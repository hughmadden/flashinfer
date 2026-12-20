"""Single-launch SM120a NVFP4/MXFP4 A16 Tensor-Core GEMV for up to 80 BF16 rows (configurable up to 128).

Streams packed E2M1 weights (`[N, K // 2]` uint8) plus F8_128x4 block scales
(E4M3 group=16 for ``recipe="nvfp4"`` or UE8M0 group=32 for ``recipe="mxfp4"``)
directly from global memory without repacking, dequantizes 8 weights per
quarter-step on-the-fly with native SM120a PTX (``cvt.rn.bf16x2.e2m1x2`` +
``cvt.rn.bf16x2.e4m3x2`` / ``cvt.rn.bf16x2.ue8m0x2`` + ``mul.bf16x2``), and
contracts against BF16 activation rows in 8-row tiles via ``bf16_mma_m16n8k16_f32``.

Two CTA layouts share the same launch/epilogue contract:
- ``n_per_cta in (16, 32)``: K-warp layout (zero barriers in the K-loop) with
  256-bit (``chunk_k=256``), 128-bit (``chunk_k=128``), or 64-bit
  (``chunk_k=64``) weight loads, optimal for small/medium ``N`` and large-vocab
  ``M <= 8`` projections.
- ``n_per_cta in (64, 128)``: 4- or 8-N-warp CTA (128 threads = 1 M-warp x 4 N-warps,
  256 threads = 2 M-warps x 4 N-warps for N=64, or 256 threads = 1 M-warp x 8 N-warps
  for N=128) with SMEM-budgeted 2-stage bank-conflict-free shared-memory activation
  staging (pipelined via ``cp.async.cg.shared.global.L2::256B``), cutting L2 activation
  traffic 4x-8x, eliminating duplicate weight LDG/dequant at N=128, and keeping register
  pressure and SMEM <= 48 KiB (2+ CTAs/SM on SM120) across ``M = 1..96``.

For ``recipe="nvfp4"``, the scalar FP32 ``global_scale`` (or its reciprocal when
``alpha_reciprocal=True``) is applied in FP32 in the epilogue before rounding to
BF16, matching ``DenseGemmKernel(weight_only="nvfp4")``. For ``recipe="mxfp4"``,
no global scale is applied or dereferenced.

When ``split_k > 1``, either SM120/SM121 DSMEM cluster reduction
(``cluster=(1, split_k, 1)``, zero scratch workspace and zero flag memset) or
L2-coherent workspace scratch with atomic arrival flags reduces FP32 partials
inside the same launch.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.atomics import ld_shared_f32
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
import b12x._lib.utils.dsmem as _dsmem
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    dsmem_partials_smem_bytes,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.math import div_rn_f32
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.sm80_pipeline import target_arch_major_minor
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    require_min_compute_sms,
    zero_u32_async,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.bf16_gemv._tensor_core import _tensors_byte_overlap

NVFP4_TC_GEMV_DEFAULT_MAX_ROWS = 80
NVFP4_TC_GEMV_MAX_ROWS = NVFP4_TC_GEMV_DEFAULT_MAX_ROWS
_NVFP4_TC_GEMV_HARD_MAX_ROWS = 128
# Keep 2-stage x_smem <= 48 KiB so SM120 (101,376 B SMEM/SM) stays >= 2 CTAs/SM.
_NVFP4_TC_GEMV_NWARP_MAX_SMEM_BYTES = 49152
_LANES = 32

MXFP4_RMSNORM_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))


def _add_f32(a: Float32, b: Float32) -> Float32:
    return a + b


def _capability_supports_mxfp4_rmsnorm(cap: tuple[int, int]) -> bool:
    return (int(cap[0]), int(cap[1])) in MXFP4_RMSNORM_SUPPORTED_CAPABILITIES


def _device_supports_mxfp4_rmsnorm(device: torch.device | int) -> bool:
    if isinstance(device, torch.device):
        return (
            device.type == "cuda"
            and _capability_supports_mxfp4_rmsnorm(target_arch_major_minor())
            and _capability_supports_mxfp4_rmsnorm(
                torch.cuda.get_device_capability(device)
            )
        )
    sm = get_sm_version(int(device))
    return _capability_supports_mxfp4_rmsnorm(
        target_arch_major_minor()
    ) and _capability_supports_mxfp4_rmsnorm((sm // 10, sm % 10))


def _verify_raw_cuda_stream_device(
    raw_handle: int, *, expected_device: torch.device, ordinal: int
) -> None:
    if not torch.cuda.is_initialized():
        raise ValueError(
            f"cannot verify CUDA device locality of raw stream handle {raw_handle:#x} for {expected_device}: CUDA is not initialized"
        )
    query_fn = getattr(cuda, "cuStreamGetDevice", None)
    if query_fn is None:
        raise ValueError(
            f"cannot verify CUDA device locality of raw stream handle {raw_handle:#x} for {expected_device}: cuStreamGetDevice is unavailable"
        )
    err, dev_id = query_fn(cuda.CUstream(raw_handle))
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise ValueError(
            f"cannot verify CUDA device locality of raw stream handle {raw_handle:#x} for {expected_device}: cuStreamGetDevice returned {err}"
        )
    if int(dev_id) != int(ordinal):
        raise ValueError(
            f"stream must reside on {expected_device}, got cuda:{int(dev_id)}"
        )


def _parse_stream_device(stream_device: object) -> torch.device:
    try:
        return torch.device(stream_device)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"stream has invalid device metadata {stream_device!r}"
        ) from exc


def _normalize_and_validate_stream(
    stream: object | None, *, expected_device: torch.device, ordinal: int
) -> int | None:
    if stream is None:
        return None
    if isinstance(stream, bool):
        raise ValueError(
            "stream must be None, a torch.cuda.Stream, CUstream, or non-negative int"
        )
    if isinstance(stream, torch.cuda.Stream):
        stream_device = getattr(stream, "device", None)
        if stream_device is None:
            raise ValueError(
                f"stream must expose a CUDA device matching {expected_device}"
            )
        resolved_dev = _parse_stream_device(stream_device)
        if resolved_dev != expected_device:
            raise ValueError(
                f"stream must reside on {expected_device}, got {resolved_dev}"
            )
        raw_handle = getattr(stream, "cuda_stream", None)
        if (
            isinstance(raw_handle, bool)
            or not isinstance(raw_handle, int)
            or raw_handle < 0
        ):
            raise ValueError(f"invalid CUDA stream handle {raw_handle!r}")
        raw_int = int(raw_handle)
        if raw_int != 0:
            _verify_raw_cuda_stream_device(
                raw_int, expected_device=expected_device, ordinal=ordinal
            )
        return raw_int
    if isinstance(stream, (int, cuda.CUstream)):
        raw_handle = int(stream)
        if raw_handle < 0:
            raise ValueError(f"invalid CUDA stream handle {raw_handle}")
        if raw_handle == 0:
            return 0
        _verify_raw_cuda_stream_device(
            raw_handle, expected_device=expected_device, ordinal=ordinal
        )
        return raw_handle
    if hasattr(stream, "cuda_stream"):
        raw_attr = getattr(stream, "cuda_stream", None)
        if isinstance(raw_attr, bool) or not isinstance(
            raw_attr, (int, cuda.CUstream)
        ):
            raise ValueError(
                f"unsupported stream object {type(stream).__name__} with invalid cuda_stream={raw_attr!r}"
            )
        raw_handle = int(raw_attr)
        if raw_handle < 0:
            raise ValueError(f"invalid CUDA stream handle {raw_handle}")
        stream_device = getattr(stream, "device", None)
        if stream_device is not None:
            resolved_dev = _parse_stream_device(stream_device)
            if resolved_dev != expected_device:
                raise ValueError(
                    f"stream must reside on {expected_device}, got {resolved_dev}"
                )
        if raw_handle != 0:
            _verify_raw_cuda_stream_device(
                raw_handle, expected_device=expected_device, ordinal=ordinal
            )
        return raw_handle
    device = getattr(stream, "device", None)
    if device is not None:
        resolved_dev = _parse_stream_device(device)
        if resolved_dev != expected_device:
            raise ValueError(
                f"stream must reside on {expected_device}, got {resolved_dev}"
            )
    raise ValueError(
        f"unsupported stream object of type {type(stream).__name__}; expected None, torch.cuda.Stream, CUstream, or int"
    )


def nvfp4_tc_gemv_n128_enabled() -> bool:
    """Return True for SM120 NVFP4 TC-GEMV N=128 + ck=128 evict_first + 2-stage pipeline."""
    return True


def nvfp4_tc_gemv_max_rows() -> int:
    """Return active row limit for NVFP4 TC-GEMV."""
    return NVFP4_TC_GEMV_MAX_ROWS


def _smem_allocator():
    memory_mod = getattr(cutlass, "memory", None)
    if memory_mod is not None and hasattr(memory_mod, "SmemAllocator"):
        return memory_mod.SmemAllocator()
    return cutlass.utils.SmemAllocator()


def nvfp4_tc_gemv_partials_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_tiles = n_per_cta // 16
    n_blocks = (int(out_features) + n_per_cta - 1) // n_per_cta
    m_tiles = (int(num_tokens) + 7) // 8
    return align_up(
        n_blocks * int(split_k) * n_tiles * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def nvfp4_tc_gemv_flags_bytes(
    out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return ((int(out_features) + n_per_cta - 1) // n_per_cta) * 4


def nvfp4_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    """Return total caller-owned scratch bytes (aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return nvfp4_tc_gemv_partials_bytes(
        num_tokens, out_features, split_k, n_per_cta
    ) + align_up(
        nvfp4_tc_gemv_flags_bytes(out_features, split_k, n_per_cta),
        SCRATCH_ALIGN_BYTES,
    )


def _uses_strided_k256(
    padded_k: int, split_k: int, mma_warps: int, n_per_cta: int
) -> bool:
    """Return whether K=256 strided warp assignment handles uneven splits or >8 warps."""
    if n_per_cta not in (16, 32) or padded_k % 256 != 0:
        return False
    chunks_total = padded_k // 256
    if chunks_total < split_k:
        return False
    if padded_k % (64 * split_k) != 0:
        return True
    if mma_warps > 8:
        return True
    return False


def effective_nvfp4_tc_gemv_chunk_k(
    padded_k: int,
    split_k: int,
    mma_warps: int,
    n_per_cta: int = 16,
    max_rows: int | None = None,
) -> int:
    padded_k = int(padded_k)
    split_k = int(split_k)
    mma_warps = int(mma_warps)
    n_per_cta = int(n_per_cta)
    if n_per_cta in (64, 128):
        max_m = ((int(max_rows) + 7) // 8) * 8 if max_rows is not None else None
        for ck in (256, 128, 64):
            if padded_k % (ck * split_k) != 0:
                continue
            # 2-stage x_smem bytes = 2 * (ck // 32) * max_m * 16 * 4 = 4 * ck * max_m.
            if (
                ck == 64
                or max_m is None
                or 4 * ck * max_m <= _NVFP4_TC_GEMV_NWARP_MAX_SMEM_BYTES
            ):
                return ck
        return 64
    if padded_k % (256 * split_k) == 0:
        chunks_256 = (padded_k // 256) // split_k
        if chunks_256 % mma_warps == 0:
            return 256
    if _uses_strided_k256(padded_k, split_k, mma_warps, n_per_cta):
        return 256
    if padded_k % (128 * split_k) == 0:
        chunks_128 = (padded_k // 128) // split_k
        if chunks_128 % mma_warps == 0:
            return 128
    return 64


def effective_nvfp4_tc_gemv_warps(
    padded_k: int,
    split_k: int,
    mma_warps: int,
    n_per_cta: int = 16,
    max_rows: int | None = None,
) -> int:
    padded_k = int(padded_k)
    split_k = int(split_k)
    mma_warps = int(mma_warps)
    n_per_cta = int(n_per_cta)
    if n_per_cta == 128:
        return 8
    if n_per_cta == 64:
        if mma_warps >= 8 and (max_rows is None or ((int(max_rows) + 7) // 8) >= 2):
            return 8
        return 4
    if _uses_strided_k256(padded_k, split_k, mma_warps, n_per_cta):
        return min(mma_warps, 16)
    chunk_k = effective_nvfp4_tc_gemv_chunk_k(
        padded_k, split_k, mma_warps, n_per_cta, max_rows=max_rows
    )
    chunks_per_split = (padded_k // chunk_k) // split_k
    w = min(mma_warps, chunks_per_split)
    while chunks_per_split % w != 0:
        w -= 1
    return w


def _nwarp_smem_u32s(
    quarters: int, max_m: int, n_tiles: int, *, use_dsmem: bool
) -> tuple[int, int]:
    """Return ``(stage_u32s, dsmem_u32s)`` for the N-warp SMEM overlay."""
    stage_u32s = quarters * max_m * 4 * 4
    max_m_tiles = max_m // 8
    dsmem_u32s = (n_tiles * max_m_tiles * _LANES * 4) if use_dsmem else 0
    return stage_u32s, dsmem_u32s


def nvfp4_tc_gemv_smem_bytes(
    max_rows: int,
    n_per_cta: int,
    padded_k: int,
    split_k: int,
    warps: int,
    *,
    use_dsmem: bool = False,
    fuse_rmsnorm: bool = False,
) -> int:
    """Return dynamic shared-memory bytes required by ``NVFP4MultiRowTCGemvKernel``."""
    n_per_cta = int(n_per_cta)
    n_tiles = max(1, n_per_cta // 16)
    max_m_tiles = (int(max_rows) + 7) // 8
    max_m = max_m_tiles * 8
    eff_warps = effective_nvfp4_tc_gemv_warps(
        padded_k, split_k, warps, n_per_cta, max_rows=max_m
    )
    if n_per_cta in (64, 128):
        chunk_k = effective_nvfp4_tc_gemv_chunk_k(
            padded_k, split_k, warps, n_per_cta, max_rows=max_m
        )
        stage_u32s, dsmem_u32s = _nwarp_smem_u32s(
            chunk_k // 32, max_m, n_tiles, use_dsmem=use_dsmem
        )
        return max(2 * stage_u32s, dsmem_u32s) * 4 + 16
    smem = dsmem_partials_smem_bytes(eff_warps, max_rows, n_tiles)
    if fuse_rmsnorm:
        smem += align_up(max_m * 4, 16)
    return smem


@dsl_user_op
def _ue8m0_to_bf16x2_sm120(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 sf;
                .reg .b32 sf_pair;
                shl.b32 sf_pair, $1, 8;
                or.b32 sf_pair, $1, sf_pair;
                cvt.u16.u32 sf, sf_pair;
                cvt.rn.bf16x2.ue8m0x2 $0, sf;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0x2_to_bf16x2_pair_sm120(scale_u16: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(scale_u16).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 sf;
            .reg .b32 both;
            cvt.u16.u32 sf, $2;
            cvt.rn.bf16x2.ue8m0x2 both, sf;
            prmt.b32 $0, both, both, 0x1010;
            prmt.b32 $1, both, both, 0x3232;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e4m3_to_bf16x2_sm120(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 sf;
                .reg .b32 sf_pair;
                shl.b32 sf_pair, $1, 8;
                or.b32 sf_pair, $1, sf_pair;
                cvt.u16.u32 sf, sf_pair;
                cvt.rn.bf16x2.e4m3x2 $0, sf;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x2_to_bf16x2_pair_sm120(scale_u16: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(scale_u16).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 sf;
            .reg .b32 both;
            cvt.u16.u32 sf, $2;
            cvt.rn.bf16x2.e4m3x2 both, sf;
            prmt.b32 $0, both, both, 0x1010;
            prmt.b32 $1, both, both, 0x3232;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e4m3x4_to_bf16x2_quad_sm120(scale_u32: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(scale_u32).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 s01, s23;
            .reg .b32 b01, b23;
            mov.b32 {s01, s23}, $4;
            cvt.rn.bf16x2.e4m3x2 b01, s01;
            cvt.rn.bf16x2.e4m3x2 b23, s23;
            prmt.b32 $0, b01, b01, 0x1010;
            prmt.b32 $1, b01, b01, 0x3232;
            prmt.b32 $2, b23, b23, 0x1010;
            prmt.b32 $3, b23, b23, 0x3232;
        }""",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _e2m1x8_scaled_to_bf16x2x4_sm120(
    packed8: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(packed8).ir_value(loc=loc, ip=ip),
            Uint32(factors_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 t1, t2, t3;
            .reg .b32 v0, v1, v2, v3;
            shr.u32 t1, $4, 8;
            shr.u32 t2, $4, 16;
            shr.u32 t3, $4, 24;
            cvt.u8.u32 b0, $4;
            cvt.u8.u32 b1, t1;
            cvt.u8.u32 b2, t2;
            cvt.u8.u32 b3, t3;
            cvt.rn.bf16x2.e2m1x2 v0, b0;
            cvt.rn.bf16x2.e2m1x2 v1, b1;
            cvt.rn.bf16x2.e2m1x2 v2, b2;
            cvt.rn.bf16x2.e2m1x2 v3, b3;
            mul.bf16x2 $0, v0, $5;
            mul.bf16x2 $1, v1, $5;
            mul.bf16x2 $2, v2, $5;
            mul.bf16x2 $3, v3, $5;
        }""",
        "=r,=r,=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_evict_last_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u16 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_noalloc_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _scale_bf16x2_by_bf16x2_f32(
    x_u32: Uint32,
    w_u32: Uint32,
    inv_rms: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(x_u32).ir_value(loc=loc, ip=ip),
                Uint32(w_u32).ir_value(loc=loc, ip=ip),
                Float32(inv_rms).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 xlo, xhi, wlo, whi;
                .reg .f32 x0, x1, w0, w1, y0, y1;
                shl.b32 xlo, $1, 16;
                and.b32 xhi, $1, 0xffff0000;
                mov.b32 x0, xlo;
                mov.b32 x1, xhi;
                shl.b32 wlo, $2, 16;
                and.b32 whi, $2, 0xffff0000;
                mov.b32 w0, wlo;
                mov.b32 w1, whi;
                mul.f32 y0, x0, $3;
                mul.f32 y1, x1, $3;
                mul.f32 y0, y0, w0;
                mul.f32 y1, y1, w1;
                cvt.rn.bf16x2.f32 $0, y1, y0;
            }""",
            "=r,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scale_bf16x2_by_f32x2(
    x_u32: Uint32,
    w0: Float32,
    w1: Float32,
    inv_rms: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(x_u32).ir_value(loc=loc, ip=ip),
                Float32(w0).ir_value(loc=loc, ip=ip),
                Float32(w1).ir_value(loc=loc, ip=ip),
                Float32(inv_rms).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 xlo, xhi;
                .reg .f32 x0, x1, y0, y1;
                shl.b32 xlo, $1, 16;
                and.b32 xhi, $1, 0xffff0000;
                mov.b32 x0, xlo;
                mov.b32 x1, xhi;
                mul.f32 y0, x0, $4;
                mul.f32 y1, x1, $4;
                mul.f32 y0, y0, $2;
                mul.f32 y1, y1, $3;
                cvt.rn.bf16x2.f32 $0, y1, y0;
            }""",
            "=r,r,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_evict_v4_u32(addr: Int64, cache_policy: Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_evict_v4_u32(addr: Int64, cache_policy: Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cp_async_cg_l2_256b(
    smem_addr: Uint32, gmem_addr: Int64, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4_u32(
    addr: Uint32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4_f32(
    addr: Uint32,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_u32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_v4_f32(
    addr: Uint32,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_wb_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _f8_128x4_offset(row: Int32, g: Int32, k_blocks4: cutlass.Constexpr[int]) -> Int64:
    tile_r = row >> Int32(7)
    tile_k = g >> Int32(2)
    r_in = row & Int32(127)
    return (
        (Int64(tile_r) * Int64(k_blocks4) + Int64(tile_k)) * Int64(32)
        + Int64(r_in & Int32(31))
    ) * Int64(16) + Int64((r_in >> Int32(5)) * Int32(4) + (g & Int32(3)))


@cute.jit
def _load_weight_chunk(
    w_base: Int64,
    row_off: Int64,
    w_off: Int64,
    chunk_k: cutlass.Constexpr[int],
    evict_first: cutlass.Constexpr[bool],
    coherent: cutlass.Constexpr[bool] = False,
    cache_policy=None,
    has_policy: cutlass.Constexpr[bool] = False,
    aligned32: cutlass.Constexpr[bool] | None = None,
):
    addr = w_base + row_off + w_off
    if cutlass.const_expr(coherent):
        if cutlass.const_expr(chunk_k == 256):
            if cutlass.const_expr(aligned32 is True):
                return _ld_global_noalloc_evict_v8_u32(addr)
            if cutlass.const_expr(aligned32 is False):
                if cutlass.const_expr(evict_first and has_policy):
                    p0, p1, p2, p3 = _ld_global_evict_v4_u32(addr, cache_policy)
                    p4, p5, p6, p7 = _ld_global_evict_v4_u32(
                        addr + Int64(16), cache_policy
                    )
                    return (p0, p1, p2, p3, p4, p5, p6, p7)
                p0, p1, p2, p3 = ld_global_v4_u32(addr)
                p4, p5, p6, p7 = ld_global_v4_u32(addr + Int64(16))
                return (p0, p1, p2, p3, p4, p5, p6, p7)
            p0 = Uint32(0)
            p1 = Uint32(0)
            p2 = Uint32(0)
            p3 = Uint32(0)
            p4 = Uint32(0)
            p5 = Uint32(0)
            p6 = Uint32(0)
            p7 = Uint32(0)
            if (w_base & Int64(31)) == Int64(0):
                p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_noalloc_evict_v8_u32(addr)
            elif cutlass.const_expr(evict_first and has_policy):
                p0, p1, p2, p3 = _ld_global_evict_v4_u32(addr, cache_policy)
                p4, p5, p6, p7 = _ld_global_evict_v4_u32(addr + Int64(16), cache_policy)
            else:
                p0, p1, p2, p3 = ld_global_v4_u32(addr)
                p4, p5, p6, p7 = ld_global_v4_u32(addr + Int64(16))
            return (p0, p1, p2, p3, p4, p5, p6, p7)
        if cutlass.const_expr(chunk_k == 128):
            if cutlass.const_expr(evict_first and has_policy):
                p0, p1, p2, p3 = _ld_global_evict_v4_u32(addr, cache_policy)
                return (p0, p1, p2, p3)
            p0, p1, p2, p3 = ld_global_v4_u32(addr)
            return (p0, p1, p2, p3)
        p0, p1 = ld_global_v2_u32(addr)
        return (p0, p1)
    if cutlass.const_expr(chunk_k == 256):
        if cutlass.const_expr(aligned32 is True):
            return ld_global_nc_noalloc_evict_first_v8_b32(addr)
        if cutlass.const_expr(aligned32 is False):
            if cutlass.const_expr(evict_first and has_policy):
                p0, p1, p2, p3 = _ld_global_nc_evict_v4_u32(addr, cache_policy)
                p4, p5, p6, p7 = _ld_global_nc_evict_v4_u32(
                    addr + Int64(16), cache_policy
                )
                return (p0, p1, p2, p3, p4, p5, p6, p7)
            p0, p1, p2, p3 = ld_global_nc_v4_u32(addr)
            p4, p5, p6, p7 = ld_global_nc_v4_u32(addr + Int64(16))
            return (p0, p1, p2, p3, p4, p5, p6, p7)
        p0 = Uint32(0)
        p1 = Uint32(0)
        p2 = Uint32(0)
        p3 = Uint32(0)
        p4 = Uint32(0)
        p5 = Uint32(0)
        p6 = Uint32(0)
        p7 = Uint32(0)
        if (w_base & Int64(31)) == Int64(0):
            p0, p1, p2, p3, p4, p5, p6, p7 = ld_global_nc_noalloc_evict_first_v8_b32(
                addr
            )
        elif cutlass.const_expr(evict_first and has_policy):
            p0, p1, p2, p3 = _ld_global_nc_evict_v4_u32(addr, cache_policy)
            p4, p5, p6, p7 = _ld_global_nc_evict_v4_u32(addr + Int64(16), cache_policy)
        else:
            p0, p1, p2, p3 = ld_global_nc_v4_u32(addr)
            p4, p5, p6, p7 = ld_global_nc_v4_u32(addr + Int64(16))
        return (p0, p1, p2, p3, p4, p5, p6, p7)
    if cutlass.const_expr(chunk_k == 128):
        if cutlass.const_expr(evict_first and has_policy):
            p0, p1, p2, p3 = _ld_global_nc_evict_v4_u32(addr, cache_policy)
            return (p0, p1, p2, p3)
        p0, p1, p2, p3 = ld_global_nc_v4_u32(addr)
        return (p0, p1, p2, p3)
    p0, p1 = _ld_global_nc_v2_u32(addr)
    return (p0, p1)


@cute.jit
def _load_scale_k256_addr(
    s_addr: Int64,
    coherent: cutlass.Constexpr[bool] = False,
    is_mxfp4: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(is_mxfp4):
        if cutlass.const_expr(coherent):
            return _ue8m0x2_to_bf16x2_pair_sm120(_ld_global_u16(s_addr))
        return _ue8m0x2_to_bf16x2_pair_sm120(_ld_global_nc_u16(s_addr))
    if cutlass.const_expr(coherent):
        return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_u32(s_addr))
    return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_nc_u32(s_addr))


@cute.jit
def _load_scale_chunk(
    s_base: Int64,
    row: Int32,
    g0: Int32,
    k_blocks4: cutlass.Constexpr[int],
    chunk_k: cutlass.Constexpr[int],
    coherent: cutlass.Constexpr[bool] = False,
    is_mxfp4: cutlass.Constexpr[bool] = False,
):
    s_addr = s_base + _f8_128x4_offset(row, g0, k_blocks4)
    if cutlass.const_expr(is_mxfp4):
        if cutlass.const_expr(coherent):
            if cutlass.const_expr(chunk_k == 256):
                return _ue8m0x2_to_bf16x2_pair_sm120(_ld_global_u16(s_addr))
            return (_ue8m0_to_bf16x2_sm120(_ld_global_u8(s_addr)),)
        if cutlass.const_expr(chunk_k == 256):
            return _ue8m0x2_to_bf16x2_pair_sm120(_ld_global_nc_u16(s_addr))
        return (_ue8m0_to_bf16x2_sm120(_ld_global_nc_u8(s_addr)),)
    if cutlass.const_expr(coherent):
        if cutlass.const_expr(chunk_k == 256):
            return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_u32(s_addr))
        if cutlass.const_expr(chunk_k == 128):
            return _e4m3x2_to_bf16x2_pair_sm120(_ld_global_u16(s_addr))
        return (_e4m3_to_bf16x2_sm120(_ld_global_u8(s_addr)),)
    if cutlass.const_expr(chunk_k == 256):
        return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_nc_u32(s_addr))
    if cutlass.const_expr(chunk_k == 128):
        return _e4m3x2_to_bf16x2_pair_sm120(_ld_global_nc_u16(s_addr))
    return (_e4m3_to_bf16x2_sm120(_ld_global_nc_u8(s_addr)),)


class NVFP4MultiRowTCGemvKernel:
    """Single-launch SM120a NVFP4/MXFP4 A16 Tensor-Core GEMV (N=16, 32, 64, or 128/CTA)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 4,
        n_per_cta: int = 16,
        alpha_reciprocal: bool = False,
        use_pdl: bool = False,
        *,
        evict_ck128: bool | None = None,
        pipeline_x: bool | None = None,
        use_dsmem: bool = False,
        recipe: str = "nvfp4",
        rmsnorm_weight_dtype: str | None = None,
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.packed_k = self.k // 2
        self.max_m_tiles = int(max_m_tiles)
        self.max_m = self.max_m_tiles * 8
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        self.recipe = str(recipe)
        self.fuse_rmsnorm = False
        self.rmsnorm_weight_dtype = None
        self.rmsnorm_weight_is_fp32 = False
        if self.recipe not in ("nvfp4", "mxfp4"):
            raise ValueError(
                f"NVFP4/MXFP4 TC-GEMV requires recipe in ('nvfp4', 'mxfp4'), got {self.recipe!r}"
            )
        self.is_mxfp4 = self.recipe == "mxfp4"
        self.alpha_reciprocal = bool(alpha_reciprocal)
        if self.is_mxfp4 and self.alpha_reciprocal:
            raise ValueError("MXFP4 TC-GEMV does not support alpha_reciprocal")
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        if self.n_per_cta not in (16, 32, 64, 128):
            raise ValueError(
                f"NVFP4 TC-GEMV requires n_per_cta in (16, 32, 64, 128), got {self.n_per_cta}"
            )
        self.n_tiles = self.n_per_cta // 16
        self.scale_group = 32 if self.is_mxfp4 else 16
        self.k_blocks4 = (self.k // self.scale_group + 3) // 4
        self.scale_shift = 2 if self.is_mxfp4 else 1
        if self.k % 64 != 0:
            raise ValueError(
                f"NVFP4 TC-GEMV requires padded_k={self.k} divisible by 64"
            )
        if self.k % (64 * self.split_k) != 0 and not (
            self.n_per_cta in (16, 32)
            and self.k % 256 == 0
            and (self.k // 256) >= self.split_k
        ):
            raise ValueError(
                f"NVFP4 TC-GEMV requires padded_k={self.k} divisible by 64*split_k "
                f"(or 256-aligned with padded_k//256 >= split_k={self.split_k})"
            )
        if self.in_features % 8 != 0 or self.in_features > self.k:
            raise ValueError("NVFP4 TC-GEMV requires 8-aligned in_features <= padded_k")
        self.strided_k256 = _uses_strided_k256(
            self.k, self.split_k, warps, self.n_per_cta
        )
        self.chunk_k = effective_nvfp4_tc_gemv_chunk_k(
            self.k, self.split_k, warps, self.n_per_cta, max_rows=self.max_m
        )
        self.quarters = self.chunk_k // 32
        self.num_scales_per_chunk = max(1, self.quarters // (4 if self.is_mxfp4 else 2))
        self.n_warp_mode = self.n_per_cta in (64, 128)
        self.n_warps = (self.n_per_cta // 16) if self.n_warp_mode else 1
        self.warps = effective_nvfp4_tc_gemv_warps(
            self.k, self.split_k, warps, self.n_per_cta, max_rows=self.max_m
        )
        self.m_warps = (self.warps // self.n_warps) if self.n_warp_mode else 1
        self.m_tiles_per_warp = (
            (self.max_m_tiles + self.m_warps - 1) // self.m_warps
            if self.n_warp_mode
            else self.max_m_tiles
        )
        self.chunks_total = self.k // self.chunk_k
        self.chunks_per_split = self.chunks_total // self.split_k
        self.chunks_per_warp = (
            self.chunks_per_split
            if self.n_warp_mode
            else self.chunks_per_split // self.warps
        )
        use_s41 = nvfp4_tc_gemv_n128_enabled()
        self.evict_ck128 = (
            (use_s41 and self.n_warp_mode and self.max_m <= 96)
            if evict_ck128 is None
            else bool(evict_ck128)
        )
        # Streaming L2::evict_first keeps activations resident in L2 for M > 16
        # and large vocab/projection matrices (>= 16 MiB) — including chunk_k=128
        # at M=60..80 (eliminates ~539 MB L2 activation thrash on Draft LM head) —
        # while letting smaller M <= 16 weights stay L2-cacheable across decode steps.
        self.evict_first = (
            (self.chunk_k == 256)
            and (self.max_m_tiles >= 3 or (self.n * self.k // 2) >= (16 << 20))
        ) or (
            self.evict_ck128
            and (self.chunk_k == 128)
            and ((self.n * self.k // 2) >= (16 << 20))
        )
        self.pipeline_x = False if pipeline_x is None else bool(pipeline_x)
        # 2-stage SMEM activation tile for n_warp_mode: [2, quarters, max_m, 4 quads, 4 u32].
        self.stage_u32s, self.nwarp_dsmem_u32s = _nwarp_smem_u32s(
            self.quarters, self.max_m, self.n_tiles, use_dsmem=self.use_dsmem
        )
        if rmsnorm_weight_dtype is not None:
            if rmsnorm_weight_dtype not in ("bfloat16", "float32"):
                raise ValueError(
                    "MXFP4 fused RMSNorm requires rmsnorm_weight_dtype in "
                    f"('bfloat16', 'float32'), got {rmsnorm_weight_dtype!r}"
                )
            if not self.is_mxfp4:
                raise ValueError("fused RMSNorm prologue requires recipe='mxfp4'")
            if self.n_per_cta not in (16, 32):
                raise ValueError(
                    "MXFP4 fused RMSNorm requires n_per_cta in (16, 32), got "
                    f"{self.n_per_cta}"
                )
            if not (1 <= self.max_m_tiles <= 2):
                raise ValueError(
                    "MXFP4 fused RMSNorm requires max_m_tiles in (1, 2) "
                    f"(max_rows <= 16), got {self.max_m_tiles}"
                )
            if self.in_features % 32 != 0:
                raise ValueError(
                    "MXFP4 fused RMSNorm requires in_features divisible by 32, got "
                    f"{self.in_features}"
                )
            if self.k % 64 != 0:
                raise ValueError(
                    "MXFP4 fused RMSNorm requires padded_k divisible by 64, got "
                    f"{self.k}"
                )
            if self.in_features > self.k:
                raise ValueError(
                    "MXFP4 fused RMSNorm requires in_features <= padded_k, got "
                    f"{self.in_features} > {self.k}"
                )
            self.fuse_rmsnorm = True
            self.rmsnorm_weight_dtype = str(rmsnorm_weight_dtype)
            self.rmsnorm_weight_is_fp32 = self.rmsnorm_weight_dtype == "float32"

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        if self.n_warp_mode:
            SharedStorage.__annotations__ = {
                "x_smem": cute.struct.Align[
                    cute.struct.MemRange[
                        Uint32, max(2 * self.stage_u32s, self.nwarp_dsmem_u32s)
                    ],
                    16,
                ],
                "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
            }
        else:
            annotations = {
                "partials": cute.struct.Align[
                    cute.struct.MemRange[
                        Float32,
                        self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles,
                    ],
                    16,
                ],
                "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
            }
            if self.fuse_rmsnorm:
                annotations["inv_rms"] = cute.struct.Align[
                    cute.struct.MemRange[Float32, self.max_m],
                    16,
                ]
            SharedStorage.__annotations__ = annotations
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        x_t = cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),)))
        out_t = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),)))
        grid = ((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1)
        block = (self.warps * _LANES, 1, 1)
        if cutlass.const_expr(self.n_warp_mode):
            if cutlass.const_expr(self.use_dsmem):
                self.kernel_nwarp(
                    x_t,
                    w_u8,
                    s_u8,
                    global_scale,
                    out_t,
                    scratch,
                    flags,
                    rows,
                    x_stride_elems,
                ).launch(
                    grid=grid,
                    block=block,
                    cluster=(1, self.split_k, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.kernel_nwarp(
                    x_t,
                    w_u8,
                    s_u8,
                    global_scale,
                    out_t,
                    scratch,
                    flags,
                    rows,
                    x_stride_elems,
                ).launch(
                    grid=grid,
                    block=block,
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
        else:
            if cutlass.const_expr(self.use_dsmem):
                self.kernel_kwarp(
                    x_t,
                    w_u8,
                    s_u8,
                    global_scale,
                    out_t,
                    scratch,
                    flags,
                    rows,
                    x_stride_elems,
                ).launch(
                    grid=grid,
                    block=block,
                    cluster=(1, self.split_k, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.kernel_kwarp(
                    x_t,
                    w_u8,
                    s_u8,
                    global_scale,
                    out_t,
                    scratch,
                    flags,
                    rows,
                    x_stride_elems,
                ).launch(
                    grid=grid,
                    block=block,
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

    @cute.jit
    def launch_rmsnorm(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rmsnorm_weight: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        rmsnorm_eps: Float32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(not self.fuse_rmsnorm or self.n_warp_mode):
            raise ValueError(
                "launch_rmsnorm requires fused K-warp MXFP4 RMSNorm kernel"
            )
        x_t = cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),)))
        out_t = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),)))
        grid = ((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1)
        block = (self.warps * _LANES, 1, 1)
        if cutlass.const_expr(self.use_dsmem):
            self.kernel_kwarp_rmsnorm(
                x_t,
                w_u8,
                s_u8,
                global_scale,
                out_t,
                scratch,
                flags,
                rmsnorm_weight,
                rows,
                x_stride_elems,
                rmsnorm_eps,
            ).launch(
                grid=grid,
                block=block,
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            self.kernel_kwarp_rmsnorm(
                x_t,
                w_u8,
                s_u8,
                global_scale,
                out_t,
                scratch,
                flags,
                rmsnorm_weight,
                rows,
                x_stride_elems,
                rmsnorm_eps,
            ).launch(
                grid=grid,
                block=block,
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel_nwarp(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        if cutlass.const_expr(self.n_warps == 8):
            n_warp = warp
            m_warp = Int32(0)
        else:
            n_warp = warp & Int32(3)
            m_warp = warp >> Int32(2)
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * self.n_per_cta
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_row_stride_bytes = x_stride_elems * Int64(2)
        split_chunk_base = Int32(k_split) * self.chunks_per_split

        storage = _smem_allocator().allocate(self._shared_storage_cls())

        x_smem_ptr = shared_ptr_to_u32(storage.x_smem.data_ptr())
        stage_bytes = Uint32(self.stage_u32s * 4)

        acc = cute.make_rmem_tensor((self.m_tiles_per_warp, 4), Float32)
        for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
            for e in cutlass.range_constexpr(4):
                acc[mt_local, e] = Float32(0.0)

        row_a = cutlass.min(first_n + n_warp * Int32(16) + group, Int32(self.n - 1))
        row_b = cutlass.min(first_n + n_warp * Int32(16) + group + 8, Int32(self.n - 1))
        row_a_off = Int64(row_a) * Int64(self.packed_k)
        row_b_off = Int64(row_b) * Int64(self.packed_k)
        s_quad_g = quad * Int32(2 if self.is_mxfp4 else 4)
        sa_row = s_base + _f8_128x4_offset(row_a, s_quad_g, self.k_blocks4)
        sb_row = s_base + _f8_128x4_offset(row_b, s_quad_g, self.k_blocks4)
        s_k256_stride = Int64(1024 if self.is_mxfp4 else 2048)

        n_threads = self.warps * _LANES
        kv_per_row = self.chunk_k // 8
        total_vecs = self.max_m * kv_per_row
        iters_x = (total_vecs + n_threads - 1) // n_threads
        q_mask = self.quarters - 1
        q_shift = 3 if self.quarters == 8 else 2 if self.quarters == 4 else 1

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Coherent loads under consumer PDL prevent ptxas from emitting
        # LDG.E.CONSTANT (ld.global.nc) and hoisting reads above ACQBULK.
        alpha_val = Float32(1.0)
        if cutlass.const_expr(not self.is_mxfp4):
            alpha_val = (
                _ld_global_f32(Int64(global_scale.toint()))
                if cutlass.const_expr(self.use_pdl)
                else _ld_global_nc_f32(Int64(global_scale.toint()))
            )
            if cutlass.const_expr(self.alpha_reciprocal):
                alpha_val = Float32(1.0) / alpha_val

        l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.evict_first)
            else Uint64(0)
        )

        if cutlass.const_expr(self.pipeline_x):
            pa_buf = cute.make_rmem_tensor((self.quarters,), Uint32)
            pb_buf = cute.make_rmem_tensor((self.quarters,), Uint32)
            sa_buf = cute.make_rmem_tensor((self.num_scales_per_chunk,), Uint32)
            sb_buf = cute.make_rmem_tensor((self.num_scales_per_chunk,), Uint32)

            # Prologue: async-load x[0] -> x_smem[0] and issue weight/scale loads for step 0.
            k_base0 = split_chunk_base * Int32(self.chunk_k)
            for xi in cutlass.range_constexpr(iters_x):
                vidx = Int32(tid) + Int32(xi * n_threads)
                if cutlass.const_expr(total_vecs % n_threads == 0) or vidx < Int32(
                    total_vecs
                ):
                    xr = vidx // Int32(kv_per_row)
                    xkv = vidx % Int32(kv_per_row)
                    k_q = k_base0 + xkv * Int32(8)
                    xqd = xkv >> Int32(q_shift)
                    xq = xkv & Int32(q_mask)
                    sm_off = Uint32(
                        ((xq * Int32(self.max_m) + xr) * Int32(4) + xqd) * Int32(16)
                    )
                    dst = x_smem_ptr + sm_off
                    if cutlass.const_expr(self.in_features == self.k):
                        tok = cutlass.min(xr, rows - 1)
                        px = (
                            x_base
                            + Int64(tok) * x_row_stride_bytes
                            + Int64(k_q) * Int64(2)
                        )
                        _cp_async_cg_l2_256b(dst, px)
                    else:
                        if k_q < Int32(self.in_features):
                            tok = cutlass.min(xr, rows - 1)
                            px = (
                                x_base
                                + Int64(tok) * x_row_stride_bytes
                                + Int64(k_q) * Int64(2)
                            )
                            _cp_async_cg_l2_256b(dst, px)
                        else:
                            _st_shared_v4_u32(
                                dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            )
            cute.arch.cp_async_commit_group()

            k_col0 = k_base0 + quad * Int32(self.chunk_k // 4)
            g0_0 = k_col0 >> Int32(5 if self.is_mxfp4 else 4)
            w_off0 = Int64(k_col0 >> Int32(1))
            pa0 = _load_weight_chunk(
                w_base,
                row_a_off,
                w_off0,
                self.chunk_k,
                self.evict_first,
                self.use_pdl,
                l2_policy,
                self.evict_first,
            )
            pb0 = _load_weight_chunk(
                w_base,
                row_b_off,
                w_off0,
                self.chunk_k,
                self.evict_first,
                self.use_pdl,
                l2_policy,
                self.evict_first,
            )
            sa0 = _load_scale_chunk(
                s_base,
                row_a,
                g0_0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
            sb0 = _load_scale_chunk(
                s_base,
                row_b,
                g0_0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
            for qi in cutlass.range_constexpr(self.quarters):
                pa_buf[qi] = pa0[qi]
                pb_buf[qi] = pb0[qi]
            for si in cutlass.range_constexpr(self.num_scales_per_chunk):
                sa_buf[si] = sa0[si]
                sb_buf[si] = sb0[si]

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            for step in cutlass.range(self.chunks_per_warp, unroll=1):
                stage = Uint32(step & Int32(1))
                s_off_base = x_smem_ptr + stage * stage_bytes
                chunk = split_chunk_base + step
                k_col = chunk * Int32(self.chunk_k) + quad * Int32(self.chunk_k // 4)
                next_step = step + Int32(1)

                if next_step < Int32(self.chunks_per_warp):
                    next_stage_ptr = x_smem_ptr + (stage ^ Uint32(1)) * stage_bytes
                    next_k_base = (split_chunk_base + next_step) * Int32(self.chunk_k)
                    for xi in cutlass.range_constexpr(iters_x):
                        vidx = Int32(tid) + Int32(xi * n_threads)
                        if cutlass.const_expr(
                            total_vecs % n_threads == 0
                        ) or vidx < Int32(total_vecs):
                            xr = vidx // Int32(kv_per_row)
                            xkv = vidx % Int32(kv_per_row)
                            k_q = next_k_base + xkv * Int32(8)
                            xqd = xkv >> Int32(q_shift)
                            xq = xkv & Int32(q_mask)
                            sm_off = Uint32(
                                ((xq * Int32(self.max_m) + xr) * Int32(4) + xqd)
                                * Int32(16)
                            )
                            dst = next_stage_ptr + sm_off
                            if cutlass.const_expr(self.in_features == self.k):
                                tok = cutlass.min(xr, rows - 1)
                                px = (
                                    x_base
                                    + Int64(tok) * x_row_stride_bytes
                                    + Int64(k_q) * Int64(2)
                                )
                                _cp_async_cg_l2_256b(dst, px)
                            else:
                                if k_q < Int32(self.in_features):
                                    tok = cutlass.min(xr, rows - 1)
                                    px = (
                                        x_base
                                        + Int64(tok) * x_row_stride_bytes
                                        + Int64(k_q) * Int64(2)
                                    )
                                    _cp_async_cg_l2_256b(dst, px)
                                else:
                                    _st_shared_v4_u32(
                                        dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                                    )
                    cute.arch.cp_async_commit_group()

                for q in cutlass.range_constexpr(self.quarters):
                    wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                        pa_buf[q], sa_buf[q >> self.scale_shift]
                    )
                    wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                        pb_buf[q], sb_buf[q >> self.scale_shift]
                    )
                    if cutlass.const_expr(self.in_features < self.k):
                        k_q = k_col + Int32(q * 8)
                        if k_q >= Int32(self.in_features):
                            wa0, wa1, wa2, wa3 = (
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            wb0, wb1, wb2, wb3 = (
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                    if cutlass.const_expr(q == self.quarters - 1):
                        if next_step < Int32(self.chunks_per_warp):
                            next_chunk = split_chunk_base + next_step
                            next_k_col = next_chunk * Int32(
                                self.chunk_k
                            ) + quad * Int32(self.chunk_k // 4)
                            next_g0 = next_k_col >> Int32(5 if self.is_mxfp4 else 4)
                            next_w_off = Int64(next_k_col >> Int32(1))
                            pan = _load_weight_chunk(
                                w_base,
                                row_a_off,
                                next_w_off,
                                self.chunk_k,
                                self.evict_first,
                                self.use_pdl,
                                l2_policy,
                                self.evict_first,
                            )
                            pbn = _load_weight_chunk(
                                w_base,
                                row_b_off,
                                next_w_off,
                                self.chunk_k,
                                self.evict_first,
                                self.use_pdl,
                                l2_policy,
                                self.evict_first,
                            )
                            san = _load_scale_chunk(
                                s_base,
                                row_a,
                                next_g0,
                                self.k_blocks4,
                                self.chunk_k,
                                self.use_pdl,
                                self.is_mxfp4,
                            )
                            sbn = _load_scale_chunk(
                                s_base,
                                row_b,
                                next_g0,
                                self.k_blocks4,
                                self.chunk_k,
                                self.use_pdl,
                                self.is_mxfp4,
                            )
                            for qi in cutlass.range_constexpr(self.quarters):
                                pa_buf[qi] = pan[qi]
                                pb_buf[qi] = pbn[qi]
                            for si in cutlass.range_constexpr(
                                self.num_scales_per_chunk
                            ):
                                sa_buf[si] = san[si]
                                sb_buf[si] = sbn[si]
                    for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                        mt = (
                            Int32(mt_local)
                            if cutlass.const_expr(self.m_warps == 1)
                            else m_warp + Int32(mt_local * self.m_warps)
                        )
                        if cutlass.const_expr(
                            self.m_warps == 1
                            or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                        ) or mt < Int32(self.max_m_tiles):
                            xr = mt * Int32(8) + group
                            sm_off = Uint32(
                                ((Int32(q) * Int32(self.max_m) + xr) * Int32(4) + quad)
                                * Int32(16)
                            )
                            x0, x1, x2, x3 = _ld_shared_v4_u32(s_off_base + sm_off)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[mt_local, 0],
                                acc[mt_local, 1],
                                acc[mt_local, 2],
                                acc[mt_local, 3],
                                wa0,
                                wb0,
                                wa1,
                                wb1,
                                x0,
                                x1,
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa2,
                                wb2,
                                wa3,
                                wb3,
                                x2,
                                x3,
                            )
                            (
                                acc[mt_local, 0],
                                acc[mt_local, 1],
                                acc[mt_local, 2],
                                acc[mt_local, 3],
                            ) = a0, a1, a2, a3

                if next_step < Int32(self.chunks_per_warp):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
        else:
            for step in cutlass.range(self.chunks_per_warp, unroll=1):
                stage = Uint32(step & Int32(1))
                s_off_base = x_smem_ptr + stage * stage_bytes
                chunk = split_chunk_base + step
                k_base = chunk * Int32(self.chunk_k)

                for xi in cutlass.range_constexpr(iters_x):
                    vidx = Int32(tid) + Int32(xi * n_threads)
                    if cutlass.const_expr(total_vecs % n_threads == 0) or vidx < Int32(
                        total_vecs
                    ):
                        xr = vidx // Int32(kv_per_row)
                        xkv = vidx % Int32(kv_per_row)
                        k_q = k_base + xkv * Int32(8)
                        vx0, vx1, vx2, vx3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.k
                        ) or k_q < Int32(self.in_features):
                            tok = cutlass.min(xr, rows - 1)
                            px = (
                                x_base
                                + Int64(tok) * x_row_stride_bytes
                                + Int64(k_q) * Int64(2)
                            )
                            if cutlass.const_expr(self.use_pdl):
                                vx0, vx1, vx2, vx3 = ld_global_v4_u32(px)
                            else:
                                vx0, vx1, vx2, vx3 = _ld_global_nc_evict_last_v4_u32(px)
                        xqd = xkv >> Int32(q_shift)
                        xq = xkv & Int32(q_mask)
                        sm_off = Uint32(
                            ((xq * Int32(self.max_m) + xr) * Int32(4) + xqd) * Int32(16)
                        )
                        _st_shared_v4_u32(s_off_base + sm_off, vx0, vx1, vx2, vx3)

                k_col = k_base + quad * Int32(self.chunk_k // 4)
                w_off = Int64(k_col >> Int32(1))
                pa = _load_weight_chunk(
                    w_base,
                    row_a_off,
                    w_off,
                    self.chunk_k,
                    self.evict_first,
                    self.use_pdl,
                    l2_policy,
                    self.evict_first,
                )
                pb = _load_weight_chunk(
                    w_base,
                    row_b_off,
                    w_off,
                    self.chunk_k,
                    self.evict_first,
                    self.use_pdl,
                    l2_policy,
                    self.evict_first,
                )
                if cutlass.const_expr(self.chunk_k == 256):
                    s_off = Int64(chunk) * s_k256_stride
                    sa = _load_scale_k256_addr(
                        sa_row + s_off, self.use_pdl, self.is_mxfp4
                    )
                    sb = _load_scale_k256_addr(
                        sb_row + s_off, self.use_pdl, self.is_mxfp4
                    )
                else:
                    g0 = k_col >> Int32(5 if self.is_mxfp4 else 4)
                    sa = _load_scale_chunk(
                        s_base,
                        row_a,
                        g0,
                        self.k_blocks4,
                        self.chunk_k,
                        self.use_pdl,
                        self.is_mxfp4,
                    )
                    sb = _load_scale_chunk(
                        s_base,
                        row_b,
                        g0,
                        self.k_blocks4,
                        self.chunk_k,
                        self.use_pdl,
                        self.is_mxfp4,
                    )

                cute.arch.sync_threads()

                for q in cutlass.range_constexpr(self.quarters):
                    wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                        pa[q], sa[q >> self.scale_shift]
                    )
                    wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                        pb[q], sb[q >> self.scale_shift]
                    )
                    if cutlass.const_expr(self.in_features < self.k):
                        k_q = k_col + Int32(q * 8)
                        if k_q >= Int32(self.in_features):
                            wa0, wa1, wa2, wa3 = (
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            wb0, wb1, wb2, wb3 = (
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                    for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                        mt = (
                            Int32(mt_local)
                            if cutlass.const_expr(self.m_warps == 1)
                            else m_warp + Int32(mt_local * self.m_warps)
                        )
                        if cutlass.const_expr(
                            self.m_warps == 1
                            or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                        ) or mt < Int32(self.max_m_tiles):
                            xr = mt * Int32(8) + group
                            sm_off = Uint32(
                                ((Int32(q) * Int32(self.max_m) + xr) * Int32(4) + quad)
                                * Int32(16)
                            )
                            x0, x1, x2, x3 = _ld_shared_v4_u32(s_off_base + sm_off)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[mt_local, 0],
                                acc[mt_local, 1],
                                acc[mt_local, 2],
                                acc[mt_local, 3],
                                wa0,
                                wb0,
                                wa1,
                                wb1,
                                x0,
                                x1,
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa2,
                                wb2,
                                wa3,
                                wb3,
                                x2,
                                x3,
                            )
                            (
                                acc[mt_local, 0],
                                acc[mt_local, 1],
                                acc[mt_local, 2],
                                acc[mt_local, 3],
                            ) = a0, a1, a2, a3

        if cutlass.const_expr(self.split_k == 1):
            for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                mt = (
                    Int32(mt_local)
                    if cutlass.const_expr(self.m_warps == 1)
                    else m_warp + Int32(mt_local * self.m_warps)
                )
                if cutlass.const_expr(
                    self.m_warps == 1
                    or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                ) or mt < Int32(self.max_m_tiles):
                    for e in cutlass.range_constexpr(4):
                        feature = (
                            first_n + n_warp * Int32(16) + group + (8 if e >= 2 else 0)
                        )
                        row = mt * Int32(8) + quad * 2 + (e % 2)
                        if feature < self.n and row < rows:
                            val = (
                                acc[mt_local, e]
                                if cutlass.const_expr(self.is_mxfp4)
                                else acc[mt_local, e] * alpha_val
                            )
                            out[Int64(row) * Int64(self.n) + Int64(feature)] = val.to(
                                BFloat16
                            )
        elif cutlass.const_expr(self.use_dsmem):
            # Ensure all warps finish reading x_smem before reusing it for DSMEM partials.
            cute.arch.sync_threads()
            for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                mt = (
                    Int32(mt_local)
                    if cutlass.const_expr(self.m_warps == 1)
                    else m_warp + Int32(mt_local * self.m_warps)
                )
                if cutlass.const_expr(
                    self.m_warps == 1
                    or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                ) or mt < Int32(self.max_m_tiles):
                    slot_idx = n_warp * Int32(self.max_m_tiles) + mt
                    s_off = x_smem_ptr + Uint32((slot_idx * _LANES + lane) * 16)
                    _st_shared_v4_f32(
                        s_off,
                        acc[mt_local, 0],
                        acc[mt_local, 1],
                        acc[mt_local, 2],
                        acc[mt_local, 3],
                    )
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                f_lo = first_n + n_warp * Int32(16) + group
                f_hi = f_lo + Int32(8)
                for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                    mt = (
                        Int32(mt_local)
                        if cutlass.const_expr(self.m_warps == 1)
                        else m_warp + Int32(mt_local * self.m_warps)
                    )
                    if cutlass.const_expr(
                        self.m_warps == 1
                        or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                    ) or mt < Int32(self.max_m_tiles):
                        slot_idx = n_warp * Int32(self.max_m_tiles) + mt
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        dsm_off = Int32(x_smem_ptr) + Int32(
                            (slot_idx * _LANES + lane) * 16
                        )
                        for sp in cutlass.range_constexpr(self.split_k):
                            v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        r0 = mt * Int32(8) + quad * 2
                        r1 = r0 + 1
                        if cutlass.const_expr(not self.is_mxfp4):
                            s0 = s0 * alpha_val
                            s1 = s1 * alpha_val
                            s2 = s2 * alpha_val
                            s3 = s3 * alpha_val
                        if f_lo < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = s0.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = s1.to(
                                    BFloat16
                                )
                        if f_hi < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = s2.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = s3.to(
                                    BFloat16
                                )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                mt = (
                    Int32(mt_local)
                    if cutlass.const_expr(self.m_warps == 1)
                    else m_warp + Int32(mt_local * self.m_warps)
                )
                if cutlass.const_expr(
                    self.m_warps == 1
                    or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                ) or mt < Int32(self.max_m_tiles):
                    slot_idx = n_warp * Int32(self.max_m_tiles) + mt
                    vaddr = scratch_base + (
                        sbase + Int64((slot_idx * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(
                        vaddr,
                        acc[mt_local, 0],
                        acc[mt_local, 1],
                        acc[mt_local, 2],
                        acc[mt_local, 3],
                    )
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                f_lo = first_n + n_warp * Int32(16) + group
                f_hi = f_lo + Int32(8)
                for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                    mt = (
                        Int32(mt_local)
                        if cutlass.const_expr(self.m_warps == 1)
                        else m_warp + Int32(mt_local * self.m_warps)
                    )
                    if cutlass.const_expr(
                        self.m_warps == 1
                        or (mt_local + 1) * self.m_warps <= self.max_m_tiles
                    ) or mt < Int32(self.max_m_tiles):
                        slot_idx = n_warp * Int32(self.max_m_tiles) + mt
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        lane_off = Int64((slot_idx * _LANES + lane) * 4)
                        for sp in cutlass.range_constexpr(self.split_k):
                            raddr = scratch_base + (
                                tbase + Int64(sp) * tile_elems + lane_off
                            ) * Int64(4)
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        r0 = mt * Int32(8) + quad * 2
                        r1 = r0 + 1
                        if cutlass.const_expr(not self.is_mxfp4):
                            s0 = s0 * alpha_val
                            s1 = s1 * alpha_val
                            s2 = s2 * alpha_val
                            s3 = s3 * alpha_val
                        if f_lo < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = s0.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = s1.to(
                                    BFloat16
                                )
                        if f_hi < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = s2.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = s3.to(
                                    BFloat16
                                )
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))

    @cute.jit
    def _mma_kwarp_chunk_n1(
        self,
        acc: cute.Tensor,
        w_base: Int64,
        row_a_off: Int64,
        row_b_off: Int64,
        s_base: Int64,
        sa_row: Int64,
        sb_row: Int64,
        row_a: Int32,
        row_b: Int32,
        chunk: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
        rmsnorm_weight_base: Int64,
        inv_rms_addr: Uint32,
    ):
        k_col = chunk * Int32(self.chunk_k) + quad * Int32(self.chunk_k // 4)
        w_off = Int64(k_col >> Int32(1))
        pa = _load_weight_chunk(
            w_base,
            row_a_off,
            w_off,
            self.chunk_k,
            self.evict_first,
            self.use_pdl,
            aligned32=aligned32,
        )
        pb = _load_weight_chunk(
            w_base,
            row_b_off,
            w_off,
            self.chunk_k,
            self.evict_first,
            self.use_pdl,
            aligned32=aligned32,
        )
        if cutlass.const_expr(self.chunk_k == 256):
            s_off = Int64(chunk) * Int64(1024 if self.is_mxfp4 else 2048)
            sa = _load_scale_k256_addr(sa_row + s_off, self.use_pdl, self.is_mxfp4)
            sb = _load_scale_k256_addr(sb_row + s_off, self.use_pdl, self.is_mxfp4)
        else:
            g0 = k_col >> Int32(5 if self.is_mxfp4 else 4)
            sa = _load_scale_chunk(
                s_base,
                row_a,
                g0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
            sb = _load_scale_chunk(
                s_base,
                row_b,
                g0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
        x_off = Int64(k_col) * Int64(2)
        for q in cutlass.range_constexpr(self.quarters):
            wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                pa[q], sa[q >> self.scale_shift]
            )
            wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                pb[q], sb[q >> self.scale_shift]
            )
            k_q = k_col + Int32(q * 8)
            q_off = x_off + Int64(q * 16)
            rw0 = Uint32(0)
            rw1 = Uint32(0)
            rw2 = Uint32(0)
            rw3 = Uint32(0)
            rf0 = Float32(0.0)
            rf1 = Float32(0.0)
            rf2 = Float32(0.0)
            rf3 = Float32(0.0)
            rf4 = Float32(0.0)
            rf5 = Float32(0.0)
            rf6 = Float32(0.0)
            rf7 = Float32(0.0)
            if cutlass.const_expr(self.fuse_rmsnorm):
                if cutlass.const_expr(self.in_features == self.k) or k_q < Int32(
                    self.in_features
                ):
                    rw_addr = rmsnorm_weight_base + Int64(k_q) * Int64(
                        4 if self.rmsnorm_weight_is_fp32 else 2
                    )
                    if cutlass.const_expr(self.rmsnorm_weight_is_fp32):
                        if cutlass.const_expr(self.use_pdl):
                            rf0, rf1, rf2, rf3 = _ld_global_v4_f32(rw_addr)
                            rf4, rf5, rf6, rf7 = _ld_global_v4_f32(
                                rw_addr + Int64(16)
                            )
                        else:
                            rf0, rf1, rf2, rf3 = _ld_global_nc_v4_f32(rw_addr)
                            rf4, rf5, rf6, rf7 = _ld_global_nc_v4_f32(
                                rw_addr + Int64(16)
                            )
                    else:
                        if cutlass.const_expr(self.use_pdl):
                            rw0, rw1, rw2, rw3 = ld_global_v4_u32(rw_addr)
                        else:
                            rw0, rw1, rw2, rw3 = ld_global_nc_v4_u32(rw_addr)
            if cutlass.const_expr(self.in_features < self.k):
                if k_q >= Int32(self.in_features):
                    wa0, wa1, wa2, wa3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    wb0, wb1, wb2, wb3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                px = x_base + Int64(token) * x_row_stride_bytes + q_off
                x0 = Uint32(0)
                x1 = Uint32(0)
                x2 = Uint32(0)
                x3 = Uint32(0)
                if cutlass.const_expr(self.in_features == self.k) or k_q < Int32(
                    self.in_features
                ):
                    if cutlass.const_expr(self.use_pdl):
                        x0, x1, x2, x3 = ld_global_v4_u32(px)
                    else:
                        x0, x1, x2, x3 = _ld_global_nc_evict_last_v4_u32(px)
                    if cutlass.const_expr(self.fuse_rmsnorm):
                        row_inv = ld_shared_f32(
                            Int32(inv_rms_addr) + token * Int32(4)
                        )
                        if cutlass.const_expr(self.rmsnorm_weight_is_fp32):
                            x0 = _scale_bf16x2_by_f32x2(x0, rf0, rf1, row_inv)
                            x1 = _scale_bf16x2_by_f32x2(x1, rf2, rf3, row_inv)
                            x2 = _scale_bf16x2_by_f32x2(x2, rf4, rf5, row_inv)
                            x3 = _scale_bf16x2_by_f32x2(x3, rf6, rf7, row_inv)
                        else:
                            x0 = _scale_bf16x2_by_bf16x2_f32(x0, rw0, row_inv)
                            x1 = _scale_bf16x2_by_bf16x2_f32(x1, rw1, row_inv)
                            x2 = _scale_bf16x2_by_bf16x2_f32(x2, rw2, row_inv)
                            x3 = _scale_bf16x2_by_bf16x2_f32(x3, rw3, row_inv)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, mt, 0],
                    acc[0, mt, 1],
                    acc[0, mt, 2],
                    acc[0, mt, 3],
                    wa0,
                    wb0,
                    wa1,
                    wb1,
                    x0,
                    x1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa2,
                    wb2,
                    wa3,
                    wb3,
                    x2,
                    x3,
                )
                (
                    acc[0, mt, 0],
                    acc[0, mt, 1],
                    acc[0, mt, 2],
                    acc[0, mt, 3],
                ) = (a0, a1, a2, a3)

    @cute.jit
    def _mma_kwarp_chunk_n2(
        self,
        acc: cute.Tensor,
        x_buf: cute.Tensor,
        w_base: Int64,
        row_a0_off: Int64,
        row_b0_off: Int64,
        row_a1_off: Int64,
        row_b1_off: Int64,
        s_base: Int64,
        sa0_row: Int64,
        sb0_row: Int64,
        sa1_row: Int64,
        sb1_row: Int64,
        row_a0: Int32,
        row_b0: Int32,
        row_a1: Int32,
        row_b1: Int32,
        chunk: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
        rmsnorm_weight_base: Int64,
        inv_rms_addr: Uint32,
    ):
        k_col = chunk * Int32(self.chunk_k) + quad * Int32(self.chunk_k // 4)
        w_off = Int64(k_col >> Int32(1))
        pa = _load_weight_chunk(
            w_base,
            row_a0_off,
            w_off,
            self.chunk_k,
            self.evict_first,
            self.use_pdl,
            aligned32=aligned32,
        )
        pb = _load_weight_chunk(
            w_base,
            row_b0_off,
            w_off,
            self.chunk_k,
            self.evict_first,
            self.use_pdl,
            aligned32=aligned32,
        )
        pc = _load_weight_chunk(
            w_base,
            row_a1_off,
            w_off,
            self.chunk_k,
            self.evict_first,
            self.use_pdl,
            aligned32=aligned32,
        )
        pd = _load_weight_chunk(
            w_base,
            row_b1_off,
            w_off,
            self.chunk_k,
            self.evict_first,
            self.use_pdl,
            aligned32=aligned32,
        )
        if cutlass.const_expr(self.chunk_k == 256):
            s_off = Int64(chunk) * Int64(1024 if self.is_mxfp4 else 2048)
            sa0 = _load_scale_k256_addr(sa0_row + s_off, self.use_pdl, self.is_mxfp4)
            sb0 = _load_scale_k256_addr(sb0_row + s_off, self.use_pdl, self.is_mxfp4)
            sa1 = _load_scale_k256_addr(sa1_row + s_off, self.use_pdl, self.is_mxfp4)
            sb1 = _load_scale_k256_addr(sb1_row + s_off, self.use_pdl, self.is_mxfp4)
        else:
            g0 = k_col >> Int32(5 if self.is_mxfp4 else 4)
            sa0 = _load_scale_chunk(
                s_base,
                row_a0,
                g0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
            sb0 = _load_scale_chunk(
                s_base,
                row_b0,
                g0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
            sa1 = _load_scale_chunk(
                s_base,
                row_a1,
                g0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
            sb1 = _load_scale_chunk(
                s_base,
                row_b1,
                g0,
                self.k_blocks4,
                self.chunk_k,
                self.use_pdl,
                self.is_mxfp4,
            )
        x_off = Int64(k_col) * Int64(2)
        for q in cutlass.range_constexpr(self.quarters):
            k_q = k_col + Int32(q * 8)
            q_off = x_off + Int64(q * 16)
            rw0 = Uint32(0)
            rw1 = Uint32(0)
            rw2 = Uint32(0)
            rw3 = Uint32(0)
            rf0 = Float32(0.0)
            rf1 = Float32(0.0)
            rf2 = Float32(0.0)
            rf3 = Float32(0.0)
            rf4 = Float32(0.0)
            rf5 = Float32(0.0)
            rf6 = Float32(0.0)
            rf7 = Float32(0.0)
            if cutlass.const_expr(self.fuse_rmsnorm):
                if cutlass.const_expr(self.in_features == self.k) or k_q < Int32(
                    self.in_features
                ):
                    rw_addr = rmsnorm_weight_base + Int64(k_q) * Int64(
                        4 if self.rmsnorm_weight_is_fp32 else 2
                    )
                    if cutlass.const_expr(self.rmsnorm_weight_is_fp32):
                        if cutlass.const_expr(self.use_pdl):
                            rf0, rf1, rf2, rf3 = _ld_global_v4_f32(rw_addr)
                            rf4, rf5, rf6, rf7 = _ld_global_v4_f32(
                                rw_addr + Int64(16)
                            )
                        else:
                            rf0, rf1, rf2, rf3 = _ld_global_nc_v4_f32(rw_addr)
                            rf4, rf5, rf6, rf7 = _ld_global_nc_v4_f32(
                                rw_addr + Int64(16)
                            )
                    else:
                        if cutlass.const_expr(self.use_pdl):
                            rw0, rw1, rw2, rw3 = ld_global_v4_u32(rw_addr)
                        else:
                            rw0, rw1, rw2, rw3 = ld_global_nc_v4_u32(rw_addr)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                px = x_base + Int64(token) * x_row_stride_bytes + q_off
                x0 = Uint32(0)
                x1 = Uint32(0)
                x2 = Uint32(0)
                x3 = Uint32(0)
                if cutlass.const_expr(self.in_features == self.k) or k_q < Int32(
                    self.in_features
                ):
                    if cutlass.const_expr(self.use_pdl):
                        x0, x1, x2, x3 = ld_global_v4_u32(px)
                    else:
                        x0, x1, x2, x3 = _ld_global_nc_evict_last_v4_u32(px)
                    if cutlass.const_expr(self.fuse_rmsnorm):
                        row_inv = ld_shared_f32(
                            Int32(inv_rms_addr) + token * Int32(4)
                        )
                        if cutlass.const_expr(self.rmsnorm_weight_is_fp32):
                            x0 = _scale_bf16x2_by_f32x2(x0, rf0, rf1, row_inv)
                            x1 = _scale_bf16x2_by_f32x2(x1, rf2, rf3, row_inv)
                            x2 = _scale_bf16x2_by_f32x2(x2, rf4, rf5, row_inv)
                            x3 = _scale_bf16x2_by_f32x2(x3, rf6, rf7, row_inv)
                        else:
                            x0 = _scale_bf16x2_by_bf16x2_f32(x0, rw0, row_inv)
                            x1 = _scale_bf16x2_by_bf16x2_f32(x1, rw1, row_inv)
                            x2 = _scale_bf16x2_by_bf16x2_f32(x2, rw2, row_inv)
                            x3 = _scale_bf16x2_by_bf16x2_f32(x3, rw3, row_inv)
                x_buf[mt, 0], x_buf[mt, 1], x_buf[mt, 2], x_buf[mt, 3] = (
                    x0,
                    x1,
                    x2,
                    x3,
                )
            # N-tile 0
            wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                pa[q], sa0[q >> self.scale_shift]
            )
            wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                pb[q], sb0[q >> self.scale_shift]
            )
            if cutlass.const_expr(self.in_features < self.k):
                if k_q >= Int32(self.in_features):
                    wa0, wa1, wa2, wa3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    wb0, wb1, wb2, wb3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, mt, 0],
                    acc[0, mt, 1],
                    acc[0, mt, 2],
                    acc[0, mt, 3],
                    wa0,
                    wb0,
                    wa1,
                    wb1,
                    x_buf[mt, 0],
                    x_buf[mt, 1],
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa2,
                    wb2,
                    wa3,
                    wb3,
                    x_buf[mt, 2],
                    x_buf[mt, 3],
                )
                (
                    acc[0, mt, 0],
                    acc[0, mt, 1],
                    acc[0, mt, 2],
                    acc[0, mt, 3],
                ) = (a0, a1, a2, a3)
            # N-tile 1
            wc0, wc1, wc2, wc3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                pc[q], sa1[q >> self.scale_shift]
            )
            wd0, wd1, wd2, wd3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                pd[q], sb1[q >> self.scale_shift]
            )
            if cutlass.const_expr(self.in_features < self.k):
                if k_q >= Int32(self.in_features):
                    wc0, wc1, wc2, wc3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    wd0, wd1, wd2, wd3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[1, mt, 0],
                    acc[1, mt, 1],
                    acc[1, mt, 2],
                    acc[1, mt, 3],
                    wc0,
                    wd0,
                    wc1,
                    wd1,
                    x_buf[mt, 0],
                    x_buf[mt, 1],
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    wc2,
                    wd2,
                    wc3,
                    wd3,
                    x_buf[mt, 2],
                    x_buf[mt, 3],
                )
                (
                    acc[1, mt, 0],
                    acc[1, mt, 1],
                    acc[1, mt, 2],
                    acc[1, mt, 3],
                ) = (a0, a1, a2, a3)

    @cute.jit
    def _run_kwarp_loop_n1(
        self,
        acc: cute.Tensor,
        w_base: Int64,
        row_a_off: Int64,
        row_b_off: Int64,
        s_base: Int64,
        sa_row: Int64,
        sb_row: Int64,
        row_a: Int32,
        row_b: Int32,
        k_split: Int32,
        warp: Int32,
        split_chunk_base: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
        rmsnorm_weight_base: Int64,
        inv_rms_addr: Uint32,
    ):
        if cutlass.const_expr(self.strided_k256):
            if cutlass.const_expr(self.split_k == 1):
                start_c = Int32(0)
                end_c = Int32(self.chunks_total)
            else:
                base_c = Int32(self.chunks_total // self.split_k)
                rem_c = Int32(self.chunks_total % self.split_k)
                start_c = k_split * base_c + cutlass.min(k_split, rem_c)
                end_c = start_c + base_c + (Int32(1) if k_split < rem_c else Int32(0))
            chunk = start_c + warp
            while chunk < end_c:
                self._mma_kwarp_chunk_n1(
                    acc,
                    w_base,
                    row_a_off,
                    row_b_off,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    chunk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    aligned32,
                    rmsnorm_weight_base,
                    inv_rms_addr,
                )
                chunk = chunk + Int32(self.warps)
        else:
            for step in cutlass.range(self.chunks_per_warp, unroll=1):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                self._mma_kwarp_chunk_n1(
                    acc,
                    w_base,
                    row_a_off,
                    row_b_off,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    chunk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    aligned32,
                    rmsnorm_weight_base,
                    inv_rms_addr,
                )

    @cute.jit
    def _run_kwarp_loop_n2(
        self,
        acc: cute.Tensor,
        x_buf: cute.Tensor,
        w_base: Int64,
        row_a0_off: Int64,
        row_b0_off: Int64,
        row_a1_off: Int64,
        row_b1_off: Int64,
        s_base: Int64,
        sa0_row: Int64,
        sb0_row: Int64,
        sa1_row: Int64,
        sb1_row: Int64,
        row_a0: Int32,
        row_b0: Int32,
        row_a1: Int32,
        row_b1: Int32,
        k_split: Int32,
        warp: Int32,
        split_chunk_base: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
        rmsnorm_weight_base: Int64,
        inv_rms_addr: Uint32,
    ):
        if cutlass.const_expr(self.strided_k256):
            if cutlass.const_expr(self.split_k == 1):
                start_c = Int32(0)
                end_c = Int32(self.chunks_total)
            else:
                base_c = Int32(self.chunks_total // self.split_k)
                rem_c = Int32(self.chunks_total % self.split_k)
                start_c = k_split * base_c + cutlass.min(k_split, rem_c)
                end_c = start_c + base_c + (Int32(1) if k_split < rem_c else Int32(0))
            chunk = start_c + warp
            while chunk < end_c:
                self._mma_kwarp_chunk_n2(
                    acc,
                    x_buf,
                    w_base,
                    row_a0_off,
                    row_b0_off,
                    row_a1_off,
                    row_b1_off,
                    s_base,
                    sa0_row,
                    sb0_row,
                    sa1_row,
                    sb1_row,
                    row_a0,
                    row_b0,
                    row_a1,
                    row_b1,
                    chunk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    aligned32,
                    rmsnorm_weight_base,
                    inv_rms_addr,
                )
                chunk = chunk + Int32(self.warps)
        else:
            for step in cutlass.range(self.chunks_per_warp, unroll=1):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                self._mma_kwarp_chunk_n2(
                    acc,
                    x_buf,
                    w_base,
                    row_a0_off,
                    row_b0_off,
                    row_a1_off,
                    row_b1_off,
                    s_base,
                    sa0_row,
                    sb0_row,
                    sa1_row,
                    sb1_row,
                    row_a0,
                    row_b0,
                    row_a1,
                    row_b1,
                    chunk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    aligned32,
                    rmsnorm_weight_base,
                    inv_rms_addr,
                )

    @cute.kernel
    def kernel_kwarp(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * self.n_per_cta
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_row_stride_bytes = x_stride_elems * Int64(2)
        split_chunk_base = Int32(k_split) * self.chunks_per_split
        s_quad_g = quad * Int32(2 if self.is_mxfp4 else 4)

        storage = _smem_allocator().allocate(self._shared_storage_cls())
        partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())

        # K-warp mode (n_per_cta in (16, 32)): zero barriers in the K-loop.
        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        alpha_val = Float32(1.0)
        if cutlass.const_expr(not self.is_mxfp4):
            alpha_val = (
                _ld_global_f32(Int64(global_scale.toint()))
                if cutlass.const_expr(self.use_pdl)
                else _ld_global_nc_f32(Int64(global_scale.toint()))
            )
            if cutlass.const_expr(self.alpha_reciprocal):
                alpha_val = Float32(1.0) / alpha_val

        if cutlass.const_expr(self.n_tiles == 1):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a_off = Int64(row_a) * Int64(self.packed_k)
            row_b_off = Int64(row_b) * Int64(self.packed_k)
            sa_row = s_base + _f8_128x4_offset(row_a, s_quad_g, self.k_blocks4)
            sb_row = s_base + _f8_128x4_offset(row_b, s_quad_g, self.k_blocks4)
            if cutlass.const_expr(self.chunk_k == 256):
                if (w_base & Int64(31)) == Int64(0):
                    self._run_kwarp_loop_n1(
                        acc,
                        w_base,
                        row_a_off,
                        row_b_off,
                        s_base,
                        sa_row,
                        sb_row,
                        row_a,
                        row_b,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        True,
                        Int64(0),
                        Uint32(0),
                    )
                else:
                    self._run_kwarp_loop_n1(
                        acc,
                        w_base,
                        row_a_off,
                        row_b_off,
                        s_base,
                        sa_row,
                        sb_row,
                        row_a,
                        row_b,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        False,
                        Int64(0),
                        Uint32(0),
                    )
            else:
                self._run_kwarp_loop_n1(
                    acc,
                    w_base,
                    row_a_off,
                    row_b_off,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    Int32(k_split),
                    warp,
                    split_chunk_base,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    False,
                    Int64(0),
                    Uint32(0),
                )
        else:
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
            row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
            row_a0_off = Int64(row_a0) * Int64(self.packed_k)
            row_b0_off = Int64(row_b0) * Int64(self.packed_k)
            row_a1_off = Int64(row_a1) * Int64(self.packed_k)
            row_b1_off = Int64(row_b1) * Int64(self.packed_k)
            sa0_row = s_base + _f8_128x4_offset(row_a0, s_quad_g, self.k_blocks4)
            sb0_row = s_base + _f8_128x4_offset(row_b0, s_quad_g, self.k_blocks4)
            sa1_row = s_base + _f8_128x4_offset(row_a1, s_quad_g, self.k_blocks4)
            sb1_row = s_base + _f8_128x4_offset(row_b1, s_quad_g, self.k_blocks4)
            x_buf = cute.make_rmem_tensor((self.max_m_tiles, 4), Uint32)
            if cutlass.const_expr(self.chunk_k == 256):
                if (w_base & Int64(31)) == Int64(0):
                    self._run_kwarp_loop_n2(
                        acc,
                        x_buf,
                        w_base,
                        row_a0_off,
                        row_b0_off,
                        row_a1_off,
                        row_b1_off,
                        s_base,
                        sa0_row,
                        sb0_row,
                        sa1_row,
                        sb1_row,
                        row_a0,
                        row_b0,
                        row_a1,
                        row_b1,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        True,
                        Int64(0),
                        Uint32(0),
                    )
                else:
                    self._run_kwarp_loop_n2(
                        acc,
                        x_buf,
                        w_base,
                        row_a0_off,
                        row_b0_off,
                        row_a1_off,
                        row_b1_off,
                        s_base,
                        sa0_row,
                        sb0_row,
                        sa1_row,
                        sb1_row,
                        row_a0,
                        row_b0,
                        row_a1,
                        row_b1,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        False,
                        Int64(0),
                        Uint32(0),
                    )
            else:
                self._run_kwarp_loop_n2(
                    acc,
                    x_buf,
                    w_base,
                    row_a0_off,
                    row_b0_off,
                    row_a1_off,
                    row_b1_off,
                    s_base,
                    sa0_row,
                    sb0_row,
                    sa1_row,
                    sb1_row,
                    row_a0,
                    row_b0,
                    row_a1,
                    row_b1,
                    Int32(k_split),
                    warp,
                    split_chunk_base,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    False,
                    Int64(0),
                    Uint32(0),
                )

        if cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    off = Uint32(((slot_idx * self.warps + warp) * _LANES + lane) * 16)
                    _st_shared_v4_f32(
                        partials_addr + off,
                        acc[nt, mt, 0],
                        acc[nt, mt, 1],
                        acc[nt, mt, 2],
                        acc[nt, mt, 3],
                    )
            cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            base_w0 = Uint32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for w_i in cutlass.range_constexpr(self.warps):
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    partials_addr + base_w0 + Uint32(w_i * _LANES * 16)
                                )
                                t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                        if cutlass.const_expr(not self.is_mxfp4):
                            t0 = t0 * alpha_val
                            t1 = t1 * alpha_val
                            t2 = t2 * alpha_val
                            t3 = t3 * alpha_val
                        f_lo = first_n + nt * 16 + group
                        f_hi = first_n + nt * 16 + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = t0.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = t1.to(
                                    BFloat16
                                )
                        if f_hi < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = t2.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = t3.to(
                                    BFloat16
                                )
        elif cutlass.const_expr(self.use_dsmem):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        base_w0 = Uint32((slot_idx * self.warps * _LANES + lane) * 16)
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    partials_addr + base_w0 + Uint32(w_i * _LANES * 16)
                                )
                                t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                        _st_shared_v4_f32(partials_addr + base_w0, t0, t1, t2, t3)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            dsm_off = Int32(partials_addr) + Int32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for sp in cutlass.range_constexpr(self.split_k):
                                v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            if cutlass.const_expr(not self.is_mxfp4):
                                s0 = s0 * alpha_val
                                s1 = s1 * alpha_val
                                s2 = s2 * alpha_val
                                s3 = s3 * alpha_val
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                        s0.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                        s1.to(BFloat16)
                                    )
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                        s2.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                        s3.to(BFloat16)
                                    )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            base_w0 = Uint32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for w_i in cutlass.range_constexpr(self.warps):
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    partials_addr + base_w0 + Uint32(w_i * _LANES * 16)
                                )
                                t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                        vaddr = scratch_base + (
                            sbase + Int64((slot_idx * _LANES + lane) * 4)
                        ) * Int64(4)
                        _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((slot_idx * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if cutlass.const_expr(not self.is_mxfp4):
                                s0 = s0 * alpha_val
                                s1 = s1 * alpha_val
                                s2 = s2 * alpha_val
                                s3 = s3 * alpha_val
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                        s0.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                        s1.to(BFloat16)
                                    )
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                        s2.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                        s3.to(BFloat16)
                                    )
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


    @cute.kernel
    def kernel_kwarp_rmsnorm(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rmsnorm_weight: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        rmsnorm_eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * self.n_per_cta
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        rmsnorm_weight_base = Int64(rmsnorm_weight.toint())
        x_row_stride_bytes = x_stride_elems * Int64(2)
        split_chunk_base = Int32(k_split) * self.chunks_per_split
        s_quad_g = quad * Int32(2 if self.is_mxfp4 else 4)

        storage = _smem_allocator().allocate(self._shared_storage_cls())
        partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
        inv_rms_addr = shared_ptr_to_u32(storage.inv_rms.data_ptr())

        # K-warp mode (n_per_cta in (16, 32)): zero barriers in the K-loop.
        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.fuse_rmsnorm):
            inv_rms_smem = storage.inv_rms.get_tensor(
                cute.make_layout((self.max_m,))
            )
            vecs_per_row = self.in_features // 8
            num_chunks = (vecs_per_row + _LANES - 1) // _LANES
            for r in cutlass.range_constexpr(self.max_m):
                if Int32(r) < rows:
                    if warp == Int32(r % self.warps):
                        row_x_base = x_base + Int64(r) * x_row_stride_bytes
                        q_tot = Float32(0.0)
                        for c in cutlass.range_constexpr(num_chunks):
                            v = Int32(c * _LANES) + lane
                            chunk_sq = Float32(0.0)
                            if cutlass.const_expr(
                                vecs_per_row % _LANES == 0
                            ) or v < Int32(vecs_per_row):
                                px = row_x_base + Int64(v) * Int64(16)
                                if cutlass.const_expr(self.use_pdl):
                                    vx0, vx1, vx2, vx3 = ld_global_v4_u32(px)
                                else:
                                    vx0, vx1, vx2, vx3 = (
                                        _ld_global_nc_evict_last_v4_u32(px)
                                    )
                                x0 = u32_as_f32(vx0 << Uint32(16))
                                x1 = u32_as_f32(vx0 & Uint32(0xFFFF0000))
                                x2 = u32_as_f32(vx1 << Uint32(16))
                                x3 = u32_as_f32(vx1 & Uint32(0xFFFF0000))
                                x4 = u32_as_f32(vx2 << Uint32(16))
                                x5 = u32_as_f32(vx2 & Uint32(0xFFFF0000))
                                x6 = u32_as_f32(vx3 << Uint32(16))
                                x7 = u32_as_f32(vx3 & Uint32(0xFFFF0000))
                                chunk_sq = (
                                    x0 * x0
                                    + x1 * x1
                                    + x2 * x2
                                    + x3 * x3
                                    + x4 * x4
                                    + x5 * x5
                                    + x6 * x6
                                    + x7 * x7
                                )
                            w_sq = warp_reduce(chunk_sq, _add_f32)
                            q_tot = q_tot + w_sq
                        if lane == Int32(0):
                            inv_rms_smem[Int32(r)] = cute.math.rsqrt(
                                div_rn_f32(
                                    q_tot, Float32(float(self.in_features))
                                )
                                + rmsnorm_eps,
                                fastmath=False,
                            )
            cute.arch.sync_threads()

        alpha_val = Float32(1.0)
        if cutlass.const_expr(not self.is_mxfp4):
            alpha_val = (
                _ld_global_f32(Int64(global_scale.toint()))
                if cutlass.const_expr(self.use_pdl)
                else _ld_global_nc_f32(Int64(global_scale.toint()))
            )
            if cutlass.const_expr(self.alpha_reciprocal):
                alpha_val = Float32(1.0) / alpha_val

        if cutlass.const_expr(self.n_tiles == 1):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a_off = Int64(row_a) * Int64(self.packed_k)
            row_b_off = Int64(row_b) * Int64(self.packed_k)
            sa_row = s_base + _f8_128x4_offset(row_a, s_quad_g, self.k_blocks4)
            sb_row = s_base + _f8_128x4_offset(row_b, s_quad_g, self.k_blocks4)
            if cutlass.const_expr(self.chunk_k == 256):
                if (w_base & Int64(31)) == Int64(0):
                    self._run_kwarp_loop_n1(
                        acc,
                        w_base,
                        row_a_off,
                        row_b_off,
                        s_base,
                        sa_row,
                        sb_row,
                        row_a,
                        row_b,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        True,
                        rmsnorm_weight_base,
                        inv_rms_addr,
                    )
                else:
                    self._run_kwarp_loop_n1(
                        acc,
                        w_base,
                        row_a_off,
                        row_b_off,
                        s_base,
                        sa_row,
                        sb_row,
                        row_a,
                        row_b,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        False,
                        rmsnorm_weight_base,
                        inv_rms_addr,
                    )
            else:
                self._run_kwarp_loop_n1(
                    acc,
                    w_base,
                    row_a_off,
                    row_b_off,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    Int32(k_split),
                    warp,
                    split_chunk_base,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    False,
                    rmsnorm_weight_base,
                    inv_rms_addr,
                )
        else:
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
            row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
            row_a0_off = Int64(row_a0) * Int64(self.packed_k)
            row_b0_off = Int64(row_b0) * Int64(self.packed_k)
            row_a1_off = Int64(row_a1) * Int64(self.packed_k)
            row_b1_off = Int64(row_b1) * Int64(self.packed_k)
            sa0_row = s_base + _f8_128x4_offset(row_a0, s_quad_g, self.k_blocks4)
            sb0_row = s_base + _f8_128x4_offset(row_b0, s_quad_g, self.k_blocks4)
            sa1_row = s_base + _f8_128x4_offset(row_a1, s_quad_g, self.k_blocks4)
            sb1_row = s_base + _f8_128x4_offset(row_b1, s_quad_g, self.k_blocks4)
            x_buf = cute.make_rmem_tensor((self.max_m_tiles, 4), Uint32)
            if cutlass.const_expr(self.chunk_k == 256):
                if (w_base & Int64(31)) == Int64(0):
                    self._run_kwarp_loop_n2(
                        acc,
                        x_buf,
                        w_base,
                        row_a0_off,
                        row_b0_off,
                        row_a1_off,
                        row_b1_off,
                        s_base,
                        sa0_row,
                        sb0_row,
                        sa1_row,
                        sb1_row,
                        row_a0,
                        row_b0,
                        row_a1,
                        row_b1,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        True,
                        rmsnorm_weight_base,
                        inv_rms_addr,
                    )
                else:
                    self._run_kwarp_loop_n2(
                        acc,
                        x_buf,
                        w_base,
                        row_a0_off,
                        row_b0_off,
                        row_a1_off,
                        row_b1_off,
                        s_base,
                        sa0_row,
                        sb0_row,
                        sa1_row,
                        sb1_row,
                        row_a0,
                        row_b0,
                        row_a1,
                        row_b1,
                        Int32(k_split),
                        warp,
                        split_chunk_base,
                        x_base,
                        x_row_stride_bytes,
                        group,
                        quad,
                        rows,
                        False,
                        rmsnorm_weight_base,
                        inv_rms_addr,
                    )
            else:
                self._run_kwarp_loop_n2(
                    acc,
                    x_buf,
                    w_base,
                    row_a0_off,
                    row_b0_off,
                    row_a1_off,
                    row_b1_off,
                    s_base,
                    sa0_row,
                    sb0_row,
                    sa1_row,
                    sb1_row,
                    row_a0,
                    row_b0,
                    row_a1,
                    row_b1,
                    Int32(k_split),
                    warp,
                    split_chunk_base,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    False,
                    rmsnorm_weight_base,
                    inv_rms_addr,
                )

        if cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    off = Uint32(((slot_idx * self.warps + warp) * _LANES + lane) * 16)
                    _st_shared_v4_f32(
                        partials_addr + off,
                        acc[nt, mt, 0],
                        acc[nt, mt, 1],
                        acc[nt, mt, 2],
                        acc[nt, mt, 3],
                    )
            cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            base_w0 = Uint32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for w_i in cutlass.range_constexpr(self.warps):
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    partials_addr + base_w0 + Uint32(w_i * _LANES * 16)
                                )
                                t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                        if cutlass.const_expr(not self.is_mxfp4):
                            t0 = t0 * alpha_val
                            t1 = t1 * alpha_val
                            t2 = t2 * alpha_val
                            t3 = t3 * alpha_val
                        f_lo = first_n + nt * 16 + group
                        f_hi = first_n + nt * 16 + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = t0.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = t1.to(
                                    BFloat16
                                )
                        if f_hi < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = t2.to(
                                    BFloat16
                                )
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = t3.to(
                                    BFloat16
                                )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
        elif cutlass.const_expr(self.use_dsmem):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        base_w0 = Uint32((slot_idx * self.warps * _LANES + lane) * 16)
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    partials_addr + base_w0 + Uint32(w_i * _LANES * 16)
                                )
                                t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                        _st_shared_v4_f32(partials_addr + base_w0, t0, t1, t2, t3)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            dsm_off = Int32(partials_addr) + Int32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for sp in cutlass.range_constexpr(self.split_k):
                                v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            if cutlass.const_expr(not self.is_mxfp4):
                                s0 = s0 * alpha_val
                                s1 = s1 * alpha_val
                                s2 = s2 * alpha_val
                                s3 = s3 * alpha_val
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                        s0.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                        s1.to(BFloat16)
                                    )
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                        s2.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                        s3.to(BFloat16)
                                    )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        t0 = (
                            acc[nt, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[nt, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[nt, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[nt, mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            base_w0 = Uint32(
                                (slot_idx * self.warps * _LANES + lane) * 16
                            )
                            for w_i in cutlass.range_constexpr(self.warps):
                                v0, v1, v2, v3 = _ld_shared_v4_f32(
                                    partials_addr + base_w0 + Uint32(w_i * _LANES * 16)
                                )
                                t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                        vaddr = scratch_base + (
                            sbase + Int64((slot_idx * _LANES + lane) * 4)
                        ) * Int64(4)
                        _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for nt in cutlass.range_constexpr(self.n_tiles):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((slot_idx * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + nt * 16 + group
                            f_hi = first_n + nt * 16 + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if cutlass.const_expr(not self.is_mxfp4):
                                s0 = s0 * alpha_val
                                s1 = s1 * alpha_val
                                s2 = s2 * alpha_val
                                s3 = s3 * alpha_val
                            if f_lo < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                        s0.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                        s1.to(BFloat16)
                                    )
                            if f_hi < self.n:
                                if r0 < rows:
                                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                        s2.to(BFloat16)
                                    )
                                if r1 < rows:
                                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                        s3.to(BFloat16)
                                    )
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.sync_threads()
                    cute.arch.griddepcontrol_launch_dependents()


@program_cache
def _compile_nvfp4_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    alpha_reciprocal: bool,
    use_pdl: bool,
    evict_ck128: bool = False,
    pipeline_x: bool = False,
    use_dsmem: bool = False,
    recipe: str = "nvfp4",
):
    max_m_tiles = (int(max_rows) + 7) // 8
    n_per_cta = int(n_per_cta)
    chunk_k = effective_nvfp4_tc_gemv_chunk_k(
        padded_k, split_k, warps, n_per_cta, max_rows=max_rows
    )
    eff_warps = effective_nvfp4_tc_gemv_warps(
        padded_k, split_k, warps, n_per_cta, max_rows=max_rows
    )
    alpha_reciprocal = bool(alpha_reciprocal)
    use_pdl = bool(use_pdl)
    evict_ck128 = bool(evict_ck128)
    pipeline_x = bool(pipeline_x)
    use_dsmem = bool(use_dsmem)
    recipe = str(recipe)
    kernel = NVFP4MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        alpha_reciprocal=alpha_reciprocal,
        use_pdl=use_pdl,
        evict_ck128=evict_ck128,
        pipeline_x=pipeline_x,
        use_dsmem=use_dsmem,
        recipe=recipe,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        chunk_k,
        eff_warps,
        n_per_cta,
        alpha_reciprocal,
        use_pdl,
        use_dsmem,
        recipe,
    )
    if kernel.evict_ck128 or kernel.pipeline_x or n_per_cta == 128:
        key = (*key, kernel.evict_first, kernel.pipeline_x)
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.nvfp4_tc_gemv", 11, key
            ),
        )

    partials_bytes = nvfp4_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = nvfp4_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = nvfp4_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    is_mxfp4 = recipe == "mxfp4"

    def run(source, values, scale_bytes, global_scale, output, scratch, flags, stream):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if not is_mxfp4 and global_scale is None:
            raise ValueError("NVFP4 TC-GEMV requires a global_scale tensor")
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            if flags is None:
                scratch_u8 = scratch.view(-1).view(torch.uint8)
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
        gs_ptr = (
            make_ptr(
                Float32,
                global_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            if global_scale is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if (scratch is not None and not use_dsmem)
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if (flags is not None and not use_dsmem)
            else make_ptr(
                Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                gs_ptr,
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    run.recipe = recipe
    return attach_programs(run, raw)


def _rmsnorm_is_fake_or_meta(tensor: torch.Tensor) -> bool:
    return hasattr(tensor, "fake_mode") or tensor.device.type == "meta"


def _rmsnorm_tensor_span_bytes(tensor: torch.Tensor) -> int:
    elem = int(tensor.element_size())
    if int(tensor.numel()) == 0:
        return 0
    max_off = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        size = int(size)
        stride = int(stride)
        if size > 1:
            if stride < 0:
                raise ValueError("tensor views with negative strides are not supported")
            max_off += (size - 1) * stride
    return (max_off + 1) * elem


def _rmsnorm_check_backing(tensor: torch.Tensor, name: str) -> None:
    if _rmsnorm_is_fake_or_meta(tensor):
        return
    span = _rmsnorm_tensor_span_bytes(tensor)
    offset = int(tensor.storage_offset()) * int(tensor.element_size())
    if offset + span > int(tensor.untyped_storage().nbytes()):
        raise ValueError(f"{name} exceeds its backing storage")


def _validate_rmsnorm_common_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    expected_device: torch.device,
    dtypes: tuple[torch.dtype, ...] | None = None,
    align: int = 1,
    require_contiguous: bool = False,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.device != expected_device:
        raise ValueError(
            f"{name} must reside on {expected_device}, got {tensor.device}"
        )
    if dtypes is not None and tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
    if require_contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if (
        align > 1
        and int(tensor.numel()) > 0
        and not _rmsnorm_is_fake_or_meta(tensor)
        and int(tensor.data_ptr()) % align != 0
    ):
        raise ValueError(f"{name} requires {align}-byte alignment")
    _rmsnorm_check_backing(tensor, name)


def _validate_mxfp4_swizzled_scale_layout(
    scale: torch.Tensor,
    *,
    groups: int,
    rank: int,
    k: int,
    name: str = "scale_bytes",
    allow_tagged_2d: bool = False,
) -> int:
    """Accept only explicit F8_128x4 swizzled UE8M0 storage."""
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    k_blocks4 = (int(k) // 32 + 3) // 4
    rt = (int(rank) + 127) // 128
    total = int(groups) * rt * k_blocks4 * 512
    shape = tuple(int(v) for v in scale.shape)
    flat_ok = scale.ndim == 1 and scale.is_contiguous() and shape == (total,)
    physical_6d_ok = (
        scale.ndim == 6
        and shape == (int(groups), rt, k_blocks4, 32, 4, 4)
        and scale.is_contiguous()
    )
    physical_5d_ok = (
        int(groups) == 1
        and scale.ndim == 5
        and shape == (rt, k_blocks4, 32, 4, 4)
        and scale.is_contiguous()
    )
    mma_6d_ok = (
        scale.ndim == 6
        and shape == (32, 4, rt, 4, k_blocks4, int(groups))
        and scale.permute(5, 2, 4, 0, 1, 3).is_contiguous()
    )
    tagged_2d_ok = (
        allow_tagged_2d
        and int(groups) == 1
        and scale.ndim == 2
        and shape == (rt * 128, k_blocks4 * 4)
        and scale.is_contiguous()
        and bool(getattr(scale, "_b12x_f8_128x4_swizzled", False))
    )
    if not (flat_ok or physical_6d_ok or physical_5d_ok or mma_6d_ok or tagged_2d_ok):
        raise ValueError(
            f"{name} must use explicit F8_128x4 swizzled storage of {total} elements "
            "(flat 1D, physical tiled [groups, rt, k_blocks4, 32, 4, 4], canonical "
            f"6D MMA view, or tagged swizzle_block_scale 2D output); got shape {shape}"
        )
    if int(scale.numel()) != total:
        raise ValueError(
            f"{name} needs exactly {total} elements, got {int(scale.numel())}"
        )
    _rmsnorm_check_backing(scale, name)
    return total


@program_cache
def _compile_mxfp4_tc_gemv_rmsnorm_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    alpha_reciprocal: bool,
    use_pdl: bool,
    evict_ck128: bool = False,
    pipeline_x: bool = False,
    use_dsmem: bool = False,
    recipe: str = "mxfp4",
    rmsnorm_weight_dtype: str | None = None,
):
    if not _device_supports_mxfp4_rmsnorm(int(ordinal)):
        raise ValueError(
            "MXFP4 fused RMSNorm requires an SM120 or SM121 device, got ordinal "
            f"{ordinal}"
        )
    if isinstance(recipe, str) and recipe in ("bfloat16", "float32"):
        if rmsnorm_weight_dtype is not None and rmsnorm_weight_dtype != recipe:
            raise ValueError(
                "conflicting rmsnorm_weight_dtype arguments for MXFP4 fused RMSNorm"
            )
        rmsnorm_weight_dtype = recipe
        recipe = "mxfp4"
    recipe = str(recipe)
    if recipe != "mxfp4":
        raise ValueError(
            f"MXFP4 fused RMSNorm requires recipe='mxfp4', got {recipe!r}"
        )
    if rmsnorm_weight_dtype not in ("bfloat16", "float32"):
        raise ValueError(
            "MXFP4 fused RMSNorm requires rmsnorm_weight_dtype in "
            f"('bfloat16', 'float32'), got {rmsnorm_weight_dtype!r}"
        )
    if any(
        isinstance(v, bool) or not isinstance(v, int) or v <= 0
        for v in (n, in_features, padded_k, max_rows, split_k, warps)
    ):
        raise ValueError(
            "MXFP4 fused RMSNorm requires positive integer n, in_features, "
            "padded_k, max_rows, split_k, and warps"
        )
    if not (1 <= int(max_rows) <= 16):
        raise ValueError(
            f"MXFP4 fused RMSNorm requires 1 <= max_rows <= 16, got {max_rows}"
        )
    n_per_cta = int(n_per_cta)
    if n_per_cta not in (16, 32):
        raise ValueError(
            f"MXFP4 fused RMSNorm requires n_per_cta in (16, 32), got {n_per_cta}"
        )
    if int(in_features) % 32 != 0:
        raise ValueError(
            "MXFP4 fused RMSNorm requires in_features divisible by 32, got "
            f"{in_features}"
        )
    if int(padded_k) % 64 != 0:
        raise ValueError(
            "MXFP4 fused RMSNorm requires padded_k divisible by 64, got "
            f"{padded_k}"
        )
    if int(in_features) > int(padded_k):
        raise ValueError(
            "MXFP4 fused RMSNorm requires in_features <= padded_k, got "
            f"{in_features} > {padded_k}"
        )
    max_m_tiles = (int(max_rows) + 7) // 8
    chunk_k = effective_nvfp4_tc_gemv_chunk_k(
        padded_k, split_k, warps, n_per_cta, max_rows=max_rows
    )
    eff_warps = effective_nvfp4_tc_gemv_warps(
        padded_k, split_k, warps, n_per_cta, max_rows=max_rows
    )
    alpha_reciprocal = bool(alpha_reciprocal)
    use_pdl = bool(use_pdl)
    evict_ck128 = bool(evict_ck128)
    pipeline_x = bool(pipeline_x)
    use_dsmem = bool(use_dsmem)
    kernel = NVFP4MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        alpha_reciprocal=alpha_reciprocal,
        use_pdl=use_pdl,
        evict_ck128=evict_ck128,
        pipeline_x=pipeline_x,
        use_dsmem=use_dsmem,
        recipe="mxfp4",
        rmsnorm_weight_dtype=rmsnorm_weight_dtype,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        chunk_k,
        eff_warps,
        n_per_cta,
        alpha_reciprocal,
        use_pdl,
        use_dsmem,
        "mxfp4",
    )
    if kernel.evict_ck128 or kernel.pipeline_x or n_per_cta == 128:
        key = (*key, kernel.evict_first, kernel.pipeline_x)
    spec_key = (*key, rmsnorm_weight_dtype)
    rw_ct = BFloat16 if rmsnorm_weight_dtype == "bfloat16" else Float32
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(rw_ct, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel.launch_rmsnorm,
            *fake,
            Int32(1),
            Int64(in_features),
            Float32(1e-6),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp4_tc_gemv_rmsnorm", 1, spec_key
            ),
        )

    partials_bytes = nvfp4_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = nvfp4_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = nvfp4_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    expected_rw_torch = (
        torch.bfloat16 if rmsnorm_weight_dtype == "bfloat16" else torch.float32
    )

    def run(
        source,
        values,
        scale_bytes,
        global_scale,
        output,
        scratch,
        flags,
        stream,
        *,
        rmsnorm_weight=None,
        rmsnorm_eps=1e-6,
    ):
        expected_device = torch.device("cuda", int(ordinal))
        stream_int = _normalize_and_validate_stream(
            stream, expected_device=expected_device, ordinal=int(ordinal)
        )
        if isinstance(rmsnorm_eps, bool):
            raise ValueError("rmsnorm_eps must be a finite nonnegative number")
        try:
            eps_value = float(rmsnorm_eps)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "rmsnorm_eps must be a finite nonnegative number"
            ) from exc
        if not math.isfinite(eps_value) or eps_value < 0.0:
            raise ValueError("rmsnorm_eps must be a finite nonnegative number")
        if rmsnorm_weight is None:
            raise ValueError("MXFP4 fused RMSNorm requires rmsnorm_weight")
        _validate_rmsnorm_common_tensor(
            rmsnorm_weight,
            "rmsnorm_weight",
            expected_device=expected_device,
            dtypes=(expected_rw_torch,),
            align=16,
            require_contiguous=True,
        )
        if rmsnorm_weight.ndim != 1 or int(rmsnorm_weight.shape[0]) != int(
            in_features
        ):
            raise ValueError(
                f"rmsnorm_weight must be 1D with shape ({int(in_features)},), "
                f"got {tuple(rmsnorm_weight.shape)}"
            )
        _validate_rmsnorm_common_tensor(
            source,
            "source",
            expected_device=expected_device,
            dtypes=(torch.bfloat16,),
            align=16,
        )
        if source.ndim != 2 or int(source.shape[1]) != int(in_features):
            raise ValueError(
                f"source must have shape (rows, {int(in_features)}), "
                f"got {tuple(source.shape)}"
            )
        rows = int(source.shape[0])
        if rows < 1 or rows > max_m_tiles * 8:
            raise ValueError(
                f"source rows {rows} out of range (1..{max_m_tiles * 8})"
            )
        if int(source.stride(1)) != 1:
            raise ValueError("source requires unit innermost stride")
        if rows > 1 and (int(source.stride(0)) * 2) % 16 != 0:
            raise ValueError(
                "source row stride must be 16-byte aligned when rows > 1"
            )
        _validate_rmsnorm_common_tensor(
            values,
            "values",
            expected_device=expected_device,
            dtypes=(torch.uint8,),
            align=16,
            require_contiguous=True,
        )
        if (
            values.ndim != 2
            or tuple(int(v) for v in values.shape)
            != (int(n), int(padded_k) // 2)
        ):
            raise ValueError(
                f"values must have shape ({int(n)}, {int(padded_k) // 2}), "
                f"got {tuple(values.shape)}"
            )
        _validate_rmsnorm_common_tensor(
            scale_bytes,
            "scale_bytes",
            expected_device=expected_device,
            dtypes=(torch.uint8, torch.float8_e8m0fnu),
            align=16,
        )
        _validate_mxfp4_swizzled_scale_layout(
            scale_bytes,
            groups=1,
            rank=int(n),
            k=int(padded_k),
            name="scale_bytes",
        )
        _validate_rmsnorm_common_tensor(
            output,
            "output",
            expected_device=expected_device,
            dtypes=(torch.bfloat16,),
            align=16,
            require_contiguous=True,
        )
        if output.ndim != 2 or tuple(int(v) for v in output.shape) != (
            rows,
            int(n),
        ):
            raise ValueError(
                f"output must have shape ({rows}, {int(n)}), got {tuple(output.shape)}"
            )
        if int(output.stride(1)) != 1 or (
            rows > 1 and int(output.stride(0)) != int(n)
        ):
            raise ValueError("output must have contiguous row stride")
        for name, operand in (
            ("source", source),
            ("values", values),
            ("scale_bytes", scale_bytes),
            ("rmsnorm_weight", rmsnorm_weight),
        ):
            if _tensors_byte_overlap(output, operand):
                raise ValueError(f"output must not overlap {name}")
        combined_flags = None
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            _validate_rmsnorm_common_tensor(
                scratch,
                "scratch",
                expected_device=expected_device,
                align=16,
                require_contiguous=True,
            )
            scratch_bytes = int(scratch.numel()) * int(scratch.element_size())
            if flags is None:
                if scratch_bytes < required_workspace:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_bytes})"
                    )
                flags_view = (
                    scratch.reshape(-1)
                    .view(torch.uint8)[partials_bytes : partials_bytes + flags_bytes]
                    .view(torch.uint32)
                )
                if (
                    int(flags_view.numel()) > 0
                    and not _rmsnorm_is_fake_or_meta(flags_view)
                    and int(flags_view.data_ptr()) % 4 != 0
                ):
                    raise ValueError("split_k > 1 flags view must be 4-byte aligned")
                for name, operand in (
                    ("source", source),
                    ("values", values),
                    ("scale_bytes", scale_bytes),
                    ("rmsnorm_weight", rmsnorm_weight),
                    ("output", output),
                ):
                    if _tensors_byte_overlap(
                        scratch, operand
                    ) or _tensors_byte_overlap(flags_view, operand):
                        raise ValueError(
                            f"split_k > 1 combined workspace must not overlap {name}"
                        )
                combined_flags = flags_view
                flags = flags_view
            else:
                if scratch_bytes < partials_bytes:
                    raise ValueError(
                        f"split_k > 1 requires at least {partials_bytes} scratch bytes, "
                        f"got {scratch_bytes}"
                    )
                _validate_rmsnorm_common_tensor(
                    flags,
                    "flags",
                    expected_device=expected_device,
                    dtypes=(torch.uint32,),
                    align=4,
                    require_contiguous=True,
                )
                flags_byte_count = int(flags.numel()) * int(flags.element_size())
                if flags_byte_count < flags_bytes:
                    raise ValueError(
                        f"split_k > 1 requires at least {flags_bytes} flag bytes, "
                        f"got {flags_byte_count}"
                    )
                if _tensors_byte_overlap(scratch, flags):
                    raise ValueError("split_k > 1 scratch and flags must not overlap")
                if _tensors_byte_overlap(scratch, output):
                    raise ValueError("split_k > 1 scratch must not overlap output")
                if _tensors_byte_overlap(flags, output):
                    raise ValueError("split_k > 1 flags must not overlap output")
                for name, operand in (
                    ("source", source),
                    ("values", values),
                    ("scale_bytes", scale_bytes),
                    ("rmsnorm_weight", rmsnorm_weight),
                ):
                    if _tensors_byte_overlap(scratch, operand):
                        raise ValueError(
                            f"split_k > 1 scratch must not overlap {name}"
                        )
                    if _tensors_byte_overlap(flags, operand):
                        raise ValueError(
                            f"split_k > 1 flags must not overlap {name}"
                        )
        else:
            if scratch is not None and not isinstance(scratch, torch.Tensor):
                raise ValueError("scratch must be a torch.Tensor")
            if flags is not None and not isinstance(flags, torch.Tensor):
                raise ValueError("flags must be a torch.Tensor")
        if use_dsmem:
            require_min_compute_sms(
                split_k,
                device=expected_device,
                stream=(
                    stream
                    if (stream is None or isinstance(stream, torch.cuda.Stream))
                    else stream_int
                ),
                owner="MXFP4TCGemv(rmsnorm,dsmem)",
            )
        with torch.cuda.device(int(ordinal)):
            cu_stream = cuda_stream_from_int_or_current(stream_int)
            if combined_flags is not None:
                zero_u32_async(combined_flags, cu_stream)
            gs_ptr = (
                make_ptr(
                    Float32,
                    global_scale.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                if isinstance(global_scale, torch.Tensor)
                else make_ptr(
                    Float32,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
            )
            sc_ptr = (
                make_ptr(
                    Float32,
                    scratch.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if (scratch is not None and not use_dsmem)
                else make_ptr(
                    Float32,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
            )
            fl_ptr = (
                make_ptr(
                    Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
                if (flags is not None and not use_dsmem)
                else make_ptr(
                    Uint32,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
            )
            rw_ptr = make_ptr(
                rw_ct,
                rmsnorm_weight.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            run_compiled(
                raw,
                (
                    make_ptr(
                        BFloat16,
                        source.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Uint8,
                        values.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Uint8,
                        scale_bytes.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    gs_ptr,
                    make_ptr(
                        BFloat16,
                        output.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    sc_ptr,
                    fl_ptr,
                    rw_ptr,
                    Int32(source.shape[0]),
                    Int64(source.stride(0)),
                    Float32(eps_value),
                    cu_stream,
                ),
            )

    run.use_dsmem = use_dsmem
    run.recipe = "mxfp4"
    run.rmsnorm_weight_dtype = rmsnorm_weight_dtype
    return attach_programs(run, raw)


def _nvfp4_tc_gemv_auto_dsmem(
    ordinal: int,
    n: int,
    split_k: int,
    n_per_cta: int,
    max_rows: int = 8,
    warps: int = 4,
    padded_k: int | None = None,
) -> bool:
    n_per_cta = int(n_per_cta)
    n_tiles = max(1, n_per_cta // 16)
    n_blocks = (int(n) + n_per_cta - 1) // n_per_cta
    if padded_k is not None:
        eff_warps = effective_nvfp4_tc_gemv_warps(
            padded_k, split_k, warps, n_per_cta, max_rows=max_rows
        )
    else:
        eff_warps = max(1, int(warps))
    max_m_tiles = (int(max_rows) + 7) // 8
    est_regs = (56 + 14 * max_m_tiles) if n_tiles == 1 else (72 + 24 * max_m_tiles)
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=eff_warps,
        max_rows=max_rows,
        n_tiles=n_tiles,
        estimated_regs_per_thread=est_regs,
        max_rows_for_split4=None,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def compile_nvfp4_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    *,
    alpha_reciprocal: bool = False,
    use_pdl: bool | None = None,
    evict_ck128: bool | None = None,
    pipeline_x: bool | None = None,
    allow_n128_upgrade: bool = True,
    use_dsmem: bool | None = None,
    recipe: str = "nvfp4",
    rmsnorm_weight_dtype: str | torch.dtype | None = None,
):
    if rmsnorm_weight_dtype is not None:
        if isinstance(rmsnorm_weight_dtype, torch.dtype):
            if rmsnorm_weight_dtype == torch.bfloat16:
                rw_name = "bfloat16"
            elif rmsnorm_weight_dtype == torch.float32:
                rw_name = "float32"
            else:
                raise ValueError(
                    "MXFP4 fused RMSNorm requires rmsnorm_weight_dtype "
                    "torch.bfloat16 or torch.float32"
                )
        elif isinstance(rmsnorm_weight_dtype, str) and rmsnorm_weight_dtype in (
            "bfloat16",
            "float32",
        ):
            rw_name = rmsnorm_weight_dtype
        else:
            raise ValueError(
                "MXFP4 fused RMSNorm requires rmsnorm_weight_dtype in "
                "('bfloat16', 'float32')"
            )
        if str(recipe) != "mxfp4":
            raise ValueError("MXFP4 fused RMSNorm requires recipe='mxfp4'")
        if not _device_supports_mxfp4_rmsnorm(int(ordinal)):
            raise ValueError(
                "MXFP4 fused RMSNorm requires an SM120 or SM121 device, got ordinal "
                f"{ordinal}"
            )
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0
            for v in (n, in_features, padded_k, max_rows, split_k, warps)
        ):
            raise ValueError(
                "MXFP4 fused RMSNorm requires positive integer n, in_features, "
                "padded_k, max_rows, split_k, and warps"
            )
        if not (1 <= int(max_rows) <= 16):
            raise ValueError(
                f"MXFP4 fused RMSNorm requires 1 <= max_rows <= 16, got {max_rows}"
            )
        eff_n_per_cta = int(n_per_cta)
        if eff_n_per_cta not in (16, 32):
            raise ValueError(
                "MXFP4 fused RMSNorm requires n_per_cta in (16, 32), got "
                f"{eff_n_per_cta}"
            )
        if (
            int(in_features) % 32 != 0
            or int(padded_k) % 64 != 0
            or int(in_features) > int(padded_k)
        ):
            raise ValueError(
                "MXFP4 fused RMSNorm requires in_features % 32 == 0, "
                "padded_k % 64 == 0, and in_features <= padded_k"
            )
        resolved_pdl = (
            sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL")
            if use_pdl is None
            else bool(use_pdl)
        )
        resolved_evict_ck128 = False if evict_ck128 is None else bool(evict_ck128)
        resolved_pipeline_x = False if pipeline_x is None else bool(pipeline_x)
        auto_dsmem = use_dsmem is None
        if auto_dsmem:
            resolved_dsmem = _nvfp4_tc_gemv_auto_dsmem(
                ordinal,
                n,
                split_k,
                eff_n_per_cta,
                max_rows=max_rows,
                warps=warps,
                padded_k=padded_k,
            )
        else:
            resolved_dsmem = bool(use_dsmem)
            if resolved_dsmem and not sm120_dsmem_cluster_feasible(
                ordinal, num_splits=split_k
            ):
                raise ValueError(
                    f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
                )
        launcher = _compile_mxfp4_tc_gemv_rmsnorm_cached(
            ordinal,
            n,
            in_features,
            padded_k,
            max_rows,
            split_k,
            warps,
            eff_n_per_cta,
            alpha_reciprocal,
            resolved_pdl,
            resolved_evict_ck128,
            resolved_pipeline_x,
            resolved_dsmem,
            "mxfp4",
            rw_name,
        )
        if resolved_dsmem:
            eff_warps = effective_nvfp4_tc_gemv_warps(
                padded_k, split_k, warps, eff_n_per_cta, max_rows=max_rows
            )
            n_blocks = (int(n) + eff_n_per_cta - 1) // eff_n_per_cta
            smem_bytes = nvfp4_tc_gemv_smem_bytes(
                max_rows,
                eff_n_per_cta,
                padded_k,
                split_k,
                warps,
                use_dsmem=True,
                fuse_rmsnorm=True,
            )
            if not validate_launcher_dsmem_cluster(
                launcher,
                grid_x=n_blocks,
                cluster_size=split_k,
                threads_per_block=eff_warps * _LANES,
                dynamic_smem_bytes=smem_bytes,
                require_single_wave=auto_dsmem
                and sm120_dsmem_auto_requires_single_wave(ordinal),
                ordinal=ordinal,
            ):
                if auto_dsmem:
                    return _compile_mxfp4_tc_gemv_rmsnorm_cached(
                        ordinal,
                        n,
                        in_features,
                        padded_k,
                        max_rows,
                        split_k,
                        warps,
                        eff_n_per_cta,
                        alpha_reciprocal,
                        resolved_pdl,
                        resolved_evict_ck128,
                        resolved_pipeline_x,
                        False,
                        "mxfp4",
                        rw_name,
                    )
                raise RuntimeError(
                    f"Compiled NVFP4MultiRowTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
                )
        return launcher
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    use_n128 = nvfp4_tc_gemv_n128_enabled()
    eff_n_per_cta = int(n_per_cta)
    if (
        allow_n128_upgrade
        and use_n128
        and eff_n_per_cta == 64
        and 17 <= int(max_rows) <= 96
        and int(n) % 128 == 0
    ):
        n128_ctas = (int(n) // 128) * int(split_k)
        if n128_ctas >= 128 or (
            n128_ctas >= 72 and 0 < _dsmem.get_active_sm_count(ordinal) <= 64
        ):
            eff_n_per_cta = 128
    resolved_evict_ck128 = (
        (use_n128 and eff_n_per_cta in (64, 128) and int(max_rows) <= 96)
        if evict_ck128 is None
        else bool(evict_ck128)
    )
    resolved_pipeline_x = False if pipeline_x is None else bool(pipeline_x)
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _nvfp4_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            eff_n_per_cta,
            max_rows=max_rows,
            warps=warps,
            padded_k=padded_k,
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
            )
    launcher = _compile_nvfp4_tc_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        eff_n_per_cta,
        alpha_reciprocal,
        resolved_pdl,
        resolved_evict_ck128,
        resolved_pipeline_x,
        resolved_dsmem,
        recipe,
    )
    if resolved_dsmem:
        eff_warps = effective_nvfp4_tc_gemv_warps(
            padded_k, split_k, warps, eff_n_per_cta, max_rows=max_rows
        )
        n_blocks = (int(n) + eff_n_per_cta - 1) // eff_n_per_cta
        smem_bytes = nvfp4_tc_gemv_smem_bytes(
            max_rows,
            eff_n_per_cta,
            padded_k,
            split_k,
            warps,
            use_dsmem=True,
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=smem_bytes,
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_nvfp4_tc_gemv_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    eff_n_per_cta,
                    alpha_reciprocal,
                    resolved_pdl,
                    resolved_evict_ck128,
                    resolved_pipeline_x,
                    False,
                    recipe,
                )
            raise RuntimeError(
                f"Compiled NVFP4MultiRowTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


def _clear_nvfp4_tc_gemv_caches():
    _compile_nvfp4_tc_gemv_cached.cache_clear()
    _compile_mxfp4_tc_gemv_rmsnorm_cached.cache_clear()


compile_nvfp4_tc_gemv.cache_clear = _clear_nvfp4_tc_gemv_caches
compile_nvfp4_tc_gemv.cache_info = _compile_nvfp4_tc_gemv_cached.cache_info
