"""Single-launch SM120a Grouped MXFP8 A16 Tensor-Core GEMV for WO-A (+ optional fused inv-RoPE).

Streams grouped MXFP8 WO-A weights [groups, rank, group_width] + F8_128x4 UE8M0
block scales directly from global memory, optionally inverse-rotates the trailing
``rope_dim`` elements of each head in registers via 128-bit coalesced cos/sin loads,
contracts against up to 32 BF16 token rows via ``bf16_mma_m16n8k16_f32``, and writes
contiguous ``[tokens, groups * rank]`` BF16 intermediate activations directly for
``MXFP8MultiRowTCGemvKernel`` (WO-B).
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.conversion import (
    e4m3x8_scaled_to_bf16x2x4_sm89_f32,
    e4m3x8_scaled_to_bf16x2x4_sm89_lowreg,
    ue8m0_to_f32_sm89,
)
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_f32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.sm80_pipeline import target_arch_major_minor, target_is_pre_hopper
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    require_min_compute_sms,
    zero_u32_async,
)
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.bf16_gemv._tensor_core import (
    _ld_act_nc_v4_u32,
    _tensors_byte_overlap,
    sm89_w12d_gemv_enabled,
)
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _atomic_add_gpu_u32,
    _bfe_u32,
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _e4m3x8_scaled_to_bf16x2x4,
    _e4m3x8_sm89_single_dispatch,
    _e4m3x16_pair_sm89_dispatch,
    _f8_128x4_offset,
    _f8_128x4_row_base,
    _ld_global_cg_v4_f32,
    _ld_global_nc_u8,
    _ld_scale_nc_u32,
    _ld_weight_v4_u32,
    _load_u8,
    _load_v4_u32,
    _load_weight_v4_u32,
    _load_weight_v8_u32,
    _load_weight_v8_u32_checked,
    _mxfp8_device_sm_count,
    _scale_offset,
    _sm89_chunk_is_fast,
    _st_global_release_u32,
    _st_global_wb_v4_f32,
    _store_tile_f32_to_bf16_vec128,
    _ue8m0_to_scale,
    effective_mxfp8_tc_gemv_warps,
    mxfp8_tc_gemv_dynamic_smem_bytes,
)
from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
    _e2m1x8_scaled_to_bf16x2x4_sm120,
    _ue8m0_to_bf16x2_sm120,
)

_LANES = 32

WO_MXFP4_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))


def _capability_supports_wo_mxfp4(cap: tuple[int, int]) -> bool:
    return (int(cap[0]), int(cap[1])) in WO_MXFP4_SUPPORTED_CAPABILITIES


def _device_supports_wo_mxfp4(device: torch.device | int) -> bool:
    if isinstance(device, torch.device):
        return (
            device.type == "cuda"
            and _capability_supports_wo_mxfp4(target_arch_major_minor())
            and _capability_supports_wo_mxfp4(
                torch.cuda.get_device_capability(device)
            )
        )
    sm = get_sm_version(int(device))
    return _capability_supports_wo_mxfp4(
        target_arch_major_minor()
    ) and _capability_supports_wo_mxfp4((sm // 10, sm % 10))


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


def _align_up(value: int, alignment: int = 256) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def wo_a16_tc_gemv_tmp_bytes(max_tokens: int, groups: int, rank: int) -> int:
    return _align_up(int(max_tokens) * int(groups) * int(rank) * 2, 256)


def _woa_streamk_geometry(
    groups: int, rank: int, group_width: int, num_ctas: int
) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(n_blocks_per_group, total_n_blocks, total_chunks, eff_ctas, q, r, max_contrib)``."""
    n_blocks_per_group = (int(rank) + 7) // 8
    total_n_blocks = int(groups) * n_blocks_per_group
    total_chunks = int(group_width) // 64
    total_work = total_n_blocks * total_chunks
    eff_ctas = max(1, min(int(num_ctas), total_work))
    q, r = divmod(total_work, eff_ctas)
    r_end = r * (q + 1)

    def _owner(x: int) -> int:
        if x < r_end:
            return x // (q + 1)
        return r + (x - r_end) // q

    max_contrib = 1
    for t in range(total_n_blocks):
        c0 = _owner(t * total_chunks)
        c1 = _owner((t + 1) * total_chunks - 1)
        span = c1 - c0 + 1
        if span > max_contrib:
            max_contrib = span
    return n_blocks_per_group, total_n_blocks, total_chunks, eff_ctas, q, r, max_contrib


def wo_a16_tc_gemv_splitk_bytes(
    max_tokens: int,
    groups: int,
    rank: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    group_width: int | None = None,
    sm_count: int = 114,
) -> int:
    split_k = int(split_k)
    if split_k < 0:
        num_ctas = abs(split_k) * int(sm_count)
        n_blocks = int(groups) * ((int(rank) + 7) // 8)
        m_tiles = (int(max_tokens) + 15) // 16
        if group_width is not None:
            _, _, _, _, _, _, max_contrib = _woa_streamk_geometry(
                groups, rank, group_width, num_ctas
            )
            if max_contrib <= 1:
                return 0
        else:
            max_contrib = max(2, (num_ctas + n_blocks - 1) // max(1, n_blocks) + 1)
        return _align_up(n_blocks * max_contrib * m_tiles * 128 * 4, 256)
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_blocks = int(groups) * ((int(rank) + n_per_cta - 1) // n_per_cta)
    m_tile_rows = 16 if n_per_cta == 8 else 8
    m_tiles = (int(max_tokens) + m_tile_rows - 1) // m_tile_rows
    return _align_up(n_blocks * split_k * m_tiles * 128 * 4, 256)


def wo_a16_tc_gemv_flags_bytes(
    groups: int,
    rank: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    group_width: int | None = None,
    sm_count: int = 114,
) -> int:
    split_k = int(split_k)
    if split_k < 0:
        num_ctas = abs(split_k) * int(sm_count)
        if group_width is not None:
            _, _, _, _, _, _, max_contrib = _woa_streamk_geometry(
                groups, rank, group_width, num_ctas
            )
            if max_contrib <= 1:
                return 0
        return int(groups) * ((int(rank) + 7) // 8) * 4
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return int(groups) * ((int(rank) + n_per_cta - 1) // n_per_cta) * 4


def wo_a16_tc_gemv_scratch_bytes(
    max_tokens: int,
    groups: int,
    rank: int,
    split_k: int = 1,
    n_per_cta: int = 16,
    *,
    group_width: int | None = None,
    sm_count: int = 114,
) -> int:
    """Return total caller-owned scratch bytes (tmp + aligned split-K partials + flags)."""
    tmp_bytes = wo_a16_tc_gemv_tmp_bytes(max_tokens, groups, rank)
    splitk_bytes = wo_a16_tc_gemv_splitk_bytes(
        max_tokens,
        groups,
        rank,
        split_k,
        n_per_cta,
        group_width=group_width,
        sm_count=sm_count,
    )
    if not splitk_bytes:
        return tmp_bytes
    flags_bytes = _align_up(
        wo_a16_tc_gemv_flags_bytes(
            groups,
            rank,
            split_k,
            n_per_cta,
            group_width=group_width,
            sm_count=sm_count,
        )
    )
    return tmp_bytes + splitk_bytes + flags_bytes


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
def _inv_rotate_bf16x2(
    packed: Uint32, cos_v: Float32, sin_v: Float32, *, loc=None, ip=None
) -> Uint32:
    """Inverse-rotate one interleaved BF16 pair (a, b) with FP32 (cos, sin) -> BF16x2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(packed).ir_value(loc=loc, ip=ip),
                Float32(cos_v).ir_value(loc=loc, ip=ip),
                Float32(sin_v).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 lo_bits, hi_bits;
                .reg .f32 a, b, ra, rb;
                shl.b32 lo_bits, $1, 16;
                and.b32 hi_bits, $1, 0xffff0000;
                mov.b32 a, lo_bits;
                mov.b32 b, hi_bits;
                mul.f32 ra, a, $2;
                fma.rn.f32 ra, b, $3, ra;
                mul.f32 rb, b, $2;
                neg.f32 a, a;
                fma.rn.f32 rb, a, $3, rb;
                cvt.rn.bf16x2.f32 $0, rb, ra;
            }""",
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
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


@cute.jit
def _load_weight_v2_u32(addr: Int64, coherent: cutlass.Constexpr[bool] = False):
    if cutlass.const_expr(coherent):
        result = _ld_global_v2_u32(addr)
    else:
        result = _ld_global_nc_v2_u32(addr)
    return result


class GroupedWoaTCGemvKernel:
    """Single-launch grouped MXFP8 A16 TC-GEMV for WO-A with optional fused inverse RoPE."""

    def __init__(
        self,
        groups: int,
        rank: int,
        group_width: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        fuse_inv_rope: bool = False,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        positions_dtype: str = "int64",
        use_pdl: bool = False,
        use_dsmem: bool = False,
        recipe: str = "mxfp8",
    ):
        self.groups = int(groups)
        self.rank = int(rank)
        self.k = int(group_width)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        self.recipe = str(recipe)
        if self.recipe not in ("mxfp8", "mxfp4"):
            raise ValueError(
                f"GroupedWoaTCGemvKernel requires recipe in ('mxfp8', 'mxfp4'), got {self.recipe!r}"
            )
        self.is_mxfp4 = self.recipe == "mxfp4"
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.half_rope = self.rope_dim // 2
        self.positions_is_i64 = positions_dtype == "int64"
        self.n_blocks_per_group = (self.rank + 15) // 16
        self.total_n_blocks = self.groups * self.n_blocks_per_group
        self.total_out_cols = self.groups * self.rank
        if self.is_mxfp4:
            if (
                self.groups <= 0
                or self.rank <= 0
                or self.k <= 0
                or self.max_m_tiles <= 0
                or int(warps) <= 0
            ):
                raise ValueError(
                    "WO MXFP4 TC-GEMV requires positive groups, rank, group_width, "
                    "max_m_tiles, and warps"
                )
            if positions_dtype not in ("int32", "int64"):
                raise ValueError(
                    f"WO MXFP4 TC-GEMV requires positions_dtype in ('int32', 'int64'), got {positions_dtype!r}"
                )
            if self.k % 64 != 0:
                raise ValueError(
                    f"WO MXFP4 TC-GEMV requires group_width divisible by 64, got {self.k}"
                )
            if self.split_k <= 0 or (self.k // 64) % self.split_k != 0:
                raise ValueError(
                    f"WO MXFP4 TC-GEMV requires (group_width // 64) divisible by split_k, got split_k={self.split_k}"
                )
            if self.fuse_inv_rope and (
                self.head_dim <= 0
                or self.nope_dim < 0
                or self.rope_dim <= 0
                or self.nope_dim + self.rope_dim != self.head_dim
                or self.k % self.head_dim != 0
                or self.nope_dim % 16 != 0
                or self.rope_dim % 16 != 0
            ):
                raise ValueError(
                    "WO MXFP4 TC-GEMV fuse_inv_rope requires positive head_dim dividing "
                    "group_width, nope_dim + rope_dim == head_dim, and 16-aligned "
                    "nope_dim/rope_dim"
                )
            self.packed_k = self.k // 2
            self.w_group_bytes = self.rank * self.packed_k
            self.k_blocks4 = (self.k // 32 + 3) // 4
            self.s_group_bytes = (
                ((self.rank + 127) // 128) * self.k_blocks4 * 512
            )
            self.chunks_per_split = (self.k // 64) // self.split_k
        else:
            self.k_blocks4 = (self.k // 32 + 3) // 4
            self.s_group_bytes = ((self.rank + 127) // 128) * self.k_blocks4 * 512
            self.w_group_bytes = self.rank * self.k
            self.chunks_per_split = (self.k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self.pair_steps = (
            self.chunks_per_warp // 2
            if (
                self.k % 128 == 0
                and self.chunks_per_warp >= 2
                and (
                    not self.fuse_inv_rope
                    or (self.head_dim % 32 == 0 and self.nope_dim % 32 == 0)
                )
            )
            else 0
        )
        self.rope_stride_gcd = (
            math.gcd(
                self.chunks_per_split * 64,
                self.chunks_per_warp * 64,
                self.head_dim,
            )
            if self.fuse_inv_rope and self.head_dim > 0
            else max(1, self.head_dim)
        )
        self.head_dim_is_pow2 = (
            self.head_dim > 0 and (self.head_dim & (self.head_dim - 1)) == 0
        )
        self._use_half_smem = (
            self.max_m_tiles == 1 and self.warps >= 2 and self.warps % 2 == 0
        )
        self.smem_warp_slots = self.warps // 2 if self._use_half_smem else self.warps
        self.dynamic_smem_bytes = mxfp8_tc_gemv_dynamic_smem_bytes(
            self.warps, self.max_m_tiles * 8, 1
        )

    def _pstep_rope_info(self, pstep: int) -> tuple[bool, int | None]:
        """Return (pstep_has_rope, single_compile_time_head_base_or_None)."""
        if not self.fuse_inv_rope:
            return (False, None)
        possible_bases = {
            (m * self.rope_stride_gcd + pstep * 128) % self.head_dim
            for m in range(self.head_dim // self.rope_stride_gcd)
        }
        has_rope = any(
            ((base + q * 32) % self.head_dim) >= self.nope_dim
            for base in possible_bases
            for q in range(4)
        )
        single_base = next(iter(possible_bases)) if len(possible_bases) == 1 else None
        return (has_rope, single_base)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.smem_warp_slots * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def _store_epilogue_tile(
        self,
        out: cute.Tensor,
        out_base: Int64,
        mt: cutlass.Constexpr[int],
        g_col_base: Int32,
        first_n: Int32,
        rows: Int32,
        group: Int32,
        quad: Int32,
        lane: Int32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
    ):
        if cutlass.const_expr(self.rank % 8 == 0 and self.max_m_tiles == 1):
            _store_tile_f32_to_bf16_vec128(
                out_base,
                self.total_out_cols,
                self.rank,
                g_col_base,
                first_n,
                Int32(mt * 8),
                rows,
                group,
                quad,
                lane,
                s0,
                s1,
                s2,
                s3,
            )
        else:
            f_lo = first_n + group
            f_hi = first_n + group + Int32(8)
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            if f_lo < self.rank:
                if r0 < rows:
                    out[
                        Int64(r0) * Int64(self.total_out_cols)
                        + Int64(g_col_base + f_lo)
                    ] = s0.to(BFloat16)
                if r1 < rows:
                    out[
                        Int64(r1) * Int64(self.total_out_cols)
                        + Int64(g_col_base + f_lo)
                    ] = s1.to(BFloat16)
            if f_hi < self.rank:
                if r0 < rows:
                    out[
                        Int64(r0) * Int64(self.total_out_cols)
                        + Int64(g_col_base + f_hi)
                    ] = s2.to(BFloat16)
                if r1 < rows:
                    out[
                        Int64(r1) * Int64(self.total_out_cols)
                        + Int64(g_col_base + f_hi)
                    ] = s3.to(BFloat16)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        positions: cute.Pointer,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_row_bytes: Int64,
        x_group_bytes: Int64,
        cos_sin_stride: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            x,
            cute.make_tensor(positions, cute.make_layout((Int64(1) << Int64(30),))),
            cos_sin,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_row_bytes,
            x_group_bytes,
            cos_sin_stride,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=(self.total_n_blocks, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=(self.total_n_blocks, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        positions: cute.Tensor,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_row_bytes: Int64,
        x_group_bytes: Int64,
        cos_sin_stride: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        gn_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        g_idx = Int32(gn_tile) // Int32(self.n_blocks_per_group)
        n_local = Int32(gn_tile) - g_idx * Int32(self.n_blocks_per_group)
        first_n = n_local * Int32(16)
        row_a = cutlass.min(first_n + group, Int32(self.rank - 1))
        row_b = cutlass.min(first_n + group + 8, Int32(self.rank - 1))

        w_base = Int64(w_u8.toint()) + Int64(g_idx) * Int64(self.w_group_bytes)
        s_base = Int64(s_u8.toint()) + Int64(g_idx) * Int64(self.s_group_bytes)
        x_base = Int64(x.toint()) + Int64(g_idx) * x_group_bytes
        cs_base = Int64(cos_sin.toint())
        out_base = get_ptr_as_int64(out, Int64(0))

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        pair_steps = self.pair_steps
        if cutlass.const_expr(pair_steps > 0):
            if cutlass.const_expr(self.max_m_tiles == 1):
                chunk0 = split_chunk_base + warp * self.chunks_per_warp
                k_col0 = chunk0 * Int32(64) + quad * Int32(32)
                sf_g0 = chunk0 * Int32(2) + quad
                if cutlass.const_expr(self.is_mxfp4):
                    wa_base = (
                        w_base
                        + Int64(row_a) * Int64(self.packed_k)
                        + Int64(k_col0 >> Int32(1))
                    )
                    wb_base = (
                        w_base
                        + Int64(row_b) * Int64(self.packed_k)
                        + Int64(k_col0 >> Int32(1))
                    )
                else:
                    wa_base = w_base + Int64(row_a) * Int64(self.k) + Int64(k_col0)
                    wb_base = w_base + Int64(row_b) * Int64(self.k) + Int64(k_col0)
                sa_base = s_base + _f8_128x4_offset(row_a, sf_g0, self.k_blocks4)
                sb_base = s_base + _f8_128x4_offset(row_b, sf_g0, self.k_blocks4)
                x_ptr0 = (
                    x_base
                    + Int64(cutlass.min(group, rows - 1)) * x_row_bytes
                    + Int64(k_col0) * Int64(2)
                )
                use_pipe = pair_steps >= 2
                if cutlass.const_expr(use_pipe):
                    if cutlass.const_expr(self.is_mxfp4):
                        cur_pa = _load_weight_v4_u32(wa_base, self.use_pdl)
                        cur_pb = _load_weight_v4_u32(wb_base, self.use_pdl)
                    else:
                        cur_pa = _load_weight_v8_u32(wa_base, self.use_pdl)
                        cur_pb = _load_weight_v8_u32(wb_base, self.use_pdl)
                    cur_sa_u8 = _load_u8(sa_base, self.use_pdl)
                    cur_sb_u8 = _load_u8(sb_base, self.use_pdl)
                for pstep in cutlass.range_constexpr(pair_steps):
                    if cutlass.const_expr(use_pipe):
                        if cutlass.const_expr(pstep + 1 < pair_steps):
                            if cutlass.const_expr(self.is_mxfp4):
                                next_pa = _load_weight_v4_u32(
                                    wa_base + Int64((pstep + 1) * 64), self.use_pdl
                                )
                                next_pb = _load_weight_v4_u32(
                                    wb_base + Int64((pstep + 1) * 64), self.use_pdl
                                )
                            else:
                                next_pa = _load_weight_v8_u32(
                                    wa_base + Int64((pstep + 1) * 128), self.use_pdl
                                )
                                next_pb = _load_weight_v8_u32(
                                    wb_base + Int64((pstep + 1) * 128), self.use_pdl
                                )
                            next_sa_u8 = _load_u8(
                                sa_base + Int64((pstep + 1) * 512), self.use_pdl
                            )
                            next_sb_u8 = _load_u8(
                                sb_base + Int64((pstep + 1) * 512), self.use_pdl
                            )
                        pa_words = cur_pa
                        pb_words = cur_pb
                        sa = _ue8m0_to_bf16x2_sm120(cur_sa_u8)
                        sb = _ue8m0_to_bf16x2_sm120(cur_sb_u8)
                    else:
                        if cutlass.const_expr(self.is_mxfp4):
                            pa_words = _load_weight_v4_u32(
                                wa_base + Int64(pstep * 64), self.use_pdl
                            )
                            pb_words = _load_weight_v4_u32(
                                wb_base + Int64(pstep * 64), self.use_pdl
                            )
                        else:
                            pa_words = _load_weight_v8_u32(
                                wa_base + Int64(pstep * 128), self.use_pdl
                            )
                            pb_words = _load_weight_v8_u32(
                                wb_base + Int64(pstep * 128), self.use_pdl
                            )
                        sa = _ue8m0_to_bf16x2_sm120(
                            _load_u8(sa_base + Int64(pstep * 512), self.use_pdl)
                        )
                        sb = _ue8m0_to_bf16x2_sm120(
                            _load_u8(sb_base + Int64(pstep * 512), self.use_pdl)
                        )

                    pstep_has_rope, single_head_base = self._pstep_rope_info(pstep)
                    if cutlass.const_expr(pstep_has_rope):
                        if cutlass.const_expr(single_head_base is not None):
                            if cutlass.const_expr(
                                single_head_base + 96 < self.head_dim
                            ):
                                head_d_base = Int32(single_head_base) + quad * Int32(32)
                            elif cutlass.const_expr(self.head_dim_is_pow2):
                                head_d_base = (
                                    Int32(single_head_base) + quad * Int32(32)
                                ) & Int32(self.head_dim - 1)
                            else:
                                head_d_base = (
                                    Int32(single_head_base) + quad * Int32(32)
                                ) % Int32(self.head_dim)
                        elif cutlass.const_expr(self.head_dim_is_pow2):
                            head_d_base = (k_col0 + Int32(pstep * 128)) & Int32(
                                self.head_dim - 1
                            )
                        else:
                            head_d_base = (k_col0 + Int32(pstep * 128)) % Int32(
                                self.head_dim
                            )
                        in_rope = head_d_base >= Int32(self.nope_dim)
                        pair0_base_bytes = Int64(
                            (head_d_base - Int32(self.nope_dim)) >> Int32(1)
                        ) * Int64(4)
                        cs_ptr0 = Int64(0)
                        if in_rope:
                            tok0 = cutlass.min(group, rows - 1)
                            pos0 = Int64(positions[tok0])
                            cs_ptr0 = (
                                cs_base
                                + pos0 * cos_sin_stride * Int64(4)
                                + pair0_base_bytes
                            )

                    for quarter in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.is_mxfp4):
                            wa0, wa1, wa2, wa3 = (
                                _e2m1x8_scaled_to_bf16x2x4_sm120(
                                    pa_words[quarter], sa
                                )
                            )
                            wb0, wb1, wb2, wb3 = (
                                _e2m1x8_scaled_to_bf16x2x4_sm120(
                                    pb_words[quarter], sb
                                )
                            )
                        else:
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2 + 1], sb
                            )
                        px = x_ptr0 + Int64(pstep * 256 + quarter * 16)
                        x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                        if cutlass.const_expr(pstep_has_rope):
                            if in_rope:
                                c_addr = cs_ptr0 + Int64(quarter * 16)
                                s_addr = c_addr + Int64(self.half_rope * 4)
                                if cutlass.const_expr(self.use_pdl):
                                    c0, c1, c2, c3 = ld_global_v4_f32(c_addr)
                                    s0, s1, s2, s3 = ld_global_v4_f32(s_addr)
                                else:
                                    c0, c1, c2, c3 = _ld_global_nc_v4_f32(c_addr)
                                    s0, s1, s2, s3 = _ld_global_nc_v4_f32(s_addr)
                                x0 = _inv_rotate_bf16x2(x0, c0, s0)
                                x1 = _inv_rotate_bf16x2(x1, c1, s1)
                                x2 = _inv_rotate_bf16x2(x2, c2, s2)
                                x3 = _inv_rotate_bf16x2(x3, c3, s3)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[0, 0],
                            acc[0, 1],
                            acc[0, 2],
                            acc[0, 3],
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
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
                    if cutlass.const_expr(use_pipe and pstep + 1 < pair_steps):
                        cur_pa = next_pa
                        cur_pb = next_pb
                        cur_sa_u8 = next_sa_u8
                        cur_sb_u8 = next_sb_u8
            else:
                for pstep in cutlass.range_constexpr(pair_steps):
                    chunk = split_chunk_base + warp * self.chunks_per_warp + pstep * 2
                    k_col = chunk * Int32(64) + quad * Int32(32)
                    sf_g = chunk * Int32(2) + quad
                    if cutlass.const_expr(self.is_mxfp4):
                        w_off = Int64(k_col >> Int32(1))
                    else:
                        w_off = Int64(k_col)
                    x_off = Int64(k_col) * Int64(2)

                    if cutlass.const_expr(self.is_mxfp4):
                        pa_words = _load_weight_v4_u32(
                            w_base
                            + Int64(row_a) * Int64(self.packed_k)
                            + w_off,
                            self.use_pdl,
                        )
                        pb_words = _load_weight_v4_u32(
                            w_base
                            + Int64(row_b) * Int64(self.packed_k)
                            + w_off,
                            self.use_pdl,
                        )
                    else:
                        pa_words = _load_weight_v8_u32_checked(
                            w_base,
                            w_base + Int64(row_a) * Int64(self.k) + w_off,
                            self.use_pdl,
                        )
                        pb_words = _load_weight_v8_u32_checked(
                            w_base,
                            w_base + Int64(row_b) * Int64(self.k) + w_off,
                            self.use_pdl,
                        )
                    sa = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, sf_g, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    sb = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, sf_g, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    for quarter in cutlass.range_constexpr(4):
                        if cutlass.const_expr(self.is_mxfp4):
                            wa0, wa1, wa2, wa3 = (
                                _e2m1x8_scaled_to_bf16x2x4_sm120(
                                    pa_words[quarter], sa
                                )
                            )
                            wb0, wb1, wb2, wb3 = (
                                _e2m1x8_scaled_to_bf16x2x4_sm120(
                                    pb_words[quarter], sb
                                )
                            )
                        else:
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2 + 1], sb
                            )
                        h_off = x_off + Int64(quarter * 16)
                        head_d = (k_col + Int32(quarter * 8)) % Int32(self.head_dim)
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                            px = x_base + Int64(token) * x_row_bytes + h_off
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                            if cutlass.const_expr(self.fuse_inv_rope):
                                if head_d >= Int32(self.nope_dim):
                                    pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                                    pos = Int64(positions[token])
                                    row_cs = cs_base + pos * cos_sin_stride * Int64(4)
                                    if cutlass.const_expr(self.use_pdl):
                                        c0, c1, c2, c3 = ld_global_v4_f32(
                                            row_cs + Int64(pair0) * Int64(4)
                                        )
                                        s0, s1, s2, s3 = ld_global_v4_f32(
                                            row_cs
                                            + Int64(self.half_rope + pair0) * Int64(4)
                                        )
                                    else:
                                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                            row_cs + Int64(pair0) * Int64(4)
                                        )
                                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                            row_cs
                                            + Int64(self.half_rope + pair0) * Int64(4)
                                        )
                                    x0 = _inv_rotate_bf16x2(x0, c0, s0)
                                    x1 = _inv_rotate_bf16x2(x1, c1, s1)
                                    x2 = _inv_rotate_bf16x2(x2, c2, s2)
                                    x3 = _inv_rotate_bf16x2(x3, c3, s3)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[mt, 0],
                                acc[mt, 1],
                                acc[mt, 2],
                                acc[mt, 3],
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
                            acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = (
                                a0,
                                a1,
                                a2,
                                a3,
                            )
        for step in cutlass.range_constexpr(pair_steps * 2, self.chunks_per_warp):
            chunk = split_chunk_base + warp * self.chunks_per_warp + step
            k_col = chunk * Int32(64) + quad * Int32(16)
            sf_g = chunk * Int32(2) + (quad >> Int32(1))
            if cutlass.const_expr(self.is_mxfp4):
                w_off = Int64(k_col >> Int32(1))
            else:
                w_off = Int64(k_col)
            x_off = Int64(k_col) * Int64(2)

            if cutlass.const_expr(self.is_mxfp4):
                pa0, pa1 = _load_weight_v2_u32(
                    w_base
                    + Int64(row_a) * Int64(self.packed_k)
                    + w_off,
                    self.use_pdl,
                )
                pb0, pb1 = _load_weight_v2_u32(
                    w_base
                    + Int64(row_b) * Int64(self.packed_k)
                    + w_off,
                    self.use_pdl,
                )
            else:
                pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                    w_base + Int64(row_a) * Int64(self.k) + w_off, self.use_pdl
                )
                pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                    w_base + Int64(row_b) * Int64(self.k) + w_off, self.use_pdl
                )
            sa = _ue8m0_to_bf16x2_sm120(
                _load_u8(
                    s_base + _f8_128x4_offset(row_a, sf_g, self.k_blocks4), self.use_pdl
                )
            )
            sb = _ue8m0_to_bf16x2_sm120(
                _load_u8(
                    s_base + _f8_128x4_offset(row_b, sf_g, self.k_blocks4), self.use_pdl
                )
            )

            for half in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.is_mxfp4):
                    wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa1, sa
                    )
                    wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb1, sb
                    )
                else:
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa
                    )
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa
                    )
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb
                    )
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb
                    )
                h_off = x_off + Int64(half * 16)
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                    px = x_base + Int64(token) * x_row_bytes + h_off
                    x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                    if cutlass.const_expr(self.fuse_inv_rope):
                        if head_d >= Int32(self.nope_dim):
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            pos = Int64(positions[token])
                            row_cs = cs_base + pos * cos_sin_stride * Int64(4)
                            if cutlass.const_expr(self.use_pdl):
                                c0, c1, c2, c3 = ld_global_v4_f32(
                                    row_cs + Int64(pair0) * Int64(4)
                                )
                                s0, s1, s2, s3 = ld_global_v4_f32(
                                    row_cs + Int64(self.half_rope + pair0) * Int64(4)
                                )
                            else:
                                c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                    row_cs + Int64(pair0) * Int64(4)
                                )
                                s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                    row_cs + Int64(self.half_rope + pair0) * Int64(4)
                                )
                            x0 = _inv_rotate_bf16x2(x0, c0, s0)
                            x1 = _inv_rotate_bf16x2(x1, c1, s1)
                            x2 = _inv_rotate_bf16x2(x2, c2, s2)
                            x3 = _inv_rotate_bf16x2(x3, c3, s3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0],
                        acc[mt, 1],
                        acc[mt, 2],
                        acc[mt, 3],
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
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.smem_warp_slots * _LANES * 4 * self.max_m_tiles,))
        )
        if cutlass.const_expr(self._use_half_smem):
            half_w = self.warps // 2
            if warp >= Int32(half_w):
                base = ((warp - Int32(half_w)) * _LANES + lane) * 4
                partials[base + 0] = acc[0, 0]
                partials[base + 1] = acc[0, 1]
                partials[base + 2] = acc[0, 2]
                partials[base + 3] = acc[0, 3]
            cute.arch.sync_threads()
            h0 = acc[0, 0]
            h1 = acc[0, 1]
            h2 = acc[0, 2]
            h3 = acc[0, 3]
            if warp < Int32(half_w):
                pbase = (warp * _LANES + lane) * 4
                h0 = h0 + partials[pbase + 0]
                h1 = h1 + partials[pbase + 1]
                h2 = h2 + partials[pbase + 2]
                h3 = h3 + partials[pbase + 3]
                if cutlass.const_expr(half_w > 1):
                    if warp > Int32(0):
                        partials[pbase + 0] = h0
                        partials[pbase + 1] = h1
                        partials[pbase + 2] = h2
                        partials[pbase + 3] = h3
            if cutlass.const_expr(half_w > 1):
                cute.arch.sync_threads()
                if warp == Int32(0):
                    for w_i in cutlass.range_constexpr(1, half_w):
                        pbase = (w_i * _LANES + lane) * 4
                        h0 = h0 + partials[pbase + 0]
                        h1 = h1 + partials[pbase + 1]
                        h2 = h2 + partials[pbase + 2]
                        h3 = h3 + partials[pbase + 3]
            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = h0, h1, h2, h3
        elif cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                base = ((mt * self.warps + warp) * _LANES + lane) * 4
                for e in cutlass.range_constexpr(4):
                    partials[base + e] = acc[mt, e]
            cute.arch.sync_threads()

        g_col_base = g_idx * Int32(self.rank)
        t0 = Float32(0.0)
        t1 = Float32(0.0)
        t2 = Float32(0.0)
        t3 = Float32(0.0)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        if cutlass.const_expr(self.split_k == 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                        t0 = acc[mt, 0]
                        t1 = acc[mt, 1]
                        t2 = acc[mt, 2]
                        t3 = acc[mt, 3]
                    else:
                        pbase0 = ((mt * self.warps) * _LANES + lane) * 4
                        t0 = partials[pbase0 + 0]
                        t1 = partials[pbase0 + 1]
                        t2 = partials[pbase0 + 2]
                        t3 = partials[pbase0 + 3]
                        for w_i in cutlass.range_constexpr(1, self.warps):
                            pbase = ((mt * self.warps + w_i) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    self._store_epilogue_tile(
                        out,
                        out_base,
                        mt,
                        g_col_base,
                        first_n,
                        rows,
                        group,
                        quad,
                        lane,
                        t0,
                        t1,
                        t2,
                        t3,
                    )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
        elif cutlass.const_expr(self.use_dsmem):
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                        t0 = acc[mt, 0]
                        t1 = acc[mt, 1]
                        t2 = acc[mt, 2]
                        t3 = acc[mt, 3]
                    else:
                        pbase0 = ((mt * self.warps) * _LANES + lane) * 4
                        t0 = partials[pbase0 + 0]
                        t1 = partials[pbase0 + 1]
                        t2 = partials[pbase0 + 2]
                        t3 = partials[pbase0 + 3]
                        for w_i in cutlass.range_constexpr(1, self.warps):
                            pbase = ((mt * self.warps + w_i) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    p_out = (mt * self.smem_warp_slots * _LANES + lane) * 4
                    partials[p_out + 0] = t0
                    partials[p_out + 1] = t1
                    partials[p_out + 2] = t2
                    partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        dsm_off = partials_addr + Int32(
                            (mt * self.smem_warp_slots * _LANES + lane) * 16
                        )
                        s0, s1, s2, s3 = ld_dsm_v4_f32(dsm_off, Int32(0))
                        for sp in cutlass.range_constexpr(1, self.split_k):
                            v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        self._store_epilogue_tile(
                            out,
                            out_base,
                            mt,
                            g_col_base,
                            first_n,
                            rows,
                            group,
                            quad,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                        )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(gn_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                        t0 = acc[mt, 0]
                        t1 = acc[mt, 1]
                        t2 = acc[mt, 2]
                        t3 = acc[mt, 3]
                    else:
                        pbase0 = ((mt * self.warps) * _LANES + lane) * 4
                        t0 = partials[pbase0 + 0]
                        t1 = partials[pbase0 + 1]
                        t2 = partials[pbase0 + 2]
                        t3 = partials[pbase0 + 3]
                        for w_i in cutlass.range_constexpr(1, self.warps):
                            pbase = ((mt * self.warps + w_i) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    vaddr = scratch_base + (
                        sbase + Int64((mt * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            flag_addr = Int64(flags.toint()) + Int64(gn_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                partials[Int32(0)] = (
                    Float32(1.0) if old == Uint32(self.split_k - 1) else Float32(0.0)
                )
            cute.arch.sync_threads()
            if partials[Int32(0)] != Float32(0.0):
                tbase = Int64(gn_tile) * self.split_k * tile_elems
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        lane_off = Int64((mt * _LANES + lane) * 4)
                        raddr0 = scratch_base + (tbase + lane_off) * Int64(4)
                        s0, s1, s2, s3 = _ld_global_cg_v4_f32(raddr0)
                        for sp in cutlass.range_constexpr(1, self.split_k):
                            raddr = scratch_base + (
                                tbase + Int64(sp) * tile_elems + lane_off
                            ) * Int64(4)
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        self._store_epilogue_tile(
                            out,
                            out_base,
                            mt,
                            g_col_base,
                            first_n,
                            rows,
                            group,
                            quad,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                        )
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.sync_threads()
                    cute.arch.griddepcontrol_launch_dependents()


@program_cache
def _compile_grouped_woa_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool,
    head_dim: int,
    nope_dim: int,
    rope_dim: int,
    positions_dtype: str,
    use_pdl: bool,
    use_dsmem: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    fuse_inv_rope = bool(fuse_inv_rope)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = GroupedWoaTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_m_tiles=max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        max_m_tiles,
        int(split_k),
        eff_warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        use_pdl,
        use_dsmem,
    )
    w_align = 32 if (kernel.pair_steps > 0 and max_m_tiles == 1) else 16
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            Uint8,
            32 if w_align == 32 else 16,
            cute.AddressSpace.gmem,
            assumed_align=w_align,
        ),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(groups * group_width * 2),
            Int64(group_width * 2),
            Int64(rope_dim),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_tc_gemv", 16, key
            ),
        )

    splitk_bytes = wo_a16_tc_gemv_splitk_bytes(max_m_tiles * 8, groups, rank, split_k)
    flags_bytes = wo_a16_tc_gemv_flags_bytes(groups, rank, split_k)
    required_splitk = splitk_bytes + _align_up(flags_bytes, 256)
    require_w_align32 = kernel.pair_steps > 0 and max_m_tiles == 1
    require_out_align16 = kernel.rank % 8 == 0 and max_m_tiles == 1

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
        *,
        linear_scales: bool = False,
    ):
        del linear_scales
        if require_w_align32 and int(w_values.data_ptr()) % 32 != 0:
            raise ValueError(
                "WO A16 TC-GEMV paired 256-bit weight loads require 32-byte-aligned weight storage"
            )
        if require_out_align16 and int(tmp_out.data_ptr()) % 16 != 0:
            raise ValueError(
                "WO A16 TC-GEMV vectorized output stores require 16-byte-aligned output storage"
            )
        x_row_bytes, x_group_bytes = validate_a16_tc_gemv_source_strides(
            source,
            groups=groups,
            group_width=group_width,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            max_tokens=max_m_tiles * 8,
        )
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            if flags is None:
                scratch_u8 = scratch.view(-1).view(torch.uint8)
                if scratch_u8.numel() < required_splitk:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_splitk} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[splitk_bytes : splitk_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
        pos_ptr = (
            make_ptr(
                pos_ct,
                positions.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if positions_dtype == "int64" else 4,
            )
            if positions is not None
            else make_ptr(
                pos_ct, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
            )
        )
        cs_ptr = (
            make_ptr(
                Float32, cos_sin.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if cos_sin is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        cs_stride = Int64(cos_sin.stride(0)) if cos_sin is not None else Int64(rope_dim)
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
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
                pos_ptr,
                cs_ptr,
                make_ptr(
                    Uint8,
                    w_values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=w_align,
                ),
                make_ptr(
                    Uint8,
                    w_scale_mma.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(x_row_bytes),
                Int64(x_group_bytes),
                cs_stride,
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    run.dynamic_smem_bytes = kernel.dynamic_smem_bytes
    return attach_programs(run, raw)


def _is_fake_or_meta_tensor(tensor: torch.Tensor) -> bool:
    return hasattr(tensor, "fake_mode") or tensor.device.type == "meta"


def _tensor_span_bytes(tensor: torch.Tensor) -> int:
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


def _check_tensor_backing(tensor: torch.Tensor, name: str) -> None:
    if _is_fake_or_meta_tensor(tensor):
        return
    span = _tensor_span_bytes(tensor)
    offset = int(tensor.storage_offset()) * int(tensor.element_size())
    if offset + span > int(tensor.untyped_storage().nbytes()):
        raise ValueError(f"{name} exceeds its backing storage")


def _validate_mxfp4_common_tensor(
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
        and not _is_fake_or_meta_tensor(tensor)
        and int(tensor.data_ptr()) % align != 0
    ):
        raise ValueError(f"{name} requires {align}-byte alignment")
    _check_tensor_backing(tensor, name)


def _validate_wo_mxfp4_w_values(
    w_values: torch.Tensor,
    *,
    expected_device: torch.device,
    groups: int,
    rank: int,
    group_width: int,
) -> None:
    _validate_mxfp4_common_tensor(
        w_values,
        "w_values",
        expected_device=expected_device,
        dtypes=(torch.uint8,),
        align=16,
    )
    packed_k = int(group_width) // 2
    shape = tuple(int(v) for v in w_values.shape)
    strides = tuple(int(v) for v in w_values.stride())
    contiguous_ok = w_values.is_contiguous() and (
        shape == (int(groups), int(rank), packed_k)
        or (int(groups) == 1 and shape == (int(rank), packed_k))
    )
    dense_view_ok = False
    if shape == (int(rank), packed_k, int(groups)):
        dense_view_ok = (
            (int(rank) <= 1 or strides[0] == packed_k)
            and (packed_k <= 1 or strides[1] == 1)
            and (int(groups) <= 1 or strides[2] == int(rank) * packed_k)
        )
    if not (contiguous_ok or dense_view_ok):
        raise ValueError(
            "w_values must have contiguous grouped [groups, rank, group_width//2] "
            "or dense-GEMM [rank, group_width//2, groups] storage"
        )
    total = int(groups) * int(rank) * packed_k
    if int(w_values.numel()) != total:
        raise ValueError(
            f"w_values needs exactly {total} bytes, got {int(w_values.numel())}"
        )


def _mxfp4_scale_group_bytes(rank: int, k: int, groups: int) -> int:
    k_blocks4 = (int(k) // 32 + 3) // 4
    rt = (int(rank) + 127) // 128
    return int(groups) * rt * k_blocks4 * 512


def _validate_mxfp4_f8_128x4_layout(
    scale: torch.Tensor,
    *,
    groups: int,
    rank: int,
    k: int,
    name: str,
) -> int:
    """Accept only explicit F8_128x4 swizzled storage (flat, physical, or 6D MMA)."""
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    k_blocks4 = (int(k) // 32 + 3) // 4
    rt = (int(rank) + 127) // 128
    total = _mxfp4_scale_group_bytes(rank, k, groups)
    shape = tuple(int(v) for v in scale.shape)
    flat_ok = (
        scale.ndim == 1
        and scale.is_contiguous()
        and shape == (total,)
    )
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
    if not (flat_ok or physical_6d_ok or physical_5d_ok or mma_6d_ok):
        raise ValueError(
            f"{name} must use explicit F8_128x4 swizzled storage of {total} elements "
            "(flat 1D, physical tiled [groups, rt, k_blocks4, 32, 4, 4], or canonical "
            f"6D MMA view); got shape {shape}"
        )
    if int(scale.numel()) != total:
        raise ValueError(
            f"{name} needs exactly {total} elements, got {int(scale.numel())}"
        )
    return total


def _validate_wo_mxfp4_w_scale(
    w_scale_mma: torch.Tensor,
    *,
    expected_device: torch.device,
    groups: int,
    rank: int,
    k: int,
) -> None:
    _validate_mxfp4_common_tensor(
        w_scale_mma,
        "w_scale_mma",
        expected_device=expected_device,
        dtypes=(torch.uint8, torch.float8_e8m0fnu),
        align=16,
    )
    _validate_mxfp4_f8_128x4_layout(
        w_scale_mma,
        groups=groups,
        rank=rank,
        k=k,
        name="w_scale_mma",
    )


@program_cache
def _compile_grouped_woa_mxfp4_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool,
    head_dim: int,
    nope_dim: int,
    rope_dim: int,
    positions_dtype: str,
    use_pdl: bool,
    use_dsmem: bool,
):
    if not _device_supports_wo_mxfp4(int(ordinal)):
        raise ValueError(
            "WO MXFP4 TC-GEMV requires an SM120 or SM121 device, got ordinal "
            f"{ordinal}"
        )
    max_m_tiles = (int(max_rows) + 7) // 8
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    fuse_inv_rope = bool(fuse_inv_rope)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = GroupedWoaTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_m_tiles=max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
        recipe="mxfp4",
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        max_m_tiles,
        int(split_k),
        eff_warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        use_pdl,
        use_dsmem,
    )
    w_align = 16
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(groups * group_width * 2),
            Int64(group_width * 2),
            Int64(rope_dim),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_mxfp4_tc_gemv", 1, key
            ),
        )

    splitk_bytes = wo_a16_tc_gemv_splitk_bytes(max_m_tiles * 8, groups, rank, split_k)
    flags_bytes = wo_a16_tc_gemv_flags_bytes(groups, rank, split_k)
    required_splitk = splitk_bytes + _align_up(flags_bytes, 256)

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
        *,
        linear_scales: bool = False,
    ):
        if linear_scales:
            raise ValueError(
                "WO MXFP4 TC-GEMV requires F8_128x4 swizzled scales"
            )
        expected_device = torch.device("cuda", int(ordinal))
        stream_int = _normalize_and_validate_stream(
            stream, expected_device=expected_device, ordinal=int(ordinal)
        )
        if not isinstance(source, torch.Tensor):
            raise ValueError("source must be a torch.Tensor")
        if source.device != expected_device:
            raise ValueError(
                f"source must reside on {expected_device}, got {source.device}"
            )
        if source.dtype != torch.bfloat16:
            raise ValueError(f"source must be torch.bfloat16, got {source.dtype}")
        x_row_bytes, x_group_bytes = validate_a16_tc_gemv_source_strides(
            source,
            groups=groups,
            group_width=group_width,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            max_tokens=max_m_tiles * 8,
        )
        _check_tensor_backing(source, "source")
        tokens = int(source.shape[0])
        _validate_wo_mxfp4_w_values(
            w_values,
            expected_device=expected_device,
            groups=groups,
            rank=rank,
            group_width=group_width,
        )
        _validate_wo_mxfp4_w_scale(
            w_scale_mma,
            expected_device=expected_device,
            groups=groups,
            rank=rank,
            k=group_width,
        )
        _validate_mxfp4_common_tensor(
            tmp_out,
            "tmp_out",
            expected_device=expected_device,
            dtypes=(torch.bfloat16,),
            align=16,
            require_contiguous=True,
        )
        if tuple(int(v) for v in tmp_out.shape) not in (
            (tokens, int(groups) * int(rank)),
            (tokens, int(groups), int(rank)),
        ):
            raise ValueError(
                "tmp_out must have shape "
                f"({tokens}, {int(groups) * int(rank)}) or "
                f"({tokens}, {int(groups)}, {int(rank)}), got {tuple(tmp_out.shape)}"
            )
        if int(tmp_out.numel()) != tokens * int(groups) * int(rank):
            raise ValueError("tmp_out byte count does not match tokens * groups * rank")
        if fuse_inv_rope:
            pos_dtype = torch.int64 if positions_dtype == "int64" else torch.int32
            pos_align = 8 if positions_dtype == "int64" else 4
            _validate_mxfp4_common_tensor(
                positions,
                "positions",
                expected_device=expected_device,
                dtypes=(pos_dtype,),
                align=pos_align,
                require_contiguous=True,
            )
            if positions.ndim != 1 or int(positions.numel()) < tokens:
                raise ValueError(
                    f"positions must be 1D with at least {tokens} entries"
                )
            _validate_mxfp4_common_tensor(
                cos_sin,
                "cos_sin",
                expected_device=expected_device,
                dtypes=(torch.float32,),
                align=16,
                require_contiguous=True,
            )
            if (
                cos_sin.ndim != 2
                or int(cos_sin.shape[0]) < 1
                or int(cos_sin.shape[1]) < int(rope_dim)
                or (int(cos_sin.shape[0]) > 1 and int(cos_sin.stride(0)) % 4 != 0)
            ):
                raise ValueError(
                    "cos_sin must be 2D with at least 1 row, rope_dim columns, "
                    "and 16-byte aligned row stride"
                )
        for name, operand in (
            ("source", source),
            ("positions", positions),
            ("cos_sin", cos_sin),
            ("w_values", w_values),
            ("w_scale_mma", w_scale_mma),
        ):
            if _tensors_byte_overlap(tmp_out, operand):
                raise ValueError(f"tmp_out must not overlap {name}")
        combined_flags = None
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 without DSMEM requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            _validate_mxfp4_common_tensor(
                scratch,
                "scratch",
                expected_device=expected_device,
                align=16,
                require_contiguous=True,
            )
            scratch_bytes = int(scratch.numel()) * int(scratch.element_size())
            if flags is None:
                if scratch_bytes < required_splitk:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_splitk} bytes, got {scratch_bytes})"
                    )
                flags_view = (
                    scratch.reshape(-1)
                    .view(torch.uint8)[splitk_bytes : splitk_bytes + flags_bytes]
                    .view(torch.uint32)
                )
                if (
                    int(flags_view.numel()) > 0
                    and not _is_fake_or_meta_tensor(flags_view)
                    and int(flags_view.data_ptr()) % 4 != 0
                ):
                    raise ValueError("split_k > 1 flags view must be 4-byte aligned")
                for name, operand in (
                    ("tmp_out", tmp_out),
                    ("source", source),
                    ("positions", positions),
                    ("cos_sin", cos_sin),
                    ("w_values", w_values),
                    ("w_scale_mma", w_scale_mma),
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
                if scratch_bytes < splitk_bytes:
                    raise ValueError(
                        f"split_k > 1 requires at least {splitk_bytes} scratch bytes, "
                        f"got {scratch_bytes}"
                    )
                _validate_mxfp4_common_tensor(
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
                if _tensors_byte_overlap(scratch, tmp_out):
                    raise ValueError("split_k > 1 scratch must not overlap tmp_out")
                if _tensors_byte_overlap(flags, tmp_out):
                    raise ValueError("split_k > 1 flags must not overlap tmp_out")
                for name, operand in (
                    ("source", source),
                    ("positions", positions),
                    ("cos_sin", cos_sin),
                    ("w_values", w_values),
                    ("w_scale_mma", w_scale_mma),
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
                owner="GroupedWoaTCGemv(mxfp4,dsmem)",
            )
        with torch.cuda.device(int(ordinal)):
            cu_stream = cuda_stream_from_int_or_current(stream_int)
            if combined_flags is not None:
                zero_u32_async(combined_flags, cu_stream)
            pos_ptr = (
                make_ptr(
                    pos_ct,
                    positions.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=8 if positions_dtype == "int64" else 4,
                )
                if isinstance(positions, torch.Tensor)
                else make_ptr(
                    pos_ct,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                )
            )
            cs_ptr = (
                make_ptr(
                    Float32,
                    cos_sin.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if isinstance(cos_sin, torch.Tensor)
                else make_ptr(
                    Float32,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
            )
            cs_stride = (
                Int64(cos_sin.stride(0))
                if isinstance(cos_sin, torch.Tensor)
                else Int64(rope_dim)
            )
            sc_ptr = (
                make_ptr(
                    Float32,
                    scratch.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if scratch is not None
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
                if flags is not None
                else make_ptr(
                    Uint32,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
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
                    pos_ptr,
                    cs_ptr,
                    make_ptr(
                        Uint8,
                        w_values.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=w_align,
                    ),
                    make_ptr(
                        Uint8,
                        w_scale_mma.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        tmp_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    sc_ptr,
                    fl_ptr,
                    Int32(source.shape[0]),
                    Int64(x_row_bytes),
                    Int64(x_group_bytes),
                    cs_stride,
                    cu_stream,
                ),
            )

    run.use_dsmem = use_dsmem
    run.dynamic_smem_bytes = kernel.dynamic_smem_bytes
    run.recipe = "mxfp4"
    return attach_programs(run, raw)


def grouped_woa_auto_dsmem(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
) -> bool:
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    total_n_blocks = int(groups) * ((int(rank) + 15) // 16)
    max_m_tiles = (int(max_rows) + 7) // 8
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=total_n_blocks,
        split_k=split_k,
        warps=eff_warps,
        max_rows=max_rows,
        n_tiles=1,
        estimated_regs_per_thread=48 + 10 * max_m_tiles,
        max_rows_for_split4=None,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def validate_a16_tc_gemv_source_strides(
    source: torch.Tensor,
    *,
    groups: int,
    group_width: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 0,
    max_tokens: int | None = None,
) -> tuple[int, int]:
    """Validate A16 TC-GEMV source layout and return ``(x_row_bytes, x_group_bytes)``."""
    elem_bytes = int(source.element_size())
    if source.ndim != 3:
        raise ValueError(
            f"WO A16 TC-GEMV source must be 3D, got shape {tuple(source.shape)}"
        )
    tokens = int(source.shape[0])
    if tokens <= 0 or (max_tokens is not None and tokens > int(max_tokens)):
        raise ValueError(
            f"WO A16 TC-GEMV source token count {tokens} out of range (1..{max_tokens})"
        )
    if int(source.stride(2)) != 1:
        raise ValueError(
            "WO A16 TC-GEMV source requires unit innermost stride, "
            f"got strides {tuple(source.stride())}"
        )
    if (
        int(source.data_ptr()) % 16 != 0
        and not hasattr(source, "fake_mode")
        and source.device.type != "meta"
    ):
        raise ValueError("WO A16 TC-GEMV source data pointer must be 16-byte aligned")
    x_row_bytes = int(source.stride(0)) * elem_bytes
    if tokens > 1 and x_row_bytes % 16 != 0:
        raise ValueError(
            "WO A16 TC-GEMV source token stride must be 16-byte aligned, "
            f"got {x_row_bytes} bytes (strides={tuple(source.stride())})"
        )
    is_grouped_shape = int(source.shape[1]) == int(groups) and int(
        source.shape[2]
    ) == int(group_width)
    if is_grouped_shape:
        x_group_bytes = int(source.stride(1)) * elem_bytes
    elif fuse_inv_rope:
        hdim = int(head_dim)
        if hdim <= 0 or int(group_width) % hdim != 0:
            raise ValueError(
                "WO A16 TC-GEMV inverse-RoPE requires positive head_dim dividing "
                f"group_width={int(group_width)}, got head_dim={hdim}"
            )
        expected_heads = int(groups) * (int(group_width) // hdim)
        if int(source.shape[1]) != expected_heads or int(source.shape[2]) != hdim:
            raise ValueError(
                "WO A16 TC-GEMV inverse-RoPE source shape must be "
                f"({tokens}, {int(groups)}, {int(group_width)}) or "
                f"({tokens}, {expected_heads}, {hdim}), got {tuple(source.shape)}"
            )
        if int(source.stride(1)) != hdim:
            raise ValueError(
                "WO A16 TC-GEMV inverse-RoPE source must be contiguous across heads "
                f"within each token (expected stride(1)={hdim}, "
                f"got {tuple(source.stride())})"
            )
        x_group_bytes = int(group_width) * elem_bytes
    else:
        raise ValueError(
            "WO A16 TC-GEMV source shape must match prepared geometry "
            f"({tokens}, {int(groups)}, {int(group_width)}), got {tuple(source.shape)}"
        )
    if int(groups) > 1 and x_group_bytes % 16 != 0:
        raise ValueError(
            "WO A16 TC-GEMV source group stride must be 16-byte aligned, "
            f"got {x_group_bytes} bytes (strides={tuple(source.stride())})"
        )
    return x_row_bytes, x_group_bytes


def compile_grouped_woa_tc_gemv(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    n_per_cta: int = 16,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool | None = None,
    *,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
    recipe: str = "mxfp8",
):
    recipe = str(recipe)
    if recipe not in ("mxfp8", "mxfp4"):
        raise ValueError(
            f"WO TC-GEMV requires recipe in ('mxfp8', 'mxfp4'), got {recipe!r}"
        )
    if recipe == "mxfp4":
        if not _device_supports_wo_mxfp4(int(ordinal)):
            raise ValueError(
                "WO MXFP4 TC-GEMV requires an SM120 or SM121 device, got ordinal "
                f"{ordinal}"
            )
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0
            for v in (groups, rank, group_width, max_rows, split_k, warps)
        ):
            raise ValueError(
                "WO MXFP4 TC-GEMV requires positive integer groups, rank, "
                "group_width, max_rows, split_k, and warps"
            )
        if positions_dtype not in ("int32", "int64"):
            raise ValueError(
                f"WO MXFP4 TC-GEMV requires positions_dtype in ('int32', 'int64'), got {positions_dtype!r}"
            )
        if (
            int(n_per_cta) != 16
            or int(group_width) % 64 != 0
            or (int(group_width) // 64) % int(split_k) != 0
        ):
            raise ValueError(
                "WO MXFP4 TC-GEMV requires split_k > 0, n_per_cta == 16, "
                "group_width divisible by 64, and (group_width // 64) divisible "
                "by split_k"
            )
        if bool(fuse_inv_rope) and (
            any(isinstance(v, bool) or not isinstance(v, int) for v in (head_dim, nope_dim, rope_dim))
            or int(head_dim) <= 0
            or int(nope_dim) < 0
            or int(rope_dim) <= 0
            or int(nope_dim) + int(rope_dim) != int(head_dim)
            or int(group_width) % int(head_dim) != 0
            or int(nope_dim) % 16 != 0
            or int(rope_dim) % 16 != 0
        ):
            raise ValueError(
                "WO MXFP4 TC-GEMV fuse_inv_rope requires positive head_dim dividing "
                "group_width, nope_dim + rope_dim == head_dim, and 16-aligned "
                "nope_dim/rope_dim"
            )
        resolved_pdl = (
            sm120_consumer_pdl_enabled(ordinal, env_var="B12X_WO_TC_GEMV_PDL")
            if use_pdl is None
            else bool(use_pdl)
        )
        auto_dsmem = use_dsmem is None
        if auto_dsmem:
            resolved_dsmem = grouped_woa_auto_dsmem(
                ordinal, groups, rank, group_width, max_rows, split_k, warps
            )
        else:
            resolved_dsmem = bool(use_dsmem)
            if resolved_dsmem and not sm120_dsmem_cluster_feasible(
                ordinal, num_splits=split_k
            ):
                raise ValueError(
                    f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
                )
        launcher = _compile_grouped_woa_mxfp4_tc_gemv_cached(
            ordinal,
            groups,
            rank,
            group_width,
            max_rows,
            split_k,
            warps,
            fuse_inv_rope,
            head_dim,
            nope_dim,
            rope_dim,
            positions_dtype,
            resolved_pdl,
            resolved_dsmem,
        )
        if resolved_dsmem:
            eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
            total_n_blocks = int(groups) * ((int(rank) + 15) // 16)
            dynamic_smem = getattr(
                launcher,
                "dynamic_smem_bytes",
                mxfp8_tc_gemv_dynamic_smem_bytes(eff_warps, max_rows, 1),
            )
            if not validate_launcher_dsmem_cluster(
                launcher,
                grid_x=total_n_blocks,
                cluster_size=split_k,
                threads_per_block=eff_warps * _LANES,
                dynamic_smem_bytes=dynamic_smem,
                require_single_wave=auto_dsmem
                and sm120_dsmem_auto_requires_single_wave(ordinal),
                ordinal=ordinal,
            ):
                if auto_dsmem:
                    return _compile_grouped_woa_mxfp4_tc_gemv_cached(
                        ordinal,
                        groups,
                        rank,
                        group_width,
                        max_rows,
                        split_k,
                        warps,
                        fuse_inv_rope,
                        head_dim,
                        nope_dim,
                        rope_dim,
                        positions_dtype,
                        resolved_pdl,
                        False,
                    )
                from b12x.preparation.types import CandidateResourceIneligibleError

                raise CandidateResourceIneligibleError(
                    f"Compiled GroupedWoaTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
                )
        return launcher
    is_sm89 = target_is_pre_hopper()
    w12d_flag = (
        (sm89_w12d_gemv_enabled() and is_sm89)
        if w12d is None
        else (bool(w12d) and is_sm89)
    )
    if int(split_k) < 0:
        num_ctas = abs(int(split_k)) * _mxfp8_device_sm_count(ordinal)
        return _compile_grouped_woa_streamk_tc_gemv_cached(
            ordinal,
            groups,
            rank,
            group_width,
            max_rows,
            num_ctas,
            warps,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            positions_dtype=positions_dtype,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
            w12d=w12d_flag,
        )
    if (is_sm89 or int(n_per_cta) == 8) and not bool(use_dsmem):
        return _compile_sm89_grouped_woa_tc_gemv_cached(
            ordinal,
            groups,
            rank,
            group_width,
            max_rows,
            split_k,
            warps,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            positions_dtype=positions_dtype,
            n_per_cta=n_per_cta,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
            w12d=w12d_flag,
        )
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_WO_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = grouped_woa_auto_dsmem(
            ordinal, groups, rank, group_width, max_rows, split_k, warps
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
            )
    launcher = _compile_grouped_woa_tc_gemv_cached(
        ordinal,
        groups,
        rank,
        group_width,
        max_rows,
        split_k,
        warps,
        fuse_inv_rope,
        head_dim,
        nope_dim,
        rope_dim,
        positions_dtype,
        resolved_pdl,
        resolved_dsmem,
    )
    if resolved_dsmem:
        eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
        total_n_blocks = int(groups) * ((int(rank) + 15) // 16)
        dynamic_smem = getattr(
            launcher,
            "dynamic_smem_bytes",
            mxfp8_tc_gemv_dynamic_smem_bytes(eff_warps, max_rows, 1),
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=total_n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dynamic_smem,
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_grouped_woa_tc_gemv_cached(
                    ordinal,
                    groups,
                    rank,
                    group_width,
                    max_rows,
                    split_k,
                    warps,
                    fuse_inv_rope,
                    head_dim,
                    nope_dim,
                    rope_dim,
                    positions_dtype,
                    resolved_pdl,
                    False,
                )
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled GroupedWoaTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


def _clear_grouped_woa_tc_gemv_caches():
    _compile_grouped_woa_tc_gemv_cached.cache_clear()
    _compile_grouped_woa_mxfp4_tc_gemv_cached.cache_clear()
    _compile_sm89_grouped_woa_tc_gemv_cached.cache_clear()
    _compile_grouped_woa_streamk_tc_gemv_cached.cache_clear()


compile_grouped_woa_tc_gemv.cache_clear = _clear_grouped_woa_tc_gemv_caches
compile_grouped_woa_tc_gemv.cache_info = _compile_grouped_woa_tc_gemv_cached.cache_info



# --- SM89 Wave 11-14 Grouped WO-A TC-GEMV & Stream-K Kernels ---

class SM89GroupedWoaTCGemvKernel:
    """Single-launch grouped MXFP8 A16 TC-GEMV for WO-A with optional fused inverse RoPE."""

    def __init__(
        self,
        groups: int,
        rank: int,
        group_width: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        fuse_inv_rope: bool = False,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        positions_dtype: str = "int64",
        n_per_cta: int = 16,
        max_rows: int | None = None,
        sm89_dequant: str = "f32",
        cache_hint: str = "stream",
        w12d: bool = False,
    ):
        self.groups = int(groups)
        self.rank = int(rank)
        self.k = int(group_width)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        if self.n_per_cta not in (8, 16):
            raise ValueError(
                f"Grouped WO-A TC-GEMV requires n_per_cta in (8, 16), got {self.n_per_cta}"
            )
        if sm89_dequant not in ("f32", "bit_nv", "bit"):
            raise ValueError(f"unsupported sm89_dequant {sm89_dequant!r}")
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.sm89_dequant = str(sm89_dequant)
        self.cache_hint = str(cache_hint)
        self.max_rows = (
            int(max_rows)
            if max_rows is not None
            else self.max_m_tiles * (16 if self.n_per_cta == 8 else 8)
        )
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.half_rope = self.rope_dim // 2
        self.positions_is_i64 = positions_dtype == "int64"
        self.n_blocks_per_group = (self.rank + self.n_per_cta - 1) // self.n_per_cta
        self.total_n_blocks = self.groups * self.n_blocks_per_group
        self.total_out_cols = self.groups * self.rank
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        self.s_group_bytes = ((self.rank + 127) // 128) * self.k_blocks4 * 512
        self.w_group_bytes = self.rank * self.k
        self.chunks_per_split = (self.k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self._is_sm89 = target_is_pre_hopper()
        self._w12d = bool(w12d) and self._is_sm89
        self.use_u32_scale = (
            self.k % 128 == 0
            and self.chunks_per_split % 2 == 0
            and (
                self.chunks_per_warp % 2 == 0
                or (self._is_sm89 and self.chunks_per_warp >= 3)
            )
        )
        self.u32_odd_tail = self.use_u32_scale and (self.chunks_per_warp % 2 == 1)
        self.head_dim_pow2 = (
            self.head_dim > 0 and (self.head_dim & (self.head_dim - 1)) == 0
        )
        self.chunk_uniform_rope = (
            self._w12d
            and self.fuse_inv_rope
            and self.nope_dim % 16 == 0
            and self.rope_dim % 16 == 0
        )

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        positions: cute.Pointer,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_row_bytes: Int64,
        x_group_bytes: Int64,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            cute.make_tensor(positions, cute.make_layout((Int64(1) << Int64(30),))),
            cos_sin,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_row_bytes,
            x_group_bytes,
            cos_sin_stride,
            s_is_linear,
        ).launch(
            grid=(self.total_n_blocks, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _compute_chunk_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
        cs_row_ptr_a: cute.Tensor,
        cs_row_ptr_b: cute.Tensor,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        s_byte: Uint32,
        k_col: Int32,
    ):
        x_off = Int64(k_col) * Int64(2)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "f32"):
            s_sc = ue8m0_to_f32_sm89(s_byte)
        else:
            s_sc = _ue8m0_to_scale(s_byte, self._is_sm89)
        is_fast = Int32(0)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "bit"):
            is_fast = _sm89_chunk_is_fast(
                s_sc, s_sc, p0, p1, p2, p3, p0, p1, p2, p3
            )
        head_d_base = Int32(0)
        chunk_in_rope = False
        if cutlass.const_expr(self.chunk_uniform_rope):
            if cutlass.const_expr(self.head_dim_pow2):
                head_d_base = k_col & Int32(self.head_dim - 1)
            else:
                head_d_base = k_col % Int32(self.head_dim)
            chunk_in_rope = head_d_base >= Int32(self.nope_dim)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            p_lo = p0 if cutlass.const_expr(half == 0) else p2
            p_hi = p1 if cutlass.const_expr(half == 0) else p3
            if cutlass.const_expr(self.chunk_uniform_rope):
                head_d = head_d_base + Int32(half * 8)
            elif cutlass.const_expr(self.head_dim_pow2):
                head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
            else:
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
            if cutlass.const_expr(self.max_m_tiles == 1):
                if cutlass.const_expr(self._w12d):
                    xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[0] + h_off)
                else:
                    xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row_ptr_a[0] + h_off)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                if cutlass.const_expr(self.max_rows > 8):
                    if cutlass.const_expr(self._w12d):
                        xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_row_ptr_b[0] + h_off)
                    else:
                        xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_row_ptr_b[0] + h_off)
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                if cutlass.const_expr(self.fuse_inv_rope):
                    do_rot = (
                        chunk_in_rope
                        if cutlass.const_expr(self.chunk_uniform_rope)
                        else (head_d >= Int32(self.nope_dim))
                    )
                    if do_rot:
                        pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                        row_cs_a = cs_row_ptr_a[0]
                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(pair0) * Int64(4)
                        )
                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                        )
                        xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                        xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                        xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                        xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                        if cutlass.const_expr(self.max_rows > 8):
                            row_cs_b = cs_row_ptr_b[0]
                            bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(pair0) * Int64(4)
                            )
                            bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                            xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                            xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                            xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0],
                    acc[0, 1],
                    acc[0, 2],
                    acc[0, 3],
                    xa0,
                    xb0,
                    xa1,
                    xb1,
                    w0,
                    w1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    xa2,
                    xb2,
                    xa3,
                    xb3,
                    w2,
                    w3,
                )
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
            else:
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if cutlass.const_expr(self._w12d):
                        xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[mt] + h_off)
                    else:
                        xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row_ptr_a[mt] + h_off)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                        if cutlass.const_expr(self._w12d):
                            xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(
                                x_row_ptr_b[mt] + h_off
                            )
                        else:
                            xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(
                                x_row_ptr_b[mt] + h_off
                            )
                    if cutlass.const_expr(self.fuse_inv_rope):
                        do_rot = (
                            chunk_in_rope
                            if cutlass.const_expr(self.chunk_uniform_rope)
                            else (head_d >= Int32(self.nope_dim))
                        )
                        if do_rot:
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            row_cs_a = cs_row_ptr_a[mt]
                            c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(pair0) * Int64(4)
                            )
                            s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                            xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                            xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                            xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                row_cs_b = cs_row_ptr_b[mt]
                                bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(pair0) * Int64(4)
                                )
                                bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                                )
                                xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                                xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                                xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                                xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0],
                        acc[mt, 1],
                        acc[mt, 2],
                        acc[mt, 3],
                        xa0,
                        xb0,
                        xa1,
                        xb1,
                        w0,
                        w1,
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        xa2,
                        xb2,
                        xa3,
                        xb3,
                        w2,
                        w3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.jit
    def _load_chunk_n8(
        self,
        w_row: Int64,
        s_row: Int64,
        chunk: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        sf_g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        p0, p1, p2, p3 = _ld_weight_v4_u32(
            w_row + w_off, self._is_sm89, self.cache_hint
        )
        s_k_off = Int64(sf_g >> Int32(2)) * s_kb_stride + Int64(sf_g & Int32(3))
        s_b = _ld_global_nc_u8(s_row + s_k_off)
        return p0, p1, p2, p3, s_b

    @cute.jit
    def _k_loop_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
        cs_row_ptr_a: cute.Tensor,
        cs_row_ptr_b: cute.Tensor,
        w_row: Int64,
        s_row: Int64,
        split_chunk_base: Int32,
        warp: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        if cutlass.const_expr(self.use_u32_scale):
            pairs = self.chunks_per_warp // 2
            pair_chunk_base = split_chunk_base + warp * Int32(pairs * 2)
            tail_chunk = split_chunk_base + Int32(self.warps * pairs * 2) + warp
            shift_lo = (quad >> Int32(1)) << Int32(3)
            shift_hi = shift_lo + Int32(16)
            kb_base = pair_chunk_base >> Int32(1)
            s_ptr = s_row + Int64(kb_base) * s_kb_stride
            k_col_base = pair_chunk_base * Int32(64) + quad * Int32(16)
            w_ptr = w_row + Int64(k_col_base)

            if cutlass.const_expr(self._w12d and pairs <= 10):
                c0, c1, c2, c3 = _ld_weight_v4_u32(w_ptr, True, self.cache_hint)
                cs = _ld_scale_nc_u32(s_ptr)
                for p in cutlass.range_constexpr(pairs):
                    w_off = Int64(p * 128)
                    k_col0 = k_col_base + Int32(p * 128)
                    o0, o1, o2, o3 = _ld_weight_v4_u32(
                        w_ptr + w_off + Int64(64), True, self.cache_hint
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        c0,
                        c1,
                        c2,
                        c3,
                        _bfe_u32(cs, shift_lo),
                        k_col0,
                    )
                    s1_b = _bfe_u32(cs, shift_hi)
                    if cutlass.const_expr(p + 1 < pairs):
                        c0, c1, c2, c3 = _ld_weight_v4_u32(
                            w_ptr + w_off + Int64(128), True, self.cache_hint
                        )
                        cs = _ld_scale_nc_u32(s_ptr + Int64(p + 1) * s_kb_stride)
                    elif cutlass.const_expr(self.u32_odd_tail):
                        t0, t1, t2, t3, ts = self._load_chunk_n8(
                            w_row, s_row, tail_chunk, quad, s_kb_stride
                        )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        o0,
                        o1,
                        o2,
                        o3,
                        s1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        t0,
                        t1,
                        t2,
                        t3,
                        ts,
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
            else:
                w_buf = cute.make_rmem_tensor((4,), Uint32)
                s_buf = cute.make_rmem_tensor((1,), Uint32)
                p0, p1, p2, p3 = _ld_weight_v4_u32(w_ptr, self._is_sm89, self.cache_hint)
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = p0, p1, p2, p3
                s_buf[0] = (
                    _ld_scale_nc_u32(s_ptr)
                    if cutlass.const_expr(self._w12d)
                    else ld_global_nc_u32(s_ptr)
                )

                for pair in cutlass.range(pairs, unroll=1):
                    pair_i32 = Int32(pair)
                    w_off = Int64(pair_i32) * Int64(128)
                    k_col0 = k_col_base + pair_i32 * Int32(128)
                    o0, o1, o2, o3 = _ld_weight_v4_u32(
                        w_ptr + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    s0_b = _bfe_u32(s_buf[0], shift_lo)
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        s0_b,
                        k_col0,
                    )
                    s1_b = _bfe_u32(s_buf[0], shift_hi)
                    if cutlass.const_expr(pairs > 1):
                        if pair_i32 + Int32(1) < Int32(pairs):
                            nxt_w_off = w_off + Int64(128)
                            nxt_s_off = Int64(pair_i32 + Int32(1)) * s_kb_stride
                            n0, n1, n2, n3 = _ld_weight_v4_u32(
                                w_ptr + nxt_w_off, self._is_sm89, self.cache_hint
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = n0, n1, n2, n3
                            s_buf[0] = (
                                _ld_scale_nc_u32(s_ptr + nxt_s_off)
                                if cutlass.const_expr(self._w12d)
                                else ld_global_nc_u32(s_ptr + nxt_s_off)
                            )
                        elif cutlass.const_expr(self.u32_odd_tail):
                            t0, t1, t2, t3, ts = self._load_chunk_n8(
                                w_row, s_row, tail_chunk, quad, s_kb_stride
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = t0, t1, t2, t3
                            s_buf[0] = ts
                    elif cutlass.const_expr(self.u32_odd_tail):
                        t0, t1, t2, t3, ts = self._load_chunk_n8(
                            w_row, s_row, tail_chunk, quad, s_kb_stride
                        )
                        w_buf[0], w_buf[1], w_buf[2], w_buf[3] = t0, t1, t2, t3
                        s_buf[0] = ts
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        o0,
                        o1,
                        o2,
                        o3,
                        s1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        s_buf[0],
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
        elif cutlass.const_expr(self.chunks_per_warp == 1):
            warp_chunk_base = split_chunk_base + warp
            p0, p1, p2, p3, s_b = self._load_chunk_n8(
                w_row, s_row, warp_chunk_base, quad, s_kb_stride
            )
            self._compute_chunk_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                cs_row_ptr_a,
                cs_row_ptr_b,
                p0,
                p1,
                p2,
                p3,
                s_b,
                warp_chunk_base * Int32(64) + quad * Int32(16),
            )
        else:
            warp_chunk_base = split_chunk_base + warp * self.chunks_per_warp
            w_buf = cute.make_rmem_tensor((4,), Uint32)
            s_buf = cute.make_rmem_tensor((1,), Uint32)
            p0, p1, p2, p3, s_b = self._load_chunk_n8(
                w_row, s_row, warp_chunk_base, quad, s_kb_stride
            )
            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = p0, p1, p2, p3
            s_buf[0] = s_b
            for step in cutlass.range(self.chunks_per_warp - 1, unroll=1):
                cur_chunk = warp_chunk_base + Int32(step)
                n0, n1, n2, n3, ns = self._load_chunk_n8(
                    w_row, s_row, cur_chunk + Int32(1), quad, s_kb_stride
                )
                self._compute_chunk_n8(
                    acc,
                    x_row_ptr_a,
                    x_row_ptr_b,
                    cs_row_ptr_a,
                    cs_row_ptr_b,
                    w_buf[0],
                    w_buf[1],
                    w_buf[2],
                    w_buf[3],
                    s_buf[0],
                    cur_chunk * Int32(64) + quad * Int32(16),
                )
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = n0, n1, n2, n3
                s_buf[0] = ns
            last_chunk = warp_chunk_base + Int32(self.chunks_per_warp - 1)
            self._compute_chunk_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                cs_row_ptr_a,
                cs_row_ptr_b,
                w_buf[0],
                w_buf[1],
                w_buf[2],
                w_buf[3],
                s_buf[0],
                last_chunk * Int32(64) + quad * Int32(16),
            )

    @cute.jit
    def _compute_chunk(
        self,
        acc: cute.Tensor,
        x_row_ptr: cute.Tensor,
        cs_row_ptr: cute.Tensor,
        pa0: Uint32,
        pa1: Uint32,
        pa2: Uint32,
        pa3: Uint32,
        pb0: Uint32,
        pb1: Uint32,
        pb2: Uint32,
        pb3: Uint32,
        sa_byte: Uint32,
        sb_byte: Uint32,
        k_col: Int32,
    ):
        x_off = Int64(k_col) * Int64(2)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "f32"):
            sa = ue8m0_to_f32_sm89(sa_byte)
            sb = ue8m0_to_f32_sm89(sb_byte)
        else:
            sa = _ue8m0_to_scale(sa_byte, self._is_sm89)
            sb = _ue8m0_to_scale(sb_byte, self._is_sm89)
        is_fast = Int32(0)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "bit"):
            is_fast = _sm89_chunk_is_fast(
                sa, sb, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3
            )
        head_d_base = Int32(0)
        chunk_in_rope = False
        if cutlass.const_expr(self.chunk_uniform_rope):
            if cutlass.const_expr(self.head_dim_pow2):
                head_d_base = k_col & Int32(self.head_dim - 1)
            else:
                head_d_base = k_col % Int32(self.head_dim)
            chunk_in_rope = head_d_base >= Int32(self.nope_dim)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            pa_lo = pa0 if cutlass.const_expr(half == 0) else pa2
            pa_hi = pa1 if cutlass.const_expr(half == 0) else pa3
            pb_lo = pb0 if cutlass.const_expr(half == 0) else pb2
            pb_hi = pb1 if cutlass.const_expr(half == 0) else pb3
            if cutlass.const_expr(self.chunk_uniform_rope):
                head_d = head_d_base + Int32(half * 8)
            elif cutlass.const_expr(self.head_dim_pow2):
                head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
            else:
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
            if cutlass.const_expr(self.max_m_tiles == 1):
                # Issue L1-cached activation load before E4M3->BF16 dequant.
                if cutlass.const_expr(self._w12d):
                    x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_row_ptr[0] + h_off)
                else:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[0] + h_off)
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pb_lo, pb_hi, sb
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pb_lo, pb_hi, sb
                        )
                    else:
                        wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3 = (
                            _e4m3x16_pair_sm89_dispatch(
                                pa_lo, pa_hi, pb_lo, pb_hi, sa, sb, is_fast
                            )
                        )
                else:
                    wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4(
                        pa_lo, pa_hi, sa, False
                    )
                    wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4(
                        pb_lo, pb_hi, sb, False
                    )
                if cutlass.const_expr(self.fuse_inv_rope):
                    do_rot = (
                        chunk_in_rope
                        if cutlass.const_expr(self.chunk_uniform_rope)
                        else (head_d >= Int32(self.nope_dim))
                    )
                    if do_rot:
                        pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                        row_cs = cs_row_ptr[0]
                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                            row_cs + Int64(pair0) * Int64(4)
                        )
                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                            row_cs + Int64(self.half_rope + pair0) * Int64(4)
                        )
                        x0 = _inv_rotate_bf16x2(x0, c0, s0)
                        x1 = _inv_rotate_bf16x2(x1, c1, s1)
                        x2 = _inv_rotate_bf16x2(x2, c2, s2)
                        x3 = _inv_rotate_bf16x2(x3, c3, s3)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0],
                    acc[0, 1],
                    acc[0, 2],
                    acc[0, 3],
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
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
            else:
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pb_lo, pb_hi, sb
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pb_lo, pb_hi, sb
                        )
                    else:
                        wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3 = (
                            _e4m3x16_pair_sm89_dispatch(
                                pa_lo, pa_hi, pb_lo, pb_hi, sa, sb, is_fast
                            )
                        )
                else:
                    wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4(
                        pa_lo, pa_hi, sa, False
                    )
                    wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4(
                        pb_lo, pb_hi, sb, False
                    )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if cutlass.const_expr(self._w12d):
                        x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_row_ptr[mt] + h_off)
                    else:
                        x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[mt] + h_off)
                    if cutlass.const_expr(self.fuse_inv_rope):
                        do_rot = (
                            chunk_in_rope
                            if cutlass.const_expr(self.chunk_uniform_rope)
                            else (head_d >= Int32(self.nope_dim))
                        )
                        if do_rot:
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            row_cs = cs_row_ptr[mt]
                            c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                row_cs + Int64(pair0) * Int64(4)
                            )
                            s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                row_cs + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            x0 = _inv_rotate_bf16x2(x0, c0, s0)
                            x1 = _inv_rotate_bf16x2(x1, c1, s1)
                            x2 = _inv_rotate_bf16x2(x2, c2, s2)
                            x3 = _inv_rotate_bf16x2(x3, c3, s3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0],
                        acc[mt, 1],
                        acc[mt, 2],
                        acc[mt, 3],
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
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.jit
    def _load_chunk(
        self,
        w_row_a: Int64,
        w_row_b: Int64,
        s_row_a: Int64,
        s_row_b: Int64,
        chunk: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        sf_g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
            w_row_a + w_off, self._is_sm89, self.cache_hint
        )
        pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
            w_row_b + w_off, self._is_sm89, self.cache_hint
        )
        s_k_off = Int64(sf_g >> Int32(2)) * s_kb_stride + Int64(sf_g & Int32(3))
        sa_b = _ld_global_nc_u8(s_row_a + s_k_off)
        sb_b = _ld_global_nc_u8(s_row_b + s_k_off)
        return pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b

    @cute.jit
    def _k_loop(
        self,
        acc: cute.Tensor,
        x_row_ptr: cute.Tensor,
        cs_row_ptr: cute.Tensor,
        w_row_a: Int64,
        w_row_b: Int64,
        s_row_a: Int64,
        s_row_b: Int64,
        split_chunk_base: Int32,
        warp: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        if cutlass.const_expr(self.use_u32_scale):
            # Paired 2-chunk (128-K) ping-pong 2-stage pipeline with u32 scale loads
            # and optional balanced odd tail chunk on SM89.
            pairs = self.chunks_per_warp // 2
            pair_chunk_base = split_chunk_base + warp * Int32(pairs * 2)
            tail_chunk = split_chunk_base + Int32(self.warps * pairs * 2) + warp
            shift_lo = (quad >> Int32(1)) << Int32(3)
            shift_hi = shift_lo + Int32(16)
            kb_base = pair_chunk_base >> Int32(1)
            s_ptr_a = s_row_a + Int64(kb_base) * s_kb_stride
            s_ptr_b = s_row_b + Int64(kb_base) * s_kb_stride
            k_col_base = pair_chunk_base * Int32(64) + quad * Int32(16)
            w_ptr_a = w_row_a + Int64(k_col_base)
            w_ptr_b = w_row_b + Int64(k_col_base)

            if cutlass.const_expr(self._w12d and pairs <= 10):
                ca0, ca1, ca2, ca3 = _ld_weight_v4_u32(w_ptr_a, True, self.cache_hint)
                cb0, cb1, cb2, cb3 = _ld_weight_v4_u32(w_ptr_b, True, self.cache_hint)
                csa = _ld_scale_nc_u32(s_ptr_a)
                csb = _ld_scale_nc_u32(s_ptr_b)
                for p in cutlass.range_constexpr(pairs):
                    w_off = Int64(p * 128)
                    k_col0 = k_col_base + Int32(p * 128)
                    oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                        w_ptr_a + w_off + Int64(64), True, self.cache_hint
                    )
                    ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                        w_ptr_b + w_off + Int64(64), True, self.cache_hint
                    )
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        ca0,
                        ca1,
                        ca2,
                        ca3,
                        cb0,
                        cb1,
                        cb2,
                        cb3,
                        _bfe_u32(csa, shift_lo),
                        _bfe_u32(csb, shift_lo),
                        k_col0,
                    )
                    sa1_b = _bfe_u32(csa, shift_hi)
                    sb1_b = _bfe_u32(csb, shift_hi)
                    if cutlass.const_expr(p + 1 < pairs):
                        nxt_w_off = w_off + Int64(128)
                        nxt_s_off = Int64(p + 1) * s_kb_stride
                        ca0, ca1, ca2, ca3 = _ld_weight_v4_u32(
                            w_ptr_a + nxt_w_off, True, self.cache_hint
                        )
                        cb0, cb1, cb2, cb3 = _ld_weight_v4_u32(
                            w_ptr_b + nxt_w_off, True, self.cache_hint
                        )
                        csa = _ld_scale_nc_u32(s_ptr_a + nxt_s_off)
                        csb = _ld_scale_nc_u32(s_ptr_b + nxt_s_off)
                    elif cutlass.const_expr(self.u32_odd_tail):
                        (
                            ta0,
                            ta1,
                            ta2,
                            ta3,
                            tb0,
                            tb1,
                            tb2,
                            tb3,
                            tsa,
                            tsb,
                        ) = self._load_chunk(
                            w_row_a,
                            w_row_b,
                            s_row_a,
                            s_row_b,
                            tail_chunk,
                            quad,
                            s_kb_stride,
                        )
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        oa0,
                        oa1,
                        oa2,
                        oa3,
                        ob0,
                        ob1,
                        ob2,
                        ob3,
                        sa1_b,
                        sb1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        ta0,
                        ta1,
                        ta2,
                        ta3,
                        tb0,
                        tb1,
                        tb2,
                        tb3,
                        tsa,
                        tsb,
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
            else:
                w_buf = cute.make_rmem_tensor((8,), Uint32)
                s_buf = cute.make_rmem_tensor((2,), Uint32)
                pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                    w_ptr_a, self._is_sm89, self.cache_hint
                )
                pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                    w_ptr_b, self._is_sm89, self.cache_hint
                )
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = pa0, pa1, pa2, pa3
                w_buf[4], w_buf[5], w_buf[6], w_buf[7] = pb0, pb1, pb2, pb3
                s_buf[0] = (
                    _ld_scale_nc_u32(s_ptr_a)
                    if cutlass.const_expr(self._w12d)
                    else ld_global_nc_u32(s_ptr_a)
                )
                s_buf[1] = (
                    _ld_scale_nc_u32(s_ptr_b)
                    if cutlass.const_expr(self._w12d)
                    else ld_global_nc_u32(s_ptr_b)
                )

                for pair in cutlass.range(pairs, unroll=1):
                    pair_i32 = Int32(pair)
                    w_off = Int64(pair_i32) * Int64(128)
                    k_col0 = k_col_base + pair_i32 * Int32(128)
                    oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                        w_ptr_a + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                        w_ptr_b + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    sa0_b = _bfe_u32(s_buf[0], shift_lo)
                    sb0_b = _bfe_u32(s_buf[1], shift_lo)
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        w_buf[4],
                        w_buf[5],
                        w_buf[6],
                        w_buf[7],
                        sa0_b,
                        sb0_b,
                        k_col0,
                    )
                    sa1_b = _bfe_u32(s_buf[0], shift_hi)
                    sb1_b = _bfe_u32(s_buf[1], shift_hi)
                    if cutlass.const_expr(pairs > 1):
                        if pair_i32 + Int32(1) < Int32(pairs):
                            nxt_w_off = w_off + Int64(128)
                            nxt_s_off = Int64(pair_i32 + Int32(1)) * s_kb_stride
                            na0, na1, na2, na3 = _ld_weight_v4_u32(
                                w_ptr_a + nxt_w_off, self._is_sm89, self.cache_hint
                            )
                            nb0, nb1, nb2, nb3 = _ld_weight_v4_u32(
                                w_ptr_b + nxt_w_off, self._is_sm89, self.cache_hint
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = na0, na1, na2, na3
                            w_buf[4], w_buf[5], w_buf[6], w_buf[7] = nb0, nb1, nb2, nb3
                            s_buf[0] = (
                                _ld_scale_nc_u32(s_ptr_a + nxt_s_off)
                                if cutlass.const_expr(self._w12d)
                                else ld_global_nc_u32(s_ptr_a + nxt_s_off)
                            )
                            s_buf[1] = (
                                _ld_scale_nc_u32(s_ptr_b + nxt_s_off)
                                if cutlass.const_expr(self._w12d)
                                else ld_global_nc_u32(s_ptr_b + nxt_s_off)
                            )
                        elif cutlass.const_expr(self.u32_odd_tail):
                            (
                                ta0,
                                ta1,
                                ta2,
                                ta3,
                                tb0,
                                tb1,
                                tb2,
                                tb3,
                                tsa,
                                tsb,
                            ) = self._load_chunk(
                                w_row_a,
                                w_row_b,
                                s_row_a,
                                s_row_b,
                                tail_chunk,
                                quad,
                                s_kb_stride,
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = ta0, ta1, ta2, ta3
                            w_buf[4], w_buf[5], w_buf[6], w_buf[7] = tb0, tb1, tb2, tb3
                            s_buf[0], s_buf[1] = tsa, tsb
                    elif cutlass.const_expr(self.u32_odd_tail):
                        (
                            ta0,
                            ta1,
                            ta2,
                            ta3,
                            tb0,
                            tb1,
                            tb2,
                            tb3,
                            tsa,
                            tsb,
                        ) = self._load_chunk(
                            w_row_a,
                            w_row_b,
                            s_row_a,
                            s_row_b,
                            tail_chunk,
                            quad,
                            s_kb_stride,
                        )
                        w_buf[0], w_buf[1], w_buf[2], w_buf[3] = ta0, ta1, ta2, ta3
                        w_buf[4], w_buf[5], w_buf[6], w_buf[7] = tb0, tb1, tb2, tb3
                        s_buf[0], s_buf[1] = tsa, tsb
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        oa0,
                        oa1,
                        oa2,
                        oa3,
                        ob0,
                        ob1,
                        ob2,
                        ob3,
                        sa1_b,
                        sb1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        w_buf[4],
                        w_buf[5],
                        w_buf[6],
                        w_buf[7],
                        s_buf[0],
                        s_buf[1],
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
        elif cutlass.const_expr(self.chunks_per_warp == 1):
            warp_chunk_base = split_chunk_base + warp
            pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b = self._load_chunk(
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                warp_chunk_base,
                quad,
                s_kb_stride,
            )
            self._compute_chunk(
                acc,
                x_row_ptr,
                cs_row_ptr,
                pa0,
                pa1,
                pa2,
                pa3,
                pb0,
                pb1,
                pb2,
                pb3,
                sa_b,
                sb_b,
                warp_chunk_base * Int32(64) + quad * Int32(16),
            )
        else:
            warp_chunk_base = split_chunk_base + warp * self.chunks_per_warp
            w_buf = cute.make_rmem_tensor((8,), Uint32)
            s_buf = cute.make_rmem_tensor((2,), Uint32)
            pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b = self._load_chunk(
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                warp_chunk_base,
                quad,
                s_kb_stride,
            )
            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = pa0, pa1, pa2, pa3
            w_buf[4], w_buf[5], w_buf[6], w_buf[7] = pb0, pb1, pb2, pb3
            s_buf[0], s_buf[1] = sa_b, sb_b
            for step in cutlass.range(self.chunks_per_warp - 1, unroll=1):
                cur_chunk = warp_chunk_base + Int32(step)
                na0, na1, na2, na3, nb0, nb1, nb2, nb3, nsa, nsb = self._load_chunk(
                    w_row_a,
                    w_row_b,
                    s_row_a,
                    s_row_b,
                    cur_chunk + Int32(1),
                    quad,
                    s_kb_stride,
                )
                self._compute_chunk(
                    acc,
                    x_row_ptr,
                    cs_row_ptr,
                    w_buf[0],
                    w_buf[1],
                    w_buf[2],
                    w_buf[3],
                    w_buf[4],
                    w_buf[5],
                    w_buf[6],
                    w_buf[7],
                    s_buf[0],
                    s_buf[1],
                    cur_chunk * Int32(64) + quad * Int32(16),
                )
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = na0, na1, na2, na3
                w_buf[4], w_buf[5], w_buf[6], w_buf[7] = nb0, nb1, nb2, nb3
                s_buf[0], s_buf[1] = nsa, nsb
            last_chunk = warp_chunk_base + Int32(self.chunks_per_warp - 1)
            self._compute_chunk(
                acc,
                x_row_ptr,
                cs_row_ptr,
                w_buf[0],
                w_buf[1],
                w_buf[2],
                w_buf[3],
                w_buf[4],
                w_buf[5],
                w_buf[6],
                w_buf[7],
                s_buf[0],
                s_buf[1],
                last_chunk * Int32(64) + quad * Int32(16),
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        positions: cute.Tensor,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_row_bytes: Int64,
        x_group_bytes: Int64,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        gn_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        g_idx = Int32(gn_tile) // Int32(self.n_blocks_per_group)
        n_local = Int32(gn_tile) - g_idx * Int32(self.n_blocks_per_group)
        first_n = n_local * Int32(self.n_per_cta)

        w_base = Int64(w_u8.toint()) + Int64(g_idx) * Int64(self.w_group_bytes)
        x_base = Int64(x.toint()) + Int64(g_idx) * x_group_bytes
        cs_base = Int64(cos_sin.toint())

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        s_kb_stride = Int64(512)
        s_base = Int64(s_u8.toint()) + Int64(g_idx) * Int64(self.s_group_bytes)
        if cutlass.const_expr(self._is_sm89):
            if s_is_linear != Int32(0):
                s_kb_stride = Int64(4)
                s_base = Int64(s_u8.toint()) + Int64(g_idx) * Int64(
                    self.rank * self.sf_k
                )

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.n_per_cta == 8):
            row_w = cutlass.min(first_n + group, Int32(self.rank - 1))
            w_row = w_base + Int64(row_w) * Int64(self.k)
            s_row = s_base + _f8_128x4_row_base(row_w, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row = s_base + Int64(row_w) * Int64(self.sf_k)
            x_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            x_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            cs_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            cs_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok_a = cutlass.min(Int32(mt * 16) + group, rows - 1)
                tok_b = cutlass.min(Int32(mt * 16 + 8) + group, rows - 1)
                x_row_ptr_a[mt] = x_base + Int64(tok_a) * x_row_bytes
                x_row_ptr_b[mt] = x_base + Int64(tok_b) * x_row_bytes
                if cutlass.const_expr(self.fuse_inv_rope):
                    pos_a = Int64(positions[tok_a])
                    pos_b = Int64(positions[tok_b])
                    cs_row_ptr_a[mt] = cs_base + pos_a * cos_sin_stride * Int64(4)
                    cs_row_ptr_b[mt] = cs_base + pos_b * cos_sin_stride * Int64(4)
                else:
                    cs_row_ptr_a[mt] = Int64(0)
                    cs_row_ptr_b[mt] = Int64(0)
            self._k_loop_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                cs_row_ptr_a,
                cs_row_ptr_b,
                w_row,
                s_row,
                split_chunk_base,
                warp,
                quad,
                s_kb_stride,
            )
        else:
            row_a = cutlass.min(first_n + group, Int32(self.rank - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.rank - 1))
            w_row_a = w_base + Int64(row_a) * Int64(self.k)
            w_row_b = w_base + Int64(row_b) * Int64(self.k)
            s_row_a = s_base + _f8_128x4_row_base(row_a, self.k_blocks4)
            s_row_b = s_base + _f8_128x4_row_base(row_b, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row_a = s_base + Int64(row_a) * Int64(self.sf_k)
                    s_row_b = s_base + Int64(row_b) * Int64(self.sf_k)
            x_row_ptr = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            cs_row_ptr = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                x_row_ptr[mt] = x_base + Int64(token) * x_row_bytes
                if cutlass.const_expr(self.fuse_inv_rope):
                    pos = Int64(positions[token])
                    cs_row_ptr[mt] = cs_base + pos * cos_sin_stride * Int64(4)
                else:
                    cs_row_ptr[mt] = Int64(0)
            self._k_loop(
                acc,
                x_row_ptr,
                cs_row_ptr,
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                split_chunk_base,
                warp,
                quad,
                s_kb_stride,
            )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        if cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                wbase = (mt * self.warps + warp) * 4
                for e in cutlass.range_constexpr(4):
                    partials[(wbase + e) * _LANES + lane] = acc[mt, e]
            cute.arch.sync_threads()

        g_col_base = g_idx * Int32(self.rank)
        if cutlass.const_expr(self.split_k == 1):
            if cutlass.const_expr(self.n_per_cta == 8):
                f0 = first_n + quad * Int32(2)
                f1 = f0 + Int32(1)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        t0 = (
                            acc[mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                wbase = (mt * self.warps + w_i) * 4
                                t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                        r_lo = Int32(mt * 16) + group
                        if r_lo < rows:
                            if f0 < Int32(self.rank):
                                out[
                                    Int64(r_lo) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f0)
                                ] = t0.to(BFloat16)
                            if f1 < Int32(self.rank):
                                out[
                                    Int64(r_lo) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f1)
                                ] = t1.to(BFloat16)
                        if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                            r_hi = r_lo + Int32(8)
                            if r_hi < rows:
                                if f0 < Int32(self.rank):
                                    out[
                                        Int64(r_hi) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f0)
                                    ] = t2.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[
                                        Int64(r_hi) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f1)
                                    ] = t3.to(BFloat16)
            else:
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        for e in cutlass.range_constexpr(4):
                            total = (
                                acc[mt, e]
                                if cutlass.const_expr(self.warps == 1)
                                else Float32(0.0)
                            )
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    total = (
                                        total
                                        + partials[
                                            ((mt * self.warps + w_i) * 4 + e) * _LANES
                                            + lane
                                        ]
                                    )
                            feature = first_n + group + (8 if e >= 2 else 0)
                            row = Int32(mt * 8) + quad * 2 + (e % 2)
                            if feature < self.rank and row < rows:
                                out[
                                    Int64(row) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + feature)
                                ] = total.to(BFloat16)
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(gn_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w_i in cutlass.range_constexpr(self.warps):
                            wbase = (mt * self.warps + w_i) * 4
                            t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                            t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                            t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                            t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                    vaddr = scratch_base + (
                        sbase + Int64((mt * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(gn_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(gn_tile) * self.split_k * tile_elems
                if cutlass.const_expr(self.n_per_cta == 8):
                    f0 = first_n + quad * Int32(2)
                    f1 = f0 + Int32(1)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((mt * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            r_lo = Int32(mt * 16) + group
                            if r_lo < rows:
                                if f0 < Int32(self.rank):
                                    out[
                                        Int64(r_lo) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f0)
                                    ] = s0.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[
                                        Int64(r_lo) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f1)
                                    ] = s1.to(BFloat16)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                if r_hi < rows:
                                    if f0 < Int32(self.rank):
                                        out[
                                            Int64(r_hi) * Int64(self.total_out_cols)
                                            + Int64(g_col_base + f0)
                                        ] = s2.to(BFloat16)
                                    if f1 < Int32(self.rank):
                                        out[
                                            Int64(r_hi) * Int64(self.total_out_cols)
                                            + Int64(g_col_base + f1)
                                        ] = s3.to(BFloat16)
                else:
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((mt * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + group
                            f_hi = first_n + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if f_lo < self.rank:
                                if r0 < rows:
                                    out[
                                        Int64(r0) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_lo)
                                    ] = s0.to(BFloat16)
                                if r1 < rows:
                                    out[
                                        Int64(r1) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_lo)
                                    ] = s1.to(BFloat16)
                            if f_hi < self.rank:
                                if r0 < rows:
                                    out[
                                        Int64(r0) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_hi)
                                    ] = s2.to(BFloat16)
                                if r1 < rows:
                                    out[
                                        Int64(r1) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_hi)
                                    ] = s3.to(BFloat16)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


class GroupedWoaStreamKTCGemvKernel:
    """Wave-exact SM89 BN=8 Stream-K grouped MXFP8 A16 TC-GEMV (+ optional inv-RoPE).

    Eliminates SM underutilization (64 CTAs on 114 SMs = 56%) by launching exact
    multiples of SM count (114 / 228 CTAs) across ``total_n_blocks * (group_width // 64)``
    work chunks using paired 128-K ``u32`` scale loads, pure read-only activation
    loads, hoisted chunk-uniform inv-RoPE, zero-atomic ``contrib == 1`` epilogue,
    and self-resetting GPU-scope boundary flags (CUDA-graph safe).
    """

    def __init__(
        self,
        groups: int,
        rank: int,
        group_width: int,
        max_rows: int = 8,
        num_ctas: int = 114,
        warps: int = 8,
        fuse_inv_rope: bool = False,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        positions_dtype: str = "int64",
        sm89_dequant: str = "f32",
        cache_hint: str = "stream",
    ):
        self.groups = int(groups)
        self.rank = int(rank)
        self.k = int(group_width)
        if self.k <= 0 or self.k % 64 != 0:
            raise ValueError(
                f"GroupedWoaStreamKTCGemvKernel requires group_width % 64 == 0, got {self.k}"
            )
        if sm89_dequant not in ("f32", "bit_nv", "bit"):
            raise ValueError(f"unsupported sm89_dequant {sm89_dequant!r}")
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.sm89_dequant = str(sm89_dequant)
        self.cache_hint = str(cache_hint)
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 15) // 16
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.half_rope = self.rope_dim // 2
        self.positions_is_i64 = positions_dtype == "int64"
        self.total_out_cols = self.groups * self.rank
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        self.s_group_bytes = ((self.rank + 127) // 128) * self.k_blocks4 * 512
        self.w_group_bytes = self.rank * self.k
        self._is_sm89 = target_is_pre_hopper()
        self.head_dim_pow2 = (
            self.head_dim > 0 and (self.head_dim & (self.head_dim - 1)) == 0
        )
        self.chunk_uniform_rope = (
            self.fuse_inv_rope and self.nope_dim % 16 == 0 and self.rope_dim % 16 == 0
        )
        self.use_paired_u32 = self.k % 128 == 0
        (
            self.n_blocks_per_group,
            self.total_n_blocks,
            self.total_chunks,
            self.eff_ctas,
            self.q,
            self.r,
            self.max_contrib,
        ) = _woa_streamk_geometry(self.groups, self.rank, self.k, int(num_ctas))
        self.r_end = self.r * (self.q + 1)
        self.warps = max(1, min(int(warps), 8))

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        positions: cute.Pointer,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_row_bytes: Int64,
        x_group_bytes: Int64,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            cute.make_tensor(positions, cute.make_layout((Int64(1) << Int64(30),))),
            cos_sin,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_row_bytes,
            x_group_bytes,
            cos_sin_stride,
            s_is_linear,
        ).launch(
            grid=(self.eff_ctas, 1, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _owner_cta(self, work_idx: Int32) -> Int32:
        if cutlass.const_expr(self.r == 0):
            return work_idx // Int32(self.q)
        hi_cta = work_idx // Int32(self.q + 1)
        lo_cta = Int32(self.r) + (work_idx - Int32(self.r_end)) // Int32(self.q)
        return hi_cta if work_idx < Int32(self.r_end) else lo_cta

    @cute.jit
    def _load_chunk_n8(
        self,
        w_row: Int64,
        s_row: Int64,
        chunk: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        sf_g = chunk * Int32(2) + (quad >> Int32(1))
        p0, p1, p2, p3 = _ld_weight_v4_u32(
            w_row + Int64(k_col), self._is_sm89, self.cache_hint
        )
        s_k_off = Int64(sf_g >> Int32(2)) * s_kb_stride + Int64(sf_g & Int32(3))
        s_b = _ld_global_nc_u8(s_row + s_k_off)
        return p0, p1, p2, p3, s_b

    @cute.jit
    def _compute_chunk_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
        cs_row_ptr_a: cute.Tensor,
        cs_row_ptr_b: cute.Tensor,
        x_group_off: Int64,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        s_byte: Uint32,
        k_col: Int32,
    ):
        x_off = x_group_off + Int64(k_col) * Int64(2)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "f32"):
            s_sc = ue8m0_to_f32_sm89(s_byte)
        else:
            s_sc = _ue8m0_to_scale(s_byte, self._is_sm89)
        is_fast = Int32(0)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "bit"):
            is_fast = _sm89_chunk_is_fast(
                s_sc, s_sc, p0, p1, p2, p3, p0, p1, p2, p3
            )
        head_d_base = Int32(0)
        chunk_in_rope = False
        if cutlass.const_expr(self.chunk_uniform_rope):
            if cutlass.const_expr(self.head_dim_pow2):
                head_d_base = k_col & Int32(self.head_dim - 1)
            else:
                head_d_base = k_col % Int32(self.head_dim)
            chunk_in_rope = head_d_base >= Int32(self.nope_dim)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            p_lo = p0 if cutlass.const_expr(half == 0) else p2
            p_hi = p1 if cutlass.const_expr(half == 0) else p3
            if cutlass.const_expr(self.chunk_uniform_rope):
                head_d = head_d_base + Int32(half * 8)
            elif cutlass.const_expr(self.head_dim_pow2):
                head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
            else:
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
            if cutlass.const_expr(self.max_m_tiles == 1):
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[0] + h_off)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                if cutlass.const_expr(self.max_rows > 8):
                    xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_row_ptr_b[0] + h_off)
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                if cutlass.const_expr(self.fuse_inv_rope):
                    do_rot = (
                        chunk_in_rope
                        if cutlass.const_expr(self.chunk_uniform_rope)
                        else (head_d >= Int32(self.nope_dim))
                    )
                    if do_rot:
                        pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                        row_cs_a = cs_row_ptr_a[0]
                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(pair0) * Int64(4)
                        )
                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                        )
                        xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                        xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                        xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                        xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                        if cutlass.const_expr(self.max_rows > 8):
                            row_cs_b = cs_row_ptr_b[0]
                            bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(pair0) * Int64(4)
                            )
                            bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                            xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                            xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                            xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                    xa0, xb0, xa1, xb1, w0, w1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, xa2, xb2, xa3, xb3, w2, w3,
                )
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
            else:
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[mt] + h_off)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                        xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_row_ptr_b[mt] + h_off)
                    if cutlass.const_expr(self.fuse_inv_rope):
                        do_rot = (
                            chunk_in_rope
                            if cutlass.const_expr(self.chunk_uniform_rope)
                            else (head_d >= Int32(self.nope_dim))
                        )
                        if do_rot:
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            row_cs_a = cs_row_ptr_a[mt]
                            c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(pair0) * Int64(4)
                            )
                            s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                            xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                            xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                            xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                row_cs_b = cs_row_ptr_b[mt]
                                bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(pair0) * Int64(4)
                                )
                                bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                                )
                                xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                                xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                                xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                                xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3],
                        xa0, xb0, xa1, xb1, w0, w1,
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa2, xb2, xa3, xb3, w2, w3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        positions: cute.Tensor,
        cos_sin_ptr: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_row_bytes: Int64,
        x_group_bytes: Int64,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cid_raw, _, _ = cute.arch.block_idx()
        cid = Int32(cid_raw)
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        x_base = Int64(x_ptr.toint())
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        cs_base = Int64(cos_sin_ptr.toint())
        x_tok_bytes = x_row_bytes
        cs_row_bytes = cos_sin_stride * Int64(4)

        x_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        x_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        cs_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        cs_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            tok_a = cutlass.min(Int32(mt * 16) + group, rows - Int32(1))
            tok_b = cutlass.min(Int32(mt * 16 + 8) + group, rows - Int32(1))
            x_row_ptr_a[mt] = x_base + Int64(tok_a) * x_tok_bytes
            x_row_ptr_b[mt] = x_base + Int64(tok_b) * x_tok_bytes
            if cutlass.const_expr(self.fuse_inv_rope):
                pos_a = Int64(positions[tok_a])
                pos_b = Int64(positions[tok_b])
                cs_row_ptr_a[mt] = cs_base + pos_a * cs_row_bytes
                cs_row_ptr_b[mt] = cs_base + pos_b * cs_row_bytes
            else:
                cs_row_ptr_a[mt] = cs_base
                cs_row_ptr_b[mt] = cs_base

        s_kb_stride = Int64(512)
        if s_is_linear != Int32(0):
            s_kb_stride = Int64(4)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        last_flag = storage.last.get_tensor(cute.make_layout((1,)))

        if cutlass.const_expr(self.r == 0):
            start_idx = cid * Int32(self.q)
            end_idx = start_idx + Int32(self.q)
        else:
            start_idx = (
                cid * Int32(self.q + 1)
                if cid < Int32(self.r)
                else Int32(self.r_end) + (cid - Int32(self.r)) * Int32(self.q)
            )
            end_idx = start_idx + (
                Int32(self.q + 1) if cid < Int32(self.r) else Int32(self.q)
            )

        tile_elems = self.max_m_tiles * 128
        scratch_base = Int64(scratch.toint())
        flags_base = Int64(flags.toint())
        quad_off = quad * Int32(16)
        shift_lo = (quad >> Int32(1)) << Int32(3)
        shift_hi = shift_lo + Int32(16)

        cur_idx = start_idx
        while cur_idx < end_idx:
            tile = cur_idx // Int32(self.total_chunks)
            tile_base = tile * Int32(self.total_chunks)
            tile_end = tile_base + Int32(self.total_chunks)
            seg_end = cutlass.min(end_idx, tile_end)
            c_start = cur_idx - tile_base
            c_end = seg_end - tile_base

            g_idx = tile // Int32(self.n_blocks_per_group)
            n_blk = tile % Int32(self.n_blocks_per_group)
            first_n = n_blk * Int32(8)
            g_col_base = g_idx * Int32(self.rank)
            x_group_off = Int64(g_idx) * x_group_bytes

            row_w = cutlass.min(first_n + group, Int32(self.rank - 1))
            w_row = (
                w_base
                + Int64(g_idx) * Int64(self.w_group_bytes)
                + Int64(row_w) * Int64(self.k)
            )
            s_row = (
                s_base
                + Int64(g_idx) * Int64(self.s_group_bytes)
                + _f8_128x4_row_base(row_w, self.k_blocks4)
            )
            if s_is_linear != Int32(0):
                s_row = (
                    s_base
                    + Int64(g_idx) * Int64(self.rank * self.sf_k)
                    + Int64(row_w) * Int64(self.sf_k)
                )

            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[mt, e] = Float32(0.0)

            if cutlass.const_expr(self.use_paired_u32):
                rem_start = c_start + (c_start & Int32(1))
                num_pairs = (c_end - rem_start) >> Int32(1)
                pair_base = rem_start >> Int32(1)
                p_idx = warp
                if p_idx < num_pairs:
                    kb = pair_base + p_idx
                    k_col0 = kb * Int32(128) + quad_off
                    c0, c1, c2, c3 = _ld_weight_v4_u32(
                        w_row + Int64(k_col0), self._is_sm89, self.cache_hint
                    )
                    cs = _ld_scale_nc_u32(s_row + Int64(kb) * s_kb_stride)
                    nxt_p = p_idx + Int32(self.warps)
                    while nxt_p < num_pairs:
                        o0, o1, o2, o3 = _ld_weight_v4_u32(
                            w_row + Int64(k_col0) + Int64(64),
                            self._is_sm89,
                            self.cache_hint,
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cs_row_ptr_a,
                            cs_row_ptr_b,
                            x_group_off,
                            c0,
                            c1,
                            c2,
                            c3,
                            _bfe_u32(cs, shift_lo),
                            k_col0,
                        )
                        s_hi = _bfe_u32(cs, shift_hi)
                        n_kb = pair_base + nxt_p
                        nk_col0 = n_kb * Int32(128) + quad_off
                        c0, c1, c2, c3 = _ld_weight_v4_u32(
                            w_row + Int64(nk_col0), self._is_sm89, self.cache_hint
                        )
                        cs = _ld_scale_nc_u32(s_row + Int64(n_kb) * s_kb_stride)
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cs_row_ptr_a,
                            cs_row_ptr_b,
                            x_group_off,
                            o0,
                            o1,
                            o2,
                            o3,
                            s_hi,
                            k_col0 + Int32(64),
                        )
                        k_col0 = nk_col0
                        nxt_p = nxt_p + Int32(self.warps)
                    o0, o1, o2, o3 = _ld_weight_v4_u32(
                        w_row + Int64(k_col0) + Int64(64),
                        self._is_sm89,
                        self.cache_hint,
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        c0,
                        c1,
                        c2,
                        c3,
                        _bfe_u32(cs, shift_lo),
                        k_col0,
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        o0,
                        o1,
                        o2,
                        o3,
                        _bfe_u32(cs, shift_hi),
                        k_col0 + Int32(64),
                    )
                if (c_start & Int32(1)) != Int32(0) and warp == Int32(0):
                    hp0, hp1, hp2, hp3, hsb = self._load_chunk_n8(
                        w_row, s_row, c_start, quad, s_kb_stride
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        hp0,
                        hp1,
                        hp2,
                        hp3,
                        hsb,
                        c_start * Int32(64) + quad_off,
                    )
                if ((c_end - rem_start) & Int32(1)) != Int32(0) and warp == Int32(
                    self.warps - 1
                ):
                    tc = c_end - Int32(1)
                    tp0, tp1, tp2, tp3, tsb = self._load_chunk_n8(
                        w_row, s_row, tc, quad, s_kb_stride
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        tp0,
                        tp1,
                        tp2,
                        tp3,
                        tsb,
                        tc * Int32(64) + quad_off,
                    )
            else:
                c = c_start + warp
                if c < c_end:
                    p0, p1, p2, p3, sb = self._load_chunk_n8(
                        w_row, s_row, c, quad, s_kb_stride
                    )
                    nxt_c = c + Int32(self.warps)
                    while nxt_c < c_end:
                        np0, np1, np2, np3, nsb = self._load_chunk_n8(
                            w_row, s_row, nxt_c, quad, s_kb_stride
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cs_row_ptr_a,
                            cs_row_ptr_b,
                            x_group_off,
                            p0,
                            p1,
                            p2,
                            p3,
                            sb,
                            c * Int32(64) + quad_off,
                        )
                        p0, p1, p2, p3, sb = np0, np1, np2, np3, nsb
                        c = nxt_c
                        nxt_c = nxt_c + Int32(self.warps)
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        p0,
                        p1,
                        p2,
                        p3,
                        sb,
                        c * Int32(64) + quad_off,
                    )

            if cutlass.const_expr(self.warps > 1):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    wbase = (mt * self.warps + warp) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[(wbase + e) * _LANES + lane] = acc[mt, e]
                cute.arch.sync_threads()

            first_cta = self._owner_cta(tile_base)
            last_cta = self._owner_cta(tile_end - Int32(1))
            contrib = last_cta - first_cta + Int32(1)
            f0 = first_n + quad * Int32(2)
            f1 = f0 + Int32(1)

            if cutlass.const_expr(self.max_contrib == 1):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                wbase = (mt * self.warps + w_i) * 4
                                t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                        r_lo = Int32(mt * 16) + group
                        if r_lo < rows:
                            if f0 < Int32(self.rank):
                                out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t0.to(BFloat16)
                            if f1 < Int32(self.rank):
                                out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t1.to(BFloat16)
                        if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                            r_hi = r_lo + Int32(8)
                            if r_hi < rows:
                                if f0 < Int32(self.rank):
                                    out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t2.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t3.to(BFloat16)
            else:
                if contrib == Int32(1):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    wbase = (mt * self.warps + w_i) * 4
                                    t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                    t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                    t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                    t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                            r_lo = Int32(mt * 16) + group
                            if r_lo < rows:
                                if f0 < Int32(self.rank):
                                    out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t0.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t1.to(BFloat16)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                if r_hi < rows:
                                    if f0 < Int32(self.rank):
                                        out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t2.to(BFloat16)
                                    if f1 < Int32(self.rank):
                                        out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t3.to(BFloat16)
                else:
                    slot = cid - first_cta
                    sbase = (
                        Int64(tile) * Int64(self.max_contrib) + Int64(slot)
                    ) * Int64(tile_elems)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    wbase = (mt * self.warps + w_i) * 4
                                    t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                    t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                    t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                    t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                            vaddr = (
                                scratch_base
                                + (sbase + Int64((mt * _LANES + lane) * 4)) * Int64(4)
                            )
                            _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
                    cute.arch.sync_threads()
                    flag_addr = flags_base + Int64(tile) * Int64(4)
                    if Int32(tid) == 0:
                        old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                        last_flag[Int32(0)] = (
                            Uint32(1)
                            if old == Uint32(contrib - Int32(1))
                            else Uint32(0)
                        )
                    cute.arch.sync_threads()
                    if last_flag[Int32(0)] == Uint32(1):
                        tbase = (
                            Int64(tile) * Int64(self.max_contrib) * Int64(tile_elems)
                        )
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            if warp == Int32(mt % self.warps):
                                s0 = Float32(0.0)
                                s1 = Float32(0.0)
                                s2 = Float32(0.0)
                                s3 = Float32(0.0)
                                lane_off = Int64((mt * _LANES + lane) * 4)
                                sp = Int32(0)
                                while sp < contrib:
                                    raddr = (
                                        scratch_base
                                        + (
                                            tbase
                                            + Int64(sp) * Int64(tile_elems)
                                            + lane_off
                                        )
                                        * Int64(4)
                                    )
                                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                    s0 = s0 + v0
                                    s1 = s1 + v1
                                    s2 = s2 + v2
                                    s3 = s3 + v3
                                    sp = sp + Int32(1)
                                r_lo = Int32(mt * 16) + group
                                if r_lo < rows:
                                    if f0 < Int32(self.rank):
                                        out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = s0.to(BFloat16)
                                    if f1 < Int32(self.rank):
                                        out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = s1.to(BFloat16)
                                if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                    r_hi = r_lo + Int32(8)
                                    if r_hi < rows:
                                        if f0 < Int32(self.rank):
                                            out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = s2.to(BFloat16)
                                        if f1 < Int32(self.rank):
                                            out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = s3.to(BFloat16)
                        cute.arch.sync_threads()
                        if Int32(tid) == 0:
                            _st_global_release_u32(flag_addr, Uint32(0))

            if seg_end < end_idx:
                cute.arch.sync_threads()
            cur_idx = seg_end






@program_cache
def _compile_grouped_woa_streamk_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    num_ctas: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool = False,
):
    compiled_max_rows = (
        8 if int(max_rows) <= 8 else (((int(max_rows) + 15) // 16) * 16)
    )
    num_ctas = int(num_ctas)
    warps = max(1, min(int(warps), 8))
    fuse_inv_rope = bool(fuse_inv_rope)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w12d_flag = bool(w12d)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = GroupedWoaStreamKTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_rows=compiled_max_rows,
        num_ctas=num_ctas,
        warps=warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        compiled_max_rows,
        num_ctas,
        warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        sm89_dequant,
        cache_hint,
        w12d_flag,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(groups * group_width * 2),
            Int64(group_width * 2),
            Int64(rope_dim),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_streamk_tc_gemv", 2, key
            ),
        )

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
        *,
        linear_scales=None,
    ):
        x_row_bytes, x_group_bytes = validate_a16_tc_gemv_source_strides(
            source,
            groups=groups,
            group_width=group_width,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
        )
        pos_ptr = (
            make_ptr(
                pos_ct,
                positions.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if positions_dtype == "int64" else 4,
            )
            if positions is not None
            else make_ptr(
                pos_ct, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
            )
        )
        cs_ptr = (
            make_ptr(
                Float32, cos_sin.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if cos_sin is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        cs_stride = Int64(cos_sin.stride(0)) if cos_sin is not None else Int64(rope_dim)
        if kernel.max_contrib > 1 and (scratch is None or flags is None):
            raise ValueError(
                "grouped_woa_streamk_tc_gemv requires non-None scratch and flags "
                f"when max_contrib={kernel.max_contrib} > 1"
            )
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        is_linear = (
            (w_scale_mma.ndim == 3) if linear_scales is None else bool(linear_scales)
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
                pos_ptr,
                cs_ptr,
                make_ptr(
                    Uint8, w_values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    w_scale_mma.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(x_row_bytes),
                Int64(x_group_bytes),
                cs_stride,
                Int32(1 if is_linear else 0),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)


@program_cache
def _compile_sm89_grouped_woa_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    n_per_cta: int = 16,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool = False,
):
    n_per_cta = int(n_per_cta)
    compiled_max_rows = ((int(max_rows) + 7) // 8) * 8
    max_m_tiles = (
        (compiled_max_rows + 15) // 16
        if n_per_cta == 8
        else (compiled_max_rows + 7) // 8
    )
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    fuse_inv_rope = bool(fuse_inv_rope)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w12d_flag = bool(w12d)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = SM89GroupedWoaTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_m_tiles=max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        n_per_cta=n_per_cta,
        max_rows=compiled_max_rows,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        compiled_max_rows,
        int(split_k),
        eff_warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        n_per_cta,
        sm89_dequant,
        cache_hint,
        w12d_flag,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(groups * group_width * 2),
            Int64(group_width * 2),
            Int64(rope_dim),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_tc_gemv_sm89", 9, key
            ),
        )

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
        *,
        linear_scales=None,
    ):
        x_row_bytes, x_group_bytes = validate_a16_tc_gemv_source_strides(
            source,
            groups=groups,
            group_width=group_width,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
        )
        pos_ptr = (
            make_ptr(
                pos_ct,
                positions.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if positions_dtype == "int64" else 4,
            )
            if positions is not None
            else make_ptr(
                pos_ct, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
            )
        )
        cs_ptr = (
            make_ptr(
                Float32, cos_sin.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if cos_sin is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        cs_stride = Int64(cos_sin.stride(0)) if cos_sin is not None else Int64(rope_dim)
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        is_linear = (
            (w_scale_mma.ndim == 3) if linear_scales is None else bool(linear_scales)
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
                pos_ptr,
                cs_ptr,
                make_ptr(
                    Uint8, w_values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    w_scale_mma.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(x_row_bytes),
                Int64(x_group_bytes),
                cs_stride,
                Int32(1 if is_linear else 0),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)

