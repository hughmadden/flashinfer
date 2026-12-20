"""Single-launch SM120a MXFP8 A16 Tensor-Core GEMV for up to 64 BF16 rows.

Streams packed E4M3 weights + F8_128x4 UE8M0 block scales directly from global
memory, dequantizes 8 weights per half-step on-the-fly with native SM120a PTX
(``cvt.rn.bf16x2.e4m3x2`` + ``cvt.rn.bf16x2.ue8m0x2`` + ``mul.bf16x2`` —
lossless in BF16 and sharing 1 scale byte across all 16 weights), and contracts
against up to 8×8 = 64 contiguous BF16 activation rows (up to 32 for strided
inputs) via ``bf16_mma_m16n8k16_f32``.

When ``split_k > 1``, partials are written to caller-provided workspace scratch
with coalesced 128-bit L2-coherent vector stores/loads and reduced inside the
same launch by the last arriving CTA per 16-row N-tile, eliminating a separate
SplitKReduce kernel.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.conversion import (
    e4m3x4_scaled_to_bf16x2x2_sm89,
    e4m3x8_scaled_to_bf16x2x4_sm89,
    e4m3x8_scaled_to_bf16x2x4_sm89_f32,
    e4m3x8_scaled_to_bf16x2x4_sm89_lowreg,
    ue8m0_to_f32_sm89,
    ue8m0_to_sm89_bias,
    ue8m0x2_to_bf16x2_sm89,
)
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    get_active_sm_count,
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

from ..bf16_gemv._tensor_core import (
    _ld_act_nc_v4_u32,
    sm89_w11a_gemv_enabled,
    sm89_w12d_gemv_enabled,
)

MXFP8_TC_GEMV_MAX_ROWS = 64
_LANES = 32


def _normalize_mxfp8_output_dtype(output_dtype: str | torch.dtype) -> str:
    if output_dtype in (torch.bfloat16, "bfloat16"):
        return "bfloat16"
    if output_dtype in (torch.float32, "float32"):
        return "float32"
    raise ValueError(
        f"MXFP8 TC-GEMV output_dtype must be bfloat16 or float32, got {output_dtype!r}"
    )


def _validate_mxfp8_tc_gemv_output(
    *,
    source: torch.Tensor,
    output: torch.Tensor,
    n: int,
    max_rows: int,
    expected_dtype: torch.dtype,
    required_align: int,
    label: str,
) -> None:
    """Reject incompatible direct-runner output layouts before pointer creation."""
    if not isinstance(source, torch.Tensor):
        raise ValueError(f"{label} source must be a torch.Tensor")
    if source.ndim != 2:
        raise ValueError(f"{label} source must be 2D, got shape {tuple(source.shape)}")
    rows = int(source.shape[0])
    if not 0 <= rows <= int(max_rows):
        raise ValueError(
            f"{label} source rows={rows} exceeds compiled max_rows={int(max_rows)}"
        )
    if not isinstance(output, torch.Tensor):
        raise ValueError(f"{label} output must be a torch.Tensor")
    if output.dtype != expected_dtype:
        raise ValueError(
            f"{label} output dtype must be {expected_dtype}, got {output.dtype}"
        )
    if output.device != source.device:
        raise ValueError(
            f"{label} output must reside on the source device {source.device}, "
            f"got {output.device}"
        )
    if tuple(output.shape) != (rows, int(n)):
        raise ValueError(
            f"{label} output must have shape {(rows, int(n))}, "
            f"got {tuple(output.shape)}"
        )
    if (
        not output.is_contiguous()
        or output.stride(-1) != 1
        or (rows > 1 and output.stride(0) != int(n))
    ):
        raise ValueError(
            f"{label} output must be a dense contiguous ({rows}, {int(n)}) tensor"
        )
    if not hasattr(output, "fake_mode") and output.device.type != "meta":
        required_bytes = rows * int(n) * output.element_size()
        avail_bytes = (
            output.untyped_storage().nbytes()
            - output.storage_offset() * output.element_size()
        )
        if required_bytes > 0 and avail_bytes < required_bytes:
            raise ValueError(
                f"{label} output storage is undersized: needs {required_bytes} bytes, "
                f"available {avail_bytes}"
            )
        if (
            output.numel() > 0
            and int(required_align) > 1
            and int(output.data_ptr()) % int(required_align) != 0
        ):
            raise ValueError(
                f"{label} output requires {int(required_align)}-byte alignment"
            )


def mxfp8_tc_gemv_dynamic_smem_bytes(
    warps: int,
    max_rows: int,
    n_tiles: int = 1,
) -> int:
    """Return dynamic SMEM bytes allocated by MXFP8/WO-A TC-GEMV SharedStorage."""
    eff_warps = int(warps)
    max_m_tiles = (int(max_rows) + 7) // 8
    n_tiles_i = int(n_tiles)
    use_half_smem = (
        max_m_tiles == 1 and n_tiles_i == 1 and eff_warps >= 2 and eff_warps % 2 == 0
    )
    smem_warp_slots = eff_warps // 2 if use_half_smem else eff_warps
    return smem_warp_slots * _LANES * 4 * max_m_tiles * n_tiles_i * 4


def _mxfp8_streamk_geometry(
    n: int, active_k: int, num_ctas: int
) -> tuple[int, int, int, int, int, int]:
    """Return ``(n_blocks, total_chunks, eff_ctas, q, r, max_contrib)`` for BN=8 Stream-K."""
    n_blocks = (int(n) + 7) // 8
    total_chunks = (int(active_k) + 63) // 64
    total_work = n_blocks * total_chunks
    eff_ctas = max(1, min(int(num_ctas), total_work))
    q, r = divmod(total_work, eff_ctas)
    r_end = r * (q + 1)

    def _owner(x: int) -> int:
        if x < r_end:
            return x // (q + 1)
        return r + (x - r_end) // q

    max_contrib = 1
    for t in range(n_blocks):
        c0 = _owner(t * total_chunks)
        c1 = _owner((t + 1) * total_chunks - 1)
        span = c1 - c0 + 1
        if span > max_contrib:
            max_contrib = span
    return n_blocks, total_chunks, eff_ctas, q, r, max_contrib


def _mxfp8_device_sm_count(ordinal: int | None = None) -> int:
    if torch.cuda.is_available():
        idx = 0 if ordinal is None else int(ordinal)
        return int(get_active_sm_count(idx))
    return 114


def mxfp8_tc_gemv_streamk_ctas(split_k: int, sm_count: int = 114) -> int:
    """Decode negative ``split_k`` (wave multiplier) to Stream-K CTA count."""
    return abs(int(split_k)) * int(sm_count)


def mxfp8_tc_gemv_partials_bytes(
    num_tokens: int,
    out_features: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    active_k: int | None = None,
    sm_count: int = 114,
) -> int:
    split_k = int(split_k)
    if split_k < 0:
        num_ctas = mxfp8_tc_gemv_streamk_ctas(split_k, sm_count)
        n_blocks = (int(out_features) + 7) // 8
        m_tiles = (int(num_tokens) + 15) // 16
        if active_k is not None:
            _, _, _, _, _, max_contrib = _mxfp8_streamk_geometry(
                out_features, active_k, num_ctas
            )
            if max_contrib <= 1:
                return 0
        else:
            max_contrib = max(2, (num_ctas + n_blocks - 1) // max(1, n_blocks) + 1)
        return align_up(n_blocks * max_contrib * m_tiles * 128 * 4, SCRATCH_ALIGN_BYTES)
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_tiles = 1 if n_per_cta <= 16 else n_per_cta // 16
    n_blocks = (int(out_features) + n_per_cta - 1) // n_per_cta
    m_tile_rows = 16 if n_per_cta == 8 else 8
    m_tiles = (int(num_tokens) + m_tile_rows - 1) // m_tile_rows
    return align_up(
        n_blocks * split_k * n_tiles * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def mxfp8_tc_gemv_flags_bytes(
    out_features: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    active_k: int | None = None,
    sm_count: int = 114,
) -> int:
    split_k = int(split_k)
    if split_k < 0:
        num_ctas = mxfp8_tc_gemv_streamk_ctas(split_k, sm_count)
        if active_k is not None:
            _, _, _, _, _, max_contrib = _mxfp8_streamk_geometry(
                out_features, active_k, num_ctas
            )
            if max_contrib <= 1:
                return 0
        return ((int(out_features) + 7) // 8) * 4
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return ((int(out_features) + n_per_cta - 1) // n_per_cta) * 4


def mxfp8_tc_gemv_workspace_bytes(
    num_tokens: int,
    out_features: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    active_k: int | None = None,
    sm_count: int = 114,
) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    partials = mxfp8_tc_gemv_partials_bytes(
        num_tokens,
        out_features,
        split_k,
        n_per_cta,
        active_k=active_k,
        sm_count=sm_count,
    )
    flags = mxfp8_tc_gemv_flags_bytes(
        out_features,
        split_k,
        n_per_cta,
        active_k=active_k,
        sm_count=sm_count,
    )
    if not partials or not flags:
        return 0
    return partials + align_up(flags, SCRATCH_ALIGN_BYTES)


def mxfp8_tc_gemv_active_k(in_features: int, padded_k: int) -> int:
    """Return the 64-aligned active K width needed by MXFP8 TC-GEMV.

    Physical weights stay padded to K128 for CUTLASS TMA DenseGemm callers,
    but TC-GEMV only needs 64-element K chunks covering ``in_features``.
    """
    return min(int(padded_k), ((int(in_features) + 63) // 64) * 64)


def effective_mxfp8_tc_gemv_warps(active_k: int, split_k: int, mma_warps: int) -> int:
    split_k = int(split_k)
    if split_k < 0:
        return max(1, min(int(mma_warps), 8))
    chunks_per_split = ((int(active_k) + 63) // 64) // split_k
    w = min(int(mma_warps), chunks_per_split)
    while chunks_per_split % w != 0:
        w -= 1
    return w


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
def _e4m3x4_scaled_to_bf16x2x2_sm120(
    packed4: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed4).ir_value(loc=loc, ip=ip),
            Uint32(factors_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b16 e01, e23;
            .reg .b32 v0, v1;
            mov.b32 {e01, e23}, $2;
            cvt.rn.bf16x2.e4m3x2 v0, e01;
            cvt.rn.bf16x2.e4m3x2 v1, e23;
            mul.bf16x2 $0, v0, $3;
            mul.bf16x2 $1, v1, $3;
        }""",
        "=r,=r,r,r",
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
def _ld_global_nc_v4_u32_ro(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_global_nc_evict_v4_u32_ro(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_first.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_global_evict_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::evict_first.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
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


@cute.jit
def _load_weight_v4_u32(addr: Int64, coherent: cutlass.Constexpr[bool] = False):
    if cutlass.const_expr(coherent):
        return _ld_global_evict_v4_u32(addr)
    return _ld_global_nc_evict_v4_u32_ro(addr)


@dsl_user_op
def _ld_global_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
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
def _ld_global_nc_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@cute.jit
def _load_weight_v8_u32_checked(
    w_base: Int64,
    addr: Int64,
    coherent: cutlass.Constexpr[bool] = False,
    is_sm89: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(is_sm89 or target_is_pre_hopper()):
        p0, p1, p2, p3 = _load_v4_u32(addr, coherent)
        p4, p5, p6, p7 = _load_v4_u32(addr + Int64(16), coherent)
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
        if cutlass.const_expr(coherent):
            p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_evict_v8_u32(addr)
        else:
            p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_nc_evict_v8_u32(addr)
    else:
        p0, p1, p2, p3 = _load_v4_u32(addr, coherent)
        p4, p5, p6, p7 = _load_v4_u32(addr + Int64(16), coherent)
    return (p0, p1, p2, p3, p4, p5, p6, p7)


@cute.jit
def _load_weight_v8_u32(
    addr: Int64,
    coherent: cutlass.Constexpr[bool] = False,
    is_sm89: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(is_sm89 or target_is_pre_hopper()):
        p0, p1, p2, p3 = _load_v4_u32(addr, coherent)
        p4, p5, p6, p7 = _load_v4_u32(addr + Int64(16), coherent)
        return (p0, p1, p2, p3, p4, p5, p6, p7)
    if cutlass.const_expr(coherent):
        return _ld_global_evict_v8_u32(addr)
    return _ld_global_nc_evict_v8_u32(addr)


@dsl_user_op
def _pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert two FP32 values to a packed BF16x2 word (lo in bits 0..15, hi in 16..31)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(hi).ir_value(loc=loc, ip=ip),
                Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _store_tile_f32_to_bf16_vec128(
    out_base: Int64,
    out_cols: cutlass.Constexpr[int],
    col_limit: cutlass.Constexpr[int],
    col_offset: Int32,
    first_col: Int32,
    row_base: Int32,
    rows: Int32,
    group: Int32,
    quad: Int32,
    lane: Int32,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
):
    """Transpose one 8x16 MMA output tile in registers via 5 shuffles and issue STG.E.128."""
    is_odd = (group & Int32(1)) != Int32(0)
    send_lo = s0 if is_odd else s1
    peer_lo = cute.arch.shuffle_sync_bfly(send_lo, offset=4)
    u_lo = _pack_f32x2_to_bf16x2(
        peer_lo if is_odd else s0,
        s1 if is_odd else peer_lo,
    )
    send_hi = s2 if is_odd else s3
    peer_hi = cute.arch.shuffle_sync_bfly(send_hi, offset=4)
    u_hi = _pack_f32x2_to_bf16x2(
        peer_hi if is_odd else s2,
        s3 if is_odd else peer_hi,
    )
    is_hi_half = (group & Int32(2)) != Int32(0)
    send_s2 = u_lo if is_hi_half else u_hi
    peer_s2 = cute.arch.shuffle_sync_bfly(send_s2, offset=8)
    w0 = peer_s2 if is_hi_half else u_lo
    w1 = u_hi if is_hi_half else peer_s2
    w2 = cute.arch.shuffle_sync_bfly(w0, offset=16)
    w3 = cute.arch.shuffle_sync_bfly(w1, offset=16)
    if lane < Int32(16):
        r_lane = row_base + quad * Int32(2) + (group & Int32(1))
        c_lane = first_col + (group >> Int32(1)) * Int32(8)
        if c_lane < Int32(col_limit) and r_lane < rows:
            st_global_v4_u32(
                out_base
                + (Int64(r_lane) * Int64(out_cols) + Int64(col_offset + c_lane))
                * Int64(2),
                w0,
                w1,
                w2,
                w3,
            )


@cute.jit
def _load_v4_u32(addr: Int64, coherent: cutlass.Constexpr[bool]):
    if cutlass.const_expr(coherent):
        return ld_global_v4_u32(addr)
    return _ld_global_nc_v4_u32_ro(addr)


@cute.jit
def _load_u8(addr: Int64, coherent: cutlass.Constexpr[bool]) -> Uint32:
    if cutlass.const_expr(coherent):
        return _ld_global_u8(addr)
    return _ld_global_nc_u8(addr)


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
def _scale_offset(
    row: Int32,
    g: Int32,
    k_blocks4: cutlass.Constexpr[int],
    sf_k: cutlass.Constexpr[int],
    linear_scales: Int32,
) -> Int64:
    return (
        Int64(row) * Int64(sf_k) + Int64(g)
        if linear_scales != Int32(0)
        else _f8_128x4_offset(row, g, k_blocks4)
    )


class MXFP8MultiRowTCGemvKernel:
    """Single-launch SM120a MXFP8 A16 Tensor-Core GEMV for up to 64 contiguous / 32 strided rows (N=16 or N=32 per CTA)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        n_per_cta: int = 16,
        rope_head_dim: int = 0,
        rope_dim: int = 64,
        use_pdl: bool = False,
        use_dsmem: bool = False,
        *,
        output_dtype: str = "bfloat16",
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        if self.n_per_cta not in (16, 32):
            raise ValueError(
                f"MXFP8 TC-GEMV requires n_per_cta in (16, 32), got {self.n_per_cta}"
            )
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        if self.rope_head_dim != 0:
            if (
                self.rope_head_dim < 128
                or (self.rope_head_dim & (self.rope_head_dim - 1)) != 0
                or self.rope_dim != 64
            ):
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires power-of-two head_dim >= 128 and rope_dim == 64, "
                    f"got head_dim={self.rope_head_dim}, rope_dim={self.rope_dim}"
                )
            if self.n <= 0 or self.n % 2 != 0:
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires positive even n so rotary pairs are complete, got n={self.n}"
                )
        self.nope_dim = self.rope_head_dim - self.rope_dim
        normalized_output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
        if normalized_output_dtype == "float32" and self.rope_head_dim != 0:
            raise ValueError("MXFP8 TC-GEMV fused RoPE requires bfloat16 output")
        self.output_dtype = normalized_output_dtype
        self.output_is_fp32 = normalized_output_dtype == "float32"
        self.n_tiles = self.n_per_cta // 16
        self.k_blocks4 = (self.k // 32 + 3) // 4
        if self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "MXFP8 TC-GEMV requires 16-aligned in_features <= padded_k"
            )
        self.active_k = mxfp8_tc_gemv_active_k(self.in_features, self.k)
        if self.active_k % (64 * self.split_k) != 0:
            raise ValueError(
                f"MXFP8 TC-GEMV requires active_k={self.active_k} divisible by 64*split_k"
            )
        self.chunks_per_split = (self.active_k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.active_k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self.pair_steps = (
            self.chunks_per_warp // 2
            if (
                self.n_tiles == 1
                and self.in_features == self.active_k
                and self.k % 128 == 0
                and self.chunks_per_warp >= 2
            )
            else 0
        )
        self._use_half_smem = (
            self.max_m_tiles == 1
            and self.n_tiles == 1
            and self.warps >= 2
            and self.warps % 2 == 0
        )
        self.smem_warp_slots = self.warps // 2 if self._use_half_smem else self.warps
        self.dynamic_smem_bytes = mxfp8_tc_gemv_dynamic_smem_bytes(
            self.warps, self.max_m_tiles * 8, self.n_tiles
        )

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32,
                    self.smem_warp_slots * _LANES * 4 * self.max_m_tiles * self.n_tiles,
                ],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            None,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def launch_rope(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        cos_sin: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            cute.make_tensor(cos_sin, cute.make_layout((Int64(1) << Int64(30),))),
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _maybe_rope(
        self,
        total: Float32,
        feature: Int32,
        row: Int32,
        rows: Int32,
        is_odd,
        in_rope,
        cos_sin,
    ) -> BFloat16:
        bf_val = total.to(BFloat16)
        if cutlass.const_expr(self.rope_head_dim > 0):
            if in_rope:
                val_f = Float32(bf_val)
                partner_f = cute.arch.shuffle_sync_bfly(val_f, offset=4)
                pair_idx = (
                    (feature & Int32(self.rope_head_dim - 1)) - Int32(self.nope_dim)
                ) >> Int32(1)
                r_safe = cutlass.min(row, rows - 1)
                c = Float32(cos_sin[Int64(r_safe) * Int64(64) + Int64(pair_idx)])
                s = Float32(
                    cos_sin[Int64(r_safe) * Int64(64) + Int64(32) + Int64(pair_idx)]
                )
                rot = (
                    (partner_f * s + val_f * c)
                    if is_odd
                    else (val_f * c - partner_f * s)
                )
                bf_val = rot.to(BFloat16)
        return bf_val

    @cute.jit
    def _store_epilogue_tile(
        self,
        out: cute.Tensor,
        out_base: Int64,
        nt: cutlass.Constexpr[int],
        mt: cutlass.Constexpr[int],
        first_n: Int32,
        rows: Int32,
        group: Int32,
        quad: Int32,
        lane: Int32,
        is_odd,
        in_rope,
        cos_sin,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
    ):
        if cutlass.const_expr(self.output_is_fp32):
            f_lo = first_n + Int32(nt * 16) + group
            f_hi = first_n + Int32(nt * 16) + group + Int32(8)
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            if f_lo < self.n:
                if r0 < rows:
                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = s0
                if r1 < rows:
                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = s1
            if f_hi < self.n:
                if r0 < rows:
                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = s2
                if r1 < rows:
                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = s3
        elif cutlass.const_expr(self.rope_head_dim > 0):
            f_lo = first_n + Int32(nt * 16) + group
            f_hi = first_n + Int32(nt * 16) + group + Int32(8)
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            b0 = self._maybe_rope(s0, f_lo, r0, rows, is_odd, in_rope, cos_sin)
            b1 = self._maybe_rope(s1, f_lo, r1, rows, is_odd, in_rope, cos_sin)
            b2 = self._maybe_rope(s2, f_hi, r0, rows, is_odd, in_rope, cos_sin)
            b3 = self._maybe_rope(s3, f_hi, r1, rows, is_odd, in_rope, cos_sin)
            if cutlass.const_expr(self.n % 8 == 0 and self.max_m_tiles == 1):
                _store_tile_f32_to_bf16_vec128(
                    out_base,
                    self.n,
                    self.n,
                    Int32(0),
                    first_n + Int32(nt * 16),
                    Int32(mt * 8),
                    rows,
                    group,
                    quad,
                    lane,
                    Float32(b0),
                    Float32(b1),
                    Float32(b2),
                    Float32(b3),
                )
            else:
                if f_lo < self.n:
                    if r0 < rows:
                        out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = b0
                    if r1 < rows:
                        out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = b1
                if f_hi < self.n:
                    if r0 < rows:
                        out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = b2
                    if r1 < rows:
                        out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = b3
        elif cutlass.const_expr(self.n % 8 == 0 and self.max_m_tiles == 1):
            _store_tile_f32_to_bf16_vec128(
                out_base,
                self.n,
                self.n,
                Int32(0),
                first_n + Int32(nt * 16),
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
            f_lo = first_n + Int32(nt * 16) + group
            f_hi = first_n + Int32(nt * 16) + group + Int32(8)
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            if f_lo < self.n:
                if r0 < rows:
                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = s0.to(BFloat16)
                if r1 < rows:
                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = s1.to(BFloat16)
            if f_hi < self.n:
                if r0 < rows:
                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = s2.to(BFloat16)
                if r1 < rows:
                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = s3.to(BFloat16)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        cos_sin,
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
        out_base = get_ptr_as_int64(out, Int64(0))

        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.n_tiles == 1):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            pair_steps = self.pair_steps
            # Wait on prior grid before ANY global weight, scale, or activation
            # load so a same-stream producer writing RHS weights/scales cannot
            # race with consumer PDL (matching the n_tiles == 2 path below).
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(pair_steps > 0):
                if cutlass.const_expr(self.max_m_tiles == 1):
                    chunk0 = split_chunk_base + warp * self.chunks_per_warp
                    k_col0 = chunk0 * Int32(64) + quad * Int32(32)
                    g0 = chunk0 * Int32(2) + quad
                    wa_base = w_base + Int64(row_a) * Int64(self.k) + Int64(k_col0)
                    wb_base = w_base + Int64(row_b) * Int64(self.k) + Int64(k_col0)
                    sa_base = s_base + _f8_128x4_offset(row_a, g0, self.k_blocks4)
                    sb_base = s_base + _f8_128x4_offset(row_b, g0, self.k_blocks4)
                    x_row_stride_bytes = x_stride_elems * Int64(2)
                    x_ptr0 = (
                        x_base
                        + Int64(cutlass.min(group, rows - 1)) * x_row_stride_bytes
                        + Int64(k_col0) * Int64(2)
                    )
                    if cutlass.const_expr(pair_steps >= 2):
                        cur_pa = _load_weight_v8_u32(wa_base, self.use_pdl)
                        cur_pb = _load_weight_v8_u32(wb_base, self.use_pdl)
                        cur_sa_u8 = _load_u8(sa_base, self.use_pdl)
                        cur_sb_u8 = _load_u8(sb_base, self.use_pdl)
                        for pstep in cutlass.range_constexpr(pair_steps):
                            if cutlass.const_expr(pstep + 1 < pair_steps):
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
                            sa = _ue8m0_to_bf16x2_sm120(cur_sa_u8)
                            sb = _ue8m0_to_bf16x2_sm120(cur_sb_u8)
                            for quarter in cutlass.range_constexpr(4):
                                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pa[quarter * 2], sa
                                )
                                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pa[quarter * 2 + 1], sa
                                )
                                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pb[quarter * 2], sb
                                )
                                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pb[quarter * 2 + 1], sb
                                )
                                px = x_ptr0 + Int64(pstep * 256 + quarter * 16)
                                x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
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
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                ) = (a0, a1, a2, a3)
                            if cutlass.const_expr(pstep + 1 < pair_steps):
                                cur_pa = next_pa
                                cur_pb = next_pb
                                cur_sa_u8 = next_sa_u8
                                cur_sb_u8 = next_sb_u8
                    else:
                        pa_words = _load_weight_v8_u32(wa_base, self.use_pdl)
                        pb_words = _load_weight_v8_u32(wb_base, self.use_pdl)
                        sa = _ue8m0_to_bf16x2_sm120(_load_u8(sa_base, self.use_pdl))
                        sb = _ue8m0_to_bf16x2_sm120(_load_u8(sb_base, self.use_pdl))
                        for quarter in cutlass.range_constexpr(4):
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
                            px = x_ptr0 + Int64(quarter * 16)
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[0, 0, 0],
                                acc[0, 0, 1],
                                acc[0, 0, 2],
                                acc[0, 0, 3],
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
                                acc[0, 0, 0],
                                acc[0, 0, 1],
                                acc[0, 0, 2],
                                acc[0, 0, 3],
                            ) = (a0, a1, a2, a3)
                else:
                    for pstep in cutlass.range_constexpr(pair_steps):
                        chunk = (
                            split_chunk_base + warp * self.chunks_per_warp + pstep * 2
                        )
                        k_col = chunk * Int32(64) + quad * Int32(32)
                        g = chunk * Int32(2) + quad
                        w_off = Int64(k_col)
                        x_off = Int64(k_col) * Int64(2)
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
                                s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                                self.use_pdl,
                            )
                        )
                        sb = _ue8m0_to_bf16x2_sm120(
                            _load_u8(
                                s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                                self.use_pdl,
                            )
                        )
                        for quarter in cutlass.range_constexpr(4):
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
                            for mt in cutlass.range_constexpr(self.max_m_tiles):
                                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                                px = (
                                    x_base
                                    + Int64(token) * (x_stride_elems * Int64(2))
                                    + h_off
                                )
                                x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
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
            for step in cutlass.range_constexpr(pair_steps * 2, self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                k_col = chunk * Int32(64) + quad * Int32(16)
                g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)
                pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                    w_base + Int64(row_a) * Int64(self.k) + w_off, self.use_pdl
                )
                pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                    w_base + Int64(row_b) * Int64(self.k) + w_off, self.use_pdl
                )
                sa = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                for half in cutlass.range_constexpr(2):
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
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = x_base + Int64(token) * (x_stride_elems * Int64(2)) + h_off
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.active_k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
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
                        acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
            row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
            x_buf = cute.make_rmem_tensor((self.max_m_tiles, 4), Uint32)
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                k_col = chunk * Int32(64) + quad * Int32(16)
                g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)
                pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                    w_base + Int64(row_a0) * Int64(self.k) + w_off, self.use_pdl
                )
                pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                    w_base + Int64(row_b0) * Int64(self.k) + w_off, self.use_pdl
                )
                pc0, pc1, pc2, pc3 = _load_weight_v4_u32(
                    w_base + Int64(row_a1) * Int64(self.k) + w_off, self.use_pdl
                )
                pd0, pd1, pd2, pd3 = _load_weight_v4_u32(
                    w_base + Int64(row_b1) * Int64(self.k) + w_off, self.use_pdl
                )
                sa0 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a0, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb0 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b0, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sa1 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a1, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb1 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b1, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                for half in cutlass.range_constexpr(2):
                    h_off = x_off + Int64(half * 16)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = x_base + Int64(token) * (x_stride_elems * Int64(2)) + h_off
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.active_k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                        x_buf[mt, 0], x_buf[mt, 1], x_buf[mt, 2], x_buf[mt, 3] = (
                            x0,
                            x1,
                            x2,
                            x3,
                        )
                    # N-tile 0
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa0
                    )
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa0
                    )
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb0
                    )
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb0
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
                        acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )
                    # N-tile 1
                    wc0, wc1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pc0 if cutlass.const_expr(half == 0) else pc2, sa1
                    )
                    wc2, wc3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pc1 if cutlass.const_expr(half == 0) else pc3, sa1
                    )
                    wd0, wd1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pd0 if cutlass.const_expr(half == 0) else pd2, sb1
                    )
                    wd2, wd3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pd1 if cutlass.const_expr(half == 0) else pd3, sb1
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
                        acc[1, mt, 0], acc[1, mt, 1], acc[1, mt, 2], acc[1, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout(
                (self.smem_warp_slots * _LANES * 4 * self.max_m_tiles * self.n_tiles,)
            )
        )
        if cutlass.const_expr(self._use_half_smem):
            half_w = self.warps // 2
            if warp >= Int32(half_w):
                base = ((warp - Int32(half_w)) * _LANES + lane) * 4
                partials[base + 0] = acc[0, 0, 0]
                partials[base + 1] = acc[0, 0, 1]
                partials[base + 2] = acc[0, 0, 2]
                partials[base + 3] = acc[0, 0, 3]
            cute.arch.sync_threads()
            h0 = acc[0, 0, 0]
            h1 = acc[0, 0, 1]
            h2 = acc[0, 0, 2]
            h3 = acc[0, 0, 3]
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
            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = h0, h1, h2, h3
        elif cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    base = ((slot_idx * self.warps + warp) * _LANES + lane) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[base + e] = acc[nt, mt, e]
            cute.arch.sync_threads()

        is_odd = (group & Int32(1)) != Int32(0)
        t0 = Float32(0.0)
        t1 = Float32(0.0)
        t2 = Float32(0.0)
        t3 = Float32(0.0)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        if cutlass.const_expr(self.split_k == 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                in_rope = False
                if cutlass.const_expr(self.rope_head_dim > 0):
                    in_rope = (
                        (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                    ) >= Int32(self.nope_dim)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                            t0 = acc[nt, mt, 0]
                            t1 = acc[nt, mt, 1]
                            t2 = acc[nt, mt, 2]
                            t3 = acc[nt, mt, 3]
                        else:
                            pbase0 = ((slot_idx * self.warps) * _LANES + lane) * 4
                            t0 = partials[pbase0 + 0]
                            t1 = partials[pbase0 + 1]
                            t2 = partials[pbase0 + 2]
                            t3 = partials[pbase0 + 3]
                            for w_i in cutlass.range_constexpr(1, self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        self._store_epilogue_tile(
                            out,
                            out_base,
                            nt,
                            mt,
                            first_n,
                            rows,
                            group,
                            quad,
                            lane,
                            is_odd,
                            in_rope,
                            cos_sin,
                            t0,
                            t1,
                            t2,
                            t3,
                        )
        elif cutlass.const_expr(self.use_dsmem):
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                            t0 = acc[nt, mt, 0]
                            t1 = acc[nt, mt, 1]
                            t2 = acc[nt, mt, 2]
                            t3 = acc[nt, mt, 3]
                        else:
                            pbase0 = ((slot_idx * self.warps) * _LANES + lane) * 4
                            t0 = partials[pbase0 + 0]
                            t1 = partials[pbase0 + 1]
                            t2 = partials[pbase0 + 2]
                            t3 = partials[pbase0 + 3]
                            for w_i in cutlass.range_constexpr(1, self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        p_out = (slot_idx * self.smem_warp_slots * _LANES + lane) * 4
                        partials[p_out + 0] = t0
                        partials[p_out + 1] = t1
                        partials[p_out + 2] = t2
                        partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            dsm_off = partials_addr + Int32(
                                (slot_idx * self.smem_warp_slots * _LANES + lane) * 16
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
                                nt,
                                mt,
                                first_n,
                                rows,
                                group,
                                quad,
                                lane,
                                is_odd,
                                in_rope,
                                cos_sin,
                                s0,
                                s1,
                                s2,
                                s3,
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
                        if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                            t0 = acc[nt, mt, 0]
                            t1 = acc[nt, mt, 1]
                            t2 = acc[nt, mt, 2]
                            t3 = acc[nt, mt, 3]
                        else:
                            pbase0 = ((slot_idx * self.warps) * _LANES + lane) * 4
                            t0 = partials[pbase0 + 0]
                            t1 = partials[pbase0 + 1]
                            t2 = partials[pbase0 + 2]
                            t3 = partials[pbase0 + 3]
                            for w_i in cutlass.range_constexpr(1, self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        vaddr = scratch_base + (
                            sbase + Int64((slot_idx * _LANES + lane) * 4)
                        ) * Int64(4)
                        _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                partials[Int32(0)] = (
                    Float32(1.0) if old == Uint32(self.split_k - 1) else Float32(0.0)
                )
            cute.arch.sync_threads()
            if partials[Int32(0)] != Float32(0.0):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            lane_off = Int64((slot_idx * _LANES + lane) * 4)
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
                                nt,
                                mt,
                                first_n,
                                rows,
                                group,
                                quad,
                                lane,
                                is_odd,
                                in_rope,
                                cos_sin,
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


@program_cache
def _compile_mxfp8_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    use_pdl: bool,
    use_dsmem: bool,
    output_dtype: str = "bfloat16",
):
    max_m_tiles = (int(max_rows) + 7) // 8
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
    output_is_fp32 = output_dtype == "float32"
    ct_out = Float32 if output_is_fp32 else BFloat16
    out_align = 4 if output_is_fp32 else 16
    expected_torch_out = torch.float32 if output_is_fp32 else torch.bfloat16
    kernel = MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
        output_dtype=output_dtype,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
        use_pdl,
        use_dsmem,
    )
    w_align = 32 if (kernel.pair_steps > 0 and max_m_tiles == 1) else 16
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            Uint8,
            32 if w_align == 32 else 16,
            cute.AddressSpace.gmem,
            assumed_align=w_align,
        ),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(ct_out, 16, cute.AddressSpace.gmem, assumed_align=out_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    spec = (
        KernelCompileSpec.from_key("gemm.blockscaled.mxfp8_tc_gemv", 20, key)
        if not output_is_fp32
        else KernelCompileSpec.from_key(
            "gemm.blockscaled.mxfp8_tc_gemv_fp32", 1, key
        )
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=spec,
        )

    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    require_w_align32 = kernel.pair_steps > 0 and max_m_tiles == 1
    require_out_align16 = (
        (not output_is_fp32) and kernel.n % 8 == 0 and max_m_tiles == 1
    )

    def run(
        source,
        values,
        scale_bytes,
        output,
        scratch,
        flags,
        stream,
        *,
        linear_scales: bool = False,
    ):
        del linear_scales
        _validate_mxfp8_tc_gemv_output(
            source=source,
            output=output,
            n=n,
            max_rows=max_m_tiles * 8,
            expected_dtype=expected_torch_out,
            required_align=(
                4 if output_is_fp32 else (16 if require_out_align16 else 2)
            ),
            label="MXFP8 TC-GEMV",
        )
        if require_w_align32 and int(values.data_ptr()) % 32 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV paired 256-bit weight loads require 32-byte-aligned weight storage"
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
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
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
                make_ptr(
                    Uint8,
                    values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=w_align,
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    ct_out,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=out_align,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    run.dynamic_smem_bytes = kernel.dynamic_smem_bytes
    return attach_programs(run, raw)


def _mxfp8_tc_gemv_auto_dsmem(
    ordinal: int,
    n: int,
    split_k: int,
    n_per_cta: int,
    max_rows: int = 8,
    warps: int = 4,
    in_features: int | None = None,
    padded_k: int | None = None,
) -> bool:
    n_per_cta = int(n_per_cta)
    n_tiles = max(1, n_per_cta // 16)
    n_blocks = (int(n) + n_per_cta - 1) // n_per_cta
    if in_features is not None and padded_k is not None:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    else:
        eff_warps = max(1, int(warps))
    max_m_tiles = (int(max_rows) + 7) // 8
    est_regs = (48 + 14 * max_m_tiles) if n_tiles == 1 else (64 + 24 * max_m_tiles)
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


def compile_mxfp8_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    *,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w11a: bool | None = None,
    w12d: bool | None = None,
    output_dtype: str | torch.dtype = "bfloat16",
):
    output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
    is_sm89 = target_is_pre_hopper()
    if int(split_k) < 0:
        num_ctas = mxfp8_tc_gemv_streamk_ctas(split_k, _mxfp8_device_sm_count(ordinal))
        return compile_mxfp8_streamk_tc_gemv(
            ordinal,
            n,
            in_features,
            padded_k,
            max_rows,
            num_ctas=num_ctas,
            warps=warps,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
            w12d=w12d,
            output_dtype=output_dtype,
        )
    if (is_sm89 or int(n_per_cta) == 8) and not bool(use_dsmem):
        w11a_flag = (
            (sm89_w11a_gemv_enabled() and is_sm89)
            if w11a is None
            else (bool(w11a) and is_sm89)
        ) and int(max_rows) <= 16
        return _compile_sm89_mxfp8_tc_gemv_cached(
            ordinal,
            n,
            in_features,
            padded_k,
            max_rows,
            split_k,
            warps,
            n_per_cta=n_per_cta,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
            w11a=w11a_flag,
            output_dtype=output_dtype,
        )
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MXFP8_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            n_per_cta,
            max_rows=max_rows,
            warps=warps,
            in_features=in_features,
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
    launcher = _compile_mxfp8_tc_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        resolved_pdl,
        resolved_dsmem,
        output_dtype=output_dtype,
    )
    if resolved_dsmem:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
        n_blocks = (int(n) + int(n_per_cta) - 1) // int(n_per_cta)
        n_tiles = int(n_per_cta) // 16
        dynamic_smem = getattr(
            launcher,
            "dynamic_smem_bytes",
            mxfp8_tc_gemv_dynamic_smem_bytes(eff_warps, max_rows, n_tiles),
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dynamic_smem,
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_mxfp8_tc_gemv_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    n_per_cta,
                    resolved_pdl,
                    False,
                    output_dtype=output_dtype,
                )
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled MXFP8MultiRowTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


def _clear_mxfp8_tc_gemv_caches():
    _compile_mxfp8_tc_gemv_cached.cache_clear()
    _compile_sm89_mxfp8_tc_gemv_cached.cache_clear()
    _compile_mxfp8_streamk_tc_gemv_cached.cache_clear()


compile_mxfp8_tc_gemv.cache_clear = _clear_mxfp8_tc_gemv_caches
compile_mxfp8_tc_gemv.cache_info = _compile_mxfp8_tc_gemv_cached.cache_info


@program_cache
def _compile_mxfp8_tc_gemv_rope_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    head_dim: int,
    rope_dim: int,
    use_pdl: bool,
    use_dsmem: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    head_dim = int(head_dim)
    rope_dim = int(rope_dim)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    kernel = MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        rope_head_dim=head_dim,
        rope_dim=rope_dim,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
        head_dim,
        rope_dim,
        use_pdl,
        use_dsmem,
    )
    w_align = 32 if (kernel.pair_steps > 0 and max_m_tiles == 1) else 16
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            Uint8,
            32 if w_align == 32 else 16,
            cute.AddressSpace.gmem,
            assumed_align=w_align,
        ),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel.launch_rope,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_tc_gemv_rope", 14, key
            ),
        )

    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    require_w_align32 = kernel.pair_steps > 0 and max_m_tiles == 1
    require_out_align16 = kernel.n % 8 == 0 and max_m_tiles == 1

    def run(
        source,
        values,
        scale_bytes,
        output,
        cos_sin,
        scratch,
        flags,
        stream,
        *,
        linear_scales: bool = False,
    ):
        del linear_scales
        if require_w_align32 and int(values.data_ptr()) % 32 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV paired 256-bit weight loads require 32-byte-aligned weight storage"
            )
        if require_out_align16 and int(output.data_ptr()) % 16 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV vectorized output stores require 16-byte-aligned output storage"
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
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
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
                make_ptr(
                    Uint8,
                    values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=w_align,
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    cos_sin.data_ptr(),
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
    run.dynamic_smem_bytes = kernel.dynamic_smem_bytes
    return attach_programs(run, raw)


def compile_mxfp8_tc_gemv_rope(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    head_dim: int = 512,
    rope_dim: int = 64,
    *,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w11a: bool | None = None,
    w12d: bool | None = None,
):
    is_sm89 = target_is_pre_hopper()
    if int(split_k) < 0:
        num_ctas = mxfp8_tc_gemv_streamk_ctas(split_k, _mxfp8_device_sm_count(ordinal))
        return compile_mxfp8_streamk_tc_gemv_rope(
            ordinal,
            n,
            in_features,
            padded_k,
            max_rows,
            num_ctas=num_ctas,
            warps=warps,
            head_dim=head_dim,
            rope_dim=rope_dim,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
            w12d=w12d,
        )
    if (is_sm89 or int(n_per_cta) == 8) and not bool(use_dsmem):
        w11a_flag = (
            (sm89_w11a_gemv_enabled() and is_sm89)
            if w11a is None
            else (bool(w11a) and is_sm89)
        ) and int(max_rows) <= 16
        return _compile_sm89_mxfp8_tc_gemv_rope_cached(
            ordinal,
            n,
            in_features,
            padded_k,
            max_rows,
            split_k,
            warps,
            n_per_cta=n_per_cta,
            head_dim=head_dim,
            rope_dim=rope_dim,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
            w11a=w11a_flag,
        )
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MXFP8_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            n_per_cta,
            max_rows=max_rows,
            warps=warps,
            in_features=in_features,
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
    launcher = _compile_mxfp8_tc_gemv_rope_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        head_dim,
        rope_dim,
        resolved_pdl,
        resolved_dsmem,
    )
    if resolved_dsmem:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
        n_blocks = (int(n) + int(n_per_cta) - 1) // int(n_per_cta)
        n_tiles = int(n_per_cta) // 16
        dynamic_smem = getattr(
            launcher,
            "dynamic_smem_bytes",
            mxfp8_tc_gemv_dynamic_smem_bytes(eff_warps, max_rows, n_tiles),
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dynamic_smem,
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_mxfp8_tc_gemv_rope_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    n_per_cta,
                    head_dim,
                    rope_dim,
                    resolved_pdl,
                    False,
                )
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled MXFP8MultiRowTCGemvKernel (rope) cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


def _clear_mxfp8_tc_gemv_rope_caches():
    _compile_mxfp8_tc_gemv_rope_cached.cache_clear()
    _compile_sm89_mxfp8_tc_gemv_rope_cached.cache_clear()
    _compile_mxfp8_streamk_tc_gemv_rope_cached.cache_clear()


compile_mxfp8_tc_gemv_rope.cache_clear = _clear_mxfp8_tc_gemv_rope_caches
compile_mxfp8_tc_gemv_rope.cache_info = _compile_mxfp8_tc_gemv_rope_cached.cache_info


# --- SM89 Wave 11-14 fast dequant, multi-row TC-GEMV, and Stream-K kernels ---

@cute.jit
def _ue8m0_to_scale(scale_byte: Uint32, is_sm89: cutlass.Constexpr[bool]) -> Uint32:
    """Prepare one UE8M0 byte for batched 8-weight decode (bias on SM89, BF16x2 on SM120)."""
    if cutlass.const_expr(is_sm89):
        return ue8m0_to_sm89_bias(scale_byte)
    return _ue8m0_to_bf16x2_sm120(scale_byte)


@cute.jit
def _e4m3x4_scaled_to_bf16x2x2(
    packed4: Uint32, factors_bf16x2: Uint32, is_sm89: cutlass.Constexpr[bool]
):
    if cutlass.const_expr(is_sm89):
        return e4m3x4_scaled_to_bf16x2x2_sm89(packed4, factors_bf16x2)
    return _e4m3x4_scaled_to_bf16x2x2_sm120(packed4, factors_bf16x2)


@dsl_user_op
def _sm89_chunk_is_fast(
    sa_bias: Uint32,
    sb_bias: Uint32,
    pa0: Uint32,
    pa1: Uint32,
    pa2: Uint32,
    pa3: Uint32,
    pb0: Uint32,
    pb1: Uint32,
    pb2: Uint32,
    pb3: Uint32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Return 1 iff both scale biases are in [0, 0x7380] and all 32 E4M3 bytes are non-NaN."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(sa_bias).ir_value(loc=loc, ip=ip),
                Uint32(sb_bias).ir_value(loc=loc, ip=ip),
                Uint32(pa0).ir_value(loc=loc, ip=ip),
                Uint32(pa1).ir_value(loc=loc, ip=ip),
                Uint32(pa2).ir_value(loc=loc, ip=ip),
                Uint32(pa3).ir_value(loc=loc, ip=ip),
                Uint32(pb0).ir_value(loc=loc, ip=ip),
                Uint32(pb1).ir_value(loc=loc, ip=ip),
                Uint32(pb2).ir_value(loc=loc, ip=ip),
                Uint32(pb3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p_fast;
                .reg .b32 smax, t0, t1, t2, t3, t4, t5, t6, t7, acc;
                max.u32 smax, $1, $2;
                setp.le.u32 p_fast, smax, 0x7380;
                and.b32 t0, $3, 0x7F7F7F7F;
                add.u32 t0, t0, 0x01010101;
                and.b32 t1, $4, 0x7F7F7F7F;
                add.u32 t1, t1, 0x01010101;
                and.b32 t2, $5, 0x7F7F7F7F;
                add.u32 t2, t2, 0x01010101;
                and.b32 t3, $6, 0x7F7F7F7F;
                add.u32 t3, t3, 0x01010101;
                lop3.b32 acc, t0, t1, t2, 0xFE;
                and.b32 t4, $7, 0x7F7F7F7F;
                add.u32 t4, t4, 0x01010101;
                and.b32 t5, $8, 0x7F7F7F7F;
                add.u32 t5, t5, 0x01010101;
                lop3.b32 acc, acc, t3, t4, 0xFE;
                and.b32 t6, $9, 0x7F7F7F7F;
                add.u32 t6, t6, 0x01010101;
                and.b32 t7, $10, 0x7F7F7F7F;
                add.u32 t7, t7, 0x01010101;
                lop3.b32 acc, acc, t5, t6, 0xFE;
                lop3.b32 acc, acc, t7, 0x80808080, 0xA8;
                setp.eq.and.u32 p_fast, acc, 0, p_fast;
                vote.sync.all.pred p_fast, p_fast, 0xffffffff;
                selp.s32 $0, 1, 0, p_fast;
            }
            """,
            "=r,r,r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x8_scaled_to_bf16x2x4_sm89_fast(
    p0: Uint32, p1: Uint32, scale_bias: Uint32, *, loc=None, ip=None
):
    """Branchless SM89 E4M3x8 * UE8M0 -> BF16x2x4 (0-ULP exact for non-NaN & s in [15, 246])."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Uint32(scale_bias).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 e01, e23, e45, e67;
            .reg .b32 c_one;
            .reg .b32 h01, h23, h45, h67;
            .reg .b32 abs01, abs23, abs45, abs67;
            .reg .b32 m01, m23, m45, m67;
            .reg .b32 nz01, nz23, nz45, nz67;
            .reg .b32 r01, r23, r45, r67;

            mov.b32 {e01, e23}, $4;
            mov.b32 {e45, e67}, $5;
            cvt.rn.f16x2.e4m3x2 h01, e01;
            cvt.rn.f16x2.e4m3x2 h23, e23;
            cvt.rn.f16x2.e4m3x2 h45, e45;
            cvt.rn.f16x2.e4m3x2 h67, e67;

            mov.b32 c_one, 0x00010001;
            and.b32 abs01, h01, 0x7FFF7FFF;
            and.b32 abs23, h23, 0x7FFF7FFF;
            and.b32 abs45, h45, 0x7FFF7FFF;
            and.b32 abs67, h67, 0x7FFF7FFF;
            shr.u32 m01, abs01, 3;
            shr.u32 m23, abs23, 3;
            shr.u32 m45, abs45, 3;
            shr.u32 m67, abs67, 3;
            min.f16x2 nz01, abs01, c_one;
            min.f16x2 nz23, abs23, c_one;
            min.f16x2 nz45, abs45, c_one;
            min.f16x2 nz67, abs67, c_one;
            mad.lo.u32 r01, nz01, $6, m01;
            mad.lo.u32 r23, nz23, $6, m23;
            mad.lo.u32 r45, nz45, $6, m45;
            mad.lo.u32 r67, nz67, $6, m67;
            lop3.b32 $0, r01, h01, 0x80008000, 0xF8;
            lop3.b32 $1, r23, h23, 0x80008000, 0xF8;
            lop3.b32 $2, r45, h45, 0x80008000, 0xF8;
            lop3.b32 $3, r67, h67, 0x80008000, 0xF8;
        }
        """,
        "=r,=r,=r,=r,r,r,r",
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
def _e4m3x8_scaled_to_bf16x2x4_sm89_slow(
    p0: Uint32, p1: Uint32, scale_bias: Uint32, *, loc=None, ip=None
):
    """Exact low-register FP32 fallback for extreme UE8M0 scales or E4M3 NaN."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Uint32(scale_bias).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p_z, p_nan;
            .reg .s32 s_rec;
            .reg .b32 sc_bits, hp;
            .reg .b16 e01, e23, h0, h1;
            .reg .f32 f0, f1, sc;

            shr.s32 s_rec, $6, 7;
            add.s32 s_rec, s_rec, 15;
            setp.eq.s32 p_z, s_rec, 0;
            setp.eq.s32 p_nan, s_rec, 255;
            shl.b32 sc_bits, s_rec, 23;
            selp.b32 sc_bits, 0x00400000, sc_bits, p_z;
            selp.b32 sc_bits, 0x7FC00000, sc_bits, p_nan;
            mov.b32 sc, sc_bits;

            mov.b32 {e01, e23}, $4;
            cvt.rn.f16x2.e4m3x2 hp, e01;
            mov.b32 {h0, h1}, hp;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.f32 f0, f0, sc;
            mul.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $0, f1, f0;

            cvt.rn.f16x2.e4m3x2 hp, e23;
            mov.b32 {h0, h1}, hp;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.f32 f0, f0, sc;
            mul.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $1, f1, f0;

            mov.b32 {e01, e23}, $5;
            cvt.rn.f16x2.e4m3x2 hp, e01;
            mov.b32 {h0, h1}, hp;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.f32 f0, f0, sc;
            mul.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $2, f1, f0;

            cvt.rn.f16x2.e4m3x2 hp, e23;
            mov.b32 {h0, h1}, hp;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.f32 f0, f0, sc;
            mul.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $3, f1, f0;
        }
        """,
        "=r,=r,=r,=r,r,r,r",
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


@cute.jit
def _e4m3x16_pair_sm89_dispatch(
    pa_lo: Uint32,
    pa_hi: Uint32,
    pb_lo: Uint32,
    pb_hi: Uint32,
    sa: Uint32,
    sb: Uint32,
    is_fast: Int32,
):
    """Warp-uniform fast/slow SM89 dequant for one (row_a, row_b) 8-weight pair."""
    wa0 = Uint32(0)
    wa1 = Uint32(0)
    wa2 = Uint32(0)
    wa3 = Uint32(0)
    wb0 = Uint32(0)
    wb1 = Uint32(0)
    wb2 = Uint32(0)
    wb3 = Uint32(0)
    if is_fast != Int32(0):
        wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4_sm89_fast(pa_lo, pa_hi, sa)
        wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4_sm89_fast(pb_lo, pb_hi, sb)
    else:
        wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4_sm89_slow(pa_lo, pa_hi, sa)
        wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4_sm89_slow(pb_lo, pb_hi, sb)
    return wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3


@cute.jit
def _e4m3x8_scaled_to_bf16x2x4(
    p0: Uint32, p1: Uint32, scale: Uint32, is_sm89: cutlass.Constexpr[bool]
):
    if cutlass.const_expr(is_sm89):
        return e4m3x8_scaled_to_bf16x2x4_sm89(p0, p1, scale)
    w0, w1 = _e4m3x4_scaled_to_bf16x2x2_sm120(p0, scale)
    w2, w3 = _e4m3x4_scaled_to_bf16x2x2_sm120(p1, scale)
    return w0, w1, w2, w3


@dsl_user_op
def _ld_global_nc_stream_v4_u32(addr: Int64, *, loc=None, ip=None):
    """16-byte streaming weight load (no L1 allocate, 128B L2 fetch) for SM80+/SM89."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_global_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    """16-byte cache-streaming weight load (``ld.global.cs.v4.u32``) for SM89."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_global_nc_evict_v4_u32(addr: Int64, *, loc=None, ip=None):
    """16-byte evict-first weight load (``L1::evict_first.L2::128B``) for SM89."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_first.L2::128B.v4.u32 {$0, $1, $2, $3}, [$4];",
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


@cute.jit
def _ld_weight_v4_u32(
    addr: Int64,
    is_sm89: cutlass.Constexpr[bool],
    cache_hint: cutlass.Constexpr[str] = "stream",
):
    if cutlass.const_expr(is_sm89):
        if cutlass.const_expr(cache_hint == "nc"):
            v0, v1, v2, v3 = ld_global_nc_v4_u32(addr)
        elif cutlass.const_expr(cache_hint == "cs"):
            v0, v1, v2, v3 = _ld_global_cs_v4_u32(addr)
        elif cutlass.const_expr(cache_hint == "evict"):
            v0, v1, v2, v3 = _ld_global_nc_evict_v4_u32(addr)
        else:
            v0, v1, v2, v3 = _ld_global_nc_stream_v4_u32(addr)
    else:
        v0, v1, v2, v3 = ld_global_nc_v4_u32(addr)
    return v0, v1, v2, v3


@cute.jit
def _e4m3x8_sm89_single_dispatch(
    p0: Uint32,
    p1: Uint32,
    s_bias: Uint32,
    is_fast: Int32,
):
    """Warp-uniform fast/slow SM89 dequant for one 8-weight row (``sm89_dequant='bit'``)."""
    w0 = Uint32(0)
    w1 = Uint32(0)
    w2 = Uint32(0)
    w3 = Uint32(0)
    if is_fast != Int32(0):
        w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4_sm89_fast(p0, p1, s_bias)
    else:
        w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4_sm89_slow(p0, p1, s_bias)
    return w0, w1, w2, w3



@dsl_user_op
def _ld_scale_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Pure (non-side-effecting) 4-byte read-only scale load for SM89 scheduling."""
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
def _bfe_u32(word: Uint32, bit_pos: Int32, *, loc=None, ip=None) -> Uint32:
    """Extract 8 bits from ``word`` starting at ``bit_pos``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(word).ir_value(loc=loc, ip=ip),
                Int32(bit_pos).ir_value(loc=loc, ip=ip),
            ],
            "bfe.u32 $0, $1, $2, 8;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )



@cute.jit
def _f8_128x4_row_base(row: Int32, k_blocks4: cutlass.Constexpr[int]) -> Int64:
    tile_r = row >> Int32(7)
    r_in = row & Int32(127)
    return (
        Int64(tile_r) * Int64(k_blocks4) * Int64(512)
        + Int64((r_in & Int32(31)) * Int32(16) + (r_in >> Int32(5)) * Int32(4))
    )


@cute.jit
def _tc_gemv_scale_row_base(
    row: Int32,
    sf_k: cutlass.Constexpr[int],
    k_blocks4: cutlass.Constexpr[int],
    s_is_linear: Int32,
    is_sm89: cutlass.Constexpr[bool],
) -> Int64:
    swz = _f8_128x4_row_base(row, k_blocks4)
    if cutlass.const_expr(is_sm89):
        lin = Int64(row) * Int64(sf_k)
        return lin if s_is_linear != Int32(0) else swz
    return swz


@cute.jit
def _tc_gemv_scale_k_offset(
    g: Int32,
    s_is_linear: Int32,
    is_sm89: cutlass.Constexpr[bool],
) -> Int64:
    swz = Int64(g >> Int32(2)) * Int64(512) + Int64(g & Int32(3))
    if cutlass.const_expr(is_sm89):
        return Int64(g) if s_is_linear != Int32(0) else swz
    return swz


@cute.jit
def _tc_gemv_scale_offset(
    row: Int32,
    g: Int32,
    sf_k: cutlass.Constexpr[int],
    k_blocks4: cutlass.Constexpr[int],
    s_is_linear: Int32,
    is_sm89: cutlass.Constexpr[bool],
) -> Int64:
    return _tc_gemv_scale_row_base(
        row, sf_k, k_blocks4, s_is_linear, is_sm89
    ) + _tc_gemv_scale_k_offset(g, s_is_linear, is_sm89)



class SM89MXFP8MultiRowTCGemvKernel:
    """Single-launch MXFP8 A16 Tensor-Core GEMV for M <= 32 (N=8, 16, or 32 per CTA)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        n_per_cta: int = 16,
        rope_head_dim: int = 0,
        rope_dim: int = 64,
        max_rows: int | None = None,
        sm89_dequant: str = "f32",
        cache_hint: str = "stream",
        w11a: bool = True,
        *,
        output_dtype: str = "bfloat16",
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        if self.n_per_cta not in (8, 16, 32):
            raise ValueError(
                f"MXFP8 TC-GEMV requires n_per_cta in (8, 16, 32), got {self.n_per_cta}"
            )
        if sm89_dequant not in ("f32", "bit_nv", "bit"):
            raise ValueError(f"unsupported sm89_dequant {sm89_dequant!r}")
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.sm89_dequant = str(sm89_dequant)
        self.cache_hint = str(cache_hint)
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        if self.rope_head_dim != 0:
            if (
                self.rope_head_dim < 128
                or (self.rope_head_dim & (self.rope_head_dim - 1)) != 0
                or self.rope_dim != 64
            ):
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires power-of-two head_dim >= 128 and rope_dim == 64, "
                    f"got head_dim={self.rope_head_dim}, rope_dim={self.rope_dim}"
                )
            if self.n <= 0 or self.n % 2 != 0:
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires positive even n so rotary pairs are complete, got n={self.n}"
                )
        self.nope_dim = self.rope_head_dim - self.rope_dim
        normalized_output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
        if normalized_output_dtype == "float32" and self.rope_head_dim != 0:
            raise ValueError("MXFP8 TC-GEMV fused RoPE requires bfloat16 output")
        self.output_dtype = normalized_output_dtype
        self.output_is_fp32 = normalized_output_dtype == "float32"
        self.n_tiles = 1 if self.n_per_cta <= 16 else self.n_per_cta // 16
        self.max_rows = (
            int(max_rows)
            if max_rows is not None
            else self.max_m_tiles * (16 if self.n_per_cta == 8 else 8)
        )
        self._is_sm89 = target_is_pre_hopper()
        # Measured on RTX 4090 D (Cold-L2 A/B): TC prefetch
        # wins 1.03-1.13x at M=1..16 (wq_b, wo_b, shared_down) but spills at
        # max_rows=32 (-1 to -2 us across all TC shapes), so gate to <= 16 rows.
        self._w11a = bool(w11a) and self._is_sm89 and self.max_rows <= 16
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        if self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "MXFP8 TC-GEMV requires 16-aligned in_features <= padded_k"
            )
        self.active_k = mxfp8_tc_gemv_active_k(self.in_features, self.k)
        self.total_chunks = (self.active_k + 63) // 64
        k_align = 32 if self._is_sm89 else 64
        if self.active_k % k_align != 0 or self.total_chunks % self.split_k != 0:
            raise ValueError(
                f"MXFP8 TC-GEMV requires active_k={self.active_k} divisible by {k_align} "
                f"and total_chunks={self.total_chunks} divisible by split_k={self.split_k}"
            )
        self.chunks_per_split = self.total_chunks // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.active_k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        _u32_pair_k_end = (
            (self.split_k - 1) * self.chunks_per_split
            + self.warps * (self.chunks_per_warp // 2) * 2
        ) * 64
        self.use_u32_scale = (
            (
                self.k % 128 == 0
                and (self.split_k == 1 or self.chunks_per_split % 2 == 0)
                and self.chunks_per_warp >= 2
                and _u32_pair_k_end <= self.in_features
            )
            if self._w11a
            else (
                self.active_k % 128 == 0
                and self.in_features == self.active_k
                and self.chunks_per_split % 2 == 0
                and (
                    self.chunks_per_warp % 2 == 0
                    or (self._is_sm89 and self.chunks_per_warp >= 3)
                )
            )
        )
        self.u32_odd_tail = self.use_u32_scale and (self.chunks_per_warp % 2 == 1)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles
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
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            s_is_linear,
            None,
        ).launch(
            grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def launch_rope(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        cos_sin: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            s_is_linear,
            cute.make_tensor(cos_sin, cute.make_layout((Int64(1) << Int64(30),))),
        ).launch(
            grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _maybe_rope(
        self,
        total: Float32,
        feature: Int32,
        row: Int32,
        rows: Int32,
        is_odd,
        in_rope,
        cos_sin,
    ) -> BFloat16:
        bf_val = total.to(BFloat16)
        if cutlass.const_expr(self.rope_head_dim > 0):
            if in_rope:
                val_f = Float32(bf_val)
                partner_f = cute.arch.shuffle_sync_bfly(val_f, offset=4)
                pair_idx = (
                    (feature & Int32(self.rope_head_dim - 1)) - Int32(self.nope_dim)
                ) >> Int32(1)
                r_safe = cutlass.min(row, rows - 1)
                c = Float32(cos_sin[Int64(r_safe) * Int64(64) + Int64(pair_idx)])
                s = Float32(
                    cos_sin[Int64(r_safe) * Int64(64) + Int64(32) + Int64(pair_idx)]
                )
                rot = (
                    (partner_f * s + val_f * c)
                    if is_odd
                    else (val_f * c - partner_f * s)
                )
                bf_val = rot.to(BFloat16)
        return bf_val

    @cute.jit
    def _maybe_rope_pair(
        self,
        even_total: Float32,
        odd_total: Float32,
        f_even: Int32,
        row: Int32,
        rows: Int32,
        in_rope,
        cos_sin,
    ):
        """Zero-shuffle fused RoPE for an in-thread (even, odd) feature pair (n_per_cta=8)."""
        bf_e = even_total.to(BFloat16)
        bf_o = odd_total.to(BFloat16)
        if cutlass.const_expr(self.rope_head_dim > 0):
            if in_rope:
                e_f = Float32(bf_e)
                o_f = Float32(bf_o)
                pair_idx = (
                    (f_even & Int32(self.rope_head_dim - 1)) - Int32(self.nope_dim)
                ) >> Int32(1)
                r_safe = cutlass.min(row, rows - 1)
                c = Float32(cos_sin[Int64(r_safe) * Int64(64) + Int64(pair_idx)])
                s = Float32(
                    cos_sin[Int64(r_safe) * Int64(64) + Int64(32) + Int64(pair_idx)]
                )
                bf_e = (e_f * c - o_f * s).to(BFloat16)
                bf_o = (e_f * s + o_f * c).to(BFloat16)
        return bf_e, bf_o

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
        g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        p0 = Uint32(0)
        p1 = Uint32(0)
        p2 = Uint32(0)
        p3 = Uint32(0)
        s_byte = Uint32(0)
        if cutlass.const_expr(self._w11a):
            if cutlass.const_expr(
                self.in_features == self.active_k and self.active_k % 64 == 0
            ) or k_col < Int32(self.in_features):
                p0, p1, p2, p3 = _ld_weight_v4_u32(
                    w_row + w_off, True, self.cache_hint
                )
                s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                s_byte = _ld_global_nc_u8(s_row + s_k_off)
        elif cutlass.const_expr(self.active_k % 64 == 0) or k_col < Int32(self.active_k):
            p0, p1, p2, p3 = _ld_weight_v4_u32(
                w_row + w_off, self._is_sm89, self.cache_hint
            )
            s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
            s_byte = _ld_global_nc_u8(s_row + s_k_off)
        return p0, p1, p2, p3, s_byte

    @cute.jit
    def _compute_chunk_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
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
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            p_lo = p0 if cutlass.const_expr(half == 0) else p2
            p_hi = p1 if cutlass.const_expr(half == 0) else p3
            if cutlass.const_expr(self.max_m_tiles == 1):
                xa0 = Uint32(0)
                xa1 = Uint32(0)
                xa2 = Uint32(0)
                xa3 = Uint32(0)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                if cutlass.const_expr(
                    self.in_features == self.active_k and self.active_k % 64 == 0
                ) or k_col < Int32(self.in_features):
                    if cutlass.const_expr(self._w11a):
                        xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[0] + h_off)
                        if cutlass.const_expr(self.max_rows > 8):
                            xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(
                                x_row_ptr_b[0] + h_off
                            )
                    else:
                        xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row_ptr_a[0] + h_off)
                        if cutlass.const_expr(self.max_rows > 8):
                            xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(
                                x_row_ptr_b[0] + h_off
                            )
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
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0, 0],
                    acc[0, 0, 1],
                    acc[0, 0, 2],
                    acc[0, 0, 3],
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
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                    a0,
                    a1,
                    a2,
                    a3,
                )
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
                    xa0 = Uint32(0)
                    xa1 = Uint32(0)
                    xa2 = Uint32(0)
                    xa3 = Uint32(0)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if cutlass.const_expr(
                        self.in_features == self.active_k and self.active_k % 64 == 0
                    ) or k_col < Int32(self.in_features):
                        if cutlass.const_expr(self._w11a):
                            xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(
                                x_row_ptr_a[mt] + h_off
                            )
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(
                                    x_row_ptr_b[mt] + h_off
                                )
                        else:
                            xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(
                                x_row_ptr_a[mt] + h_off
                            )
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(
                                    x_row_ptr_b[mt] + h_off
                                )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[0, mt, 0],
                        acc[0, mt, 1],
                        acc[0, mt, 2],
                        acc[0, mt, 3],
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
                    acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                        a0,
                        a1,
                        a2,
                        a3,
                    )

    @cute.jit
    def _k_loop_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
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

            if cutlass.const_expr(self._w11a):
                # Wave 11A SM89: 2-pair (256B/row = 2048B/warp, 4x deeper MLP)
                # compile-time unrolled prefetch for short loops (pairs <= 6,
                # covering wo_b pairs=2, wq_b pairs=2+tail, qkv_a pairs=5),
                # and 1-pair (128B) branchless double-buffering for long loops.
                if cutlass.const_expr(pairs == 1):
                    a0, a1, a2, a3 = _ld_weight_v4_u32(w_ptr, True, self.cache_hint)
                    b0, b1, b2, b3 = _ld_weight_v4_u32(
                        w_ptr + Int64(64), True, self.cache_hint
                    )
                    s0 = _ld_scale_nc_u32(s_ptr)
                    if cutlass.const_expr(self.u32_odd_tail):
                        t0, t1, t2, t3, ts = self._load_chunk_n8(
                            w_row, s_row, tail_chunk, quad, s_kb_stride
                        )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        a0,
                        a1,
                        a2,
                        a3,
                        _bfe_u32(s0, shift_lo),
                        k_col_base,
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        b0,
                        b1,
                        b2,
                        b3,
                        _bfe_u32(s0, shift_hi),
                        k_col_base + Int32(64),
                    )
                    if cutlass.const_expr(self.u32_odd_tail):
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            t0,
                            t1,
                            t2,
                            t3,
                            ts,
                            tail_chunk * Int32(64) + quad * Int32(16),
                        )
                elif cutlass.const_expr(pairs <= 6):
                    ca0, ca1, ca2, ca3 = _ld_weight_v4_u32(w_ptr, True, self.cache_hint)
                    cb0, cb1, cb2, cb3 = _ld_weight_v4_u32(
                        w_ptr + Int64(64), True, self.cache_hint
                    )
                    cs = _ld_scale_nc_u32(s_ptr)
                    na0, na1, na2, na3 = _ld_weight_v4_u32(
                        w_ptr + Int64(128), True, self.cache_hint
                    )
                    nb0, nb1, nb2, nb3 = _ld_weight_v4_u32(
                        w_ptr + Int64(192), True, self.cache_hint
                    )
                    ns = _ld_scale_nc_u32(s_ptr + s_kb_stride)
                    for p in cutlass.range_constexpr(pairs):
                        k_col0 = k_col_base + Int32(p * 128)
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            ca0,
                            ca1,
                            ca2,
                            ca3,
                            _bfe_u32(cs, shift_lo),
                            k_col0,
                        )
                        if cutlass.const_expr(p + 2 < pairs):
                            fa0, fa1, fa2, fa3 = _ld_weight_v4_u32(
                                w_ptr + Int64((p + 2) * 128), True, self.cache_hint
                            )
                            fs = _ld_scale_nc_u32(
                                s_ptr + Int64(p + 2) * s_kb_stride
                            )
                        elif cutlass.const_expr(p + 2 == pairs and self.u32_odd_tail):
                            t0, t1, t2, t3, ts = self._load_chunk_n8(
                                w_row, s_row, tail_chunk, quad, s_kb_stride
                            )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cb0,
                            cb1,
                            cb2,
                            cb3,
                            _bfe_u32(cs, shift_hi),
                            k_col0 + Int32(64),
                        )
                        if cutlass.const_expr(p + 2 < pairs):
                            fb0, fb1, fb2, fb3 = _ld_weight_v4_u32(
                                w_ptr + Int64((p + 2) * 128 + 64),
                                True,
                                self.cache_hint,
                            )
                            ca0, ca1, ca2, ca3 = na0, na1, na2, na3
                            cb0, cb1, cb2, cb3 = nb0, nb1, nb2, nb3
                            cs = ns
                            na0, na1, na2, na3 = fa0, fa1, fa2, fa3
                            nb0, nb1, nb2, nb3 = fb0, fb1, fb2, fb3
                            ns = fs
                        elif cutlass.const_expr(p + 1 < pairs):
                            ca0, ca1, ca2, ca3 = na0, na1, na2, na3
                            cb0, cb1, cb2, cb3 = nb0, nb1, nb2, nb3
                            cs = ns
                    if cutlass.const_expr(self.u32_odd_tail):
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            t0,
                            t1,
                            t2,
                            t3,
                            ts,
                            tail_chunk * Int32(64) + quad * Int32(16),
                        )
                else:
                    w_buf8 = cute.make_rmem_tensor((8,), Uint32)
                    s_buf = cute.make_rmem_tensor((1,), Uint32)
                    a0, a1, a2, a3 = _ld_weight_v4_u32(w_ptr, True, self.cache_hint)
                    b0, b1, b2, b3 = _ld_weight_v4_u32(
                        w_ptr + Int64(64), True, self.cache_hint
                    )
                    w_buf8[0], w_buf8[1], w_buf8[2], w_buf8[3] = a0, a1, a2, a3
                    w_buf8[4], w_buf8[5], w_buf8[6], w_buf8[7] = b0, b1, b2, b3
                    s_buf[0] = _ld_scale_nc_u32(s_ptr)
                    for pair in cutlass.range(pairs - 1, unroll=1):
                        pair_i32 = Int32(pair)
                        w_off = Int64(pair_i32) * Int64(128)
                        k_col0 = k_col_base + pair_i32 * Int32(128)
                        na0, na1, na2, na3 = _ld_weight_v4_u32(
                            w_ptr + w_off + Int64(128), True, self.cache_hint
                        )
                        nb0, nb1, nb2, nb3 = _ld_weight_v4_u32(
                            w_ptr + w_off + Int64(192), True, self.cache_hint
                        )
                        ns = _ld_scale_nc_u32(
                            s_ptr + Int64(pair_i32 + Int32(1)) * s_kb_stride
                        )
                        cs = s_buf[0]
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            w_buf8[0],
                            w_buf8[1],
                            w_buf8[2],
                            w_buf8[3],
                            _bfe_u32(cs, shift_lo),
                            k_col0,
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            w_buf8[4],
                            w_buf8[5],
                            w_buf8[6],
                            w_buf8[7],
                            _bfe_u32(cs, shift_hi),
                            k_col0 + Int32(64),
                        )
                        w_buf8[0], w_buf8[1], w_buf8[2], w_buf8[3] = na0, na1, na2, na3
                        w_buf8[4], w_buf8[5], w_buf8[6], w_buf8[7] = nb0, nb1, nb2, nb3
                        s_buf[0] = ns
                    last_k0 = k_col_base + Int32((pairs - 1) * 128)
                    cs = s_buf[0]
                    if cutlass.const_expr(self.u32_odd_tail):
                        t0, t1, t2, t3, ts = self._load_chunk_n8(
                            w_row, s_row, tail_chunk, quad, s_kb_stride
                        )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        w_buf8[0],
                        w_buf8[1],
                        w_buf8[2],
                        w_buf8[3],
                        _bfe_u32(cs, shift_lo),
                        last_k0,
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        w_buf8[4],
                        w_buf8[5],
                        w_buf8[6],
                        w_buf8[7],
                        _bfe_u32(cs, shift_hi),
                        last_k0 + Int32(64),
                    )
                    if cutlass.const_expr(self.u32_odd_tail):
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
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
                s_buf[0] = ld_global_nc_u32(s_ptr)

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
                            s_buf[0] = ld_global_nc_u32(s_ptr + nxt_s_off)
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
                w_buf[0],
                w_buf[1],
                w_buf[2],
                w_buf[3],
                s_buf[0],
                last_chunk * Int32(64) + quad * Int32(16),
            )

    @cute.jit
    def _load_chunk_n1(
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
        g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        pa0 = Uint32(0)
        pa1 = Uint32(0)
        pa2 = Uint32(0)
        pa3 = Uint32(0)
        pb0 = Uint32(0)
        pb1 = Uint32(0)
        pb2 = Uint32(0)
        pb3 = Uint32(0)
        sa_byte = Uint32(0)
        sb_byte = Uint32(0)
        if cutlass.const_expr(self._w11a):
            if cutlass.const_expr(
                self.in_features == self.active_k and self.active_k % 64 == 0
            ) or k_col < Int32(self.in_features):
                pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                    w_row_a + w_off, True, self.cache_hint
                )
                pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                    w_row_b + w_off, True, self.cache_hint
                )
                s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                sa_byte = _ld_global_nc_u8(s_row_a + s_k_off)
                sb_byte = _ld_global_nc_u8(s_row_b + s_k_off)
        elif cutlass.const_expr(self.active_k % 64 == 0) or k_col < Int32(self.active_k):
            pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                w_row_a + w_off, self._is_sm89, self.cache_hint
            )
            pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                w_row_b + w_off, self._is_sm89, self.cache_hint
            )
            s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
            sa_byte = _ld_global_nc_u8(s_row_a + s_k_off)
            sb_byte = _ld_global_nc_u8(s_row_b + s_k_off)
        return pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_byte, sb_byte

    @cute.jit
    def _compute_chunk_n1(
        self,
        acc: cute.Tensor,
        x_row_ptr: cute.Tensor,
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
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            pa_lo = pa0 if cutlass.const_expr(half == 0) else pa2
            pa_hi = pa1 if cutlass.const_expr(half == 0) else pa3
            pb_lo = pb0 if cutlass.const_expr(half == 0) else pb2
            pb_hi = pb1 if cutlass.const_expr(half == 0) else pb3
            if cutlass.const_expr(self.max_m_tiles == 1):
                # Issue L1-cached activation load before E4M3->BF16 dequant to hide L1 latency.
                x0 = Uint32(0)
                x1 = Uint32(0)
                x2 = Uint32(0)
                x3 = Uint32(0)
                if cutlass.const_expr(
                    self.in_features == self.active_k and self.active_k % 64 == 0
                ) or k_col < Int32(self.in_features):
                    if cutlass.const_expr(self._w11a):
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
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0, 0],
                    acc[0, 0, 1],
                    acc[0, 0, 2],
                    acc[0, 0, 3],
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
                acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = (
                    a0,
                    a1,
                    a2,
                    a3,
                )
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
                    x0 = Uint32(0)
                    x1 = Uint32(0)
                    x2 = Uint32(0)
                    x3 = Uint32(0)
                    if cutlass.const_expr(
                        self.in_features == self.active_k and self.active_k % 64 == 0
                    ) or k_col < Int32(self.in_features):
                        if cutlass.const_expr(self._w11a):
                            x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_row_ptr[mt] + h_off)
                        else:
                            x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[mt] + h_off)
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
                    acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                        a0,
                        a1,
                        a2,
                        a3,
                    )

    @cute.jit
    def _k_loop_n1(
        self,
        acc: cute.Tensor,
        x_row_ptr: cute.Tensor,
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
            # Paired 2-chunk (128-K) ping-pong software pipeline with 4-byte u32 scale
            # loads (2x fewer scale transactions, unified s_kb_stride eliminating 2x
            # K-loop duplication, keeping register count <= 64 on SM89).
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

            if cutlass.const_expr(self._w11a and pairs <= 6):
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
                    self._compute_chunk_n1(
                        acc,
                        x_row_ptr,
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
                        ) = self._load_chunk_n1(
                            w_row_a,
                            w_row_b,
                            s_row_a,
                            s_row_b,
                            tail_chunk,
                            quad,
                            s_kb_stride,
                        )
                    self._compute_chunk_n1(
                        acc,
                        x_row_ptr,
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
                    self._compute_chunk_n1(
                        acc,
                        x_row_ptr,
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
                if cutlass.const_expr(self._w11a):
                    s_buf[0] = _ld_scale_nc_u32(s_ptr_a)
                    s_buf[1] = _ld_scale_nc_u32(s_ptr_b)
                else:
                    s_buf[0] = ld_global_nc_u32(s_ptr_a)
                    s_buf[1] = ld_global_nc_u32(s_ptr_b)

                for pair in cutlass.range(pairs, unroll=1):
                    pair_i32 = Int32(pair)
                    w_off = Int64(pair_i32) * Int64(128)
                    k_col0 = k_col_base + pair_i32 * Int32(128)
                    # Substep 0: prefetch odd chunk weights while computing even chunk
                    oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                        w_ptr_a + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                        w_ptr_b + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    sa0_b = _bfe_u32(s_buf[0], shift_lo)
                    sb0_b = _bfe_u32(s_buf[1], shift_lo)
                    self._compute_chunk_n1(
                        acc,
                        x_row_ptr,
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
                    # Substep 1: extract odd scale bytes, then overwrite w_buf/s_buf
                    # in place with next pair's loads (or odd tail chunk) before running odd compute.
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
                            if cutlass.const_expr(self._w11a):
                                s_buf[0] = _ld_scale_nc_u32(s_ptr_a + nxt_s_off)
                                s_buf[1] = _ld_scale_nc_u32(s_ptr_b + nxt_s_off)
                            else:
                                s_buf[0] = ld_global_nc_u32(s_ptr_a + nxt_s_off)
                                s_buf[1] = ld_global_nc_u32(s_ptr_b + nxt_s_off)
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
                            ) = self._load_chunk_n1(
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
                        ) = self._load_chunk_n1(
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
                    self._compute_chunk_n1(
                        acc,
                        x_row_ptr,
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
                    self._compute_chunk_n1(
                        acc,
                        x_row_ptr,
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
            pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b = self._load_chunk_n1(
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                warp_chunk_base,
                quad,
                s_kb_stride,
            )
            self._compute_chunk_n1(
                acc,
                x_row_ptr,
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
            # General 1-chunk 2-stage software-pipelined loop (handles unaligned K=288).
            w_buf = cute.make_rmem_tensor((8,), Uint32)
            s_buf = cute.make_rmem_tensor((2,), Uint32)
            pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b = self._load_chunk_n1(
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
                na0, na1, na2, na3, nb0, nb1, nb2, nb3, nsa, nsb = self._load_chunk_n1(
                    w_row_a,
                    w_row_b,
                    s_row_a,
                    s_row_b,
                    cur_chunk + Int32(1),
                    quad,
                    s_kb_stride,
                )
                self._compute_chunk_n1(
                    acc,
                    x_row_ptr,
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
            self._compute_chunk_n1(
                acc,
                x_row_ptr,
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

    @cute.jit
    def _compute_chunk_n2_sm89(
        self,
        acc: cute.Tensor,
        x_buf: cute.Tensor,
        x_row_ptr: cute.Tensor,
        pa0: Uint32,
        pa1: Uint32,
        pa2: Uint32,
        pa3: Uint32,
        pb0: Uint32,
        pb1: Uint32,
        pb2: Uint32,
        pb3: Uint32,
        pc0: Uint32,
        pc1: Uint32,
        pc2: Uint32,
        pc3: Uint32,
        pd0: Uint32,
        pd1: Uint32,
        pd2: Uint32,
        pd3: Uint32,
        sa0_byte: Uint32,
        sb0_byte: Uint32,
        sa1_byte: Uint32,
        sb1_byte: Uint32,
        k_col: Int32,
    ):
        x_off = Int64(k_col) * Int64(2)
        if cutlass.const_expr(self.sm89_dequant == "f32"):
            sa0 = ue8m0_to_f32_sm89(sa0_byte)
            sb0 = ue8m0_to_f32_sm89(sb0_byte)
            sa1 = ue8m0_to_f32_sm89(sa1_byte)
            sb1 = ue8m0_to_f32_sm89(sb1_byte)
        else:
            sa0 = ue8m0_to_sm89_bias(sa0_byte)
            sb0 = ue8m0_to_sm89_bias(sb0_byte)
            sa1 = ue8m0_to_sm89_bias(sa1_byte)
            sb1 = ue8m0_to_sm89_bias(sb1_byte)
        fast0 = Int32(0)
        fast1 = Int32(0)
        if cutlass.const_expr(self.sm89_dequant == "bit"):
            fast0 = _sm89_chunk_is_fast(
                sa0, sb0, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3
            )
            fast1 = _sm89_chunk_is_fast(
                sa1, sb1, pc0, pc1, pc2, pc3, pd0, pd1, pd2, pd3
            )
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                x0 = Uint32(0)
                x1 = Uint32(0)
                x2 = Uint32(0)
                x3 = Uint32(0)
                if cutlass.const_expr(
                    self.in_features == self.active_k and self.active_k % 64 == 0
                ) or k_col < Int32(self.in_features):
                    if cutlass.const_expr(self._w11a):
                        x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_row_ptr[mt] + h_off)
                    else:
                        x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[mt] + h_off)
                x_buf[mt, 0], x_buf[mt, 1], x_buf[mt, 2], x_buf[mt, 3] = (
                    x0,
                    x1,
                    x2,
                    x3,
                )
            pa_lo = pa0 if cutlass.const_expr(half == 0) else pa2
            pa_hi = pa1 if cutlass.const_expr(half == 0) else pa3
            pb_lo = pb0 if cutlass.const_expr(half == 0) else pb2
            pb_hi = pb1 if cutlass.const_expr(half == 0) else pb3
            if cutlass.const_expr(self.sm89_dequant == "f32"):
                wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                    pa_lo, pa_hi, sa0
                )
                wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                    pb_lo, pb_hi, sb0
                )
            elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                    pa_lo, pa_hi, sa0
                )
                wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                    pb_lo, pb_hi, sb0
                )
            else:
                wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3 = _e4m3x16_pair_sm89_dispatch(
                    pa_lo, pa_hi, pb_lo, pb_hi, sa0, sb0, fast0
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
                acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                    a0,
                    a1,
                    a2,
                    a3,
                )
            pc_lo = pc0 if cutlass.const_expr(half == 0) else pc2
            pc_hi = pc1 if cutlass.const_expr(half == 0) else pc3
            pd_lo = pd0 if cutlass.const_expr(half == 0) else pd2
            pd_hi = pd1 if cutlass.const_expr(half == 0) else pd3
            if cutlass.const_expr(self.sm89_dequant == "f32"):
                wc0, wc1, wc2, wc3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                    pc_lo, pc_hi, sa1
                )
                wd0, wd1, wd2, wd3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                    pd_lo, pd_hi, sb1
                )
            elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                wc0, wc1, wc2, wc3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                    pc_lo, pc_hi, sa1
                )
                wd0, wd1, wd2, wd3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                    pd_lo, pd_hi, sb1
                )
            else:
                wc0, wc1, wc2, wc3, wd0, wd1, wd2, wd3 = _e4m3x16_pair_sm89_dispatch(
                    pc_lo, pc_hi, pd_lo, pd_hi, sa1, sb1, fast1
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
                acc[1, mt, 0], acc[1, mt, 1], acc[1, mt, 2], acc[1, mt, 3] = (
                    a0,
                    a1,
                    a2,
                    a3,
                )

    @cute.jit
    def _k_loop_n2_sm89(
        self,
        acc: cute.Tensor,
        x_buf: cute.Tensor,
        x_row_ptr: cute.Tensor,
        w_row_a0: Int64,
        w_row_b0: Int64,
        w_row_a1: Int64,
        w_row_b1: Int64,
        s_row_a0: Int64,
        s_row_b0: Int64,
        s_row_a1: Int64,
        s_row_b1: Int64,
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
            s_ptr_a0 = s_row_a0 + Int64(kb_base) * s_kb_stride
            s_ptr_b0 = s_row_b0 + Int64(kb_base) * s_kb_stride
            s_ptr_a1 = s_row_a1 + Int64(kb_base) * s_kb_stride
            s_ptr_b1 = s_row_b1 + Int64(kb_base) * s_kb_stride
            k_col_base = pair_chunk_base * Int32(64) + quad * Int32(16)
            w_ptr_a0 = w_row_a0 + Int64(k_col_base)
            w_ptr_b0 = w_row_b0 + Int64(k_col_base)
            w_ptr_a1 = w_row_a1 + Int64(k_col_base)
            w_ptr_b1 = w_row_b1 + Int64(k_col_base)
            if cutlass.const_expr(self._w11a):
                # Wave 11A SM89: 2-stage software-pipelined even/odd prefetch
                # for n_per_cta=32 (M=16/32 decode), overlapping next chunk
                # weight loads with current dequant+MMA.
                w_buf = cute.make_rmem_tensor((16,), Uint32)
                s_buf = cute.make_rmem_tensor((4,), Uint32)
                pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(w_ptr_a0, True, self.cache_hint)
                pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(w_ptr_b0, True, self.cache_hint)
                pc0, pc1, pc2, pc3 = _ld_weight_v4_u32(w_ptr_a1, True, self.cache_hint)
                pd0, pd1, pd2, pd3 = _ld_weight_v4_u32(w_ptr_b1, True, self.cache_hint)
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = pa0, pa1, pa2, pa3
                w_buf[4], w_buf[5], w_buf[6], w_buf[7] = pb0, pb1, pb2, pb3
                w_buf[8], w_buf[9], w_buf[10], w_buf[11] = pc0, pc1, pc2, pc3
                w_buf[12], w_buf[13], w_buf[14], w_buf[15] = pd0, pd1, pd2, pd3
                s_buf[0] = _ld_scale_nc_u32(s_ptr_a0)
                s_buf[1] = _ld_scale_nc_u32(s_ptr_b0)
                s_buf[2] = _ld_scale_nc_u32(s_ptr_a1)
                s_buf[3] = _ld_scale_nc_u32(s_ptr_b1)
                if cutlass.const_expr(pairs > 1):
                    for pair in cutlass.range(pairs - 1, unroll=1):
                        pair_i32 = Int32(pair)
                        w_off = Int64(pair_i32) * Int64(128)
                        k_col0 = k_col_base + pair_i32 * Int32(128)
                        oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                            w_ptr_a0 + w_off + Int64(64), True, self.cache_hint
                        )
                        ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                            w_ptr_b0 + w_off + Int64(64), True, self.cache_hint
                        )
                        oc0, oc1, oc2, oc3 = _ld_weight_v4_u32(
                            w_ptr_a1 + w_off + Int64(64), True, self.cache_hint
                        )
                        od0, od1, od2, od3 = _ld_weight_v4_u32(
                            w_ptr_b1 + w_off + Int64(64), True, self.cache_hint
                        )
                        self._compute_chunk_n2_sm89(
                            acc,
                            x_buf,
                            x_row_ptr,
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3],
                            w_buf[4], w_buf[5], w_buf[6], w_buf[7],
                            w_buf[8], w_buf[9], w_buf[10], w_buf[11],
                            w_buf[12], w_buf[13], w_buf[14], w_buf[15],
                            _bfe_u32(s_buf[0], shift_lo),
                            _bfe_u32(s_buf[1], shift_lo),
                            _bfe_u32(s_buf[2], shift_lo),
                            _bfe_u32(s_buf[3], shift_lo),
                            k_col0,
                        )
                        sa0_hi = _bfe_u32(s_buf[0], shift_hi)
                        sb0_hi = _bfe_u32(s_buf[1], shift_hi)
                        sa1_hi = _bfe_u32(s_buf[2], shift_hi)
                        sb1_hi = _bfe_u32(s_buf[3], shift_hi)
                        nxt_w_off = w_off + Int64(128)
                        nxt_s_off = Int64(pair_i32 + Int32(1)) * s_kb_stride
                        na0, na1, na2, na3 = _ld_weight_v4_u32(
                            w_ptr_a0 + nxt_w_off, True, self.cache_hint
                        )
                        nb0, nb1, nb2, nb3 = _ld_weight_v4_u32(
                            w_ptr_b0 + nxt_w_off, True, self.cache_hint
                        )
                        nc0, nc1, nc2, nc3 = _ld_weight_v4_u32(
                            w_ptr_a1 + nxt_w_off, True, self.cache_hint
                        )
                        nd0, nd1, nd2, nd3 = _ld_weight_v4_u32(
                            w_ptr_b1 + nxt_w_off, True, self.cache_hint
                        )
                        w_buf[0], w_buf[1], w_buf[2], w_buf[3] = na0, na1, na2, na3
                        w_buf[4], w_buf[5], w_buf[6], w_buf[7] = nb0, nb1, nb2, nb3
                        w_buf[8], w_buf[9], w_buf[10], w_buf[11] = nc0, nc1, nc2, nc3
                        w_buf[12], w_buf[13], w_buf[14], w_buf[15] = nd0, nd1, nd2, nd3
                        s_buf[0] = _ld_scale_nc_u32(s_ptr_a0 + nxt_s_off)
                        s_buf[1] = _ld_scale_nc_u32(s_ptr_b0 + nxt_s_off)
                        s_buf[2] = _ld_scale_nc_u32(s_ptr_a1 + nxt_s_off)
                        s_buf[3] = _ld_scale_nc_u32(s_ptr_b1 + nxt_s_off)
                        self._compute_chunk_n2_sm89(
                            acc,
                            x_buf,
                            x_row_ptr,
                            oa0, oa1, oa2, oa3,
                            ob0, ob1, ob2, ob3,
                            oc0, oc1, oc2, oc3,
                            od0, od1, od2, od3,
                            sa0_hi, sb0_hi, sa1_hi, sb1_hi,
                            k_col0 + Int32(64),
                        )
                last_w_off = Int64((pairs - 1) * 128)
                last_k0 = k_col_base + Int32((pairs - 1) * 128)
                oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                    w_ptr_a0 + last_w_off + Int64(64), True, self.cache_hint
                )
                ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                    w_ptr_b0 + last_w_off + Int64(64), True, self.cache_hint
                )
                oc0, oc1, oc2, oc3 = _ld_weight_v4_u32(
                    w_ptr_a1 + last_w_off + Int64(64), True, self.cache_hint
                )
                od0, od1, od2, od3 = _ld_weight_v4_u32(
                    w_ptr_b1 + last_w_off + Int64(64), True, self.cache_hint
                )
                self._compute_chunk_n2_sm89(
                    acc,
                    x_buf,
                    x_row_ptr,
                    w_buf[0], w_buf[1], w_buf[2], w_buf[3],
                    w_buf[4], w_buf[5], w_buf[6], w_buf[7],
                    w_buf[8], w_buf[9], w_buf[10], w_buf[11],
                    w_buf[12], w_buf[13], w_buf[14], w_buf[15],
                    _bfe_u32(s_buf[0], shift_lo),
                    _bfe_u32(s_buf[1], shift_lo),
                    _bfe_u32(s_buf[2], shift_lo),
                    _bfe_u32(s_buf[3], shift_lo),
                    last_k0,
                )
                sa0_hi = _bfe_u32(s_buf[0], shift_hi)
                sb0_hi = _bfe_u32(s_buf[1], shift_hi)
                sa1_hi = _bfe_u32(s_buf[2], shift_hi)
                sb1_hi = _bfe_u32(s_buf[3], shift_hi)
                if cutlass.const_expr(self.u32_odd_tail):
                    k_col_t = tail_chunk * Int32(64) + quad * Int32(16)
                    g_t = tail_chunk * Int32(2) + (quad >> Int32(1))
                    w_off_t = Int64(k_col_t)
                    s_off_t = Int64(g_t >> Int32(2)) * s_kb_stride + Int64(
                        g_t & Int32(3)
                    )
                    ta0 = Uint32(0)
                    ta1 = Uint32(0)
                    ta2 = Uint32(0)
                    ta3 = Uint32(0)
                    tb0 = Uint32(0)
                    tb1 = Uint32(0)
                    tb2 = Uint32(0)
                    tb3 = Uint32(0)
                    tc0 = Uint32(0)
                    tc1 = Uint32(0)
                    tc2 = Uint32(0)
                    tc3 = Uint32(0)
                    td0 = Uint32(0)
                    td1 = Uint32(0)
                    td2 = Uint32(0)
                    td3 = Uint32(0)
                    tsa0 = Uint32(0)
                    tsb0 = Uint32(0)
                    tsa1 = Uint32(0)
                    tsb1 = Uint32(0)
                    if cutlass.const_expr(
                        self.in_features == self.active_k and self.active_k % 64 == 0
                    ) or k_col_t < Int32(self.in_features):
                        ta0, ta1, ta2, ta3 = _ld_weight_v4_u32(
                            w_row_a0 + w_off_t, True, self.cache_hint
                        )
                        tb0, tb1, tb2, tb3 = _ld_weight_v4_u32(
                            w_row_b0 + w_off_t, True, self.cache_hint
                        )
                        tc0, tc1, tc2, tc3 = _ld_weight_v4_u32(
                            w_row_a1 + w_off_t, True, self.cache_hint
                        )
                        td0, td1, td2, td3 = _ld_weight_v4_u32(
                            w_row_b1 + w_off_t, True, self.cache_hint
                        )
                        tsa0 = _ld_global_nc_u8(s_row_a0 + s_off_t)
                        tsb0 = _ld_global_nc_u8(s_row_b0 + s_off_t)
                        tsa1 = _ld_global_nc_u8(s_row_a1 + s_off_t)
                        tsb1 = _ld_global_nc_u8(s_row_b1 + s_off_t)
                self._compute_chunk_n2_sm89(
                    acc,
                    x_buf,
                    x_row_ptr,
                    oa0, oa1, oa2, oa3,
                    ob0, ob1, ob2, ob3,
                    oc0, oc1, oc2, oc3,
                    od0, od1, od2, od3,
                    sa0_hi, sb0_hi, sa1_hi, sb1_hi,
                    last_k0 + Int32(64),
                )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk_n2_sm89(
                        acc,
                        x_buf,
                        x_row_ptr,
                        ta0, ta1, ta2, ta3,
                        tb0, tb1, tb2, tb3,
                        tc0, tc1, tc2, tc3,
                        td0, td1, td2, td3,
                        tsa0, tsb0, tsa1, tsb1,
                        k_col_t,
                    )
            else:
                for pair in cutlass.range(pairs, unroll=1):
                    pair_i32 = Int32(pair)
                    w_off = Int64(pair_i32) * Int64(128)
                    s_off = Int64(pair_i32) * s_kb_stride
                    k_col0 = k_col_base + pair_i32 * Int32(128)
                    s_a0 = ld_global_nc_u32(s_ptr_a0 + s_off)
                    s_b0 = ld_global_nc_u32(s_ptr_b0 + s_off)
                    s_a1 = ld_global_nc_u32(s_ptr_a1 + s_off)
                    s_b1 = ld_global_nc_u32(s_ptr_b1 + s_off)
                    pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                        w_ptr_a0 + w_off, True, self.cache_hint
                    )
                    pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                        w_ptr_b0 + w_off, True, self.cache_hint
                    )
                    pc0, pc1, pc2, pc3 = _ld_weight_v4_u32(
                        w_ptr_a1 + w_off, True, self.cache_hint
                    )
                    pd0, pd1, pd2, pd3 = _ld_weight_v4_u32(
                        w_ptr_b1 + w_off, True, self.cache_hint
                    )
                    self._compute_chunk_n2_sm89(
                        acc,
                        x_buf,
                        x_row_ptr,
                        pa0,
                        pa1,
                        pa2,
                        pa3,
                        pb0,
                        pb1,
                        pb2,
                        pb3,
                        pc0,
                        pc1,
                        pc2,
                        pc3,
                        pd0,
                        pd1,
                        pd2,
                        pd3,
                        _bfe_u32(s_a0, shift_lo),
                        _bfe_u32(s_b0, shift_lo),
                        _bfe_u32(s_a1, shift_lo),
                        _bfe_u32(s_b1, shift_lo),
                        k_col0,
                    )
                    pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                        w_ptr_a0 + w_off + Int64(64), True, self.cache_hint
                    )
                    pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                        w_ptr_b0 + w_off + Int64(64), True, self.cache_hint
                    )
                    pc0, pc1, pc2, pc3 = _ld_weight_v4_u32(
                        w_ptr_a1 + w_off + Int64(64), True, self.cache_hint
                    )
                    pd0, pd1, pd2, pd3 = _ld_weight_v4_u32(
                        w_ptr_b1 + w_off + Int64(64), True, self.cache_hint
                    )
                    self._compute_chunk_n2_sm89(
                        acc,
                        x_buf,
                        x_row_ptr,
                        pa0,
                        pa1,
                        pa2,
                        pa3,
                        pb0,
                        pb1,
                        pb2,
                        pb3,
                        pc0,
                        pc1,
                        pc2,
                        pc3,
                        pd0,
                        pd1,
                        pd2,
                        pd3,
                        _bfe_u32(s_a0, shift_hi),
                        _bfe_u32(s_b0, shift_hi),
                        _bfe_u32(s_a1, shift_hi),
                        _bfe_u32(s_b1, shift_hi),
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    k_col = tail_chunk * Int32(64) + quad * Int32(16)
                    g = tail_chunk * Int32(2) + (quad >> Int32(1))
                    w_off = Int64(k_col)
                    s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                    pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                        w_row_a0 + w_off, True, self.cache_hint
                    )
                    pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                        w_row_b0 + w_off, True, self.cache_hint
                    )
                    pc0, pc1, pc2, pc3 = _ld_weight_v4_u32(
                        w_row_a1 + w_off, True, self.cache_hint
                    )
                    pd0, pd1, pd2, pd3 = _ld_weight_v4_u32(
                        w_row_b1 + w_off, True, self.cache_hint
                    )
                    self._compute_chunk_n2_sm89(
                        acc,
                        x_buf,
                        x_row_ptr,
                        pa0,
                        pa1,
                        pa2,
                        pa3,
                        pb0,
                        pb1,
                        pb2,
                        pb3,
                        pc0,
                        pc1,
                        pc2,
                        pc3,
                        pd0,
                        pd1,
                        pd2,
                        pd3,
                        _ld_global_nc_u8(s_row_a0 + s_k_off),
                        _ld_global_nc_u8(s_row_b0 + s_k_off),
                        _ld_global_nc_u8(s_row_a1 + s_k_off),
                        _ld_global_nc_u8(s_row_b1 + s_k_off),
                        k_col,
                    )
        else:
            warp_chunk_base = split_chunk_base + warp * self.chunks_per_warp
            for step in cutlass.range(self.chunks_per_warp, unroll=1):
                chunk = warp_chunk_base + Int32(step)
                k_col = chunk * Int32(64) + quad * Int32(16)
                g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                pa0 = Uint32(0)
                pa1 = Uint32(0)
                pa2 = Uint32(0)
                pa3 = Uint32(0)
                pb0 = Uint32(0)
                pb1 = Uint32(0)
                pb2 = Uint32(0)
                pb3 = Uint32(0)
                pc0 = Uint32(0)
                pc1 = Uint32(0)
                pc2 = Uint32(0)
                pc3 = Uint32(0)
                pd0 = Uint32(0)
                pd1 = Uint32(0)
                pd2 = Uint32(0)
                pd3 = Uint32(0)
                sa0_b = Uint32(0)
                sb0_b = Uint32(0)
                sa1_b = Uint32(0)
                sb1_b = Uint32(0)
                if cutlass.const_expr(self.active_k % 64 == 0) or k_col < Int32(
                    self.active_k
                ):
                    pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                        w_row_a0 + w_off, True, self.cache_hint
                    )
                    pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                        w_row_b0 + w_off, True, self.cache_hint
                    )
                    pc0, pc1, pc2, pc3 = _ld_weight_v4_u32(
                        w_row_a1 + w_off, True, self.cache_hint
                    )
                    pd0, pd1, pd2, pd3 = _ld_weight_v4_u32(
                        w_row_b1 + w_off, True, self.cache_hint
                    )
                    s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                    sa0_b = _ld_global_nc_u8(s_row_a0 + s_k_off)
                    sb0_b = _ld_global_nc_u8(s_row_b0 + s_k_off)
                    sa1_b = _ld_global_nc_u8(s_row_a1 + s_k_off)
                    sb1_b = _ld_global_nc_u8(s_row_b1 + s_k_off)
                self._compute_chunk_n2_sm89(
                    acc,
                    x_buf,
                    x_row_ptr,
                    pa0,
                    pa1,
                    pa2,
                    pa3,
                    pb0,
                    pb1,
                    pb2,
                    pb3,
                    pc0,
                    pc1,
                    pc2,
                    pc3,
                    pd0,
                    pd1,
                    pd2,
                    pd3,
                    sa0_b,
                    sb0_b,
                    sa1_b,
                    sb1_b,
                    k_col,
                )

    @cute.jit
    def _k_step_n2(
        self,
        acc: cute.Tensor,
        x_buf: cute.Tensor,
        x_row_ptr: cute.Tensor,
        w_row_a0: Int64,
        w_row_b0: Int64,
        w_row_a1: Int64,
        w_row_b1: Int64,
        s_row_a0: Int64,
        s_row_b0: Int64,
        s_row_a1: Int64,
        s_row_b1: Int64,
        chunk: Int32,
        quad: Int32,
        linear_scales: cutlass.Constexpr[bool],
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        x_off = Int64(k_col) * Int64(2)
        pa0 = Uint32(0)
        pa1 = Uint32(0)
        pa2 = Uint32(0)
        pa3 = Uint32(0)
        pb0 = Uint32(0)
        pb1 = Uint32(0)
        pb2 = Uint32(0)
        pb3 = Uint32(0)
        pc0 = Uint32(0)
        pc1 = Uint32(0)
        pc2 = Uint32(0)
        pc3 = Uint32(0)
        pd0 = Uint32(0)
        pd1 = Uint32(0)
        pd2 = Uint32(0)
        pd3 = Uint32(0)
        sa0_byte = Uint32(0)
        sb0_byte = Uint32(0)
        sa1_byte = Uint32(0)
        sb1_byte = Uint32(0)
        if cutlass.const_expr(self.active_k % 64 == 0) or k_col < Int32(self.active_k):
            pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(w_row_a0 + w_off, self._is_sm89)
            pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(w_row_b0 + w_off, self._is_sm89)
            pc0, pc1, pc2, pc3 = _ld_weight_v4_u32(w_row_a1 + w_off, self._is_sm89)
            pd0, pd1, pd2, pd3 = _ld_weight_v4_u32(w_row_b1 + w_off, self._is_sm89)
            if cutlass.const_expr(linear_scales):
                s_k_off = Int64(g)
            else:
                s_k_off = Int64(g >> Int32(2)) * Int64(512) + Int64(g & Int32(3))
            sa0_byte = _ld_global_nc_u8(s_row_a0 + s_k_off)
            sb0_byte = _ld_global_nc_u8(s_row_b0 + s_k_off)
            sa1_byte = _ld_global_nc_u8(s_row_a1 + s_k_off)
            sb1_byte = _ld_global_nc_u8(s_row_b1 + s_k_off)
        sa0 = _ue8m0_to_scale(sa0_byte, self._is_sm89)
        sb0 = _ue8m0_to_scale(sb0_byte, self._is_sm89)
        sa1 = _ue8m0_to_scale(sa1_byte, self._is_sm89)
        sb1 = _ue8m0_to_scale(sb1_byte, self._is_sm89)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                x0 = Uint32(0)
                x1 = Uint32(0)
                x2 = Uint32(0)
                x3 = Uint32(0)
                if cutlass.const_expr(
                    self.in_features == self.active_k and self.active_k % 64 == 0
                ) or k_col < Int32(self.in_features):
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[mt] + h_off)
                x_buf[mt, 0], x_buf[mt, 1], x_buf[mt, 2], x_buf[mt, 3] = (
                    x0,
                    x1,
                    x2,
                    x3,
                )
            # N-tile 0
            wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4(
                pa0 if cutlass.const_expr(half == 0) else pa2,
                pa1 if cutlass.const_expr(half == 0) else pa3,
                sa0,
                self._is_sm89,
            )
            wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4(
                pb0 if cutlass.const_expr(half == 0) else pb2,
                pb1 if cutlass.const_expr(half == 0) else pb3,
                sb0,
                self._is_sm89,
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
                acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                    a0,
                    a1,
                    a2,
                    a3,
                )
            # N-tile 1
            wc0, wc1, wc2, wc3 = _e4m3x8_scaled_to_bf16x2x4(
                pc0 if cutlass.const_expr(half == 0) else pc2,
                pc1 if cutlass.const_expr(half == 0) else pc3,
                sa1,
                self._is_sm89,
            )
            wd0, wd1, wd2, wd3 = _e4m3x8_scaled_to_bf16x2x4(
                pd0 if cutlass.const_expr(half == 0) else pd2,
                pd1 if cutlass.const_expr(half == 0) else pd3,
                sb1,
                self._is_sm89,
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
                acc[1, mt, 0], acc[1, mt, 1], acc[1, mt, 2], acc[1, mt, 3] = (
                    a0,
                    a1,
                    a2,
                    a3,
                )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        cos_sin,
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
        x_row_bytes = x_stride_elems * Int64(2)

        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        s_kb_stride = Int64(512)
        if cutlass.const_expr(self._is_sm89):
            if s_is_linear != Int32(0):
                s_kb_stride = Int64(4)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        warp_chunk_base = split_chunk_base + warp * self.chunks_per_warp
        if cutlass.const_expr(self.n_per_cta == 8):
            x_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            x_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok_a = cutlass.min(Int32(mt * 16) + group, rows - 1)
                tok_b = cutlass.min(Int32(mt * 16 + 8) + group, rows - 1)
                x_row_ptr_a[mt] = x_base + Int64(tok_a) * x_row_bytes
                x_row_ptr_b[mt] = x_base + Int64(tok_b) * x_row_bytes
            row_w = cutlass.min(first_n + group, Int32(self.n - 1))
            w_row = w_base + Int64(row_w) * Int64(self.k)
            s_row = s_base + _f8_128x4_row_base(row_w, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row = s_base + Int64(row_w) * Int64(self.sf_k)
            self._k_loop_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                w_row,
                s_row,
                split_chunk_base,
                warp,
                quad,
                s_kb_stride,
            )
        elif cutlass.const_expr(self.n_tiles == 1):
            x_row_ptr = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                x_row_ptr[mt] = x_base + Int64(token) * x_row_bytes
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            w_row_a = w_base + Int64(row_a) * Int64(self.k)
            w_row_b = w_base + Int64(row_b) * Int64(self.k)
            s_row_a = s_base + _f8_128x4_row_base(row_a, self.k_blocks4)
            s_row_b = s_base + _f8_128x4_row_base(row_b, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row_a = s_base + Int64(row_a) * Int64(self.sf_k)
                    s_row_b = s_base + Int64(row_b) * Int64(self.sf_k)
            self._k_loop_n1(
                acc,
                x_row_ptr,
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                split_chunk_base,
                warp,
                quad,
                s_kb_stride,
            )
        else:
            x_row_ptr = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                x_row_ptr[mt] = x_base + Int64(token) * x_row_bytes
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
            row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
            w_row_a0 = w_base + Int64(row_a0) * Int64(self.k)
            w_row_b0 = w_base + Int64(row_b0) * Int64(self.k)
            w_row_a1 = w_base + Int64(row_a1) * Int64(self.k)
            w_row_b1 = w_base + Int64(row_b1) * Int64(self.k)
            x_buf = cute.make_rmem_tensor((self.max_m_tiles, 4), Uint32)
            s_row_a0 = s_base + _f8_128x4_row_base(row_a0, self.k_blocks4)
            s_row_b0 = s_base + _f8_128x4_row_base(row_b0, self.k_blocks4)
            s_row_a1 = s_base + _f8_128x4_row_base(row_a1, self.k_blocks4)
            s_row_b1 = s_base + _f8_128x4_row_base(row_b1, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row_a0 = s_base + Int64(row_a0) * Int64(self.sf_k)
                    s_row_b0 = s_base + Int64(row_b0) * Int64(self.sf_k)
                    s_row_a1 = s_base + Int64(row_a1) * Int64(self.sf_k)
                    s_row_b1 = s_base + Int64(row_b1) * Int64(self.sf_k)
                self._k_loop_n2_sm89(
                    acc,
                    x_buf,
                    x_row_ptr,
                    w_row_a0,
                    w_row_b0,
                    w_row_a1,
                    w_row_b1,
                    s_row_a0,
                    s_row_b0,
                    s_row_a1,
                    s_row_b1,
                    split_chunk_base,
                    warp,
                    quad,
                    s_kb_stride,
                )
            else:
                for step in cutlass.range_constexpr(self.chunks_per_warp):
                    self._k_step_n2(
                        acc,
                        x_buf,
                        x_row_ptr,
                        w_row_a0,
                        w_row_b0,
                        w_row_a1,
                        w_row_b1,
                        s_row_a0,
                        s_row_b0,
                        s_row_a1,
                        s_row_b1,
                        warp_chunk_base + Int32(step),
                        quad,
                        False,
                    )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout(
                (self.warps * _LANES * 4 * self.max_m_tiles * self.n_tiles,)
            )
        )
        if cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    slot_warp = (slot_idx * self.warps + warp) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[(slot_warp + e) * _LANES + lane] = acc[nt, mt, e]
            cute.arch.sync_threads()

        is_odd = (group & Int32(1)) != Int32(0)
        if cutlass.const_expr(self.split_k == 1):
            if cutlass.const_expr(self.n_per_cta == 8):
                in_rope = False
                if cutlass.const_expr(self.rope_head_dim > 0):
                    in_rope = (first_n & Int32(self.rope_head_dim - 1)) >= Int32(
                        self.nope_dim
                    )
                f0 = first_n + quad * Int32(2)
                f1 = f0 + Int32(1)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        t0 = (
                            acc[0, mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[0, mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[0, mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[0, mt, 3]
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
                        if cutlass.const_expr(self.output_is_fp32):
                            if r_lo < rows:
                                if f0 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = t0
                                if f1 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = t1
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                if r_hi < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = t2
                                    if f1 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = t3
                        else:
                            b0, b1 = self._maybe_rope_pair(
                                t0, t1, f0, r_lo, rows, in_rope, cos_sin
                            )
                            if r_lo < rows:
                                if f0 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = b0
                                if f1 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = b1
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                b2, b3 = self._maybe_rope_pair(
                                    t2, t3, f0, r_hi, rows, in_rope, cos_sin
                                )
                                if r_hi < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = b2
                                    if f1 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = b3
            else:
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            for e in cutlass.range_constexpr(4):
                                total = (
                                    acc[nt, mt, e]
                                    if cutlass.const_expr(self.warps == 1)
                                    else Float32(0.0)
                                )
                                if cutlass.const_expr(self.warps > 1):
                                    for w_i in cutlass.range_constexpr(self.warps):
                                        total = (
                                            total
                                            + partials[
                                                ((slot_idx * self.warps + w_i) * 4 + e)
                                                * _LANES
                                                + lane
                                            ]
                                        )
                                feature = (
                                    first_n + nt * 16 + group + (8 if e >= 2 else 0)
                                )
                                row = Int32(mt * 8) + quad * 2 + (e % 2)
                                if cutlass.const_expr(self.output_is_fp32):
                                    if feature < self.n and row < rows:
                                        out[
                                            Int64(row) * Int64(self.n) + Int64(feature)
                                        ] = total
                                else:
                                    bf_val = self._maybe_rope(
                                        total,
                                        feature,
                                        row,
                                        rows,
                                        is_odd,
                                        in_rope,
                                        cos_sin,
                                    )
                                    if feature < self.n and row < rows:
                                        out[
                                            Int64(row) * Int64(self.n) + Int64(feature)
                                        ] = bf_val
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
                            for w_i in cutlass.range_constexpr(self.warps):
                                wbase = (slot_idx * self.warps + w_i) * 4
                                t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                t3 = t3 + partials[(wbase + 3) * _LANES + lane]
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
                if cutlass.const_expr(self.n_per_cta == 8):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (first_n & Int32(self.rope_head_dim - 1)) >= Int32(
                            self.nope_dim
                        )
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
                            if cutlass.const_expr(self.output_is_fp32):
                                if r_lo < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = s0
                                    if f1 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = s1
                                if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                    r_hi = r_lo + Int32(8)
                                    if r_hi < rows:
                                        if f0 < Int32(self.n):
                                            out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = s2
                                        if f1 < Int32(self.n):
                                            out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = s3
                            else:
                                b0, b1 = self._maybe_rope_pair(
                                    s0, s1, f0, r_lo, rows, in_rope, cos_sin
                                )
                                if r_lo < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = b0
                                    if f1 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = b1
                                if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                    r_hi = r_lo + Int32(8)
                                    b2, b3 = self._maybe_rope_pair(
                                        s2, s3, f0, r_hi, rows, in_rope, cos_sin
                                    )
                                    if r_hi < rows:
                                        if f0 < Int32(self.n):
                                            out[
                                                Int64(r_hi) * Int64(self.n) + Int64(f0)
                                            ] = b2
                                        if f1 < Int32(self.n):
                                            out[
                                                Int64(r_hi) * Int64(self.n) + Int64(f1)
                                            ] = b3
                else:
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        in_rope = False
                        if cutlass.const_expr(self.rope_head_dim > 0):
                            in_rope = (
                                (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                            ) >= Int32(self.nope_dim)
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
                                if cutlass.const_expr(self.output_is_fp32):
                                    if f_lo < self.n:
                                        if r0 < rows:
                                            out[
                                                Int64(r0) * Int64(self.n) + Int64(f_lo)
                                            ] = s0
                                        if r1 < rows:
                                            out[
                                                Int64(r1) * Int64(self.n) + Int64(f_lo)
                                            ] = s1
                                    if f_hi < self.n:
                                        if r0 < rows:
                                            out[
                                                Int64(r0) * Int64(self.n) + Int64(f_hi)
                                            ] = s2
                                        if r1 < rows:
                                            out[
                                                Int64(r1) * Int64(self.n) + Int64(f_hi)
                                            ] = s3
                                else:
                                    b0 = self._maybe_rope(
                                        s0, f_lo, r0, rows, is_odd, in_rope, cos_sin
                                    )
                                    b1 = self._maybe_rope(
                                        s1, f_lo, r1, rows, is_odd, in_rope, cos_sin
                                    )
                                    b2 = self._maybe_rope(
                                        s2, f_hi, r0, rows, is_odd, in_rope, cos_sin
                                    )
                                    b3 = self._maybe_rope(
                                        s3, f_hi, r1, rows, is_odd, in_rope, cos_sin
                                    )
                                    if f_lo < self.n:
                                        if r0 < rows:
                                            out[
                                                Int64(r0) * Int64(self.n) + Int64(f_lo)
                                            ] = b0
                                        if r1 < rows:
                                            out[
                                                Int64(r1) * Int64(self.n) + Int64(f_lo)
                                            ] = b1
                                    if f_hi < self.n:
                                        if r0 < rows:
                                            out[
                                                Int64(r0) * Int64(self.n) + Int64(f_hi)
                                            ] = b2
                                        if r1 < rows:
                                            out[
                                                Int64(r1) * Int64(self.n) + Int64(f_hi)
                                            ] = b3
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


class MXFP8StreamKTCGemvKernel:
    """Wave-exact SM89 MXFP8 A16 BN=8 Stream-K Tensor-Core GEMV (plain & fused RoPE).

    Eliminates 114-SM wave quantization tail waves (e.g. wq_b 512=4.49x,
    wo_b 640=5.61x, shared_gu 72=0.63x) by launching exact multiples of 114 CTAs
    (114/228/456) and distributing ``n_blocks * total_chunks`` 64-K weight chunks
    evenly across all CTAs with 2-chunk-ahead prefetch.  Fully-owned tiles take a
    zero-scratch zero-atomic direct epilogue; boundary tiles reduce via L2-coherent
    128-bit vector partials and self-resetting GPU-scope flags (CUDA-graph safe).
    """

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_rows: int = 8,
        num_ctas: int = 228,
        warps: int = 4,
        rope_head_dim: int = 0,
        rope_dim: int = 64,
        sm89_dequant: str = "f32",
        cache_hint: str = "stream",
        w12d: bool = False,
        *,
        output_dtype: str = "bfloat16",
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.max_rows = int(max_rows)
        if not 1 <= self.max_rows <= MXFP8_TC_GEMV_MAX_ROWS:
            raise ValueError(
                f"MXFP8 Stream-K TC-GEMV supports 1..{MXFP8_TC_GEMV_MAX_ROWS} rows"
            )
        if self.in_features <= 0 or self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "MXFP8 Stream-K TC-GEMV requires 16-aligned in_features <= padded_k"
            )
        if sm89_dequant not in ("f32", "bit_nv", "bit"):
            raise ValueError(f"unsupported sm89_dequant {sm89_dequant!r}")
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.sm89_dequant = str(sm89_dequant)
        self.cache_hint = str(cache_hint)
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        if self.rope_head_dim != 0:
            if (
                self.rope_head_dim < 128
                or (self.rope_head_dim & (self.rope_head_dim - 1)) != 0
                or self.rope_dim != 64
            ):
                raise ValueError(
                    "MXFP8 Stream-K fused RoPE requires power-of-two head_dim >= 128 and rope_dim == 64"
                )
            if self.n <= 0 or self.n % 2 != 0:
                raise ValueError(
                    "MXFP8 Stream-K fused RoPE requires positive even n"
                )
        self.nope_dim = self.rope_head_dim - self.rope_dim
        normalized_output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
        if normalized_output_dtype == "float32" and self.rope_head_dim != 0:
            raise ValueError("MXFP8 TC-GEMV fused RoPE requires bfloat16 output")
        self.output_dtype = normalized_output_dtype
        self.output_is_fp32 = normalized_output_dtype == "float32"
        self.max_m_tiles = (self.max_rows + 15) // 16
        self._is_sm89 = target_is_pre_hopper()
        self._w12d = bool(w12d) and self._is_sm89
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        self.active_k = mxfp8_tc_gemv_active_k(self.in_features, self.k)
        self.use_paired_u32 = (
            self._w12d
            and self.in_features == self.active_k
            and self.active_k % 128 == 0
        )
        (
            self.n_blocks,
            self.total_chunks,
            self.eff_ctas,
            self.q,
            self.r,
            self.max_contrib,
        ) = _mxfp8_streamk_geometry(self.n, self.active_k, int(num_ctas))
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
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            s_is_linear,
            None,
        ).launch(
            grid=(self.eff_ctas, 1, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def launch_rope(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        cos_sin: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            s_is_linear,
            cute.make_tensor(cos_sin, cute.make_layout((Int64(1) << Int64(30),))),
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
    def _maybe_rope_pair(
        self,
        even_total: Float32,
        odd_total: Float32,
        f_even: Int32,
        row: Int32,
        rows: Int32,
        in_rope,
        cos_sin,
    ):
        bf_e = even_total.to(BFloat16)
        bf_o = odd_total.to(BFloat16)
        if cutlass.const_expr(self.rope_head_dim > 0):
            if in_rope:
                e_f = Float32(bf_e)
                o_f = Float32(bf_o)
                pair_idx = (
                    (f_even & Int32(self.rope_head_dim - 1)) - Int32(self.nope_dim)
                ) >> Int32(1)
                r_safe = cutlass.min(row, rows - 1)
                c = Float32(cos_sin[Int64(r_safe) * Int64(64) + Int64(pair_idx)])
                s = Float32(
                    cos_sin[Int64(r_safe) * Int64(64) + Int64(32) + Int64(pair_idx)]
                )
                bf_e = (e_f * c - o_f * s).to(BFloat16)
                bf_o = (e_f * s + o_f * c).to(BFloat16)
        return bf_e, bf_o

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
        g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        p0 = Uint32(0)
        p1 = Uint32(0)
        p2 = Uint32(0)
        p3 = Uint32(0)
        s_byte = Uint32(0)
        if cutlass.const_expr(
            self.in_features == self.active_k and self.active_k % 64 == 0
        ) or k_col < Int32(self.in_features):
            p0, p1, p2, p3 = _ld_weight_v4_u32(
                w_row + w_off, self._is_sm89, self.cache_hint
            )
            s_k_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
            s_byte = _ld_global_nc_u8(s_row + s_k_off)
        return p0, p1, p2, p3, s_byte

    @cute.jit
    def _compute_chunk_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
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
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            p_lo = p0 if cutlass.const_expr(half == 0) else p2
            p_hi = p1 if cutlass.const_expr(half == 0) else p3
            if cutlass.const_expr(self.max_m_tiles == 1):
                xa0 = Uint32(0)
                xa1 = Uint32(0)
                xa2 = Uint32(0)
                xa3 = Uint32(0)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                if cutlass.const_expr(
                    self.in_features == self.active_k and self.active_k % 64 == 0
                ) or k_col < Int32(self.in_features):
                    xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[0] + h_off)
                    if cutlass.const_expr(self.max_rows > 8):
                        xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(
                            x_row_ptr_b[0] + h_off
                        )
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
                    xa0 = Uint32(0)
                    xa1 = Uint32(0)
                    xa2 = Uint32(0)
                    xa3 = Uint32(0)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if cutlass.const_expr(
                        self.in_features == self.active_k and self.active_k % 64 == 0
                    ) or k_col < Int32(self.in_features):
                        xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(
                            x_row_ptr_a[mt] + h_off
                        )
                        if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                            xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(
                                x_row_ptr_b[mt] + h_off
                            )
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
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        cos_sin,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cid_raw, _, _ = cute.arch.block_idx()
        cid = Int32(cid_raw)
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_row_bytes = x_stride_elems * Int64(2)

        x_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        x_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            tok_a = cutlass.min(Int32(mt * 16) + group, rows - 1)
            tok_b = cutlass.min(Int32(mt * 16 + 8) + group, rows - 1)
            x_row_ptr_a[mt] = x_base + Int64(tok_a) * x_row_bytes
            x_row_ptr_b[mt] = x_base + Int64(tok_b) * x_row_bytes

        s_kb_stride = Int64(512)
        if s_is_linear != Int32(0):
            s_kb_stride = Int64(4)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        w_cur = cute.make_rmem_tensor((4,), Uint32)
        w_nxt = cute.make_rmem_tensor((4,), Uint32)
        s_cur = cute.make_rmem_tensor((1,), Uint32)
        s_nxt = cute.make_rmem_tensor((1,), Uint32)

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

        cur_idx = start_idx
        while cur_idx < end_idx:
            tile = cur_idx // Int32(self.total_chunks)
            tile_base = tile * Int32(self.total_chunks)
            tile_end = tile_base + Int32(self.total_chunks)
            seg_end = cutlass.min(end_idx, tile_end)
            c_start = cur_idx - tile_base
            c_end = seg_end - tile_base

            first_n = tile * Int32(8)
            row_w = cutlass.min(first_n + group, Int32(self.n - 1))
            w_row = w_base + Int64(row_w) * Int64(self.k)
            s_row = s_base + _f8_128x4_row_base(row_w, self.k_blocks4)
            if s_is_linear != Int32(0):
                s_row = s_base + Int64(row_w) * Int64(self.sf_k)

            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[mt, e] = Float32(0.0)

            if cutlass.const_expr(self.use_paired_u32):
                # Wave 12D: paired 128-K SSA pipeline using 4-byte u32 scale loads
                # (2x fewer scale loads, zero rmem copy-backs) over [c_start, c_end).
                shift_lo = (quad >> Int32(1)) << Int32(3)
                shift_hi = shift_lo + Int32(16)
                quad_off = quad * Int32(16)
                rem_start = c_start + (c_start & Int32(1))
                num_pairs = (c_end - rem_start) >> Int32(1)
                pair_base = rem_start >> Int32(1)
                p_idx = warp
                if p_idx < num_pairs:
                    kb = pair_base + p_idx
                    k_col0 = kb * Int32(128) + quad_off
                    c0, c1, c2, c3 = _ld_weight_v4_u32(
                        w_row + Int64(k_col0), True, self.cache_hint
                    )
                    cs = _ld_scale_nc_u32(s_row + Int64(kb) * s_kb_stride)
                    nxt_p = p_idx + Int32(self.warps)
                    while nxt_p < num_pairs:
                        o0, o1, o2, o3 = _ld_weight_v4_u32(
                            w_row + Int64(k_col0) + Int64(64), True, self.cache_hint
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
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
                            w_row + Int64(nk_col0), True, self.cache_hint
                        )
                        cs = _ld_scale_nc_u32(s_row + Int64(n_kb) * s_kb_stride)
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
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
                        w_row + Int64(k_col0) + Int64(64), True, self.cache_hint
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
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
                    w_cur[0], w_cur[1], w_cur[2], w_cur[3] = p0, p1, p2, p3
                    s_cur[0] = sb
                    c1 = c + Int32(self.warps)
                    if c1 < c_end:
                        n0, n1, n2, n3, nsb = self._load_chunk_n8(
                            w_row, s_row, c1, quad, s_kb_stride
                        )
                        w_nxt[0], w_nxt[1], w_nxt[2], w_nxt[3] = n0, n1, n2, n3
                        s_nxt[0] = nsb
                        c2 = c1 + Int32(self.warps)
                        while c2 < c_end:
                            f0, f1, f2, f3, fsb = self._load_chunk_n8(
                                w_row, s_row, c2, quad, s_kb_stride
                            )
                            self._compute_chunk_n8(
                                acc,
                                x_row_ptr_a,
                                x_row_ptr_b,
                                w_cur[0],
                                w_cur[1],
                                w_cur[2],
                                w_cur[3],
                                s_cur[0],
                                c * Int32(64) + quad * Int32(16),
                            )
                            w_cur[0], w_cur[1], w_cur[2], w_cur[3] = (
                                w_nxt[0],
                                w_nxt[1],
                                w_nxt[2],
                                w_nxt[3],
                            )
                            s_cur[0] = s_nxt[0]
                            w_nxt[0], w_nxt[1], w_nxt[2], w_nxt[3] = f0, f1, f2, f3
                            s_nxt[0] = fsb
                            c = c1
                            c1 = c2
                            c2 = c2 + Int32(self.warps)
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            w_cur[0],
                            w_cur[1],
                            w_cur[2],
                            w_cur[3],
                            s_cur[0],
                            c * Int32(64) + quad * Int32(16),
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            w_nxt[0],
                            w_nxt[1],
                            w_nxt[2],
                            w_nxt[3],
                            s_nxt[0],
                            c1 * Int32(64) + quad * Int32(16),
                        )
                    else:
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            w_cur[0],
                            w_cur[1],
                            w_cur[2],
                            w_cur[3],
                            s_cur[0],
                            c * Int32(64) + quad * Int32(16),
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
            in_rope = False
            if cutlass.const_expr(self.rope_head_dim > 0):
                in_rope = (first_n & Int32(self.rope_head_dim - 1)) >= Int32(
                    self.nope_dim
                )
            f0 = first_n + quad * Int32(2)
            f1 = f0 + Int32(1)

            if cutlass.const_expr(self.max_contrib == 1):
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
                        if cutlass.const_expr(self.output_is_fp32):
                            if r_lo < rows:
                                if f0 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = t0
                                if f1 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = t1
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                if r_hi < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = t2
                                    if f1 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = t3
                        else:
                            b0, b1 = self._maybe_rope_pair(
                                t0, t1, f0, r_lo, rows, in_rope, cos_sin
                            )
                            if r_lo < rows:
                                if f0 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = b0
                                if f1 < Int32(self.n):
                                    out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = b1
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                b2, b3 = self._maybe_rope_pair(
                                    t2, t3, f0, r_hi, rows, in_rope, cos_sin
                                )
                                if r_hi < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = b2
                                    if f1 < Int32(self.n):
                                        out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = b3
            else:
                if contrib == Int32(1):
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
                            if cutlass.const_expr(self.output_is_fp32):
                                if r_lo < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = t0
                                    if f1 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = t1
                                if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                    r_hi = r_lo + Int32(8)
                                    if r_hi < rows:
                                        if f0 < Int32(self.n):
                                            out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = t2
                                        if f1 < Int32(self.n):
                                            out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = t3
                            else:
                                b0, b1 = self._maybe_rope_pair(
                                    t0, t1, f0, r_lo, rows, in_rope, cos_sin
                                )
                                if r_lo < rows:
                                    if f0 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = b0
                                    if f1 < Int32(self.n):
                                        out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = b1
                                if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                    r_hi = r_lo + Int32(8)
                                    b2, b3 = self._maybe_rope_pair(
                                        t2, t3, f0, r_hi, rows, in_rope, cos_sin
                                    )
                                    if r_hi < rows:
                                        if f0 < Int32(self.n):
                                            out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = b2
                                        if f1 < Int32(self.n):
                                            out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = b3
                else:
                    slot = cid - first_cta
                    sbase = (
                        Int64(tile) * Int64(self.max_contrib) + Int64(slot)
                    ) * Int64(tile_elems)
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
                                if cutlass.const_expr(self.output_is_fp32):
                                    if r_lo < rows:
                                        if f0 < Int32(self.n):
                                            out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = s0
                                        if f1 < Int32(self.n):
                                            out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = s1
                                    if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                        r_hi = r_lo + Int32(8)
                                        if r_hi < rows:
                                            if f0 < Int32(self.n):
                                                out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = s2
                                            if f1 < Int32(self.n):
                                                out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = s3
                                else:
                                    b0, b1 = self._maybe_rope_pair(
                                        s0, s1, f0, r_lo, rows, in_rope, cos_sin
                                    )
                                    if r_lo < rows:
                                        if f0 < Int32(self.n):
                                            out[Int64(r_lo) * Int64(self.n) + Int64(f0)] = b0
                                        if f1 < Int32(self.n):
                                            out[Int64(r_lo) * Int64(self.n) + Int64(f1)] = b1
                                    if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                        r_hi = r_lo + Int32(8)
                                        b2, b3 = self._maybe_rope_pair(
                                            s2, s3, f0, r_hi, rows, in_rope, cos_sin
                                        )
                                        if r_hi < rows:
                                            if f0 < Int32(self.n):
                                                out[Int64(r_hi) * Int64(self.n) + Int64(f0)] = b2
                                            if f1 < Int32(self.n):
                                                out[Int64(r_hi) * Int64(self.n) + Int64(f1)] = b3
                        cute.arch.sync_threads()
                        if Int32(tid) == 0:
                            _st_global_release_u32(flag_addr, Uint32(0))

            if seg_end < end_idx:
                cute.arch.sync_threads()
            cur_idx = seg_end



@program_cache
def _compile_sm89_mxfp8_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w11a: bool = False,
    output_dtype: str = "bfloat16",
):
    n_per_cta = int(n_per_cta)
    compiled_max_rows = ((int(max_rows) + 7) // 8) * 8
    max_m_tiles = (
        (compiled_max_rows + 15) // 16
        if n_per_cta == 8
        else (compiled_max_rows + 7) // 8
    )
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w11a_flag = bool(w11a)
    output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
    output_is_fp32 = output_dtype == "float32"
    ct_out = Float32 if output_is_fp32 else BFloat16
    out_align = 4 if output_is_fp32 else 16
    expected_torch_out = torch.float32 if output_is_fp32 else torch.bfloat16
    kernel = SM89MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        max_rows=compiled_max_rows,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w11a=w11a_flag,
        output_dtype=output_dtype,
    )
    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        compiled_max_rows, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        compiled_max_rows, n, split_k, n_per_cta
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        compiled_max_rows,
        int(split_k),
        eff_warps,
        n_per_cta,
        sm89_dequant,
        cache_hint,
        w11a_flag,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(ct_out, 16, cute.AddressSpace.gmem, assumed_align=out_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    spec = (
        KernelCompileSpec.from_key("gemm.blockscaled.mxfp8_tc_gemv_sm89", 14, key)
        if not output_is_fp32
        else KernelCompileSpec.from_key(
            "gemm.blockscaled.mxfp8_tc_gemv_sm89_fp32", 1, key
        )
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            Int32(0),
            current_cuda_stream(),
            compile_spec=spec,
        )

    def run(
        source,
        values,
        scale_bytes,
        output,
        scratch,
        flags,
        stream,
        *,
        linear_scales=None,
    ):
        _validate_mxfp8_tc_gemv_output(
            source=source,
            output=output,
            n=n,
            max_rows=compiled_max_rows,
            expected_dtype=expected_torch_out,
            required_align=4 if output_is_fp32 else 2,
            label="MXFP8 TC-GEMV",
        )
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1:
            if scratch is None:
                scratch = torch.empty(
                    required_workspace, dtype=torch.uint8, device=source.device
                )
            if flags is None:
                scratch_u8 = scratch.view(torch.uint8).reshape(-1)
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        f"MXFP8 TC-GEMV workspace requires {required_workspace} bytes, got {scratch_u8.numel()}"
                    )
                flags = scratch_u8[
                    partials_bytes : partials_bytes + flags_bytes
                ].view(torch.uint32)
                zero_u32_async(flags, cu_stream)
            sc_ptr = make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            fl_ptr = make_ptr(
                Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        else:
            sc_ptr = make_ptr(
                Float32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
            fl_ptr = make_ptr(
                Uint32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        is_linear = (
            (scale_bytes.ndim == 3) if linear_scales is None else bool(linear_scales)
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
                make_ptr(
                    ct_out,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=out_align,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                Int32(1 if is_linear else 0),
                cu_stream,
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)


@program_cache
def _compile_sm89_mxfp8_tc_gemv_rope_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    head_dim: int = 512,
    rope_dim: int = 64,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w11a: bool = False,
):
    n_per_cta = int(n_per_cta)
    compiled_max_rows = ((int(max_rows) + 7) // 8) * 8
    max_m_tiles = (
        (compiled_max_rows + 15) // 16
        if n_per_cta == 8
        else (compiled_max_rows + 7) // 8
    )
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    head_dim = int(head_dim)
    rope_dim = int(rope_dim)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w11a_flag = bool(w11a)
    kernel = SM89MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        rope_head_dim=head_dim,
        rope_dim=rope_dim,
        max_rows=compiled_max_rows,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w11a=w11a_flag,
    )
    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        compiled_max_rows, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        compiled_max_rows, n, split_k, n_per_cta
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        compiled_max_rows,
        int(split_k),
        eff_warps,
        n_per_cta,
        head_dim,
        rope_dim,
        sm89_dequant,
        cache_hint,
        w11a_flag,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel.launch_rope,
            *fake,
            Int32(1),
            Int64(in_features),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_tc_gemv_rope_sm89", 10, key
            ),
        )

    def run(
        source,
        values,
        scale_bytes,
        output,
        cos_sin,
        scratch,
        flags,
        stream,
        *,
        linear_scales=None,
    ):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1:
            if scratch is None:
                scratch = torch.empty(
                    required_workspace, dtype=torch.uint8, device=source.device
                )
            if flags is None:
                scratch_u8 = scratch.view(torch.uint8).reshape(-1)
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        f"MXFP8 TC-GEMV RoPE workspace requires {required_workspace} bytes, got {scratch_u8.numel()}"
                    )
                flags = scratch_u8[
                    partials_bytes : partials_bytes + flags_bytes
                ].view(torch.uint32)
                zero_u32_async(flags, cu_stream)
            sc_ptr = make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            fl_ptr = make_ptr(
                Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        else:
            sc_ptr = make_ptr(
                Float32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
            fl_ptr = make_ptr(
                Uint32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        is_linear = (
            (scale_bytes.ndim == 3) if linear_scales is None else bool(linear_scales)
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
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    cos_sin.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                Int32(1 if is_linear else 0),
                cu_stream,
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)


@program_cache
def _compile_mxfp8_streamk_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    num_ctas: int = 228,
    warps: int = 4,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool = False,
    output_dtype: str = "bfloat16",
):
    """Compile one wave-exact SM89 MXFP8StreamKTCGemvKernel (BN=8)."""
    compiled_max_rows = (
        8 if int(max_rows) <= 8 else (((int(max_rows) + 15) // 16) * 16)
    )
    num_ctas = int(num_ctas)
    warps = max(1, min(int(warps), 8))
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w12d_flag = bool(w12d)
    output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
    output_is_fp32 = output_dtype == "float32"
    ct_out = Float32 if output_is_fp32 else BFloat16
    out_align = 4 if output_is_fp32 else 16
    expected_torch_out = torch.float32 if output_is_fp32 else torch.bfloat16
    kernel = MXFP8StreamKTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_rows=compiled_max_rows,
        num_ctas=num_ctas,
        warps=warps,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
        output_dtype=output_dtype,
    )
    needs_bufs = kernel.max_contrib > 1
    n_blocks = (int(n) + 7) // 8
    m_tiles = (compiled_max_rows + 15) // 16
    partials_bytes = (
        align_up(n_blocks * kernel.max_contrib * m_tiles * 128 * 4, SCRATCH_ALIGN_BYTES)
        if needs_bufs
        else 0
    )
    flags_bytes = (n_blocks * 4) if needs_bufs else 0
    workspace_bytes = (
        partials_bytes + align_up(flags_bytes, SCRATCH_ALIGN_BYTES)
        if needs_bufs
        else 0
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        compiled_max_rows,
        num_ctas,
        warps,
        sm89_dequant,
        cache_hint,
        w12d_flag,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(ct_out, 16, cute.AddressSpace.gmem, assumed_align=out_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    spec = (
        KernelCompileSpec.from_key("gemm.blockscaled.mxfp8_streamk_tc_gemv", 3, key)
        if not output_is_fp32
        else KernelCompileSpec.from_key(
            "gemm.blockscaled.mxfp8_streamk_tc_gemv_fp32", 1, key
        )
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            Int32(0),
            current_cuda_stream(),
            compile_spec=spec,
        )

    def run(
        source,
        values,
        scale_bytes,
        output,
        scratch=None,
        flags=None,
        stream=None,
        *,
        linear_scales=None,
    ):
        _validate_mxfp8_tc_gemv_output(
            source=source,
            output=output,
            n=n,
            max_rows=compiled_max_rows,
            expected_dtype=expected_torch_out,
            required_align=4 if output_is_fp32 else 2,
            label="MXFP8 Stream-K TC-GEMV",
        )
        cu_stream = cuda_stream_from_int_or_current(stream)
        if needs_bufs:
            if scratch is None:
                scratch = torch.empty(
                    workspace_bytes, dtype=torch.uint8, device=source.device
                )
            if flags is None:
                scratch_u8 = scratch.view(torch.uint8).reshape(-1)
                if scratch_u8.numel() < workspace_bytes:
                    raise ValueError(
                        f"MXFP8 Stream-K TC-GEMV workspace requires {workspace_bytes} bytes, got {scratch_u8.numel()}"
                    )
                flags = scratch_u8[
                    partials_bytes : partials_bytes + flags_bytes
                ].view(torch.uint32)
                zero_u32_async(flags, cu_stream)
            sc_ptr = make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            fl_ptr = make_ptr(
                Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        else:
            sc_ptr = make_ptr(
                Float32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
            fl_ptr = make_ptr(
                Uint32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        is_linear = (
            (scale_bytes.ndim == 3) if linear_scales is None else bool(linear_scales)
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
                make_ptr(
                    ct_out,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=out_align,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                Int32(1 if is_linear else 0),
                cu_stream,
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)


def compile_mxfp8_streamk_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    num_ctas: int = 228,
    warps: int = 4,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool | None = None,
    output_dtype: str | torch.dtype = "bfloat16",
):
    output_dtype = _normalize_mxfp8_output_dtype(output_dtype)
    is_sm89 = target_is_pre_hopper()
    w12d_flag = (
        (sm89_w12d_gemv_enabled() and is_sm89)
        if w12d is None
        else (bool(w12d) and is_sm89)
    )
    return _compile_mxfp8_streamk_tc_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        num_ctas=num_ctas,
        warps=warps,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
        output_dtype=output_dtype,
    )


compile_mxfp8_streamk_tc_gemv.cache_clear = (
    _compile_mxfp8_streamk_tc_gemv_cached.cache_clear
)
compile_mxfp8_streamk_tc_gemv.cache_info = (
    _compile_mxfp8_streamk_tc_gemv_cached.cache_info
)


@program_cache
def _compile_mxfp8_streamk_tc_gemv_rope_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    num_ctas: int = 228,
    warps: int = 4,
    head_dim: int = 512,
    rope_dim: int = 64,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool = False,
):
    """Compile one wave-exact fused-RoPE SM89 MXFP8StreamKTCGemvKernel (BN=8)."""
    compiled_max_rows = (
        8 if int(max_rows) <= 8 else (((int(max_rows) + 15) // 16) * 16)
    )
    num_ctas = int(num_ctas)
    warps = max(1, min(int(warps), 8))
    head_dim = int(head_dim)
    rope_dim = int(rope_dim)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w12d_flag = bool(w12d)
    kernel = MXFP8StreamKTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_rows=compiled_max_rows,
        num_ctas=num_ctas,
        warps=warps,
        rope_head_dim=head_dim,
        rope_dim=rope_dim,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
    )
    needs_bufs = kernel.max_contrib > 1
    n_blocks = (int(n) + 7) // 8
    m_tiles = (compiled_max_rows + 15) // 16
    partials_bytes = (
        align_up(n_blocks * kernel.max_contrib * m_tiles * 128 * 4, SCRATCH_ALIGN_BYTES)
        if needs_bufs
        else 0
    )
    flags_bytes = (n_blocks * 4) if needs_bufs else 0
    workspace_bytes = (
        partials_bytes + align_up(flags_bytes, SCRATCH_ALIGN_BYTES)
        if needs_bufs
        else 0
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        compiled_max_rows,
        num_ctas,
        warps,
        head_dim,
        rope_dim,
        sm89_dequant,
        cache_hint,
        w12d_flag,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel.launch_rope,
            *fake,
            Int32(1),
            Int64(in_features),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_streamk_tc_gemv_rope", 3, key
            ),
        )

    def run(
        source,
        values,
        scale_bytes,
        output,
        cos_sin,
        scratch=None,
        flags=None,
        stream=None,
        *,
        linear_scales=None,
    ):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if needs_bufs:
            if scratch is None:
                scratch = torch.empty(
                    workspace_bytes, dtype=torch.uint8, device=source.device
                )
            if flags is None:
                scratch_u8 = scratch.view(torch.uint8).reshape(-1)
                if scratch_u8.numel() < workspace_bytes:
                    raise ValueError(
                        f"MXFP8 Stream-K TC-GEMV RoPE workspace requires {workspace_bytes} bytes, got {scratch_u8.numel()}"
                    )
                flags = scratch_u8[
                    partials_bytes : partials_bytes + flags_bytes
                ].view(torch.uint32)
                zero_u32_async(flags, cu_stream)
            sc_ptr = make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            fl_ptr = make_ptr(
                Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        else:
            sc_ptr = make_ptr(
                Float32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
            fl_ptr = make_ptr(
                Uint32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        is_linear = (
            (scale_bytes.ndim == 3) if linear_scales is None else bool(linear_scales)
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
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    cos_sin.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                Int32(1 if is_linear else 0),
                cu_stream,
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)


def compile_mxfp8_streamk_tc_gemv_rope(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    num_ctas: int = 228,
    warps: int = 4,
    head_dim: int = 512,
    rope_dim: int = 64,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool | None = None,
):
    is_sm89 = target_is_pre_hopper()
    w12d_flag = (
        (sm89_w12d_gemv_enabled() and is_sm89)
        if w12d is None
        else (bool(w12d) and is_sm89)
    )
    return _compile_mxfp8_streamk_tc_gemv_rope_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        num_ctas=num_ctas,
        warps=warps,
        head_dim=head_dim,
        rope_dim=rope_dim,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
    )


compile_mxfp8_streamk_tc_gemv_rope.cache_clear = (
    _compile_mxfp8_streamk_tc_gemv_rope_cached.cache_clear
)
compile_mxfp8_streamk_tc_gemv_rope.cache_info = (
    _compile_mxfp8_streamk_tc_gemv_rope_cached.cache_info
)
