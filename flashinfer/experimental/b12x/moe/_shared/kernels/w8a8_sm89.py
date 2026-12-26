"""SM89 (Ada) W8A8 MXFP8 routed-expert MoE kernels (decode/verify + prefill).

Consumes source-native ``PreparedW8A8MXFP8Weights`` directly with ZERO weight
repacking and ZERO extra VRAM copies:

* Weights: byte-exact checkpoint E4M3 codes ``w13 [E, w13_rows, H]`` and
  ``w2 [E, H, I]`` (contiguous uint8 / float8_e4m3fn, one byte per element).
* Scales: canonical ``F8_128x4`` swizzled UE8M0 K/32 block scales produced by
  ``prepare_w8a8_mxfp8_weights`` (supports both unified ``[E, pad128(2I), pad4(H/32)]``
  and split up/gate ``[2, E, pad128(I), pad4(H/32)]`` FC1 scale layouts, plus
  ``[E, pad128(H), pad4(I/32)]`` FC2 scale layout).
* Runtime scales: per-expert ``w13_alpha`` / ``w2_alpha`` combined with
  ``a1_gscale`` / ``a2_gscale`` so both unit-scale MXFP8 checkpoints and
  calibrated non-unit activation scales match ``moe_reference_w8a8_mx`` exactly.

Two regimes share the exact same weight/scale contract:

* **Decode / verify** (``num_tokens <= B12X_SM89_W8A8_PREFILL_THRESHOLD``,
  default 96): swap-AB ``group_m = 8`` kernels with 128B-coalesced warp-private
  ``cp.async.cg`` (8 threads x 16B = 1 full 128B cache line, zero DRAM overfetch,
  zero ``sync_threads()`` in the K-loop) + ``ldmatrix.m8n8x4.b16`` + unlocked
  Ada ``mma.m16n8k32.f32.e4m3``, inter-CTA ``k_split`` for small-M SM saturation,
  dual-prologue FC2 for ``k_tiles == 2`` (adaptive ``BN in {64, 128}``), and
  fused arrival-counted deterministic ascending-slot TopKReduce.
* **Prefill** (``num_tokens > B12X_SM89_W8A8_PREFILL_THRESHOLD``): normal-AB
  tiled grouped GEMM (``BM in {64, 128}, BN_inter = 64 [up+gate = 128], BK = 128``
  FC1 and ``BM = 64, BN = 128`` / ``BM = 128, BN = 64`` FC2, both 2 CTAs/SM with
  zero register spills) with 2/3-stage ``cp.async`` + 8-bank XOR swizzle +
  ``ldmatrix.m8n8x4.b16`` + unlocked Ada ``mma.m16n8k32.f32.e4m3``, dual-prologue
  FC2 for ``k_tiles == 2``, fused register-only SwiGLU/ReLU2 + MXFP8 requant with
  16-byte coalesced intermediate stores, and fused L2-hot FP32->BF16/FP16 cast.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import MappingProxyType

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x2_to_f16x2_pair,
    pow2_ceil_ue8m0,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import f16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.mxfp8_sidecars import validate_mxfp8_sidecars
from b12x.moe._shared.kernels.activations import (
    is_gated_moe_activation,
    normalize_moe_activation,
)
from b12x.moe._shared.kernels.w4a8_sm89 import (
    _align_up,
    _input_scale_mma_bytes,
    _apply_activation_scalar,
    _atomic_add_f32_global,
    _atomic_add_gpu_u32,
    _compile_cast_f32_out,
    _compile_route_group,
    _compile_topk_reduce,
    _cp_async_ca_4,
    _cp_async_cg_16,
    _cp_async_commit_group,
    _cp_async_wait_group,
    _cute_out_type,
    _cvt_a_f16,
    _cvt_b_f16,
    _cvt_f32x2_to_e4m3x2,
    _div_topk,
    _fence_acq_rel_gpu,
    _ffma,
    _fmul_rn,
    _ld_global_cg_f32,
    _ld_global_cg_v4_f32,
    _ld_nc_u32,
    _ld_nc_v2,
    _ld_shared_f32,
    _ld_shared_u32,
    _ld_shared_v4_u32,
    _mma_m16n8k32_f32_e4m3,
    _pack_bf16x2,
    _pack_f16x2,
    _shfl_idx,
    _shfl_xor_f32,
    _sm89_meta_cols,
    _st_global_cg_f32,
    _st_global_cg_v4_f32,
    _st_global_u32,
    _st_shared_f32,
    _st_shared_u32,
    _st_shared_v4_u32,
    _st_u8,
    _ue8m0_to_inv_f32_exact,
    sm89_max_groups,
)

# ---------------------------------------------------------------------------
# Environment Knobs & Regime Selection
# ---------------------------------------------------------------------------

SM89_W8A8_MMA_ENV = "B12X_SM89_W8A8_MMA"
SM89_W8A8_PREFILL_MMA_ENV = "B12X_SM89_W8A8_PREFILL_MMA"
SM89_W8A8_PREFILL_THRESHOLD_ENV = "B12X_SM89_W8A8_PREFILL_THRESHOLD"
SM89_W8A8_PREFILL_BM_ENV = "B12X_SM89_W8A8_PREFILL_BM"
SM89_W8A8_PREFILL_FC2_BN_ENV = "B12X_SM89_W8A8_PREFILL_FC2_BN"
SM89_W8A8_PREFILL_STAGES_ENV = "B12X_SM89_W8A8_PREFILL_STAGES"
SM89_W8A8_DECODE_FC1_KSPLIT_ENV = "B12X_SM89_W8A8_DECODE_FC1_KSPLIT"
SM89_W8A8_DECODE_FC2_BN_ENV = "B12X_SM89_W8A8_DECODE_FC2_BN"
SM89_W8A8_DECODE_STAGES_ENV = "B12X_SM89_W8A8_DECODE_STAGES"
SM89_W8A8_DECODE_FUSED_REDUCE_ENV = "B12X_SM89_W8A8_DECODE_FUSED_REDUCE"
SM89_W8A8_PREFILL_FUSED_CAST_ENV = "B12X_SM89_W8A8_PREFILL_FUSED_CAST"
SM89_W8A8_WEIGHT_EVICT_FIRST_ENV = "B12X_SM89_W8A8_WEIGHT_EVICT_FIRST"

_DEFAULT_PREFILL_THRESHOLD = 96
_DEFAULT_PREFILL_BM128_MIN_RPE = 48
_DECODE_GROUP_M = 8
_MMA_MODES = ("fp8", "f16")
_ALIGN = 16


def sm89_w8a8_env_cache_key() -> tuple[str | None, ...]:
    return (
        os.environ.get(SM89_W8A8_MMA_ENV),
        os.environ.get(SM89_W8A8_PREFILL_MMA_ENV),
        os.environ.get(SM89_W8A8_PREFILL_THRESHOLD_ENV, ""),
        os.environ.get(SM89_W8A8_PREFILL_BM_ENV, ""),
        os.environ.get(SM89_W8A8_PREFILL_FC2_BN_ENV, ""),
        os.environ.get(SM89_W8A8_PREFILL_STAGES_ENV, ""),
        os.environ.get(SM89_W8A8_DECODE_FC1_KSPLIT_ENV, ""),
        os.environ.get(SM89_W8A8_DECODE_FC2_BN_ENV, ""),
        os.environ.get(SM89_W8A8_DECODE_STAGES_ENV, ""),
        os.environ.get(SM89_W8A8_DECODE_FUSED_REDUCE_ENV, ""),
        os.environ.get(SM89_W8A8_PREFILL_FUSED_CAST_ENV, ""),
        os.environ.get(SM89_W8A8_WEIGHT_EVICT_FIRST_ENV, ""),
    )


def sm89_w8a8_decode_mma_mode() -> str:
    raw = os.environ.get(SM89_W8A8_MMA_ENV, "fp8").strip().lower()
    if raw not in _MMA_MODES:
        raise ValueError(f"{SM89_W8A8_MMA_ENV} must be one of {_MMA_MODES}, got {raw!r}")
    return raw


def sm89_w8a8_prefill_mma_mode() -> str:
    raw = os.environ.get(SM89_W8A8_PREFILL_MMA_ENV, "fp8").strip().lower()
    if raw not in _MMA_MODES:
        raise ValueError(
            f"{SM89_W8A8_PREFILL_MMA_ENV} must be one of {_MMA_MODES}, got {raw!r}"
        )
    return raw


def sm89_w8a8_prefill_threshold() -> int:
    raw = os.environ.get(
        SM89_W8A8_PREFILL_THRESHOLD_ENV, str(_DEFAULT_PREFILL_THRESHOLD)
    ).strip()
    val = int(raw) if raw else _DEFAULT_PREFILL_THRESHOLD
    if val < 0:
        raise ValueError(f"{SM89_W8A8_PREFILL_THRESHOLD_ENV} must be >= 0, got {val}")
    return val


def sm89_w8a8_use_prefill(num_tokens: int) -> bool:
    return int(num_tokens) > sm89_w8a8_prefill_threshold()


def sm89_w8a8_prefill_bm(
    num_tokens: int, *, num_topk: int, num_experts: int
) -> int:
    raw = os.environ.get(SM89_W8A8_PREFILL_BM_ENV, "auto").strip().lower()
    if raw in ("64", "128"):
        return int(raw)
    if raw not in ("", "auto"):
        raise ValueError(
            f"{SM89_W8A8_PREFILL_BM_ENV} must be 'auto', '64', or '128', got {raw!r}"
        )
    rpe = (int(num_tokens) * int(num_topk)) / max(1, int(num_experts))
    return 128 if rpe >= _DEFAULT_PREFILL_BM128_MIN_RPE else 64


def sm89_w8a8_prefill_fc2_bn(bm: int) -> int:
    raw = os.environ.get(SM89_W8A8_PREFILL_FC2_BN_ENV, "auto").strip().lower()
    if raw in ("64", "128"):
        return int(raw)
    if raw not in ("", "auto"):
        raise ValueError(
            f"{SM89_W8A8_PREFILL_FC2_BN_ENV} must be 'auto', '64', or '128', got {raw!r}"
        )
    # BM=128 + BN=64 fits 2 stages in 50,176 B (2 CTAs/SM, 32 acc regs, single-pass sOut[128, 68])!
    return 64 if int(bm) == 128 else 128


def sm89_w8a8_prefill_stages_override() -> int | None:
    raw = os.environ.get(SM89_W8A8_PREFILL_STAGES_ENV, "").strip().lower()
    if raw in ("", "auto"):
        return None
    val = int(raw)
    if val not in (2, 3):
        raise ValueError(f"{SM89_W8A8_PREFILL_STAGES_ENV} must be 2 or 3, got {raw!r}")
    return val


def sm89_w8a8_weight_evict_first() -> bool:
    raw = os.environ.get(SM89_W8A8_WEIGHT_EVICT_FIRST_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def sm89_w8a8_decode_fused_reduce_enabled() -> bool:
    raw = os.environ.get(SM89_W8A8_DECODE_FUSED_REDUCE_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def sm89_w8a8_prefill_fused_cast_enabled() -> bool:
    raw = os.environ.get(SM89_W8A8_PREFILL_FUSED_CAST_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def sm89_w8a8_decode_fc1_ksplit(
    num_tokens: int,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_topk: int,
    num_experts: int,
    sm_count: int = 114,
) -> int:
    k_tiles = int(hidden_size) // 128
    raw = os.environ.get(SM89_W8A8_DECODE_FC1_KSPLIT_ENV, "auto").strip().lower()
    if raw not in ("", "auto"):
        val = int(raw)
        if val not in (1, 2, 4) or k_tiles < val:
            raise ValueError(
                f"invalid {SM89_W8A8_DECODE_FC1_KSPLIT_ENV}={raw!r} for k_tiles={k_tiles}"
            )
        return val
    blocks_i = int(intermediate_size) // 32
    est_groups = min(int(num_experts), max(1, int(num_tokens) * int(num_topk)))
    base_ctas = est_groups * blocks_i
    if base_ctas < int(sm_count) and k_tiles >= 4:
        return 4
    if base_ctas < int(1.6 * sm_count) and k_tiles >= 2:
        return 2
    return 1


def sm89_w8a8_decode_stages_override() -> int | None:
    raw = os.environ.get(SM89_W8A8_DECODE_STAGES_ENV, "").strip().lower()
    if raw in ("", "auto"):
        return None
    val = int(raw)
    if val not in (2, 3):
        raise ValueError(f"{SM89_W8A8_DECODE_STAGES_ENV} must be 2 or 3, got {raw!r}")
    return val


def sm89_w8a8_decode_fc2_bn(
    num_tokens: int,
    *,
    hidden_size: int,
    num_topk: int,
    num_experts: int,
    sm_count: int = 114,
) -> int:
    raw = os.environ.get(SM89_W8A8_DECODE_FC2_BN_ENV, "auto").strip().lower()
    if raw not in ("", "auto"):
        val = int(raw)
        if val not in (64, 128, 256) or int(hidden_size) % val != 0:
            raise ValueError(
                f"invalid {SM89_W8A8_DECODE_FC2_BN_ENV}={raw!r} for hidden_size={hidden_size}"
            )
        return val
    # BN=64 uses 16 KiB SMEM/CTA (6 CTAs/SM = 24 warps/SM) for small T<=4;
    # BN=128 uses 32 KiB SMEM/CTA (3 CTAs/SM) and achieves >930 GB/s for T>=8!
    est_groups = min(int(num_experts), max(1, int(num_tokens) * int(num_topk)))
    if (
        int(hidden_size) % 128 == 0
        and est_groups * (int(hidden_size) // 128) >= 4 * int(sm_count)
    ):
        return 128
    return 64 if int(hidden_size) % 64 == 0 else 128


# ---------------------------------------------------------------------------
# PTX Helpers (UE8M0 Fast Decode, Shared u16, cp.async, Promoted MMA)
# ---------------------------------------------------------------------------


@dsl_user_op
def _ue8m0_byte_to_f32_fast(word: Uint32, step: int, *, loc=None, ip=None) -> Float32:
    """Predicate-free 3-op bit-exact UE8M0 byte decode (e==0 -> 2^-127, 1..254 -> 2^(e-127))."""
    st = int(step)
    if st == 0:
        shift_op = "shl.b32 bits, $1, 23;"
    elif st == 1:
        shift_op = "shl.b32 bits, $1, 15;"
    elif st == 2:
        shift_op = "shl.b32 bits, $1, 7;"
    else:
        shift_op = "shr.u32 bits, $1, 1;"
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 bits; "
            f"{shift_op} "
            "and.b32 bits, bits, 0x7f800000; "
            "max.u32 bits, bits, 0x00400000; "
            "mov.b32 $0, bits; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_u16(smem_addr: Int32, value: Uint32, *, loc=None, ip=None) -> None:
    """2-byte shared-memory store (for packed E4M3x2 epilogue staging)."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u16 v; cvt.u16.u32 v, $1; st.shared.u16 [$0], v; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async16_zfill(smem_addr: Int32, gmem_addr: Int64, live, *, loc=None, ip=None) -> None:
    """16-byte cp.async.cg.L2::128B that zero-fills (touching no gmem) when live==0."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(live).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; .reg .u32 n; setp.ne.b32 p, $2, 0; selp.u32 n, 16, 0, p; "
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, n; }",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async16_l2_uncond(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """Unconditional 16-byte cp.async.cg.L2::128B."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_zfill(smem_addr: Int32, gmem_addr: Int64, live, *, loc=None, ip=None) -> None:
    """4-byte cp.async.ca that zero-fills (touching no gmem) when live==0."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(live).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; .reg .u32 n; setp.ne.b32 p, $2, 0; selp.u32 n, 4, 0, p; "
        "cp.async.ca.shared.global [$0], [$1], 4, n; }",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_idx_f32(value: Float32, source_lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(value).ir_value(loc=loc, ip=ip),
                Int32(source_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, -1;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _f8_128x4_word_base(
    expert: Int64,
    row: Int32,
    r_tiles: cutlass.Constexpr[int],
    k_tiles: cutlass.Constexpr[int],
) -> Int64:
    """Byte offset of the kt=0 4-byte UE8M0 scale word in canonical F8_128x4 layout.

    Advancing kt by 1 always adds +512 bytes.
    For any 32-aligned row0, rows row0 + 0..31 have stride +16 bytes/row.
    """
    m_tile = row >> Int32(7)
    r_in = row & Int32(127)
    r32 = r_in & Int32(31)
    g4 = r_in >> Int32(5)
    return (
        (expert * Int64(r_tiles) + Int64(m_tile)) * Int64(k_tiles * 512)
        + Int64(r32 * Int32(16) + g4 * Int32(4))
    )


@cute.jit
def _mma_k32_promoted(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    use_f16_mma: cutlass.Constexpr[bool],
):
    """Run one 16x8x32 E4M3 MMA (native SM89 FP8 or exact widened FP16)."""
    zero = Float32(0.0)
    if cutlass.const_expr(not use_f16_mma):
        return _mma_m16n8k32_f32_e4m3(
            zero, zero, zero, zero, a0, a1, a2, a3, b0, b1
        )
    a0l, a0h = cvt_e4m3x2_to_f16x2_pair(a0)
    a1l, a1h = cvt_e4m3x2_to_f16x2_pair(a1)
    b0l, b0h = cvt_e4m3x2_to_f16x2_pair(b0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    a2l, a2h = cvt_e4m3x2_to_f16x2_pair(a2)
    a3l, a3h = cvt_e4m3x2_to_f16x2_pair(a3)
    b1l, b1h = cvt_e4m3x2_to_f16x2_pair(b1)
    return f16_mma_m16n8k16_f32(d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h)


@cute.jit
def _mma_k32_f16_preconv_b(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b_f16,
):
    """Exact widened FP16 MMA with pre-converted B (activation) fragments."""
    b0l, b0h, b1l, b1h = b_f16
    a0l, a0h = cvt_e4m3x2_to_f16x2_pair(a0)
    a1l, a1h = cvt_e4m3x2_to_f16x2_pair(a1)
    zero = Float32(0.0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    a2l, a2h = cvt_e4m3x2_to_f16x2_pair(a2)
    a3l, a3h = cvt_e4m3x2_to_f16x2_pair(a3)
    return f16_mma_m16n8k16_f32(d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h)


# ---------------------------------------------------------------------------
# Kernel 1: Decode / Verify FC1 (Swap-AB, group_m=8, Zero Weight SMEM)
# ---------------------------------------------------------------------------


class _Sm89W8A8DecodeFc1Kernel:
    """SM89 W8A8 decode FC1: 128B-coalesced warp-private cp.async + ldmatrix.x4.

    * Swap-AB (``group_m = 8``): A = weights [16, 32], B = activations [32, 8].
    * Gated activations use 4 warps (warp 0/1 = up[0..15 / 16..31], warp 2/3 =
      gate[0..15 / 16..31]); ungated activations use 2 warps (up[0..15 / 16..31]).
    * Each warp streams its own 16 weight rows x 128B (8 threads x 16B = 1 full
      128B cache line, zero overfetch!) into warp-private XOR-swizzled SMEM
      with ZERO ``sync_threads()`` in the entire K-loop (only ``sync_warp()``!).
    * Supports inter-CTA ``k_split in {1, 2, 4}``, fused SwiGLU/ReLU2 +
      ``a2_gscale`` scaling, and warp-coalesced 32-byte intermediate stores.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        activation: str,
        swiglu_limit: float | None,
        swiglu_clamp_after_silu: bool,
        fast_math: bool,
        mma: str,
        k_split: int = 1,
        stages: int | None = None,
        weight_evict_first: bool = True,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.use_f16_mma = mma == "f16"
        self.weight_evict_first = bool(weight_evict_first)
        if self.hidden % 128 != 0 or self.intermediate % 32 != 0:
            raise ValueError(
                "SM89 W8A8 decode FC1 requires hidden % 128 == 0 and intermediate % 32 == 0"
            )
        self.blocks_i = self.intermediate // 32
        self.k_blocks = self.hidden // 32
        self.k_tiles = self.hidden // 128
        self.int_scale_stride = _align_up(self.blocks_i, 4)
        self.w13_rows = (2 * self.intermediate) if self.is_gated else self.intermediate
        self.split_fc1_scales = self.is_gated and (self.intermediate % 128 != 0)
        self.r_tiles_sf = (
            ((self.intermediate + 127) // 128)
            if (self.split_fc1_scales or not self.is_gated)
            else ((self.w13_rows + 127) // 128)
        )
        self.gate_sf_row_off = (
            0 if (self.split_fc1_scales or not self.is_gated) else self.intermediate
        )
        self.n_m_tiles = 4 if self.is_gated else 2
        self.k_split = int(k_split)
        if self.k_split not in (1, 2, 4) or self.k_tiles < self.k_split:
            raise ValueError(
                f"invalid decode FC1 k_split={self.k_split} for k_tiles={self.k_tiles}"
            )
        self.split_base_tiles = self.k_tiles // self.k_split
        self.split_long_parts = self.k_tiles % self.k_split
        self.warps = self.n_m_tiles  # 4 (gated) or 2 (ungated)
        self.threads = 32 * self.warps
        if stages is not None:
            self.stages = int(stages)
        else:
            # 2 stages = 16 KiB/CTA -> 6 CTAs/SM (24 warps/SM) on AD102 (fastest at T=1..64!).
            self.stages = 2
        self.warp_stage_bytes = 2048  # 16 rows x 128B
        self.total_smem_bytes = max(2048, self.warps * self.stages * self.warp_stage_bytes)
        self.group_m = _DECODE_GROUP_M
        self.meta_cols = _sm89_meta_cols(self.group_m, True)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[
                cute.struct.MemRange[Float32, self.total_smem_bytes // 4], 128
            ],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_up_ptr: cute.Pointer,
        s13_gate_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        a1_gs_ptr: cute.Pointer,
        a1_gs_mask: Int32,
        a2_gs_ptr: cute.Pointer,
        a2_gs_mask: Int32,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        split_scratch_ptr: cute.Pointer,
        split_flags_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        a1_gs = cute.make_tensor(a1_gs_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        a2_gs = cute.make_tensor(a2_gs_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        grid_x = Int32(self.blocks_i * self.k_split)
        self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_up_ptr.toint()),
            Int64(s13_gate_ptr.toint()),
            alpha1,
            a1_gs,
            a1_gs_mask,
            a2_gs,
            a2_gs_mask,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            active,
            Int64(split_scratch_ptr.toint()),
            Int64(split_flags_ptr.toint()),
        ).launch(grid=(grid_x, max_groups, Int32(1)), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _issue_warp_stage(
        self,
        stage_ptr: Int32,
        kt: Int32,
        w_src_base: Int64,
        dst_0: Int32,
        dst_1: Int32,
        dst_2: Int32,
        dst_3: Int32,
        w_l2_policy: Uint64,
        use_evict,
    ) -> None:
        k_byte = Int64(kt) * Int64(128)
        r4_bytes = Int64(4 * self.hidden)
        src0 = w_src_base + k_byte
        src1 = src0 + r4_bytes
        src2 = src1 + r4_bytes
        src3 = src2 + r4_bytes
        if cutlass.const_expr(self.weight_evict_first):
            if use_evict:
                cp_async4_shared_global_l2hint(stage_ptr + dst_0, src0, w_l2_policy)
                cp_async4_shared_global_l2hint(stage_ptr + dst_1, src1, w_l2_policy)
                cp_async4_shared_global_l2hint(stage_ptr + dst_2, src2, w_l2_policy)
                cp_async4_shared_global_l2hint(stage_ptr + dst_3, src3, w_l2_policy)
            else:
                _cp_async16_l2_uncond(stage_ptr + dst_0, src0)
                _cp_async16_l2_uncond(stage_ptr + dst_1, src1)
                _cp_async16_l2_uncond(stage_ptr + dst_2, src2)
                _cp_async16_l2_uncond(stage_ptr + dst_3, src3)
        else:
            _cp_async16_l2_uncond(stage_ptr + dst_0, src0)
            _cp_async16_l2_uncond(stage_ptr + dst_1, src1)
            _cp_async16_l2_uncond(stage_ptr + dst_2, src2)
            _cp_async16_l2_uncond(stage_ptr + dst_3, src3)
        _cp_async_commit_group()

    @cute.jit
    def _epilogue_store(
        self,
        acc,
        eff_a1: Float32,
        a2_g: Float32,
        rows: Int32,
        g: Int32,
        c: Int32,
        lane: Int32,
        block: Int32,
        route_base: Int64,
        int_fp8_base: Int64,
        int_scale_base: Int64,
    ) -> None:
        h = cute.make_rmem_tensor((2, 4), Float32)
        for mm in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(4):
                row = Int32(2) * c + Int32(e % 2)
                val = Float32(0.0)
                if row < rows:
                    uv = _fmul_rn(acc[mm, e], eff_a1)
                    gv = (
                        _fmul_rn(acc[2 + mm, e], eff_a1)
                        if cutlass.const_expr(self.is_gated)
                        else uv
                    )
                    val = _fmul_rn(
                        _apply_activation_scalar(
                            gv,
                            uv,
                            activation=self.activation,
                            swiglu_limit=self.swiglu_limit,
                            swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                            fast_math=self.fast_math,
                        ),
                        a2_g,
                    )
                h[mm, e] = val

        # Warp-coalesced 32-byte L2 sector stores for int_fp8 (0 SMEM).
        g_src = lane & Int32(7)
        q_shift = (lane >> Int32(3)).to(Uint32) << Uint32(3)
        for i in cutlass.range_constexpr(2):
            amax = fmax_f32(
                fmax_f32(fabs_f32(h[0, i]), fabs_f32(h[0, 2 + i])),
                fmax_f32(fabs_f32(h[1, i]), fabs_f32(h[1, 2 + i])),
            )
            for mask in (4, 8, 16):
                amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
            row = Int32(2) * c + Int32(i)
            q_pack = Uint32(0)
            if row < rows:
                byte = Uint32(0)
                inverse = Float32(0.0)
                if amax > Float32(0.0):
                    _, byte = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
                    inverse = _ue8m0_to_inv_f32_exact(byte)
                p0 = _cvt_f32x2_to_e4m3x2(h[0, i] * inverse, h[0, 2 + i] * inverse)
                p1 = _cvt_f32x2_to_e4m3x2(h[1, i] * inverse, h[1, 2 + i] * inverse)
                q_pack = p0 | (p1 << Uint32(16))
                if g == Int32(0):
                    route = route_base + Int64(row)
                    _st_u8(
                        int_scale_base
                        + route * Int64(self.int_scale_stride)
                        + Int64(block),
                        byte,
                    )
            for row_p in cutlass.range_constexpr(4):
                row_t = Int32(2 * row_p + i)
                if row_t < rows:
                    src_l = (g_src << Int32(2)) | Int32(row_p)
                    q_shfl = _shfl_idx(q_pack, src_l)
                    out_t = (
                        int_fp8_base
                        + (route_base + Int64(row_t)) * Int64(self.intermediate)
                        + Int64(block * Int32(32))
                        + Int64(lane)
                    )
                    _st_u8(out_t, q_shfl >> q_shift)

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_up_base: Int64,
        s_gt_base: Int64,
        alpha1: cute.Tensor,
        a1_gs: cute.Tensor,
        a1_gs_mask: Int32,
        a2_gs: cute.Tensor,
        a2_gs_mask: Int32,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        split_scratch_base: Int64,
        split_flags_base: Int64,
    ) -> None:
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(
            storage.ring.get_tensor(cute.make_layout((4,))).iterator
        )
        bid_x = Int32(cute.arch.block_idx()[0])
        group = Int32(cute.arch.block_idx()[1])
        active_g = Int32(active[0])
        if group < active_g:
            m_base = Int64(group) * Int64(self.meta_cols)
            expert = Int64(meta[m_base])
            rows = Int32(meta[m_base + Int64(1)])
            route_base = Int64(meta[m_base + Int64(2)])
            if rows > Int32(0):
                tid = Int32(cute.arch.thread_idx()[0])
                warp = tid >> Int32(5)
                lane = tid & Int32(31)
                g = lane >> Int32(2)
                c = lane & Int32(3)

                if cutlass.const_expr(self.k_split == 1):
                    block = bid_x
                    split_id = Int32(0)
                else:
                    block = bid_x // Int32(self.k_split)
                    split_id = bid_x % Int32(self.k_split)

                col0 = block * Int32(32)
                is_gate_w = (
                    (warp >= Int32(2))
                    if cutlass.const_expr(self.is_gated)
                    else cutlass.Boolean(False)
                )
                m_half = warp & Int32(1)
                row0_warp = col0 + m_half * Int32(16)

                w_l2_policy = (
                    create_l2_evict_first_policy()
                    if cutlass.const_expr(self.weight_evict_first)
                    else Uint64(0)
                )
                use_evict = cutlass.Boolean(self.weight_evict_first)
                if cutlass.const_expr(self.weight_evict_first):
                    if (group + Int32(1)) < active_g:
                        next_e = Int64(
                            meta[Int64(group + Int32(1)) * Int64(self.meta_cols)]
                        )
                        if next_e == expert:
                            use_evict = cutlass.Boolean(False)

                # 128B-coalesced cp.async coordinates (8 threads x 16B = 128B/row).
                h64 = Int64(self.hidden)
                r_ld = lane >> Int32(3)
                ch_ld = lane & Int32(7)
                dst_0 = r_ld * Int32(128) + ((ch_ld ^ r_ld) << Int32(4))
                dst_1 = (r_ld + Int32(4)) * Int32(128) + (
                    (ch_ld ^ (r_ld + Int32(4))) << Int32(4)
                )
                dst_2 = (r_ld + Int32(8)) * Int32(128) + ((ch_ld ^ r_ld) << Int32(4))
                dst_3 = (r_ld + Int32(12)) * Int32(128) + (
                    (ch_ld ^ (r_ld + Int32(4))) << Int32(4)
                )

                w_exp_base = w_base + expert * Int64(self.w13_rows * self.hidden)
                w_sec_off = (
                    Int64(self.intermediate * self.hidden)
                    if is_gate_w
                    else Int64(0)
                )
                w_src_base = (
                    w_exp_base
                    + w_sec_off
                    + Int64(row0_warp + r_ld) * h64
                    + Int64(ch_ld * Int32(16))
                )

                # F8_128x4 weight scale pointer for this warp's 16 rows (+128B for +8 rows).
                s_base_w = s_gt_base if is_gate_w else s_up_base
                sf_row_off = (
                    Int32(self.gate_sf_row_off) if is_gate_w else Int32(0)
                )
                s_ptr_lo = s_base_w + _f8_128x4_word_base(
                    expert, sf_row_off + row0_warp + g, self.r_tiles_sf, self.k_tiles
                )

                # Activation pointers (canonical K32 byte order matching ldmatrix.x4).
                safe_g = g if g < rows else Int32(0)
                tok_g = _div_topk(
                    Int32(meta[m_base + Int64(3) + Int64(safe_g)]), self.topk
                )
                b_row_ptr = x_base + Int64(tok_g) * h64 + Int64(c * Int32(4))

                r_a0 = Int32(2) * c
                r_a1 = r_a0 + Int32(1)
                safe_a0 = r_a0 if r_a0 < rows else Int32(0)
                safe_a1 = r_a1 if r_a1 < rows else Int32(0)
                tok_a0 = _div_topk(
                    Int32(meta[m_base + Int64(3) + Int64(safe_a0)]), self.topk
                )
                tok_a1 = _div_topk(
                    Int32(meta[m_base + Int64(3) + Int64(safe_a1)]), self.topk
                )
                xs_a0_base = xs_base + Int64(tok_a0) * Int64(self.k_blocks)
                xs_a1_base = xs_base + Int64(tok_a1) * Int64(self.k_blocks)

                if cutlass.const_expr(self.k_split == 1):
                    s_begin = Int32(0)
                    s_end = Int32(self.k_tiles)
                else:
                    s_begin = (
                        split_id * Int32(self.split_base_tiles)
                        + cutlass.min(split_id, Int32(self.split_long_parts))
                    )
                    s_len = Int32(self.split_base_tiles) + (
                        Int32(1)
                        if split_id < Int32(self.split_long_parts)
                        else Int32(0)
                    )
                    s_end = s_begin + s_len

                warp_ring = ring + warp * Int32(self.stages * self.warp_stage_bytes)
                warp_ring_end = warp_ring + Int32(self.stages * self.warp_stage_bytes)

                # Prologue: fill warp-private cp.async stages (zero sync_threads!).
                for s in cutlass.range_constexpr(self.stages - 1):
                    kt_p = s_begin + Int32(s)
                    if kt_p < s_end:
                        self._issue_warp_stage(
                            warp_ring + Int32(s * self.warp_stage_bytes),
                            kt_p,
                            w_src_base,
                            dst_0,
                            dst_1,
                            dst_2,
                            dst_3,
                            w_l2_policy,
                            use_evict,
                        )
                    else:
                        _cp_async_commit_group()

                # Overlap initial kt scale loads with prologue cp.async latency.
                sw_lo = _ld_nc_u32(s_ptr_lo + Int64(s_begin) * Int64(512))
                sw_hi = _ld_nc_u32(s_ptr_lo + Int64(s_begin) * Int64(512) + Int64(128))
                sa0_w = _ld_nc_u32(xs_a0_base + Int64(s_begin * Int32(4)))
                sa1_w = _ld_nc_u32(xs_a1_base + Int64(s_begin * Int32(4)))

                q = lane >> Int32(3)
                r8 = lane & Int32(7)
                a_row = r8 + ((q & Int32(1)) << Int32(3))
                a_half = q >> Int32(1)
                a_row_byte = a_row * Int32(128)
                a_row_mask = a_row & Int32(7)

                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                acc2 = Float32(0.0)
                acc3 = Float32(0.0)

                ring_ptrs = cute.make_rmem_tensor((2,), Int32)
                ring_ptrs[0] = warp_ring
                ring_ptrs[1] = warp_ring + Int32(
                    ((self.stages - 1) % self.stages) * self.warp_stage_bytes
                )

                kt = s_begin
                while kt < s_end:
                    stage_ptr = ring_ptrs[0]
                    issue_ptr = ring_ptrs[1]
                    _cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_warp()

                    nxt_issue = kt + Int32(self.stages - 1)
                    if nxt_issue < s_end:
                        self._issue_warp_stage(
                            issue_ptr,
                            nxt_issue,
                            w_src_base,
                            dst_0,
                            dst_1,
                            dst_2,
                            dst_3,
                            w_l2_policy,
                            use_evict,
                        )
                    else:
                        _cp_async_commit_group()

                    kb0 = kt * Int32(4)
                    nxt_kt = kt + Int32(1)
                    for u in cutlass.range_constexpr(4):
                        ch = Int32(2 * u) + a_half
                        ldm_addr = (
                            stage_ptr
                            + a_row_byte
                            + ((ch ^ a_row_mask) << Int32(4))
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(ldm_addr)
                        kb_byte = Int64(kb0 + Int32(u)) * Int64(32)
                        b0 = _ld_nc_u32(b_row_ptr + kb_byte)
                        b1 = _ld_nc_u32(b_row_ptr + kb_byte + Int64(16))
                        s_lo = _ue8m0_byte_to_f32_fast(sw_lo, u)
                        s_hi = _ue8m0_byte_to_f32_fast(sw_hi, u)
                        sa0 = _ue8m0_byte_to_f32_fast(sa0_w, u)
                        sa1 = _ue8m0_byte_to_f32_fast(sa1_w, u)
                        if cutlass.const_expr(u == 3):
                            if nxt_kt < s_end:
                                nxt_sf = Int64(nxt_kt) * Int64(512)
                                sw_lo = _ld_nc_u32(s_ptr_lo + nxt_sf)
                                sw_hi = _ld_nc_u32(s_ptr_lo + nxt_sf + Int64(128))
                                sa0_w = _ld_nc_u32(xs_a0_base + Int64(nxt_kt * Int32(4)))
                                sa1_w = _ld_nc_u32(xs_a1_base + Int64(nxt_kt * Int32(4)))
                        d0, d1, d2, d3 = _mma_k32_promoted(
                            a0, a1, a2, a3, b0, b1, self.use_f16_mma
                        )
                        acc0 = _ffma(d0, _fmul_rn(s_lo, sa0), acc0)
                        acc1 = _ffma(d1, _fmul_rn(s_lo, sa1), acc1)
                        acc2 = _ffma(d2, _fmul_rn(s_hi, sa0), acc2)
                        acc3 = _ffma(d3, _fmul_rn(s_hi, sa1), acc3)

                    p0 = stage_ptr + Int32(self.warp_stage_bytes)
                    p1 = issue_ptr + Int32(self.warp_stage_bytes)
                    ring_ptrs[0] = warp_ring if p0 == warp_ring_end else p0
                    ring_ptrs[1] = warp_ring if p1 == warp_ring_end else p1
                    kt = nxt_kt

                _cp_async_wait_group(0)

                if cutlass.const_expr(self.k_split == 1):
                    # Combine the 4 warps' 16x8 tiles in dead SMEM, then warp 0 runs epilogue.
                    cute.arch.sync_threads()
                    w_base_f = ring + (warp * Int32(128) + lane * Int32(4)) * Int32(4)
                    _st_shared_f32(w_base_f, acc0)
                    _st_shared_f32(w_base_f + Int32(4), acc1)
                    _st_shared_f32(w_base_f + Int32(8), acc2)
                    _st_shared_f32(w_base_f + Int32(12), acc3)
                    cute.arch.sync_threads()
                    if warp == Int32(0):
                        acc_all = cute.make_rmem_tensor((self.n_m_tiles, 4), Float32)
                        for m in cutlass.range_constexpr(self.n_m_tiles):
                            m_base_f = ring + (
                                Int32(m * 128) + lane * Int32(4)
                            ) * Int32(4)
                            acc_all[m, 0] = _ld_shared_f32(m_base_f)
                            acc_all[m, 1] = _ld_shared_f32(m_base_f + Int32(4))
                            acc_all[m, 2] = _ld_shared_f32(m_base_f + Int32(8))
                            acc_all[m, 3] = _ld_shared_f32(m_base_f + Int32(12))
                        e_i32 = expert.to(Int32)
                        eff_a1 = _fmul_rn(alpha1[e_i32], a1_gs[e_i32 & a1_gs_mask])
                        a2_g = a2_gs[e_i32 & a2_gs_mask]
                        self._epilogue_store(
                            acc_all,
                            eff_a1,
                            a2_g,
                            rows,
                            g,
                            c,
                            lane,
                            block,
                            route_base,
                            int_fp8_base,
                            int_scale_base,
                        )
                else:
                    # Inter-CTA k_split: each warp stores its 512B partial directly.
                    pair_id = Int64(group * Int32(self.blocks_i) + block)
                    sp_bytes = Int64(2048)
                    my_dst = (
                        split_scratch_base
                        + (pair_id * Int64(self.k_split) + Int64(split_id)) * sp_bytes
                    )
                    _st_global_cg_v4_f32(
                        my_dst + Int64(warp * Int32(512)) + Int64(lane * Int32(16)),
                        acc0,
                        acc1,
                        acc2,
                        acc3,
                    )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        _fence_acq_rel_gpu()
                        prev = _atomic_add_gpu_u32(
                            split_flags_base + pair_id * Int64(4), Uint32(1)
                        )
                        _st_shared_u32(
                            ring,
                            Uint32(1)
                            if prev == Uint32(self.k_split - 1)
                            else Uint32(0),
                        )
                    cute.arch.sync_threads()
                    if warp == Int32(0) and _ld_shared_u32(ring) != Uint32(0):
                        acc_all = cute.make_rmem_tensor((self.n_m_tiles, 4), Float32)
                        acc_all.fill(0)
                        for sp in cutlass.range_constexpr(self.k_split):
                            sp_src = (
                                split_scratch_base
                                + (pair_id * Int64(self.k_split) + Int64(sp))
                                * sp_bytes
                            )
                            for m in cutlass.range_constexpr(self.n_m_tiles):
                                p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                    sp_src
                                    + Int64(m * 512)
                                    + Int64(lane * Int32(16))
                                )
                                acc_all[m, 0] = acc_all[m, 0] + p0
                                acc_all[m, 1] = acc_all[m, 1] + p1
                                acc_all[m, 2] = acc_all[m, 2] + p2
                                acc_all[m, 3] = acc_all[m, 3] + p3
                        e_i32 = expert.to(Int32)
                        eff_a1 = _fmul_rn(alpha1[e_i32], a1_gs[e_i32 & a1_gs_mask])
                        a2_g = a2_gs[e_i32 & a2_gs_mask]
                        self._epilogue_store(
                            acc_all,
                            eff_a1,
                            a2_g,
                            rows,
                            g,
                            c,
                            lane,
                            block,
                            route_base,
                            int_fp8_base,
                            int_scale_base,
                        )


# ---------------------------------------------------------------------------
# Kernel 2: Decode / Verify FC2 (128B-Coalesced cp.async + Fused Reduce)
# ---------------------------------------------------------------------------


class _Sm89W8A8DecodeFc2Kernel:
    """SM89 W8A8 decode FC2: 128B-coalesced warp-private cp.async + ldmatrix.x4.

    * 4 independent warps each own ``BN // 4`` hidden rows (16, 32, or 64 rows ->
      1, 2, or 4 m16 tiles/warp) and stream source-native ``[E, H, I]`` E4M3
      weights at 100% 128B cache-line efficiency into warp-private XOR-swizzled
      SMEM with ZERO ``sync_threads()`` in the entire K-loop.
    * When ``k_tiles == 2`` (e.g. Qwen4 TP2 ``I = 256``), issues BOTH K128 tiles
      simultaneously in the prologue in 2 stages (16 KiB/CTA for BN=64 -> 6 CTAs/SM).
    * Handles arbitrary ``I % 32 == 0`` (including ``I % 128 != 0`` tails),
      warp-coalesced 128B burst stores, and optional arrival-counted fused reduce.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        mma: str,
        bn: int = 64,
        stages: int | None = None,
        fused_reduce: bool = True,
        output_dtype: str = "bfloat16",
        weight_evict_first: bool = True,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.use_f16_mma = mma == "f16"
        self.bn = int(bn)
        self.fused_reduce = bool(fused_reduce)
        self.output_dtype = str(output_dtype)
        self.weight_evict_first = bool(weight_evict_first)
        if self.bn not in (64, 128, 256) or self.hidden % self.bn != 0:
            raise ValueError(
                f"SM89 W8A8 decode FC2 requires bn in (64, 128, 256) dividing hidden={self.hidden}"
            )
        if self.intermediate % 32 != 0:
            raise ValueError(
                f"SM89 W8A8 decode FC2 requires intermediate % 32 == 0, got {self.intermediate}"
            )
        self.warps = 4
        self.threads = 128
        self.rows_per_warp = self.bn // 4
        self.m_tiles = self.rows_per_warp // 16  # 1, 2, or 4
        self.blocks_h = self.hidden // self.bn
        self.k_blocks = self.intermediate // 32
        self.k_tiles = (self.intermediate + 127) // 128
        self.k_aligned_128 = (self.intermediate % 128) == 0
        self.r_tiles_sf = (self.hidden + 127) // 128
        self.int_scale_stride = _align_up(self.k_blocks, 4)
        self.warp_stage_bytes = self.rows_per_warp * 128  # 2048, 4096, or 8192 B
        if stages is not None:
            self.stages = int(stages)
        else:
            if self.k_tiles <= 2:
                self.stages = 2
            elif self.bn == 64:
                self.stages = 3
            else:
                self.stages = 2
        if self.warps * self.stages * self.warp_stage_bytes > 98304:
            self.stages = 2
        self.dual_prologue = (self.k_tiles == 2) and (self.stages == 2)
        self.total_smem_bytes = max(
            128, self.warps * self.stages * self.warp_stage_bytes
        )
        self.group_m = _DECODE_GROUP_M
        self.meta_cols = _sm89_meta_cols(self.group_m, True)
        self.vh_cta = self.bn // 4

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[
                cute.struct.MemRange[Float32, self.total_smem_bytes // 4], 128
            ],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        a2_gs_ptr: cute.Pointer,
        a2_gs_mask: Int32,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        route_valid_ptr: cute.Pointer,
        final_out_ptr: cute.Pointer,
        fc2_flags_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        max_groups: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        a2_gs = cute.make_tensor(a2_gs_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        topk_w = cute.make_tensor(
            topk_weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        route_v = cute.make_tensor(
            route_valid_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        grid = (
            (max_groups, Int32(self.blocks_h), Int32(1))
            if cutlass.const_expr(self.fused_reduce)
            else (Int32(self.blocks_h), max_groups, Int32(1))
        )
        self.kernel(
            Int64(w2_ptr.toint()),
            Int64(s2_ptr.toint()),
            alpha2,
            a2_gs,
            a2_gs_mask,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            Int64(out_ptr.toint()),
            topk_w,
            route_v,
            Int64(final_out_ptr.toint()),
            Int64(fc2_flags_ptr.toint()),
            meta,
            active,
            num_tokens,
        ).launch(grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _issue_warp_stage(
        self,
        stage_ptr: Int32,
        kt: Int32,
        w_src_base: Int64,
        dst_0: Int32,
        dst_1: Int32,
        dst_2: Int32,
        dst_3: Int32,
        ch_ld: Int32,
        w_l2_policy: Uint64,
        use_evict,
    ) -> None:
        k_byte = Int64(kt) * Int64(128)
        r4_bytes = Int64(4 * self.intermediate)
        k_live = (
            (kt * Int32(128) + ch_ld * Int32(16)) < Int32(self.intermediate)
            if cutlass.const_expr(not self.k_aligned_128)
            else cutlass.Boolean(True)
        )
        for m in cutlass.range_constexpr(self.m_tiles):
            m_smem = stage_ptr + Int32(m * 2048)
            src0 = w_src_base + Int64(m * 16 * self.intermediate) + k_byte
            src1 = src0 + r4_bytes
            src2 = src1 + r4_bytes
            src3 = src2 + r4_bytes
            if cutlass.const_expr(self.k_aligned_128):
                if cutlass.const_expr(self.weight_evict_first):
                    if use_evict:
                        cp_async4_shared_global_l2hint(m_smem + dst_0, src0, w_l2_policy)
                        cp_async4_shared_global_l2hint(m_smem + dst_1, src1, w_l2_policy)
                        cp_async4_shared_global_l2hint(m_smem + dst_2, src2, w_l2_policy)
                        cp_async4_shared_global_l2hint(m_smem + dst_3, src3, w_l2_policy)
                    else:
                        _cp_async16_l2_uncond(m_smem + dst_0, src0)
                        _cp_async16_l2_uncond(m_smem + dst_1, src1)
                        _cp_async16_l2_uncond(m_smem + dst_2, src2)
                        _cp_async16_l2_uncond(m_smem + dst_3, src3)
                else:
                    _cp_async16_l2_uncond(m_smem + dst_0, src0)
                    _cp_async16_l2_uncond(m_smem + dst_1, src1)
                    _cp_async16_l2_uncond(m_smem + dst_2, src2)
                    _cp_async16_l2_uncond(m_smem + dst_3, src3)
            else:
                _cp_async16_zfill(m_smem + dst_0, src0, k_live)
                _cp_async16_zfill(m_smem + dst_1, src1, k_live)
                _cp_async16_zfill(m_smem + dst_2, src2, k_live)
                _cp_async16_zfill(m_smem + dst_3, src3, k_live)
        _cp_async_commit_group()

    @cute.jit
    def _compute_kt_tile(
        self,
        acc,
        stage_ptr: Int32,
        kt: Int32,
        a_row_byte: Int32,
        a_row_mask: Int32,
        a_half: Int32,
        b_row_ptr: Int64,
        sw_words,
        sa0_w: Uint32,
        sa1_w: Uint32,
    ) -> None:
        kb0 = kt * Int32(4)
        for u in cutlass.range_constexpr(4):
            kb = kb0 + Int32(u)
            if cutlass.const_expr(self.k_aligned_128) or (kb < Int32(self.k_blocks)):
                ch = Int32(2 * u) + a_half
                ldm_off = a_row_byte + ((ch ^ a_row_mask) << Int32(4))
                kb_byte = Int64(kb) * Int64(32)
                b0 = _ld_nc_u32(b_row_ptr + kb_byte)
                b1 = _ld_nc_u32(b_row_ptr + kb_byte + Int64(16))
                sa0 = _ue8m0_byte_to_f32_fast(sa0_w, u)
                sa1 = _ue8m0_byte_to_f32_fast(sa1_w, u)
                if cutlass.const_expr(self.use_f16_mma):
                    b_f16 = _cvt_b_f16(b0, b1)
                    for m in cutlass.range_constexpr(self.m_tiles):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            stage_ptr + Int32(m * 2048) + ldm_off
                        )
                        d0, d1, d2, d3 = _mma_k32_f16_preconv_b(
                            a0, a1, a2, a3, b_f16
                        )
                        s_lo = _ue8m0_byte_to_f32_fast(sw_words[2 * m], u)
                        s_hi = _ue8m0_byte_to_f32_fast(sw_words[2 * m + 1], u)
                        acc[m, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[m, 0])
                        acc[m, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[m, 1])
                        acc[m, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[m, 2])
                        acc[m, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[m, 3])
                else:
                    for m in cutlass.range_constexpr(self.m_tiles):
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            stage_ptr + Int32(m * 2048) + ldm_off
                        )
                        d0, d1, d2, d3 = _mma_k32_promoted(
                            a0, a1, a2, a3, b0, b1, False
                        )
                        s_lo = _ue8m0_byte_to_f32_fast(sw_words[2 * m], u)
                        s_hi = _ue8m0_byte_to_f32_fast(sw_words[2 * m + 1], u)
                        acc[m, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[m, 0])
                        acc[m, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[m, 1])
                        acc[m, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[m, 2])
                        acc[m, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[m, 3])

    @cute.jit
    def _fused_reduce_block(
        self,
        part_base: Int64,
        topk_w: cute.Tensor,
        route_v: cute.Tensor,
        final_out_base: Int64,
        block: Int32,
        num_tokens: Int32,
        tid: Int32,
    ) -> None:
        vh = Int64(self.vh_cta)
        total = Int64(num_tokens) * vh
        h_bytes = Int64(self.hidden * 4)
        out_h_bytes = Int64(self.hidden * 2)
        col_base_bytes = Int64(block * Int32(self.bn)) * Int64(4)
        out_col_base_bytes = Int64(block * Int32(self.bn)) * Int64(2)
        idx = Int64(tid)
        while idx < total:
            tok = idx // vh
            vcol = idx % vh
            col_off = col_base_bytes + vcol * Int64(16)
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            base_r = tok * Int64(self.topk)
            for s in cutlass.range_constexpr(self.topk):
                r = base_r + Int64(s)
                if route_v[r] != Int32(0):
                    wr = topk_w[r]
                    p0, p1, p2, p3 = _ld_global_cg_v4_f32(part_base + r * h_bytes + col_off)
                    a0 = _ffma(p0, wr, a0)
                    a1 = _ffma(p1, wr, a1)
                    a2 = _ffma(p2, wr, a2)
                    a3 = _ffma(p3, wr, a3)
            if cutlass.const_expr(self.output_dtype == "bfloat16"):
                pk0 = _pack_bf16x2(a0, a1)
                pk1 = _pack_bf16x2(a2, a3)
            else:
                pk0 = _pack_f16x2(a0, a1)
                pk1 = _pack_f16x2(a2, a3)
            out_addr = (
                final_out_base
                + tok * out_h_bytes
                + out_col_base_bytes
                + vcol * Int64(8)
            )
            _st_global_u32(out_addr, pk0)
            _st_global_u32(out_addr + Int64(4), pk1)
            idx += Int64(self.threads)

    @cute.jit
    def _zero_out_block(
        self,
        final_out_base: Int64,
        block: Int32,
        num_tokens: Int32,
        tid: Int32,
    ) -> None:
        vh = Int64(self.vh_cta)
        total = Int64(num_tokens) * vh
        out_h_bytes = Int64(self.hidden * 2)
        out_col_base_bytes = Int64(block * Int32(self.bn)) * Int64(2)
        idx = Int64(tid)
        while idx < total:
            tok = idx // vh
            vcol = idx % vh
            out_addr = (
                final_out_base
                + tok * out_h_bytes
                + out_col_base_bytes
                + vcol * Int64(8)
            )
            _st_global_u32(out_addr, Uint32(0))
            _st_global_u32(out_addr + Int64(4), Uint32(0))
            idx += Int64(self.threads)

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        a2_gs: cute.Tensor,
        a2_gs_mask: Int32,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        out_base: Int64,
        topk_w: cute.Tensor,
        route_v: cute.Tensor,
        final_out_base: Int64,
        fc2_flags_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        num_tokens: Int32,
    ) -> None:
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(
            storage.ring.get_tensor(cute.make_layout((4,))).iterator
        )
        if cutlass.const_expr(self.fused_reduce):
            group = Int32(cute.arch.block_idx()[0])
            block = Int32(cute.arch.block_idx()[1])
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        active_g = Int32(active[0])

        if cutlass.const_expr(self.fused_reduce):
            if active_g == Int32(0):
                if group == Int32(0):
                    self._zero_out_block(final_out_base, block, num_tokens, tid)

        if group < active_g:
            m_base = Int64(group) * Int64(self.meta_cols)
            expert = Int64(meta[m_base])
            rows = Int32(meta[m_base + Int64(1)])
            route_base = Int64(meta[m_base + Int64(2)])
            if rows > Int32(0):
                warp = tid >> Int32(5)
                lane = tid & Int32(31)
                g = lane >> Int32(2)
                c = lane & Int32(3)

                row0_warp = block * Int32(self.bn) + warp * Int32(self.rows_per_warp)
                i64 = Int64(self.intermediate)
                w_l2_policy = (
                    create_l2_evict_first_policy()
                    if cutlass.const_expr(self.weight_evict_first)
                    else Uint64(0)
                )
                use_evict = cutlass.Boolean(self.weight_evict_first)
                if cutlass.const_expr(self.weight_evict_first):
                    if (group + Int32(1)) < active_g:
                        next_e = Int64(
                            meta[Int64(group + Int32(1)) * Int64(self.meta_cols)]
                        )
                        if next_e == expert:
                            use_evict = cutlass.Boolean(False)

                r_ld = lane >> Int32(3)
                ch_ld = lane & Int32(7)
                dst_0 = r_ld * Int32(128) + ((ch_ld ^ r_ld) << Int32(4))
                dst_1 = (r_ld + Int32(4)) * Int32(128) + (
                    (ch_ld ^ (r_ld + Int32(4))) << Int32(4)
                )
                dst_2 = (r_ld + Int32(8)) * Int32(128) + ((ch_ld ^ r_ld) << Int32(4))
                dst_3 = (r_ld + Int32(12)) * Int32(128) + (
                    (ch_ld ^ (r_ld + Int32(4))) << Int32(4)
                )

                w_exp_base = w_base + expert * Int64(self.hidden * self.intermediate)
                w_src_base = (
                    w_exp_base
                    + Int64(row0_warp + r_ld) * i64
                    + Int64(ch_ld * Int32(16))
                )

                s_ptr0 = s_base + _f8_128x4_word_base(
                    expert, row0_warp + g, self.r_tiles_sf, self.k_tiles
                )
                s_ptr1 = (
                    s_base
                    + _f8_128x4_word_base(
                        expert,
                        row0_warp + Int32(32) + g,
                        self.r_tiles_sf,
                        self.k_tiles,
                    )
                    if cutlass.const_expr(self.m_tiles == 4)
                    else s_ptr0
                )

                safe_g = g if g < rows else Int32(0)
                b_row_ptr = (
                    int_fp8_base + (route_base + Int64(safe_g)) * i64 + Int64(c * Int32(4))
                )
                r_a0 = Int32(2) * c
                r_a1 = r_a0 + Int32(1)
                safe_a0 = r_a0 if r_a0 < rows else Int32(0)
                safe_a1 = r_a1 if r_a1 < rows else Int32(0)
                sc_a0_base = (
                    int_scale_base
                    + (route_base + Int64(safe_a0)) * Int64(self.int_scale_stride)
                )
                sc_a1_base = (
                    int_scale_base
                    + (route_base + Int64(safe_a1)) * Int64(self.int_scale_stride)
                )

                warp_ring = ring + warp * Int32(self.stages * self.warp_stage_bytes)
                q = lane >> Int32(3)
                r8 = lane & Int32(7)
                a_row = r8 + ((q & Int32(1)) << Int32(3))
                a_half = q >> Int32(1)
                a_row_byte = a_row * Int32(128)
                a_row_mask = a_row & Int32(7)

                acc = cute.make_rmem_tensor((self.m_tiles, 4), Float32)
                acc.fill(0)
                sw_words = cute.make_rmem_tensor((2 * self.m_tiles,), Uint32)

                if cutlass.const_expr(self.dual_prologue):
                    # Special fast path for I=129..256 (k_tiles=2): BOTH K128 tiles
                    # issue immediately into 2 warp-private stages (zero stalls!).
                    self._issue_warp_stage(
                        warp_ring,
                        Int32(0),
                        w_src_base,
                        dst_0,
                        dst_1,
                        dst_2,
                        dst_3,
                        ch_ld,
                        w_l2_policy,
                        use_evict,
                    )
                    self._issue_warp_stage(
                        warp_ring + Int32(self.warp_stage_bytes),
                        Int32(1),
                        w_src_base,
                        dst_0,
                        dst_1,
                        dst_2,
                        dst_3,
                        ch_ld,
                        w_l2_policy,
                        use_evict,
                    )
                    # Tile 0 scales overlap behind dual prologue DRAM burst.
                    sw_words[0] = _ld_nc_u32(s_ptr0)
                    sw_words[1] = _ld_nc_u32(s_ptr0 + Int64(128))
                    if cutlass.const_expr(self.m_tiles >= 2):
                        sw_words[2] = _ld_nc_u32(s_ptr0 + Int64(256))
                        sw_words[3] = _ld_nc_u32(s_ptr0 + Int64(384))
                    if cutlass.const_expr(self.m_tiles == 4):
                        sw_words[4] = _ld_nc_u32(s_ptr1)
                        sw_words[5] = _ld_nc_u32(s_ptr1 + Int64(128))
                        sw_words[6] = _ld_nc_u32(s_ptr1 + Int64(256))
                        sw_words[7] = _ld_nc_u32(s_ptr1 + Int64(384))
                    sa0_w = _ld_nc_u32(sc_a0_base)
                    sa1_w = _ld_nc_u32(sc_a1_base)
                    _cp_async_wait_group(1)
                    cute.arch.sync_warp()
                    self._compute_kt_tile(
                        acc,
                        warp_ring,
                        Int32(0),
                        a_row_byte,
                        a_row_mask,
                        a_half,
                        b_row_ptr,
                        sw_words,
                        sa0_w,
                        sa1_w,
                    )
                    # Tile 1 scales + wait.
                    sw_words[0] = _ld_nc_u32(s_ptr0 + Int64(512))
                    sw_words[1] = _ld_nc_u32(s_ptr0 + Int64(640))
                    if cutlass.const_expr(self.m_tiles >= 2):
                        sw_words[2] = _ld_nc_u32(s_ptr0 + Int64(768))
                        sw_words[3] = _ld_nc_u32(s_ptr0 + Int64(896))
                    if cutlass.const_expr(self.m_tiles == 4):
                        sw_words[4] = _ld_nc_u32(s_ptr1 + Int64(512))
                        sw_words[5] = _ld_nc_u32(s_ptr1 + Int64(640))
                        sw_words[6] = _ld_nc_u32(s_ptr1 + Int64(768))
                        sw_words[7] = _ld_nc_u32(s_ptr1 + Int64(896))
                    sa0_w = _ld_nc_u32(sc_a0_base + Int64(4))
                    sa1_w = _ld_nc_u32(sc_a1_base + Int64(4))
                    _cp_async_wait_group(0)
                    cute.arch.sync_warp()
                    self._compute_kt_tile(
                        acc,
                        warp_ring + Int32(self.warp_stage_bytes),
                        Int32(1),
                        a_row_byte,
                        a_row_mask,
                        a_half,
                        b_row_ptr,
                        sw_words,
                        sa0_w,
                        sa1_w,
                    )
                else:
                    warp_ring_end = warp_ring + Int32(
                        self.stages * self.warp_stage_bytes
                    )
                    for s in cutlass.range_constexpr(self.stages - 1):
                        if s < self.k_tiles:
                            self._issue_warp_stage(
                                warp_ring + Int32(s * self.warp_stage_bytes),
                                Int32(s),
                                w_src_base,
                                dst_0,
                                dst_1,
                                dst_2,
                                dst_3,
                                ch_ld,
                                w_l2_policy,
                                use_evict,
                            )
                        else:
                            _cp_async_commit_group()
                    ring_ptrs = cute.make_rmem_tensor((2,), Int32)
                    ring_ptrs[0] = warp_ring
                    ring_ptrs[1] = warp_ring + Int32(
                        ((self.stages - 1) % self.stages) * self.warp_stage_bytes
                    )
                    for kt in cutlass.range(self.k_tiles, unroll=1):
                        stage_ptr = ring_ptrs[0]
                        issue_ptr = ring_ptrs[1]
                        kt_sf_off = Int64(kt) * Int64(512)
                        sw_words[0] = _ld_nc_u32(s_ptr0 + kt_sf_off)
                        sw_words[1] = _ld_nc_u32(s_ptr0 + kt_sf_off + Int64(128))
                        if cutlass.const_expr(self.m_tiles >= 2):
                            sw_words[2] = _ld_nc_u32(s_ptr0 + kt_sf_off + Int64(256))
                            sw_words[3] = _ld_nc_u32(s_ptr0 + kt_sf_off + Int64(384))
                        if cutlass.const_expr(self.m_tiles == 4):
                            sw_words[4] = _ld_nc_u32(s_ptr1 + kt_sf_off)
                            sw_words[5] = _ld_nc_u32(s_ptr1 + kt_sf_off + Int64(128))
                            sw_words[6] = _ld_nc_u32(s_ptr1 + kt_sf_off + Int64(256))
                            sw_words[7] = _ld_nc_u32(s_ptr1 + kt_sf_off + Int64(384))
                        sa0_w = _ld_nc_u32(sc_a0_base + Int64(kt * Int32(4)))
                        sa1_w = _ld_nc_u32(sc_a1_base + Int64(kt * Int32(4)))
                        _cp_async_wait_group(self.stages - 2)
                        cute.arch.sync_warp()
                        nxt_issue = Int32(kt) + Int32(self.stages - 1)
                        if nxt_issue < Int32(self.k_tiles):
                            self._issue_warp_stage(
                                issue_ptr,
                                nxt_issue,
                                w_src_base,
                                dst_0,
                                dst_1,
                                dst_2,
                                dst_3,
                                ch_ld,
                                w_l2_policy,
                                use_evict,
                            )
                        else:
                            _cp_async_commit_group()
                        self._compute_kt_tile(
                            acc,
                            stage_ptr,
                            Int32(kt),
                            a_row_byte,
                            a_row_mask,
                            a_half,
                            b_row_ptr,
                            sw_words,
                            sa0_w,
                            sa1_w,
                        )
                        p0 = stage_ptr + Int32(self.warp_stage_bytes)
                        p1 = issue_ptr + Int32(self.warp_stage_bytes)
                        ring_ptrs[0] = warp_ring if p0 == warp_ring_end else p0
                        ring_ptrs[1] = warp_ring if p1 == warp_ring_end else p1
                    _cp_async_wait_group(0)

                # Warp-coalesced 128B L2 burst stores for ALL active rows.
                e_i32 = expert.to(Int32)
                eff_a2 = alpha2[e_i32]
                h_bytes = Int64(self.hidden * 4)
                for m_pair in cutlass.range_constexpr((self.m_tiles + 1) // 2):
                    m0 = 2 * m_pair
                    has_m1 = (m0 + 1) < self.m_tiles
                    col_base = Int64(row0_warp + Int32(16 * m0))
                    lane_g = lane & Int32(7)
                    lane_half = (lane >> Int32(3)) & Int32(1)
                    lane_m1 = lane >> Int32(4)
                    for row_t in range(rows):
                        orig_route = Int64(meta[m_base + Int64(3) + Int64(row_t)])
                        src_c = row_t >> Int32(1)
                        row_odd = row_t & Int32(1)
                        src_lane = (lane_g << Int32(2)) | src_c
                        if cutlass.const_expr(has_m1):
                            v_m0_lo = acc[m0, 1] if row_odd != Int32(0) else acc[m0, 0]
                            v_m0_hi = acc[m0, 3] if row_odd != Int32(0) else acc[m0, 2]
                            v_m1_lo = (
                                acc[m0 + 1, 1]
                                if row_odd != Int32(0)
                                else acc[m0 + 1, 0]
                            )
                            v_m1_hi = (
                                acc[m0 + 1, 3]
                                if row_odd != Int32(0)
                                else acc[m0 + 1, 2]
                            )
                            s0 = _shfl_idx_f32(v_m0_lo, src_lane)
                            s1 = _shfl_idx_f32(v_m0_hi, src_lane)
                            s2 = _shfl_idx_f32(v_m1_lo, src_lane)
                            s3 = _shfl_idx_f32(v_m1_hi, src_lane)
                            v_lo = s1 if lane_half != Int32(0) else s0
                            v_hi = s3 if lane_half != Int32(0) else s2
                            val = _fmul_rn(
                                v_hi if lane_m1 != Int32(0) else v_lo, eff_a2
                            )
                            dst_addr = (
                                out_base
                                + orig_route * h_bytes
                                + (col_base + Int64(lane)) * Int64(4)
                            )
                            _st_global_cg_f32(dst_addr, val)
                        else:
                            v_lo = acc[m0, 1] if row_odd != Int32(0) else acc[m0, 0]
                            v_hi = acc[m0, 3] if row_odd != Int32(0) else acc[m0, 2]
                            s0 = _shfl_idx_f32(v_lo, src_lane)
                            s1 = _shfl_idx_f32(v_hi, src_lane)
                            if lane < Int32(16):
                                val = _fmul_rn(
                                    s1 if lane_half != Int32(0) else s0, eff_a2
                                )
                                dst_addr = (
                                    out_base
                                    + orig_route * h_bytes
                                    + (col_base + Int64(lane)) * Int64(4)
                                )
                                _st_global_cg_f32(dst_addr, val)

            if cutlass.const_expr(self.fused_reduce):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _fence_acq_rel_gpu()
                    prev = _atomic_add_gpu_u32(
                        fc2_flags_base + Int64(block) * Int64(4), Uint32(1)
                    )
                    _st_shared_u32(
                        ring,
                        Uint32(1) if prev == Uint32(active_g - Int32(1)) else Uint32(0),
                    )
                cute.arch.sync_threads()
                if _ld_shared_u32(ring) != Uint32(0):
                    self._fused_reduce_block(
                        out_base,
                        topk_w,
                        route_v,
                        final_out_base,
                        block,
                        num_tokens,
                        tid,
                    )


# ---------------------------------------------------------------------------
# Kernel 3: Prefill FC1 (Normal-AB, BM=64/128, BN_inter=64, BK=128, 8 warps)
# ---------------------------------------------------------------------------


class _Sm89W8A8PrefillFc1Kernel:
    """SM89 W8A8 prefill FC1: 2/3-stage cp.async + ldmatrix.x4 + unlocked FP8 MMA.

    Normal-AB layout: A = grouped activations [BM, 128], B = up+gate weights
    [BN_inter (or 2*BN_inter), 128]. 8 warps arranged as 4M x 2N_inter so each
    warp owns 32 intermediate columns (BOTH 32 up + 32 gate cols in registers!)
    for BM/4 routes -> ZERO SMEM for SwiGLU, 2 warp shuffles for 32-elem amax,
    and 16-byte coalesced intermediate E4M3 stores via warp-private dead SMEM.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        activation: str,
        swiglu_limit: float | None,
        swiglu_clamp_after_silu: bool,
        fast_math: bool,
        mma: str,
        bm: int = 64,
        stages: int | None = None,
        weight_evict_first: bool = True,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.use_f16_mma = mma == "f16"
        self.weight_evict_first = bool(weight_evict_first)
        if self.hidden % 128 != 0 or self.intermediate % 32 != 0:
            raise ValueError(
                "SM89 W8A8 prefill FC1 requires hidden % 128 == 0 and intermediate % 32 == 0"
            )
        self.bm = int(bm)
        if self.bm not in (64, 128):
            raise ValueError(f"SM89 W8A8 prefill FC1 requires bm in (64, 128), got {self.bm}")
        self.bn_inter = 64
        self.bn_total = 128 if self.is_gated else 64
        self.wm = 4
        self.wn = 2
        self.warps = 8
        self.threads = 256
        self.warp_rows = self.bm // 4  # 16 (BM=64) or 32 (BM=128)
        self.mt = self.warp_rows // 16  # 1 or 2
        self.nt_half = 4  # 32 intermediate cols per warp
        self.nt_total = 8 if self.is_gated else 4
        self.n_pairs = 4 if self.is_gated else 2
        self.blocks_i = (self.intermediate + 63) // 64
        self.k_blocks = self.hidden // 32
        self.k_tiles = self.hidden // 128
        self.int_scale_stride = _align_up(self.intermediate // 32, 4)
        self.w13_rows = (2 * self.intermediate) if self.is_gated else self.intermediate
        self.split_fc1_scales = self.is_gated and (self.intermediate % 128 != 0)
        self.r_tiles_sf = (
            ((self.intermediate + 127) // 128)
            if (self.split_fc1_scales or not self.is_gated)
            else ((self.w13_rows + 127) // 128)
        )
        self.gate_sf_row_off = (
            0 if (self.split_fc1_scales or not self.is_gated) else self.intermediate
        )
        self.b_aligned_n = (self.intermediate % 64) == 0
        self.meta_cols = 3 + self.bm

        self.a_off = 0
        self.b_up_off = self.bm * 128
        self.b_gt_off = self.b_up_off + self.bn_inter * 128
        self.sa_off = self.b_up_off + self.bn_total * 128
        self.stage_bytes = _align_up(self.sa_off + self.bm * 4, 128)
        if stages is not None:
            self.stages = int(stages)
        else:
            # 3-stage cp.async pipe fits <= 101 KiB for BOTH BM=64 (74.5 KiB) and BM=128 (99.8 KiB)
            # with zero register spills (STACK=0) across every configuration!
            self.stages = 3
        if self.stages * self.stage_bytes > 101376:
            self.stages = 2
        self.min_blocks_per_mp = 1
        self.a_chunks = self.bm // 32  # 2 for BM=64, 4 for BM=128

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[
                cute.struct.MemRange[Float32, self.stages * self.stage_bytes // 4], 128
            ],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_up_ptr: cute.Pointer,
        s13_gate_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        a1_gs_ptr: cute.Pointer,
        a1_gs_mask: Int32,
        a2_gs_ptr: cute.Pointer,
        a2_gs_mask: Int32,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        a1_gs = cute.make_tensor(a1_gs_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        a2_gs = cute.make_tensor(a2_gs_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        klaunch = self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_up_ptr.toint()),
            Int64(s13_gate_ptr.toint()),
            alpha1,
            a1_gs,
            a1_gs_mask,
            a2_gs,
            a2_gs_mask,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            active,
        )
        if cutlass.const_expr(self.min_blocks_per_mp > 1):
            klaunch.launch(
                grid=(Int32(self.blocks_i), max_groups, Int32(1)),
                block=(self.threads, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=stream,
            )
        else:
            klaunch.launch(
                grid=(Int32(self.blocks_i), max_groups, Int32(1)),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.jit
    def _issue_stage(
        self,
        stage_ptr: Int32,
        kt: Int32,
        tidx: Int32,
        r0: Int32,
        ab_dst0: Int32,
        rows: Int32,
        x_base: Int64,
        ch_off: Int64,
        a_tok,
        a_sc_src: Int64,
        b_up_src0: Int64,
        b_up_src1: Int64,
        b0_live,
        b1_live,
        w_l2_policy: Uint64,
        use_evict,
    ) -> None:
        k_byte = Int64(kt) * Int64(128)
        h64 = Int64(self.hidden)
        x_k_base = x_base + ch_off + k_byte
        for i in cutlass.range_constexpr(self.a_chunks):
            r_i = r0 + Int32(32 * i)
            _cp_async16_zfill(
                stage_ptr + Int32(self.a_off + 32 * i * 128) + ab_dst0,
                x_k_base + Int64(a_tok[i]) * h64,
                r_i < rows,
            )
        if tidx < Int32(self.bm):
            _cp_async4_zfill(
                stage_ptr + Int32(self.sa_off) + tidx * Int32(4),
                a_sc_src + Int64(kt * Int32(4)),
                tidx < rows,
            )
        dst_u0 = stage_ptr + Int32(self.b_up_off) + ab_dst0
        dst_u1 = dst_u0 + Int32(32 * 128)
        u0_src = b_up_src0 + k_byte
        u1_src = (
            u0_src + Int64(32 * self.hidden)
            if cutlass.const_expr(self.b_aligned_n)
            else (b_up_src1 + k_byte)
        )
        gate_byte_off = Int64(self.intermediate * self.hidden)
        if cutlass.const_expr(self.b_aligned_n):
            if cutlass.const_expr(self.weight_evict_first):
                if use_evict:
                    cp_async4_shared_global_l2hint(dst_u0, u0_src, w_l2_policy)
                    cp_async4_shared_global_l2hint(dst_u1, u1_src, w_l2_policy)
                else:
                    _cp_async16_l2_uncond(dst_u0, u0_src)
                    _cp_async16_l2_uncond(dst_u1, u1_src)
            else:
                _cp_async16_l2_uncond(dst_u0, u0_src)
                _cp_async16_l2_uncond(dst_u1, u1_src)
            if cutlass.const_expr(self.is_gated):
                dst_g0 = stage_ptr + Int32(self.b_gt_off) + ab_dst0
                dst_g1 = dst_g0 + Int32(32 * 128)
                g0_src = u0_src + gate_byte_off
                g1_src = u1_src + gate_byte_off
                if cutlass.const_expr(self.weight_evict_first):
                    if use_evict:
                        cp_async4_shared_global_l2hint(dst_g0, g0_src, w_l2_policy)
                        cp_async4_shared_global_l2hint(dst_g1, g1_src, w_l2_policy)
                    else:
                        _cp_async16_l2_uncond(dst_g0, g0_src)
                        _cp_async16_l2_uncond(dst_g1, g1_src)
                else:
                    _cp_async16_l2_uncond(dst_g0, g0_src)
                    _cp_async16_l2_uncond(dst_g1, g1_src)
        else:
            _cp_async16_zfill(dst_u0, u0_src, b0_live)
            _cp_async16_zfill(dst_u1, u1_src, b1_live)
            if cutlass.const_expr(self.is_gated):
                dst_g0 = stage_ptr + Int32(self.b_gt_off) + ab_dst0
                dst_g1 = dst_g0 + Int32(32 * 128)
                _cp_async16_zfill(dst_g0, u0_src + gate_byte_off, b0_live)
                _cp_async16_zfill(dst_g1, u1_src + gate_byte_off, b1_live)
        _cp_async_commit_group()

    @cute.jit
    def _load_a_frags(
        self,
        afr,
        stage_ptr: Int32,
        a_row: Int32,
        a_half: Int32,
        st: int,
    ) -> None:
        ch = Int32(2 * st) + a_half
        for mt in cutlass.range_constexpr(self.mt):
            row = a_row + Int32(16 * mt)
            addr = (
                stage_ptr
                + Int32(self.a_off)
                + row * Int32(128)
                + ((ch ^ (row & Int32(7))) << Int32(4))
            )
            f = mt * 4
            afr[f], afr[f + 1], afr[f + 2], afr[f + 3] = ldmatrix_m8n8x4_b16(addr)

    @cute.jit
    def _load_b_pair(
        self,
        bfr,
        pbuf: int,
        stage_ptr: Int32,
        b_row: Int32,
        b_half: Int32,
        st: int,
        pair: int,
    ) -> None:
        base_off = self.b_gt_off if (pair >= 2) else self.b_up_off
        np = pair & 1
        row = b_row + Int32(16 * np)
        ch = Int32(2 * st) + b_half
        addr = (
            stage_ptr
            + Int32(base_off)
            + row * Int32(128)
            + ((ch ^ (row & Int32(7))) << Int32(4))
        )
        f = pbuf * 4
        bfr[f], bfr[f + 1], bfr[f + 2], bfr[f + 3] = ldmatrix_m8n8x4_b16(addr)

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_up_base: Int64,
        s_gt_base: Int64,
        alpha1: cute.Tensor,
        a1_gs: cute.Tensor,
        a1_gs_mask: Int32,
        a2_gs: cute.Tensor,
        a2_gs_mask: Int32,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
    ) -> None:
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(
            storage.ring.get_tensor(cute.make_layout((4,))).iterator
        )
        block = Int32(cute.arch.block_idx()[0])
        group = Int32(cute.arch.block_idx()[1])
        active_g = Int32(active[0])
        if group < active_g:
            m_base = Int64(group) * Int64(self.meta_cols)
            expert = Int64(meta[m_base])
            rows = Int32(meta[m_base + Int64(1)])
            route_base = Int64(meta[m_base + Int64(2)])
            if rows > Int32(0):
                self._run_tile(
                    x_base,
                    xs_base,
                    w_base,
                    s_up_base,
                    s_gt_base,
                    alpha1,
                    a1_gs,
                    a1_gs_mask,
                    a2_gs,
                    a2_gs_mask,
                    int_fp8_base,
                    int_scale_base,
                    meta,
                    ring,
                    block,
                    group,
                    active_g,
                    m_base,
                    expert,
                    rows,
                    route_base,
                )

    @cute.jit
    def _run_tile(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_up_base: Int64,
        s_gt_base: Int64,
        alpha1: cute.Tensor,
        a1_gs: cute.Tensor,
        a1_gs_mask: Int32,
        a2_gs: cute.Tensor,
        a2_gs_mask: Int32,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        ring: Int32,
        block: Int32,
        group: Int32,
        active_g: Int32,
        m_base: Int64,
        expert: Int64,
        rows: Int32,
        route_base: Int64,
    ) -> None:
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        # Stage token indices briefly in ring[0..bm*4], read into registers, then sync.
        if tidx < Int32(self.bm):
            safe = tidx if tidx < rows else Int32(0)
            orig_r = Int32(meta[m_base + Int64(3) + Int64(safe)])
            tok_v = _div_topk(orig_r, self.topk)
            _st_shared_u32(ring + tidx * Int32(4), tok_v.to(Uint32))
        cute.arch.sync_threads()

        r0 = tidx >> Int32(3)
        ch0 = tidx & Int32(7)
        ab_dst0 = r0 * Int32(128) + ((ch0 ^ (r0 & Int32(7))) << Int32(4))
        h64 = Int64(self.hidden)
        ch_off = Int64(ch0 * Int32(16))
        a_tok = cute.make_rmem_tensor((self.a_chunks,), Int32)
        for i in cutlass.range_constexpr(self.a_chunks):
            a_tok[i] = _ld_shared_u32(ring + (r0 + Int32(32 * i)) * Int32(4)).to(Int32)
        sc_tok = _ld_shared_u32(ring + (tidx & Int32(self.bm - 1)) * Int32(4)).to(Int32)
        a_sc_src = xs_base + Int64(sc_tok) * Int64(self.k_blocks)
        cute.arch.sync_threads()

        # Evict-first L2 hint if next group is a different expert.
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        use_evict = cutlass.Boolean(self.weight_evict_first)
        if cutlass.const_expr(self.weight_evict_first):
            if (group + Int32(1)) < active_g:
                next_e = Int64(meta[Int64(group + Int32(1)) * Int64(self.meta_cols)])
                if next_e == expert:
                    use_evict = cutlass.Boolean(False)

        col_base = block * Int32(64)
        w_exp_base = w_base + expert * Int64(self.w13_rows * self.hidden)
        r_u0 = col_base + r0
        r_u1 = r_u0 + Int32(32)
        b0_live = r_u0 < Int32(self.intermediate)
        b1_live = r_u1 < Int32(self.intermediate)
        r_u0_safe = r_u0 if b0_live else Int32(0)
        r_u1_safe = r_u1 if b1_live else Int32(0)
        b_up_src0 = w_exp_base + Int64(r_u0_safe) * h64 + ch_off
        b_up_src1 = (
            b_up_src0
            if cutlass.const_expr(self.b_aligned_n)
            else (w_exp_base + Int64(r_u1_safe) * h64 + ch_off)
        )

        # Prologue cp.async stages.
        for s in cutlass.range_constexpr(self.stages - 1):
            if s < self.k_tiles:
                self._issue_stage(
                    ring + Int32(s * self.stage_bytes),
                    Int32(s),
                    tidx,
                    r0,
                    ab_dst0,
                    rows,
                    x_base,
                    ch_off,
                    a_tok,
                    a_sc_src,
                    b_up_src0,
                    b_up_src1,
                    b0_live,
                    b1_live,
                    w_l2_policy,
                    use_evict,
                )
            else:
                _cp_async_commit_group()

        wm_i = warp >> Int32(1)
        wn_i = warp & Int32(1)
        m_row0 = wm_i * Int32(self.warp_rows)
        col0_warp = col_base + wn_i * Int32(32)
        warp_active = (m_row0 < rows) and (col0_warp < Int32(self.intermediate))

        q = lane >> Int32(3)
        r8 = lane & Int32(7)
        a_row = m_row0 + r8 + ((q & Int32(1)) << Int32(3))
        a_half = q >> Int32(1)
        b_row = wn_i * Int32(32) + r8 + ((q >> Int32(1)) << Int32(3))
        b_half = q & Int32(1)

        # Collapsed F8_128x4 weight scale bases (col0_warp is 32-aligned -> stride 16B/row).
        col0_safe = col0_warp if (col0_warp < Int32(self.intermediate)) else Int32(0)
        sb_up_base = s_up_base + _f8_128x4_word_base(
            expert, col0_safe + Int32(2) * c, self.r_tiles_sf, self.k_tiles
        )
        sb_gt_base = (
            s_gt_base
            + _f8_128x4_word_base(
                expert,
                Int32(self.gate_sf_row_off) + col0_safe + Int32(2) * c,
                self.r_tiles_sf,
                self.k_tiles,
            )
            if cutlass.const_expr(self.is_gated)
            else sb_up_base
        )

        # Zero-spill register budget: single-buffered afr + 2-pair ping-pong bfr[8]
        # + on-the-fly fb0/fb1 scalar decode (0 stack spills on both BM=64 and BM=128!).
        acc = cute.make_rmem_tensor((self.mt * self.nt_total * 4,), Float32)
        acc.fill(0)
        afr = cute.make_rmem_tensor((self.mt * 4,), Uint32)
        bfr = cute.make_rmem_tensor((8,), Uint32)
        sa_w = cute.make_rmem_tensor((2 * self.mt,), Uint32)
        sb_c0_w = cute.make_rmem_tensor((self.nt_total,), Uint32)
        sb_c1_w = cute.make_rmem_tensor((self.nt_total,), Uint32)

        # Overlap kt=0 weight scale loads behind prologue cp.async wait.
        if warp_active:
            for nt in cutlass.range_constexpr(4):
                off0 = Int64(8 * nt * 16)
                sb_c0_w[nt] = _ld_nc_u32(sb_up_base + off0)
                sb_c1_w[nt] = _ld_nc_u32(sb_up_base + off0 + Int64(16))
                if cutlass.const_expr(self.is_gated):
                    sb_c0_w[4 + nt] = _ld_nc_u32(sb_gt_base + off0)
                    sb_c1_w[4 + nt] = _ld_nc_u32(sb_gt_base + off0 + Int64(16))

        ring_end = ring + Int32(self.stages * self.stage_bytes)
        ring_ptrs = cute.make_rmem_tensor((2,), Int32)
        ring_ptrs[0] = ring
        ring_ptrs[1] = ring + Int32(((self.stages - 1) % self.stages) * self.stage_bytes)

        for kt in cutlass.range(self.k_tiles, unroll=1):
            stage_ptr = ring_ptrs[0]
            issue_ptr = ring_ptrs[1]
            _cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()

            nxt_kt = Int32(kt) + Int32(self.stages - 1)
            if nxt_kt < Int32(self.k_tiles):
                self._issue_stage(
                    issue_ptr,
                    nxt_kt,
                    tidx,
                    r0,
                    ab_dst0,
                    rows,
                    x_base,
                    ch_off,
                    a_tok,
                    a_sc_src,
                    b_up_src0,
                    b_up_src1,
                    b0_live,
                    b1_live,
                    w_l2_policy,
                    use_evict,
                )
            else:
                _cp_async_commit_group()

            if warp_active:
                for mt in cutlass.range_constexpr(self.mt):
                    sa_w[2 * mt] = _ld_shared_u32(
                        stage_ptr
                        + Int32(self.sa_off)
                        + (m_row0 + Int32(16 * mt) + g) * Int32(4)
                    )
                    sa_w[2 * mt + 1] = _ld_shared_u32(
                        stage_ptr
                        + Int32(self.sa_off)
                        + (m_row0 + Int32(16 * mt + 8) + g) * Int32(4)
                    )
                nxt_sb_kt = Int32(kt) + Int32(1)
                nxt_sf_off = Int64(nxt_sb_kt) * Int64(512)
                for st in cutlass.range_constexpr(4):
                    self._load_a_frags(afr, stage_ptr, a_row, a_half, st)
                    self._load_b_pair(bfr, 0, stage_ptr, b_row, b_half, st, 0)
                    for pair in cutlass.range_constexpr(self.n_pairs):
                        pbuf = pair & 1
                        if cutlass.const_expr(pair + 1 < self.n_pairs):
                            self._load_b_pair(
                                bfr,
                                1 - pbuf,
                                stage_ptr,
                                b_row,
                                b_half,
                                st,
                                pair + 1,
                            )
                        for j in cutlass.range_constexpr(2):
                            nt = 2 * pair + j
                            fb = pbuf * 4 + 2 * j
                            fb0_v = _ue8m0_byte_to_f32_fast(sb_c0_w[nt], st)
                            fb1_v = _ue8m0_byte_to_f32_fast(sb_c1_w[nt], st)
                            if cutlass.const_expr(st == 3):
                                if nxt_sb_kt < Int32(self.k_tiles):
                                    off0 = Int64(8 * (nt & 3) * 16) + nxt_sf_off
                                    if cutlass.const_expr(nt < 4):
                                        sb_c0_w[nt] = _ld_nc_u32(sb_up_base + off0)
                                        sb_c1_w[nt] = _ld_nc_u32(
                                            sb_up_base + off0 + Int64(16)
                                        )
                                    else:
                                        sb_c0_w[nt] = _ld_nc_u32(sb_gt_base + off0)
                                        sb_c1_w[nt] = _ld_nc_u32(
                                            sb_gt_base + off0 + Int64(16)
                                        )
                            for mt in cutlass.range_constexpr(self.mt):
                                fa = mt * 4
                                fa_lo_v = _ue8m0_byte_to_f32_fast(sa_w[2 * mt], st)
                                fa_hi_v = _ue8m0_byte_to_f32_fast(
                                    sa_w[2 * mt + 1], st
                                )
                                o = (mt * self.nt_total + nt) * 4
                                d0, d1, d2, d3 = _mma_k32_promoted(
                                    afr[fa],
                                    afr[fa + 1],
                                    afr[fa + 2],
                                    afr[fa + 3],
                                    bfr[fb],
                                    bfr[fb + 1],
                                    self.use_f16_mma,
                                )
                                acc[o] = _ffma(d0, _fmul_rn(fa_lo_v, fb0_v), acc[o])
                                acc[o + 1] = _ffma(
                                    d1, _fmul_rn(fa_lo_v, fb1_v), acc[o + 1]
                                )
                                acc[o + 2] = _ffma(
                                    d2, _fmul_rn(fa_hi_v, fb0_v), acc[o + 2]
                                )
                                acc[o + 3] = _ffma(
                                    d3, _fmul_rn(fa_hi_v, fb1_v), acc[o + 3]
                                )

            p0 = stage_ptr + Int32(self.stage_bytes)
            p1 = issue_ptr + Int32(self.stage_bytes)
            ring_ptrs[0] = ring if p0 == ring_end else p0
            ring_ptrs[1] = ring if p1 == ring_end else p1

        # Wait for all warps to finish reading ring before epilogue reuses dead ring SMEM.
        _cp_async_wait_group(0)
        cute.arch.sync_threads()

        if warp_active:
            e_i32 = expert.to(Int32)
            eff_a1 = _fmul_rn(alpha1[e_i32], a1_gs[e_i32 & a1_gs_mask])
            a2_g = a2_gs[e_i32 & a2_gs_mask]
            warp_smem = ring + warp * Int32(512)
            col_block_warp = col0_warp >> Int32(5)
            h_row = cute.make_rmem_tensor((8,), Float32)

            for mt in cutlass.range_constexpr(self.mt):
                mt_row0 = m_row0 + Int32(16 * mt)
                if mt_row0 < rows:
                    for half in cutlass.range_constexpr(2):
                        r_loc = Int32(8 * half) + g
                        r_abs = mt_row0 + r_loc
                        amax = Float32(0.0)
                        for nt in cutlass.range_constexpr(4):
                            o_u = (mt * self.nt_total + nt) * 4 + 2 * half
                            o_g = (
                                (mt * self.nt_total + 4 + nt) * 4 + 2 * half
                                if cutlass.const_expr(self.is_gated)
                                else o_u
                            )
                            uv0 = _fmul_rn(acc[o_u], eff_a1)
                            uv1 = _fmul_rn(acc[o_u + 1], eff_a1)
                            gv0 = (
                                _fmul_rn(acc[o_g], eff_a1)
                                if cutlass.const_expr(self.is_gated)
                                else uv0
                            )
                            gv1 = (
                                _fmul_rn(acc[o_g + 1], eff_a1)
                                if cutlass.const_expr(self.is_gated)
                                else uv1
                            )
                            a0 = _fmul_rn(
                                _apply_activation_scalar(
                                    gv0,
                                    uv0,
                                    activation=self.activation,
                                    swiglu_limit=self.swiglu_limit,
                                    swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                    fast_math=self.fast_math,
                                ),
                                a2_g,
                            )
                            a1 = _fmul_rn(
                                _apply_activation_scalar(
                                    gv1,
                                    uv1,
                                    activation=self.activation,
                                    swiglu_limit=self.swiglu_limit,
                                    swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                    fast_math=self.fast_math,
                                ),
                                a2_g,
                            )
                            h_row[2 * nt] = a0
                            h_row[2 * nt + 1] = a1
                            amax = fmax_f32(amax, fmax_f32(fabs_f32(a0), fabs_f32(a1)))
                        # Reduce amax across the 4 lanes c=0..3 (32 elements of row r_abs).
                        amax = fmax_f32(amax, _shfl_xor_f32(amax, 1))
                        amax = fmax_f32(amax, _shfl_xor_f32(amax, 2))
                        byte = Uint32(0)
                        inverse = Float32(0.0)
                        if r_abs < rows and amax > Float32(0.0):
                            _, byte = pow2_ceil_ue8m0(
                                amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                            )
                            inverse = _ue8m0_to_inv_f32_exact(byte)
                        if r_abs < rows and c == Int32(0):
                            _st_u8(
                                int_scale_base
                                + (route_base + Int64(r_abs))
                                * Int64(self.int_scale_stride)
                                + Int64(col_block_warp),
                                byte,
                            )
                        row_smem = warp_smem + r_loc * Int32(32) + c * Int32(2)
                        for nt in cutlass.range_constexpr(4):
                            pk = _cvt_f32x2_to_e4m3x2(
                                h_row[2 * nt] * inverse, h_row[2 * nt + 1] * inverse
                            )
                            _st_shared_u16(row_smem + Int32(8 * nt), pk)
                    cute.arch.sync_warp()
                    # 32 lanes drain 16 rows x 32 bytes in one 16-byte coalesced store/lane!
                    out_r = lane >> Int32(1)
                    out_half = lane & Int32(1)
                    row_g = mt_row0 + out_r
                    if row_g < rows:
                        v0, v1, v2, v3 = _ld_shared_v4_u32(warp_smem + lane * Int32(16))
                        st_global_v4_u32(
                            int_fp8_base
                            + (route_base + Int64(row_g)) * Int64(self.intermediate)
                            + Int64(col0_warp + out_half * Int32(16)),
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    cute.arch.sync_warp()


# ---------------------------------------------------------------------------
# Kernel 4: Prefill FC2 (Normal-AB, BM=64/128, BN=128, BK=128, 8 warps)
# ---------------------------------------------------------------------------


class _Sm89W8A8PrefillFc2Kernel:
    """SM89 W8A8 prefill FC2: 2/3-stage cp.async + ldmatrix.x4 + unlocked FP8 MMA.

    Supports ``BM=64, BN=128`` (2 CTAs/SM, 49.6 KiB) and ``BM=128, BN=64``
    (2 CTAs/SM, 50.1 KiB, 32 acc regs, single-pass ``sOut[128, 68]`` epilogue!)
    as well as ``BM=128, BN=128``. When ``k_tiles == 2`` (e.g. Qwen4 TP2
    ``I = 256``), issues BOTH K128 tiles immediately in the prologue!
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        mma: str,
        scatter_mode: str,
        bm: int = 64,
        bn: int | None = None,
        stages: int | None = None,
        fused_cast: bool = True,
        output_dtype: str = "bfloat16",
        weight_evict_first: bool = True,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.use_f16_mma = mma == "f16"
        self.scatter_mode = str(scatter_mode)
        self.bm = int(bm)
        self.bn = (64 if self.bm == 128 else 128) if bn is None else int(bn)
        self.fused_cast = bool(fused_cast) and (self.scatter_mode == "atomic_f32")
        self.output_dtype = str(output_dtype)
        self.weight_evict_first = bool(weight_evict_first)
        if self.hidden % 128 != 0 or self.intermediate % 32 != 0:
            raise ValueError(
                "SM89 W8A8 prefill FC2 requires hidden % 128 == 0 and intermediate % 32 == 0"
            )
        if self.bm not in (64, 128) or self.bn not in (64, 128):
            raise ValueError(
                f"SM89 W8A8 prefill FC2 requires bm/bn in (64, 128), got bm={self.bm} bn={self.bn}"
            )
        self.warps = 8
        self.threads = 256
        if self.bm == 64:
            self.wm, self.wn = 2, 4
        else:
            self.wm, self.wn = 4, 2
        self.warp_rows = self.bm // self.wm  # 32
        self.warp_cols = self.bn // self.wn  # 32 (BM=64,BN=128 or BM=128,BN=64) or 64
        self.mt = self.warp_rows // 16  # 2
        self.nt = self.warp_cols // 8  # 4 or 8
        self.blocks_h = self.hidden // self.bn
        self.k_blocks = self.intermediate // 32
        self.k_tiles = (self.intermediate + 127) // 128
        self.k_aligned_128 = (self.intermediate % 128) == 0
        self.r_tiles_sf = (self.hidden + 127) // 128
        self.int_scale_stride = _align_up(self.k_blocks, 4)
        self.meta_cols = 3 + self.bm

        self.a_off = 0
        self.b_off = self.bm * 128
        self.sa_off = self.b_off + self.bn * 128
        self.stage_bytes = _align_up(self.sa_off + self.bm * 4, 128)
        if stages is not None:
            self.stages = int(stages)
        else:
            if self.bm == 64 or self.bn == 64 or self.k_tiles <= 2:
                self.stages = 2
            else:
                self.stages = 3
        if self.stages * self.stage_bytes > 101376:
            self.stages = 2
        self.dual_prologue = (self.k_tiles == 2) and (self.stages == 2)
        self.sout_rows = 128 if (self.bm == 128 and self.bn == 64) else 64
        self.sout_stride = self.bn + 4  # 68 or 132 (bank-conflict-free)
        self.n_halves = self.bm // self.sout_rows  # 1 (BM=64 or BN=64) or 2
        sout_bytes = self.sout_rows * self.sout_stride * 4
        self.total_smem_bytes = max(sout_bytes + 16, self.stages * self.stage_bytes)
        # Never force min_blocks_per_mp=2 (which caps regs at 128 and causes stack spills):
        # BM=64, BN=128 and BM=128, BN=64 naturally fit in <=128..136 regs with STACK=0!
        self.min_blocks_per_mp = 1
        self.a_chunks = self.bm // 32  # 2 or 4
        self.b_chunks = self.bn // 32  # 2 or 4

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[
                cute.struct.MemRange[Float32, self.total_smem_bytes // 4], 128
            ],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        a2_gs_ptr: cute.Pointer,
        a2_gs_mask: Int32,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        final_out_ptr: cute.Pointer,
        cast_flags_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        max_groups: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        a2_gs = cute.make_tensor(a2_gs_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        topk_w = cute.make_tensor(
            weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        # Group-inner, h-block-outer grid pins the [M, 128] accum slice in L2.
        klaunch = self.kernel(
            Int64(w2_ptr.toint()),
            Int64(s2_ptr.toint()),
            alpha2,
            a2_gs,
            a2_gs_mask,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            topk_w,
            Int64(out_ptr.toint()),
            Int64(final_out_ptr.toint()),
            Int64(cast_flags_ptr.toint()),
            meta,
            active,
            num_tokens,
        )
        if cutlass.const_expr(self.min_blocks_per_mp > 1):
            klaunch.launch(
                grid=(max_groups, Int32(self.blocks_h), Int32(1)),
                block=(self.threads, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=stream,
            )
        else:
            klaunch.launch(
                grid=(max_groups, Int32(self.blocks_h), Int32(1)),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.jit
    def _fused_cast_block(
        self,
        accum_base: Int64,
        final_out_base: Int64,
        block: Int32,
        num_tokens: Int32,
        tid: Int32,
    ) -> None:
        v8_per_blk = self.bn // 8  # 8 (BN=64) or 16 (BN=128)
        v8_shift = 3 if self.bn == 64 else 4
        v8_mask = v8_per_blk - 1
        total_v8 = Int64(num_tokens) * Int64(v8_per_blk)
        acc_col_off = Int64(block * Int32(self.bn)) * Int64(4)
        out_col_off = Int64(block * Int32(self.bn)) * Int64(2)
        h_acc_bytes = Int64(self.hidden * 4)
        h_out_bytes = Int64(self.hidden * 2)
        idx = Int64(tid)
        while idx < total_v8:
            tok = idx >> Int64(v8_shift)
            vcol = idx & Int64(v8_mask)
            a_addr = accum_base + tok * h_acc_bytes + acc_col_off + vcol * Int64(32)
            v0, v1, v2, v3 = _ld_global_cg_v4_f32(a_addr)
            v4, v5, v6, v7 = _ld_global_cg_v4_f32(a_addr + Int64(16))
            if cutlass.const_expr(self.output_dtype == "bfloat16"):
                pk0 = _pack_bf16x2(v0, v1)
                pk1 = _pack_bf16x2(v2, v3)
                pk2 = _pack_bf16x2(v4, v5)
                pk3 = _pack_bf16x2(v6, v7)
            else:
                pk0 = _pack_f16x2(v0, v1)
                pk1 = _pack_f16x2(v2, v3)
                pk2 = _pack_f16x2(v4, v5)
                pk3 = _pack_f16x2(v6, v7)
            st_global_v4_u32(
                final_out_base + tok * h_out_bytes + out_col_off + vcol * Int64(16),
                pk0,
                pk1,
                pk2,
                pk3,
            )
            idx += Int64(256)

    @cute.jit
    def _zero_out_block(
        self,
        final_out_base: Int64,
        block: Int32,
        num_tokens: Int32,
        tid: Int32,
    ) -> None:
        v8_per_blk = self.bn // 8
        v8_shift = 3 if self.bn == 64 else 4
        v8_mask = v8_per_blk - 1
        total_v8 = Int64(num_tokens) * Int64(v8_per_blk)
        out_col_off = Int64(block * Int32(self.bn)) * Int64(2)
        h_out_bytes = Int64(self.hidden * 2)
        idx = Int64(tid)
        while idx < total_v8:
            tok = idx >> Int64(v8_shift)
            vcol = idx & Int64(v8_mask)
            st_global_v4_u32(
                final_out_base + tok * h_out_bytes + out_col_off + vcol * Int64(16),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            idx += Int64(256)

    @cute.jit
    def _issue_stage(
        self,
        stage_ptr: Int32,
        kt: Int32,
        tidx: Int32,
        r0: Int32,
        ch0: Int32,
        ab_dst0: Int32,
        rows: Int32,
        a_src0: Int64,
        a_sc_src: Int64,
        b_src0: Int64,
        w_l2_policy: Uint64,
        use_evict,
    ) -> None:
        k_byte = Int64(kt) * Int64(128)
        k_live = (
            (kt * Int32(128) + ch0 * Int32(16)) < Int32(self.intermediate)
            if cutlass.const_expr(not self.k_aligned_128)
            else cutlass.Boolean(True)
        )
        i64 = Int64(self.intermediate)
        for i in cutlass.range_constexpr(self.a_chunks):
            r_i = r0 + Int32(32 * i)
            live_a = (r_i < rows) and k_live if cutlass.const_expr(not self.k_aligned_128) else (r_i < rows)
            _cp_async16_zfill(
                stage_ptr + Int32(self.a_off + 32 * i * 128) + ab_dst0,
                a_src0 + Int64(32 * i) * i64 + k_byte,
                live_a,
            )
        if tidx < Int32(self.bm):
            _cp_async4_zfill(
                stage_ptr + Int32(self.sa_off) + tidx * Int32(4),
                a_sc_src + Int64(kt * Int32(4)),
                tidx < rows,
            )
        for i in cutlass.range_constexpr(self.b_chunks):
            dst_b = stage_ptr + Int32(self.b_off + 32 * i * 128) + ab_dst0
            src_b = b_src0 + Int64(32 * i) * i64 + k_byte
            if cutlass.const_expr(self.k_aligned_128):
                if cutlass.const_expr(self.weight_evict_first):
                    if use_evict:
                        cp_async4_shared_global_l2hint(dst_b, src_b, w_l2_policy)
                    else:
                        _cp_async16_l2_uncond(dst_b, src_b)
                else:
                    _cp_async16_l2_uncond(dst_b, src_b)
            else:
                _cp_async16_zfill(dst_b, src_b, k_live)
        _cp_async_commit_group()

    @cute.jit
    def _load_a_frags(
        self,
        afr,
        stage_ptr: Int32,
        a_row: Int32,
        a_half: Int32,
        st: int,
    ) -> None:
        ch = Int32(2 * st) + a_half
        for mt in cutlass.range_constexpr(self.mt):
            row = a_row + Int32(16 * mt)
            addr = (
                stage_ptr
                + Int32(self.a_off)
                + row * Int32(128)
                + ((ch ^ (row & Int32(7))) << Int32(4))
            )
            f = mt * 4
            afr[f], afr[f + 1], afr[f + 2], afr[f + 3] = ldmatrix_m8n8x4_b16(addr)

    @cute.jit
    def _load_b_pair(
        self,
        bfr,
        pbuf: int,
        stage_ptr: Int32,
        b_row: Int32,
        b_half: Int32,
        st: int,
        pair: int,
    ) -> None:
        row = b_row + Int32(16 * pair)
        ch = Int32(2 * st) + b_half
        addr = (
            stage_ptr
            + Int32(self.b_off)
            + row * Int32(128)
            + ((ch ^ (row & Int32(7))) << Int32(4))
        )
        f = pbuf * 4
        bfr[f], bfr[f + 1], bfr[f + 2], bfr[f + 3] = ldmatrix_m8n8x4_b16(addr)

    @cute.jit
    def _drain_sOut(
        self,
        ring: Int32,
        half_r0: Int32,
        rows: Int32,
        row0_h: Int32,
        m_base: Int64,
        meta: cute.Tensor,
        topk_w: cute.Tensor,
        out_base: Int64,
        warp: Int32,
        lane: Int32,
    ) -> None:
        # Each of the 8 warps drains sout_rows/8 rows of sOut[sout_rows, sout_stride].
        for p in cutlass.range_constexpr(self.sout_rows // 8):
            r_loc = Int32(p * 8) + warp
            r_abs = half_r0 + r_loc
            if r_abs < rows:
                orig_r_i32 = Int32(meta[m_base + Int64(3) + Int64(r_abs)])
                orig_r = Int64(orig_r_i32)
                s_row = ring + r_loc * Int32(self.sout_stride * 4)
                if cutlass.const_expr(self.scatter_mode == "atomic_f32"):
                    rw = topk_w[orig_r]
                    tok = Int64(_div_topk(orig_r_i32, self.topk))
                    tok_base = (
                        out_base
                        + tok * Int64(self.hidden * 4)
                        + Int64(row0_h) * Int64(4)
                    )
                    for k4 in cutlass.range_constexpr(self.bn // 32):
                        col_in = Int32(k4 * 32) + lane
                        val = _ld_shared_f32(s_row + col_in * Int32(4))
                        _atomic_add_f32_global(
                            tok_base + Int64(col_in) * Int64(4), _fmul_rn(val, rw)
                        )
                else:
                    route_addr = (
                        out_base
                        + orig_r * Int64(self.hidden * 2)
                        + Int64(row0_h) * Int64(2)
                    )
                    for k2 in cutlass.range_constexpr(self.bn // 64):
                        col_pair = Int32(k2 * 64) + lane * Int32(2)
                        v0 = _ld_shared_f32(s_row + col_pair * Int32(4))
                        v1 = _ld_shared_f32(s_row + (col_pair + Int32(1)) * Int32(4))
                        if cutlass.const_expr(self.scatter_mode == "route_bf16"):
                            pk = _pack_bf16x2(v0, v1)
                        else:
                            pk = _pack_f16x2(v0, v1)
                        _st_global_u32(route_addr + Int64(col_pair) * Int64(2), pk)

    @cute.jit
    def _compute_kt_stage(
        self,
        acc,
        afr,
        bfr,
        sa_w,
        sb_c0_w,
        sb_c1_w,
        stage_ptr: Int32,
        kt: Int32,
        m_row0: Int32,
        g: Int32,
        a_row: Int32,
        a_half: Int32,
        b_row: Int32,
        b_half: Int32,
        sb_base: Int64,
        prefetch_next_sb,
    ) -> None:
        n_pairs = self.nt // 2
        for mt in cutlass.range_constexpr(self.mt):
            sa_w[2 * mt] = _ld_shared_u32(
                stage_ptr
                + Int32(self.sa_off)
                + (m_row0 + Int32(16 * mt) + g) * Int32(4)
            )
            sa_w[2 * mt + 1] = _ld_shared_u32(
                stage_ptr
                + Int32(self.sa_off)
                + (m_row0 + Int32(16 * mt + 8) + g) * Int32(4)
            )
        nxt_sb_kt = Int32(kt) + Int32(1)
        nxt_sf_off = Int64(nxt_sb_kt) * Int64(512)
        for st in cutlass.range_constexpr(4):
            if cutlass.const_expr(self.k_aligned_128) or (
                Int32(kt) * Int32(4) + Int32(st) < Int32(self.k_blocks)
            ):
                self._load_a_frags(afr, stage_ptr, a_row, a_half, st)
                self._load_b_pair(bfr, 0, stage_ptr, b_row, b_half, st, 0)
                for pair in cutlass.range_constexpr(n_pairs):
                    pbuf = pair & 1
                    if cutlass.const_expr(pair + 1 < n_pairs):
                        self._load_b_pair(
                            bfr, 1 - pbuf, stage_ptr, b_row, b_half, st, pair + 1
                        )
                    for j in cutlass.range_constexpr(2):
                        nt = 2 * pair + j
                        fb = pbuf * 4 + 2 * j
                        fb0_v = _ue8m0_byte_to_f32_fast(sb_c0_w[nt], st)
                        fb1_v = _ue8m0_byte_to_f32_fast(sb_c1_w[nt], st)
                        if cutlass.const_expr(st == 3):
                            if prefetch_next_sb and (nxt_sb_kt < Int32(self.k_tiles)):
                                sub_off = (
                                    Int64(
                                        (8 * (nt & 3)) * 16 + (4 if nt >= 4 else 0)
                                    )
                                    + nxt_sf_off
                                )
                                sb_c0_w[nt] = _ld_nc_u32(sb_base + sub_off)
                                sb_c1_w[nt] = _ld_nc_u32(
                                    sb_base + sub_off + Int64(16)
                                )
                        for mt in cutlass.range_constexpr(self.mt):
                            fa = mt * 4
                            fa_lo_v = _ue8m0_byte_to_f32_fast(sa_w[2 * mt], st)
                            fa_hi_v = _ue8m0_byte_to_f32_fast(sa_w[2 * mt + 1], st)
                            o = (mt * self.nt + nt) * 4
                            d0, d1, d2, d3 = _mma_k32_promoted(
                                afr[fa],
                                afr[fa + 1],
                                afr[fa + 2],
                                afr[fa + 3],
                                bfr[fb],
                                bfr[fb + 1],
                                self.use_f16_mma,
                            )
                            acc[o] = _ffma(d0, _fmul_rn(fa_lo_v, fb0_v), acc[o])
                            acc[o + 1] = _ffma(
                                d1, _fmul_rn(fa_lo_v, fb1_v), acc[o + 1]
                            )
                            acc[o + 2] = _ffma(
                                d2, _fmul_rn(fa_hi_v, fb0_v), acc[o + 2]
                            )
                            acc[o + 3] = _ffma(
                                d3, _fmul_rn(fa_hi_v, fb1_v), acc[o + 3]
                            )

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        a2_gs: cute.Tensor,
        a2_gs_mask: Int32,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_w: cute.Tensor,
        out_base: Int64,
        final_out_base: Int64,
        cast_flags_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        num_tokens: Int32,
    ) -> None:
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(
            storage.ring.get_tensor(cute.make_layout((4,))).iterator
        )
        group = Int32(cute.arch.block_idx()[0])
        block = Int32(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])
        active_g = Int32(active[0])

        if cutlass.const_expr(self.fused_cast):
            if active_g == Int32(0):
                if group == Int32(0):
                    self._zero_out_block(final_out_base, block, num_tokens, tidx)

        if group < active_g:
            m_base = Int64(group) * Int64(self.meta_cols)
            expert = Int64(meta[m_base])
            rows = Int32(meta[m_base + Int64(1)])
            route_base = Int64(meta[m_base + Int64(2)])
            if rows > Int32(0):
                self._run_tile(
                    w_base,
                    s_base,
                    alpha2,
                    a2_gs,
                    a2_gs_mask,
                    int_fp8_base,
                    int_scale_base,
                    topk_w,
                    out_base,
                    final_out_base,
                    cast_flags_base,
                    meta,
                    ring,
                    group,
                    block,
                    tidx,
                    active_g,
                    m_base,
                    expert,
                    rows,
                    route_base,
                    num_tokens,
                )

    @cute.jit
    def _run_tile(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        a2_gs: cute.Tensor,
        a2_gs_mask: Int32,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_w: cute.Tensor,
        out_base: Int64,
        final_out_base: Int64,
        cast_flags_base: Int64,
        meta: cute.Tensor,
        ring: Int32,
        group: Int32,
        block: Int32,
        tidx: Int32,
        active_g: Int32,
        m_base: Int64,
        expert: Int64,
        rows: Int32,
        route_base: Int64,
        num_tokens: Int32,
    ) -> None:
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        use_evict = cutlass.Boolean(self.weight_evict_first)
        if cutlass.const_expr(self.weight_evict_first):
            if (group + Int32(1)) < active_g:
                next_e = Int64(meta[Int64(group + Int32(1)) * Int64(self.meta_cols)])
                if next_e == expert:
                    use_evict = cutlass.Boolean(False)

        row0_h = block * Int32(self.bn)
        r0 = tidx >> Int32(3)
        ch0 = tidx & Int32(7)
        ab_dst0 = r0 * Int32(128) + ((ch0 ^ (r0 & Int32(7))) << Int32(4))
        i64 = Int64(self.intermediate)
        ch_off = Int64(ch0 * Int32(16))
        a_src0 = int_fp8_base + (route_base + Int64(r0)) * i64 + ch_off
        a_sc_src = (
            int_scale_base
            + (route_base + Int64(tidx)) * Int64(self.int_scale_stride)
        )
        b_src0 = (
            w_base
            + expert * Int64(self.hidden * self.intermediate)
            + Int64(row0_h + r0) * i64
            + ch_off
        )

        wm_i = warp // Int32(self.wn)
        wn_i = warp % Int32(self.wn)
        m_row0 = wm_i * Int32(self.warp_rows)
        warp_active = m_row0 < rows

        q = lane >> Int32(3)
        r8 = lane & Int32(7)
        a_row = m_row0 + r8 + ((q & Int32(1)) << Int32(3))
        a_half = q >> Int32(1)
        b_row = wn_i * Int32(self.warp_cols) + r8 + ((q >> Int32(1)) << Int32(3))
        b_half = q & Int32(1)

        sb_base = s_base + _f8_128x4_word_base(
            expert,
            row0_h + wn_i * Int32(self.warp_cols) + Int32(2) * c,
            self.r_tiles_sf,
            self.k_tiles,
        )

        use_pp = self.min_blocks_per_mp == 1
        acc = cute.make_rmem_tensor((self.mt * self.nt * 4,), Float32)
        acc.fill(0)
        afr = cute.make_rmem_tensor((self.mt * 4,), Uint32)
        bfr = cute.make_rmem_tensor((8 if use_pp else 4,), Uint32)
        sa_w = cute.make_rmem_tensor((2 * self.mt,), Uint32)
        sb_c0_w = cute.make_rmem_tensor((self.nt if use_pp else 1,), Uint32)
        sb_c1_w = cute.make_rmem_tensor((self.nt if use_pp else 1,), Uint32)

        if cutlass.const_expr(self.dual_prologue):
            # Issue BOTH K128 tiles immediately in prologue (zero stalls at I=256!).
            self._issue_stage(
                ring,
                Int32(0),
                tidx,
                r0,
                ch0,
                ab_dst0,
                rows,
                a_src0,
                a_sc_src,
                b_src0,
                w_l2_policy,
                use_evict,
            )
            self._issue_stage(
                ring + Int32(self.stage_bytes),
                Int32(1),
                tidx,
                r0,
                ch0,
                ab_dst0,
                rows,
                a_src0,
                a_sc_src,
                b_src0,
                w_l2_policy,
                use_evict,
            )
            if cutlass.const_expr(use_pp):
                if warp_active:
                    for nt in cutlass.range_constexpr(self.nt):
                        sub_off = Int64((8 * (nt & 3)) * 16 + (4 if nt >= 4 else 0))
                        sb_c0_w[nt] = _ld_nc_u32(sb_base + sub_off)
                        sb_c1_w[nt] = _ld_nc_u32(sb_base + sub_off + Int64(16))
            _cp_async_wait_group(1)
            cute.arch.sync_threads()
            if warp_active:
                self._compute_kt_stage(
                    acc,
                    afr,
                    bfr,
                    sa_w,
                    sb_c0_w,
                    sb_c1_w,
                    ring,
                    Int32(0),
                    m_row0,
                    g,
                    a_row,
                    a_half,
                    b_row,
                    b_half,
                    sb_base,
                    cutlass.Boolean(True),
                )
            _cp_async_wait_group(0)
            cute.arch.sync_threads()
            if warp_active:
                self._compute_kt_stage(
                    acc,
                    afr,
                    bfr,
                    sa_w,
                    sb_c0_w,
                    sb_c1_w,
                    ring + Int32(self.stage_bytes),
                    Int32(1),
                    m_row0,
                    g,
                    a_row,
                    a_half,
                    b_row,
                    b_half,
                    sb_base,
                    cutlass.Boolean(False),
                )
        else:
            for s in cutlass.range_constexpr(self.stages - 1):
                if s < self.k_tiles:
                    self._issue_stage(
                        ring + Int32(s * self.stage_bytes),
                        Int32(s),
                        tidx,
                        r0,
                        ch0,
                        ab_dst0,
                        rows,
                        a_src0,
                        a_sc_src,
                        b_src0,
                        w_l2_policy,
                        use_evict,
                    )
                else:
                    _cp_async_commit_group()
            if cutlass.const_expr(use_pp):
                if warp_active:
                    for nt in cutlass.range_constexpr(self.nt):
                        sub_off = Int64((8 * (nt & 3)) * 16 + (4 if nt >= 4 else 0))
                        sb_c0_w[nt] = _ld_nc_u32(sb_base + sub_off)
                        sb_c1_w[nt] = _ld_nc_u32(sb_base + sub_off + Int64(16))
            ring_end = ring + Int32(self.stages * self.stage_bytes)
            ring_ptrs = cute.make_rmem_tensor((2,), Int32)
            ring_ptrs[0] = ring
            ring_ptrs[1] = ring + Int32(
                ((self.stages - 1) % self.stages) * self.stage_bytes
            )
            for kt in cutlass.range(self.k_tiles, unroll=1):
                stage_ptr = ring_ptrs[0]
                issue_ptr = ring_ptrs[1]
                _cp_async_wait_group(self.stages - 2)
                cute.arch.sync_threads()

                nxt_kt = Int32(kt) + Int32(self.stages - 1)
                if nxt_kt < Int32(self.k_tiles):
                    self._issue_stage(
                        issue_ptr,
                        nxt_kt,
                        tidx,
                        r0,
                        ch0,
                        ab_dst0,
                        rows,
                        a_src0,
                        a_sc_src,
                        b_src0,
                        w_l2_policy,
                        use_evict,
                    )
                else:
                    _cp_async_commit_group()

                if warp_active:
                    self._compute_kt_stage(
                        acc,
                        afr,
                        bfr,
                        sa_w,
                        sb_c0_w,
                        sb_c1_w,
                        stage_ptr,
                        Int32(kt),
                        m_row0,
                        g,
                        a_row,
                        a_half,
                        b_row,
                        b_half,
                        sb_base,
                        cutlass.Boolean(True),
                    )
                p0 = stage_ptr + Int32(self.stage_bytes)
                p1 = issue_ptr + Int32(self.stage_bytes)
                ring_ptrs[0] = ring if p0 == ring_end else p0
                ring_ptrs[1] = ring if p1 == ring_end else p1
            _cp_async_wait_group(0)

        cute.arch.sync_threads()

        # Epilogue: stage into sOut[sout_rows, sout_stride] f32 in dead ring SMEM.
        e_i32 = expert.to(Int32)
        eff_a2 = alpha2[e_i32]
        col_w0 = wn_i * Int32(self.warp_cols) + Int32(2) * c
        for half_i in cutlass.range_constexpr(self.n_halves):
            half_r0 = Int32(half_i * self.sout_rows)
            if half_r0 < rows:
                in_half = (
                    cutlass.Boolean(True)
                    if cutlass.const_expr(self.n_halves == 1)
                    else (
                        (m_row0 >= half_r0)
                        and (m_row0 < half_r0 + Int32(self.sout_rows))
                    )
                )
                if warp_active and in_half:
                    r_base_half = (
                        m_row0
                        if cutlass.const_expr(self.n_halves == 1)
                        else (m_row0 - half_r0)
                    )
                    for mt in cutlass.range_constexpr(self.mt):
                        r_lo = r_base_half + Int32(16 * mt) + g
                        r_hi = r_lo + Int32(8)
                        for nt in cutlass.range_constexpr(self.nt):
                            o = (mt * self.nt + nt) * 4
                            col = col_w0 + Int32(8 * nt)
                            if half_r0 + r_lo < rows:
                                row_off = r_lo * Int32(self.sout_stride) + col
                                _st_shared_f32(
                                    ring + row_off * Int32(4), _fmul_rn(acc[o], eff_a2)
                                )
                                _st_shared_f32(
                                    ring + (row_off + Int32(1)) * Int32(4),
                                    _fmul_rn(acc[o + 1], eff_a2),
                                )
                            if half_r0 + r_hi < rows:
                                row_off = r_hi * Int32(self.sout_stride) + col
                                _st_shared_f32(
                                    ring + row_off * Int32(4),
                                    _fmul_rn(acc[o + 2], eff_a2),
                                )
                                _st_shared_f32(
                                    ring + (row_off + Int32(1)) * Int32(4),
                                    _fmul_rn(acc[o + 3], eff_a2),
                                )
                cute.arch.sync_threads()
                self._drain_sOut(
                    ring,
                    half_r0,
                    rows,
                    row0_h,
                    m_base,
                    meta,
                    topk_w,
                    out_base,
                    warp,
                    lane,
                )
                if cutlass.const_expr(self.n_halves > 1 or self.fused_cast):
                    cute.arch.sync_threads()

        if cutlass.const_expr(self.fused_cast):
            # Reuse ring[0..3] for CTA-uniform arrival broadcast.
            if tidx == Int32(0):
                _fence_acq_rel_gpu()
                prev = _atomic_add_gpu_u32(
                    cast_flags_base + Int64(block) * Int64(4), Uint32(1)
                )
                _st_shared_u32(
                    ring, Uint32(1) if prev == Uint32(active_g - Int32(1)) else Uint32(0)
                )
            cute.arch.sync_threads()
            if _ld_shared_u32(ring) != Uint32(0):
                self._fused_cast_block(out_base, final_out_base, block, num_tokens, tidx)


# ---------------------------------------------------------------------------
# Scratch Sizing, Compilation, and Host Dispatch
# ---------------------------------------------------------------------------


def sm89_w8a8_scratch_nbytes(
    *,
    max_tokens: int,
    num_topk: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    deterministic_output: bool = False,
    raw_routes: bool = False,
    prequantized_input: bool = False,
    sm_count: int | None = None,
) -> int:
    """Exact upper-bound byte capacity for the SM89 W8A8 MoE scratch arena."""
    m = max(1, int(max_tokens))
    topk = max(1, int(num_topk))
    routes = m * topk
    h = int(hidden_size)
    i = int(intermediate_size)
    prefill = sm89_w8a8_use_prefill(m)
    group_m = (
        sm89_w8a8_prefill_bm(m, num_topk=topk, num_experts=num_experts)
        if prefill
        else _DECODE_GROUP_M
    )
    max_g = sm89_max_groups(m, topk, num_experts, group_m)

    total = 0

    def reserve(nbytes: int, align: int = _ALIGN) -> None:
        nonlocal total
        total = _align_up(total, align) + int(nbytes)

    if not prequantized_input:
        reserve(m * h)  # x_fp8
        reserve(m * (h // 32))  # x_scale
        reserve(_input_scale_mma_bytes(m, h))  # dummy mma scale buf
    reserve(routes * i)  # int_fp8
    reserve(routes * _align_up(i // 32, 4))  # int_scale
    meta_cols = _sm89_meta_cols(group_m, not prefill)
    reserve(max_g * meta_cols * 4)  # metadata
    reserve(16)  # active_groups
    reserve(routes * 4)  # route_valid
    if not prefill:
        reserve(routes * h * 4)  # fc2 FP32 route partials
        # Worst-case k_split scratch across live m <= max_tokens (including m1/m4 buckets).
        blocks_i = i // 32
        sms = int(sm_count) if sm_count is not None else 144
        worst_split_bytes = 0
        worst_flag_bytes = 0
        for cand_m in {m, min(m, 4), 1}:
            ks = sm89_w8a8_decode_fc1_ksplit(
                cand_m,
                hidden_size=h,
                intermediate_size=i,
                num_topk=topk,
                num_experts=num_experts,
                sm_count=sms,
            )
            if ks > 1:
                cg = sm89_max_groups(cand_m, topk, num_experts, _DECODE_GROUP_M)
                worst_split_bytes = max(worst_split_bytes, cg * blocks_i * ks * 2048)
                worst_flag_bytes = max(worst_flag_bytes, cg * blocks_i * 4)
        if worst_split_bytes > 0:
            reserve(worst_split_bytes)
            reserve(worst_flag_bytes)
        reserve(max(1, h // 64) * 4)  # aux_flags for fused decode reduce
    else:
        reserve(max(16, (2 + h // 64) * 4))  # aux_flags for fused cast (bn=64 or 128)
        if raw_routes:
            pass
        elif deterministic_output:
            reserve(routes * h * 2)  # BF16/FP16 route partials
        else:
            reserve(m * h * 4)  # atomic FP32 accum [M, H]
    return _align_up(total, 256)


@dataclass(frozen=True)
class Sm89W8A8Launches:
    """Prepared native SM89 W8A8 MXFP8 MoE program bundle."""

    prefill: bool
    group_m: int
    output_dtype: str
    scatter_mode: str
    raw_routes: bool
    is_gated: bool
    split_fc1_scales: bool
    quantize: object | None
    route_group: MappingProxyType
    fc1: object
    fc1_k_split: int
    fc1_m1: object | None
    fc1_m1_k_split: int
    fc1_m4: object | None
    fc1_m4_k_split: int
    fc2: object
    fc2_bn: int
    fc2_fused_reduce: bool
    fc2_m4: object | None
    fc2_m4_bn: int
    fc2_m4_fused_reduce: bool
    fc2_m16: object | None
    fc2_m16_bn: int
    fc2_m16_fused_reduce: bool
    prefill_fused_cast: bool
    reduce_or_cast: object | None


@program_cache
def _compile_w8a8_decode_fc1(
    ordinal: int,
    hidden: int,
    intermediate: int,
    topk: int,
    activation: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    fast_math: bool,
    mma: str,
    k_split: int,
    stages: int | None,
    weight_evict_first: bool,
):
    kernel = _Sm89W8A8DecodeFc1Kernel(
        hidden=hidden,
        intermediate=intermediate,
        topk=topk,
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        fast_math=fast_math,
        mma=mma,
        k_split=k_split,
        stages=stages,
        weight_evict_first=weight_evict_first,
    )
    key = (
        int(hidden),
        int(intermediate),
        int(topk),
        str(activation),
        None if swiglu_limit is None else float(swiglu_limit),
        bool(swiglu_clamp_after_silu),
        bool(fast_math),
        str(mma),
        int(k_split),
        kernel.stages,
        bool(weight_evict_first),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w8a8_decode_fc1", 3, key),
        )


@program_cache
def _compile_w8a8_decode_fc2(
    ordinal: int,
    hidden: int,
    intermediate: int,
    topk: int,
    mma: str,
    bn: int,
    stages: int | None,
    fused_reduce: bool,
    output_dtype: str,
    weight_evict_first: bool,
):
    kernel = _Sm89W8A8DecodeFc2Kernel(
        hidden=hidden,
        intermediate=intermediate,
        topk=topk,
        mma=mma,
        bn=bn,
        stages=stages,
        fused_reduce=fused_reduce,
        output_dtype=output_dtype,
        weight_evict_first=weight_evict_first,
    )
    key = (
        int(hidden),
        int(intermediate),
        int(topk),
        str(mma),
        int(bn),
        kernel.stages,
        bool(fused_reduce),
        str(output_dtype),
        bool(weight_evict_first),
    )
    out_t = _cute_out_type(output_dtype)
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(out_t, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w8a8_decode_fc2", 3, key),
        )


@program_cache
def _compile_w8a8_prefill_fc1(
    ordinal: int,
    hidden: int,
    intermediate: int,
    topk: int,
    activation: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    fast_math: bool,
    mma: str,
    bm: int,
    stages: int | None,
    weight_evict_first: bool,
):
    kernel = _Sm89W8A8PrefillFc1Kernel(
        hidden=hidden,
        intermediate=intermediate,
        topk=topk,
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        fast_math=fast_math,
        mma=mma,
        bm=bm,
        stages=stages,
        weight_evict_first=weight_evict_first,
    )
    key = (
        int(hidden),
        int(intermediate),
        int(topk),
        str(activation),
        None if swiglu_limit is None else float(swiglu_limit),
        bool(swiglu_clamp_after_silu),
        bool(fast_math),
        str(mma),
        int(bm),
        kernel.stages,
        bool(weight_evict_first),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w8a8_prefill_fc1", 6, key),
        )


@program_cache
def _compile_w8a8_prefill_fc2(
    ordinal: int,
    hidden: int,
    intermediate: int,
    topk: int,
    mma: str,
    scatter_mode: str,
    bm: int,
    bn: int,
    stages: int | None,
    fused_cast: bool,
    output_dtype: str,
    weight_evict_first: bool,
):
    kernel = _Sm89W8A8PrefillFc2Kernel(
        hidden=hidden,
        intermediate=intermediate,
        topk=topk,
        mma=mma,
        scatter_mode=scatter_mode,
        bm=bm,
        bn=bn,
        stages=stages,
        fused_cast=fused_cast,
        output_dtype=output_dtype,
        weight_evict_first=weight_evict_first,
    )
    key = (
        int(hidden),
        int(intermediate),
        int(topk),
        str(mma),
        str(scatter_mode),
        int(bm),
        int(bn),
        kernel.stages,
        bool(fused_cast),
        str(output_dtype),
        bool(weight_evict_first),
    )
    out_t = (
        Float32
        if scatter_mode == "atomic_f32"
        else _cute_out_type(output_dtype)
    )
    final_t = _cute_out_type(output_dtype)
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(out_t, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(final_t, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w8a8_prefill_fc2", 6, key),
        )


def compile_sm89_w8a8_moe(
    *,
    ordinal: int,
    max_tokens: int,
    num_topk: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    io_dtype: torch.dtype,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = True,
    deterministic_output: bool = False,
    raw_routes: bool = False,
    prequantized_input: bool = False,
) -> Sm89W8A8Launches:
    """Compile and attach all native programs for one SM89 W8A8 MXFP8 MoE capacity."""
    max_tokens = max(1, int(max_tokens))
    num_topk = int(num_topk)
    num_experts = int(num_experts)
    hidden_size = int(hidden_size)
    intermediate_size = int(intermediate_size)
    act_norm = normalize_moe_activation(activation)
    if act_norm not in ("silu", "situ", "relu2"):
        raise ValueError(
            f"SM89 W8A8 MoE does not support activation {act_norm!r}; "
            "supported activations are 'silu', 'situ', and 'relu2'"
        )
    if io_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"SM89 W8A8 MoE requires bfloat16 or float16 I/O, got {io_dtype}"
        )
    gated = is_gated_moe_activation(act_norm)
    split_fc1_scales = gated and (intermediate_size % 128 != 0)
    prefill = sm89_w8a8_use_prefill(max_tokens)
    mma = sm89_w8a8_prefill_mma_mode() if prefill else sm89_w8a8_decode_mma_mode()
    device = torch.device("cuda", ordinal)
    sm_count = get_active_sm_count(device)
    weight_evict = sm89_w8a8_weight_evict_first()
    dtype_name = "bfloat16" if io_dtype == torch.bfloat16 else "float16"

    if prefill:
        group_m = sm89_w8a8_prefill_bm(
            max_tokens, num_topk=num_topk, num_experts=num_experts
        )
        stages_ov = sm89_w8a8_prefill_stages_override()
        scatter_mode = (
            ("route_bf16" if dtype_name == "bfloat16" else "route_fp16")
            if (raw_routes or deterministic_output)
            else "atomic_f32"
        )
        prefill_fused_cast = (
            scatter_mode == "atomic_f32" and sm89_w8a8_prefill_fused_cast_enabled()
        )
        rg_wide = True
        rg_warp_only = False
    else:
        group_m = _DECODE_GROUP_M
        stages_ov = None
        scatter_mode = "route_f32"
        prefill_fused_cast = False
        rg_wide = False
        rg_warp_only = (max_tokens * num_topk <= 64) and (num_experts <= 512)

    route_group = {
        (ids_dtype, mapped): _compile_route_group(
            ordinal,
            num_experts,
            group_m,
            ids_dtype == torch.int64,
            mapped,
            wide=rg_wide,
            w12c=not prefill,
            warp_only=rg_warp_only,
            w13c=not prefill,
        )
        for ids_dtype in (torch.int32, torch.int64)
        for mapped in (False, True)
    }

    quantize = None
    if not prequantized_input:
        from b12x._lib.quant.mxfp8_rows import (
            _get_compiled_mxfp8_rows_quant,
            mxfp8_rows_quant_launch_options,
        )

        subgroup, threads = mxfp8_rows_quant_launch_options(max_tokens, "linear")
        quantize = _get_compiled_mxfp8_rows_quant(
            hidden_size,
            io_dtype,
            subgroup,
            threads,
            "linear",
            device_ordinal=ordinal,
            sm_count=sm_count,
            release_dependents=False,
        )

    fc1_m1 = None
    fc1_m1_ks = 1
    fc1_m4 = None
    fc1_m4_ks = 1
    fc2_m4 = None
    fc2_m4_bn = 64
    fc2_m4_fr = False
    fc2_m16 = None
    fc2_m16_bn = 128
    fc2_m16_fr = False

    if prefill:
        fc1_ks = 1
        fc1 = _compile_w8a8_prefill_fc1(
            ordinal,
            hidden_size,
            intermediate_size,
            num_topk,
            act_norm,
            swiglu_limit,
            swiglu_clamp_after_silu,
            fast_math,
            mma,
            group_m,
            stages_ov,
            weight_evict,
        )
        fc2_bn = sm89_w8a8_prefill_fc2_bn(group_m)
        fc2_fr = False
        fc2 = _compile_w8a8_prefill_fc2(
            ordinal,
            hidden_size,
            intermediate_size,
            num_topk,
            mma,
            scatter_mode,
            group_m,
            fc2_bn,
            stages_ov,
            prefill_fused_cast,
            dtype_name,
            weight_evict,
        )
        if raw_routes:
            reduce_or_cast = None
        elif scatter_mode == "atomic_f32":
            reduce_or_cast = (
                None
                if prefill_fused_cast
                else _compile_cast_f32_out(ordinal, hidden_size, dtype_name)
            )
        else:
            reduce_or_cast = _compile_topk_reduce(
                ordinal,
                hidden_size,
                num_topk,
                dtype_name,
                dtype_name,
                False,
            )
    else:
        decode_stages_ov = sm89_w8a8_decode_stages_override()
        fc1_ks = sm89_w8a8_decode_fc1_ksplit(
            max_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_topk=num_topk,
            num_experts=num_experts,
            sm_count=sm_count,
        )
        fc1 = _compile_w8a8_decode_fc1(
            ordinal,
            hidden_size,
            intermediate_size,
            num_topk,
            act_norm,
            swiglu_limit,
            swiglu_clamp_after_silu,
            fast_math,
            mma,
            fc1_ks,
            decode_stages_ov,
            weight_evict,
        )
        # Precompile small-M fast buckets so live counts 1..4 inside larger capacity
        # plans stay 100% SM-saturated under frozen kernel resolution.
        if max_tokens > 1:
            m1_ks = sm89_w8a8_decode_fc1_ksplit(
                1,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_topk=num_topk,
                num_experts=num_experts,
                sm_count=sm_count,
            )
            if m1_ks != fc1_ks:
                fc1_m1_ks = m1_ks
                fc1_m1 = _compile_w8a8_decode_fc1(
                    ordinal,
                    hidden_size,
                    intermediate_size,
                    num_topk,
                    act_norm,
                    swiglu_limit,
                    swiglu_clamp_after_silu,
                    fast_math,
                    mma,
                    m1_ks,
                    decode_stages_ov,
                    weight_evict,
                )
        if max_tokens > 4:
            m4_ks = sm89_w8a8_decode_fc1_ksplit(
                4,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_topk=num_topk,
                num_experts=num_experts,
                sm_count=sm_count,
            )
            if m4_ks != fc1_ks and m4_ks != fc1_m1_ks:
                fc1_m4_ks = m4_ks
                fc1_m4 = _compile_w8a8_decode_fc1(
                    ordinal,
                    hidden_size,
                    intermediate_size,
                    num_topk,
                    act_norm,
                    swiglu_limit,
                    swiglu_clamp_after_silu,
                    fast_math,
                    mma,
                    m4_ks,
                    decode_stages_ov,
                    weight_evict,
                )

        fused_ok = (not raw_routes) and sm89_w8a8_decode_fused_reduce_enabled()
        fc2_bn = sm89_w8a8_decode_fc2_bn(
            max_tokens,
            hidden_size=hidden_size,
            num_topk=num_topk,
            num_experts=num_experts,
            sm_count=sm_count,
        )
        fc2_fr = fused_ok and (max_tokens <= 64)
        fc2 = _compile_w8a8_decode_fc2(
            ordinal,
            hidden_size,
            intermediate_size,
            num_topk,
            mma,
            fc2_bn,
            decode_stages_ov,
            fc2_fr,
            dtype_name,
            weight_evict,
        )
        if max_tokens > 4:
            m4_bn = sm89_w8a8_decode_fc2_bn(
                4,
                hidden_size=hidden_size,
                num_topk=num_topk,
                num_experts=num_experts,
                sm_count=sm_count,
            )
            m4_fr = fused_ok
            if m4_bn != fc2_bn or m4_fr != fc2_fr:
                fc2_m4_bn = m4_bn
                fc2_m4_fr = m4_fr
                fc2_m4 = _compile_w8a8_decode_fc2(
                    ordinal,
                    hidden_size,
                    intermediate_size,
                    num_topk,
                    mma,
                    m4_bn,
                    decode_stages_ov,
                    m4_fr,
                    dtype_name,
                    weight_evict,
                )
        if max_tokens > 16:
            m16_bn = sm89_w8a8_decode_fc2_bn(
                16,
                hidden_size=hidden_size,
                num_topk=num_topk,
                num_experts=num_experts,
                sm_count=sm_count,
            )
            m16_fr = fused_ok
            if (m16_bn != fc2_bn or m16_fr != fc2_fr) and (
                fc2_m4 is None or m16_bn != fc2_m4_bn or m16_fr != fc2_m4_fr
            ):
                fc2_m16_bn = m16_bn
                fc2_m16_fr = m16_fr
                fc2_m16 = _compile_w8a8_decode_fc2(
                    ordinal,
                    hidden_size,
                    intermediate_size,
                    num_topk,
                    mma,
                    m16_bn,
                    decode_stages_ov,
                    m16_fr,
                    dtype_name,
                    weight_evict,
                )

        need_standalone_reduce = raw_routes or (not fc2_fr)
        reduce_or_cast = (
            _compile_topk_reduce(
                ordinal,
                hidden_size,
                num_topk,
                "float32",
                dtype_name,
                raw_routes,
            )
            if need_standalone_reduce
            else None
        )

    bundle = Sm89W8A8Launches(
        prefill=prefill,
        group_m=group_m,
        output_dtype=dtype_name,
        scatter_mode=scatter_mode,
        raw_routes=bool(raw_routes),
        is_gated=gated,
        split_fc1_scales=split_fc1_scales,
        quantize=quantize,
        route_group=MappingProxyType(route_group),
        fc1=fc1,
        fc1_k_split=fc1_ks,
        fc1_m1=fc1_m1,
        fc1_m1_k_split=fc1_m1_ks,
        fc1_m4=fc1_m4,
        fc1_m4_k_split=fc1_m4_ks,
        fc2=fc2,
        fc2_bn=fc2_bn,
        fc2_fused_reduce=fc2_fr,
        fc2_m4=fc2_m4,
        fc2_m4_bn=fc2_m4_bn,
        fc2_m4_fused_reduce=fc2_m4_fr,
        fc2_m16=fc2_m16,
        fc2_m16_bn=fc2_m16_bn,
        fc2_m16_fused_reduce=fc2_m16_fr,
        prefill_fused_cast=prefill_fused_cast,
        reduce_or_cast=reduce_or_cast,
    )
    programs = [*route_group.values(), fc1, fc2]
    for extra in (quantize, fc1_m1, fc1_m4, fc2_m4, fc2_m16, reduce_or_cast):
        if extra is not None:
            programs.append(extra)
    return attach_programs(bundle, *programs)


def launch_sm89_w8a8_moe(
    *,
    launches: Sm89W8A8Launches,
    scratch: torch.Tensor,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w13_gate_scales: torch.Tensor | None,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    route_expert_map: torch.Tensor | None = None,
    prequant_a_values: torch.Tensor | None = None,
    prequant_a_scales: torch.Tensor | None = None,
    a_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute prepared SM89 W8A8 MXFP8 MoE over caller-owned scratch."""
    has_sidecars = validate_mxfp8_sidecars(
        a,
        prequant_a_values,
        prequant_a_scales,
        hidden_size=hidden_size,
        a_scales=a_scales,
    )
    m = int(a.shape[0])
    num_topk = int(topk_ids.shape[1])
    routes = m * num_topk
    h = int(hidden_size)
    i = int(intermediate_size)
    if m == 0:
        return output

    stream = current_cuda_stream()
    if not scratch.is_contiguous() or scratch.data_ptr() % _ALIGN:
        raise ValueError("SM89 MoE scratch must be contiguous and 16-byte aligned")
    arena = scratch.view(torch.uint8).view(-1)
    off = 0

    def take_slice(nbytes: int, align: int = _ALIGN) -> torch.Tensor:
        nonlocal off
        off = _align_up(off, align)
        if off + nbytes > arena.numel():
            raise ValueError(
                "SM89 MoE scratch is smaller than the live launch requires"
            )
        sl = arena[off : off + nbytes]
        off += nbytes
        return sl

    def take(nbytes: int, align: int = _ALIGN) -> int:
        return take_slice(nbytes, align).data_ptr()

    # 1. Input MXFP8 activation (prequantized or on-the-fly linear row quant).
    if has_sidecars:
        x_ptr = prequant_a_values.data_ptr()
        xs_ptr = prequant_a_scales.data_ptr()
    elif a_scales is not None:
        x_ptr = a.data_ptr()
        xs_ptr = a_scales.data_ptr()
    else:
        x_buf = take_slice(m * h)
        xs_buf = take_slice(m * (h // 32))
        dummy_mma_buf = take_slice(_input_scale_mma_bytes(m, h))
        if launches.quantize is None:
            raise RuntimeError(
                "SM89 W8A8 MoE requires a prepared MXFP8 input quantizer"
            )
        launches.quantize(a, x_buf, xs_buf, dummy_mma_buf)
        x_ptr = x_buf.data_ptr()
        xs_ptr = xs_buf.data_ptr()

    # 2. Select decode bucket if live m < capacity.
    if not launches.prefill:
        if launches.fc1_m1 is not None and m <= 1:
            fc1_prog = launches.fc1_m1
            eff_fc1_ks = launches.fc1_m1_k_split
        elif launches.fc1_m4 is not None and m <= 4:
            fc1_prog = launches.fc1_m4
            eff_fc1_ks = launches.fc1_m4_k_split
        else:
            fc1_prog = launches.fc1
            eff_fc1_ks = launches.fc1_k_split

        if launches.fc2_m4 is not None and m <= 4:
            fc2_prog = launches.fc2_m4
            eff_fc2_bn = launches.fc2_m4_bn
            eff_fused_reduce = launches.fc2_m4_fused_reduce
        elif launches.fc2_m16 is not None and m <= 16:
            fc2_prog = launches.fc2_m16
            eff_fc2_bn = launches.fc2_m16_bn
            eff_fused_reduce = launches.fc2_m16_fused_reduce
        else:
            fc2_prog = launches.fc2
            eff_fc2_bn = launches.fc2_bn
            eff_fused_reduce = launches.fc2_fused_reduce
    else:
        fc1_prog = launches.fc1
        eff_fc1_ks = 1
        fc2_prog = launches.fc2
        eff_fc2_bn = launches.fc2_bn
        eff_fused_reduce = False

    # 3. Partition caller-owned scratch arena.
    int_fp8_ptr = take(routes * i)
    int_scale_ptr = take(routes * _align_up(i // 32, 4))
    max_g = sm89_max_groups(m, num_topk, num_experts, launches.group_m)
    meta_cols = _sm89_meta_cols(launches.group_m, not launches.prefill)
    meta_ptr = take(max_g * meta_cols * 4)
    active_ptr = take(16)
    valid_ptr = take(routes * 4)

    fc1_split_scratch_ptr = active_ptr
    fc1_split_flags_ptr = active_ptr
    num_fc1_flags = 0
    aux_flags_ptr = active_ptr
    num_aux_flags = 0

    if not launches.prefill:
        fc2_out_ptr = take(routes * h * 4)
        fc2_out_type = Float32
        if eff_fc1_ks > 1:
            num_fc1_pairs = max_g * (i // 32)
            fc1_split_scratch_ptr = take(num_fc1_pairs * eff_fc1_ks * 2048)
            fc1_split_flags_ptr = take(num_fc1_pairs * 4)
            num_fc1_flags = num_fc1_pairs
        if eff_fused_reduce:
            num_aux_flags = max(1, h // eff_fc2_bn)
            aux_flags_ptr = take(num_aux_flags * 4)
    else:
        num_aux_flags = 2 + (h // eff_fc2_bn if launches.prefill_fused_cast else 0)
        aux_flags_ptr = take(max(16, num_aux_flags * 4))
        if launches.raw_routes:
            output.zero_()
            fc2_out_ptr = output.data_ptr()
            fc2_out_type = _cute_out_type(launches.output_dtype)
        elif launches.scatter_mode in ("route_bf16", "route_fp16"):
            fc2_out_ptr = take(routes * h * 2)
            fc2_out_type = _cute_out_type(launches.output_dtype)
        else:
            accum_off = _align_up(off, _ALIGN)
            accum_bytes = m * h * 4
            arena.narrow(0, accum_off, accum_bytes).zero_()
            fc2_out_ptr = take(accum_bytes)
            fc2_out_type = Float32

    if off > arena.numel():
        raise RuntimeError(
            f"SM89 W8A8 scratch overflow: needed {off} bytes, got {arena.numel()}"
        )

    # 4. Route grouping (clears fc1_split_flags + aux_flags in-band).
    flat_ids = topk_ids.reshape(-1)
    flat_weights = topk_weights.reshape(-1)
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()
    if not flat_weights.is_contiguous():
        flat_weights = flat_weights.contiguous()
    if flat_weights.dtype != torch.float32:
        flat_weights = flat_weights.float()

    has_map = route_expert_map is not None
    ids64 = flat_ids.dtype == torch.int64
    id_type = Int64 if ids64 else Int32
    id_align = 8 if ids64 else 4
    route_e = int(route_expert_map.numel()) if has_map else int(num_experts)
    emap_ptr = route_expert_map.data_ptr() if has_map else active_ptr
    launches.route_group[(flat_ids.dtype, has_map)](
        make_ptr(id_type, flat_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=id_align),
        make_ptr(Int32, emap_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, valid_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, fc1_split_flags_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, aux_flags_ptr, cute.AddressSpace.gmem, assumed_align=4),
        Int32(routes),
        Int32(route_e),
        Int32(num_fc1_flags),
        Int32(num_aux_flags),
        stream,
    )

    s13_gate_ptr = (
        w13_gate_scales.data_ptr()
        if (launches.split_fc1_scales and w13_gate_scales is not None)
        else w13_scales.data_ptr()
    )
    a1_gs_mask = Int32(0) if a1_gscale.numel() == 1 else Int32(-1)
    a2_gs_mask = Int32(0) if a2_gscale.numel() == 1 else Int32(-1)

    # 5. FC1 + activation + MXFP8 intermediate requant.
    if launches.prefill:
        fc1_prog(
            make_ptr(Uint8, x_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, xs_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w13_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, s13_gate_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, a1_gscale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            a1_gs_mask,
            make_ptr(Float32, a2_gscale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            a2_gs_mask,
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            Int32(max_g),
            stream,
        )
    else:
        fc1_prog(
            make_ptr(Uint8, x_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, xs_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w13_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, s13_gate_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, a1_gscale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            a1_gs_mask,
            make_ptr(Float32, a2_gscale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            a2_gs_mask,
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                Float32, fc1_split_scratch_ptr, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, fc1_split_flags_ptr, cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(max_g),
            stream,
        )

    # 6. FC2 (with fused deterministic reduce on decode or fused cast on prefill).
    final_out_type = _cute_out_type(launches.output_dtype)
    if launches.prefill:
        fc2_prog(
            make_ptr(Uint8, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w2_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, a2_gscale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            a2_gs_mask,
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                Float32, flat_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(fc2_out_type, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                final_out_type, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(Uint32, aux_flags_ptr + 8, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            Int32(max_g),
            Int32(m),
            stream,
        )
    else:
        fc2_prog(
            make_ptr(Uint8, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w2_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, a2_gscale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            a2_gs_mask,
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Float32, flat_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Int32, valid_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                final_out_type, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(Uint32, aux_flags_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            Int32(max_g),
            Int32(m),
            stream,
        )

    # 7. Standalone TopKReduce / FP32->BF16 cast (when not fused into FC2).
    if launches.reduce_or_cast is not None and (
        launches.prefill or (not eff_fused_reduce)
    ):
        if launches.prefill and launches.scatter_mode == "atomic_f32":
            launches.reduce_or_cast(
                make_ptr(Float32, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    final_out_type,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(m),
                stream,
            )
        else:
            launches.reduce_or_cast(
                make_ptr(
                    fc2_out_type, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Float32,
                    flat_weights.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(Int32, valid_ptr, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(
                    final_out_type,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(m),
                stream,
            )
    return output


__all__ = [
    "SM89_W8A8_DECODE_FC1_KSPLIT_ENV",
    "SM89_W8A8_DECODE_FC2_BN_ENV",
    "SM89_W8A8_DECODE_FUSED_REDUCE_ENV",
    "SM89_W8A8_DECODE_STAGES_ENV",
    "SM89_W8A8_MMA_ENV",
    "SM89_W8A8_PREFILL_BM_ENV",
    "SM89_W8A8_PREFILL_FC2_BN_ENV",
    "SM89_W8A8_PREFILL_FUSED_CAST_ENV",
    "SM89_W8A8_PREFILL_MMA_ENV",
    "SM89_W8A8_PREFILL_STAGES_ENV",
    "SM89_W8A8_PREFILL_THRESHOLD_ENV",
    "SM89_W8A8_WEIGHT_EVICT_FIRST_ENV",
    "Sm89W8A8Launches",
    "compile_sm89_w8a8_moe",
    "launch_sm89_w8a8_moe",
    "sm89_w8a8_decode_fc1_ksplit",
    "sm89_w8a8_decode_fc2_bn",
    "sm89_w8a8_decode_fused_reduce_enabled",
    "sm89_w8a8_decode_mma_mode",
    "sm89_w8a8_decode_stages_override",
    "sm89_w8a8_env_cache_key",
    "sm89_w8a8_prefill_bm",
    "sm89_w8a8_prefill_fc2_bn",
    "sm89_w8a8_prefill_fused_cast_enabled",
    "sm89_w8a8_prefill_mma_mode",
    "sm89_w8a8_prefill_stages_override",
    "sm89_w8a8_prefill_threshold",
    "sm89_w8a8_scratch_nbytes",
    "sm89_w8a8_use_prefill",
    "sm89_w8a8_weight_evict_first",
]
