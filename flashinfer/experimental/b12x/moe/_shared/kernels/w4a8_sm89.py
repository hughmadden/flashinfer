"""SM89 (Ada) W4A8 MXFP4 routed-expert MoE kernels (decode/verify + prefill).

Consumes unpadded 32-aligned N32/K32 lane-major packed E2M1 weights and
destination-3 UE8M0 block scales (identical byte-for-byte for both native
scales and CSF-expanded scales) with zero row/column padding so TP8
``I_local = 288`` (``9 x 32``) fits tightly in 48 GB VRAM.

Two regimes share the exact same weight/scale representation and contract:

* **Decode / verify** (``num_tokens <= B12X_SM89_MOE_PREFILL_THRESHOLD``,
  default 128): adapted from the proven 95.5%-BW swap-AB SM89 kernel.
  - FC1: one CTA per ``(32 intermediate cols, 16-route group, k_split)`` with
    4 warps/CTA, 2-stage K32 register software pipelining, and inter-CTA
    ``k_split=2`` (for ``M <= 8``, lock-free L2 partial handoff, 95% SM fill
    on 114-SM AD102), fused SwiGLU/SiTU/ReLU2 + BF16 boundary + MXFP8 requant.
  - FC2: one 4-warp CTA per ``(128 hidden rows, 16-route group)`` when
    ``K < 512`` (full ``_UnpaddedPlane`` ``nt`` tile, contiguous 2 KiB W2
    bursts, 0 SMEM/sync) or ``(64 hidden rows, 16-route group)`` with intra-CTA
    K-split for larger K, writing ordered FP32 route partials.
  - Top-K reduction: deterministic ascending-slot FP32 weighted sum to BF16/FP16
    (or raw unweighted route outputs when ``output_layout == "routes"``).
  - Controlled by ``B12X_SM89_MOE_MMA=f16|fp8`` (default ``f16``: exact
    ``cvt.rn.f16x2.e4m3x2`` + 2x ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32``
    + FP32 UE8M0 scale promotion).

* **Prefill** (``num_tokens > B12X_SM89_MOE_PREFILL_THRESHOLD``): tiled 2D
  grouped GEMM (``BM=64, BN=64, BK=32``, 3-stage ``Sm80CpAsyncPipeline`` into
  ~12.6 KiB SMEM, 1M x 4N warp layout with CTA-uniform dynamic 8-row tile skip)
  over per-expert 64-route tiles.
  - Controlled by ``B12X_SM89_MOE_PREFILL_MMA=fp8|f16`` (default ``fp8``:
    384 TF/s SM89 FP8 MMA, verified cos=0.999999 / rel=0.00161 vs ``f16``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import MappingProxyType

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x2_to_f16x2_pair,
    cvt_f32_to_e4m3,
    e2m1x8_to_e4m3x8,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import f16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_num_sm
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.activations import (
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
    is_gated_moe_activation,
    normalize_moe_activation,
)


SM89_MOE_W12C_ENV = "B12X_MOE_SM89_W12C"
SM89_W13C_MOE_ENV = "B12X_SM89_W13C_MOE"
SM89_W13C_ONE_TILE_MAX_M_ENV = "B12X_SM89_W13C_ONE_TILE_MAX_M"
SM89_W13C_FC2_COALESCED_STORE_ENV = "B12X_SM89_W13C_FC2_COALESCED_STORE"
SM89_W13C_FC2_BN256_MIN_M_ENV = "B12X_SM89_W13C_FC2_BN256_MIN_M"
SM89_W13C_FUSED_REDUCE_MAX_M_ENV = "B12X_SM89_W13C_FUSED_REDUCE_MAX_M"
SM89_W13C_FC1_COALESCED_EPILOGUE_ENV = "B12X_SM89_W13C_FC1_COALESCED_EPILOGUE"
SM89_W13C_FC1_WARPS_LARGE_M_ENV = "B12X_SM89_W13C_FC1_WARPS_LARGE_M"
SM89_W13C_PREFILL_PIPE_ENV = "B12X_SM89_W13C_PREFILL_PIPE"
SM89_DECODE_MMA_ENV = "B12X_SM89_MOE_MMA"
SM89_NVFP4_DECODE_MMA_ENV = "B12X_SM89_NVFP4_DECODE_MMA"
SM89_NVFP4_PREFILL_MMA_ENV = "B12X_SM89_NVFP4_PREFILL_MMA"
SM89_PREFILL_MMA_ENV = "B12X_SM89_MOE_PREFILL_MMA"
SM89_PREFILL_THRESHOLD_ENV = "B12X_SM89_MOE_PREFILL_THRESHOLD"
SM89_FC1_KSPLIT_ENV = "B12X_SM89_MOE_FC1_KSPLIT"
SM89_FC1_WARPS_ENV = "B12X_SM89_MOE_FC1_WARPS"
SM89_DECODE_ONE_TILE_ENV = "B12X_SM89_MOE_DECODE_ONE_TILE"
SM89_DECODE_FC2_BN_ENV = "B12X_SM89_MOE_DECODE_FC2_BN"
SM89_PREFILL_V2_ENV = "B12X_SM89_MOE_PREFILL_V2"
SM89_PREFILL_V3_ENV = "B12X_SM89_MOE_PREFILL_V3"
SM89_PREFILL_STAGES_ENV = "B12X_SM89_MOE_PREFILL_STAGES"
SM89_MOE_WEIGHT_EVICT_FIRST_ENV = "B12X_SM89_MOE_WEIGHT_EVICT_FIRST"
SM89_MOE_CSF_INLINE_ENV = "B12X_SM89_MOE_CSF_INLINE"
SM89_DECODE_STREAMK_ENV = "B12X_SM89_MOE_DECODE_STREAMK"
SM89_DECODE_STREAMK_CTAS_PER_SM_ENV = "B12X_SM89_MOE_DECODE_STREAMK_CTAS_PER_SM"
SM89_DECODE_FUSED_REDUCE_ENV = "B12X_SM89_MOE_DECODE_FUSED_REDUCE"
SM89_PREFILL_RESERVE_SMS_ENV = "B12X_SM89_MOE_PREFILL_RESERVE_SMS"
SM89_DECODE_PREFETCH2_ENV = "B12X_SM89_MOE_DECODE_PREFETCH2"
SM89_PREFILL_FUSED_CAST_ENV = "B12X_SM89_MOE_PREFILL_FUSED_CAST"
SM89_PREFILL_V4_ENV = "B12X_SM89_MOE_PREFILL_V4"
SM89_ROUTE_GROUP_WIDE_ENV = "B12X_SM89_MOE_ROUTE_GROUP_WIDE"

_DEFAULT_PREFILL_THRESHOLD = 128
_DEFAULT_PREFILL_V2_MIN_TOKENS = 1536
_DEFAULT_PREFILL_V3_MIN_TOKENS = 1536
_DEFAULT_PREFILL_V4_MIN_TOKENS = 1536
_DEFAULT_PREFILL_V4_MIN_ROUTES_PER_EXPERT = 48
_DEFAULT_PREFILL_RESERVE_SMS = 0
_DEFAULT_FC1_KSPLIT_MAX_TOKENS = 2
_DEFAULT_STREAMK_CTAS_PER_SM = 2
_SM89_SCRATCH_SM_FLOOR = 144
_DECODE_ONE_TILE_MAX_TOKENS = 8
_MMA_MODES = ("f16", "fp8")
_DECODE_GROUP_M_ONE_TILE = 8
_DECODE_GROUP_M = 16
_PREFILL_GROUP_M = 64
_PREFILL_V3_GROUP_M = 128
_PREFILL_V4_GROUP_M = 128
_PREFILL_STAGES = 3
_SA_STRIDE = 48  # 32 payload bytes + 16 pad bytes: 16B aligned, 0 SMEM bank conflicts.
_ALIGN = 16


def sm89_moe_w12c_enabled() -> bool:
    """Master toggle for Wave 12C SM89 MoE optimizations (default ON; =0 restores Wave 11)."""
    raw = os.environ.get(SM89_MOE_W12C_ENV, "1").strip().lower()
    if raw in ("", "auto", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_MOE_W12C_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_w13c_moe_enabled() -> bool:
    """Master toggle for Wave 13C SM89 batch-decode (C4-C32) & prefill MoE optimizations.

    Default ON (follows ``B12X_MOE_SM89_W12C`` when unset/auto). Set
    ``B12X_SM89_W13C_MOE=0`` to restore exact Wave 12C behavior for clean A/B.
    """
    raw = os.environ.get(SM89_W13C_MOE_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return sm89_moe_w12c_enabled()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_W13C_MOE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_w13c_one_tile_max_m() -> int:
    """Maximum decode batch M using lean ``one_tile`` (``group_m=8``) FC1/FC2 kernels.

    Wave 13C raises the default from 8 to 128 so C4/C8/C16/C32 (M=16..128) keep
    28 fewer live registers/thread, zero ``if two:`` branches, and ``rows==1``
    fast paths across the 95%+ of groups that have <= 8 tokens per expert.
    """
    raw = os.environ.get(SM89_W13C_ONE_TILE_MAX_M_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return 128 if sm89_w13c_moe_enabled() else _DECODE_ONE_TILE_MAX_TOKENS
    val = int(raw)
    if val < 1:
        raise ValueError(
            f"{SM89_W13C_ONE_TILE_MAX_M_ENV} must be >= 1 or 'auto', got {raw!r}"
        )
    return val


def sm89_w13c_fc2_coalesced_store_enabled() -> bool:
    """Warp-coalesced 128B L2 burst stores for ALL rows in decode FC2 (0 SMEM, 0 ULP)."""
    raw = os.environ.get(SM89_W13C_FC2_COALESCED_STORE_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return sm89_w13c_moe_enabled()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_W13C_FC2_COALESCED_STORE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_w13c_fc2_bn256_min_m() -> int:
    """Minimum decode M to auto-enable ``BN=256`` (``blocks_h=20``) in ``one_tile`` FC2.

    At M >= 16 (active_groups >= 80), 20*active_groups >= 1600 CTAs saturates 114 SMs
    while halving int_fp8/scale reads and CTA prologues. ``0``/``off`` disables auto-BN256.
    Explicit ``B12X_SM89_MOE_DECODE_FC2_BN`` always takes precedence.
    """
    raw = os.environ.get(SM89_W13C_FC2_BN256_MIN_M_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return 16 if sm89_w13c_moe_enabled() else 0
    if raw in ("0", "false", "no", "off"):
        return 0
    val = int(raw)
    if val < 0:
        raise ValueError(
            f"{SM89_W13C_FC2_BN256_MIN_M_ENV} must be >= 0, 'off', or 'auto', got {raw!r}"
        )
    return val


def sm89_w13c_fused_reduce_max_m() -> int:
    """Maximum decode M using FC2 fused arrival-counted TopKReduce.

    Measured on RTX 4090 D: M <= 64 keeps fused reduce
    to avoid a ~25 us standalone-launch penalty on Zipf hot-expert traffic,
    while M > 64 (C32 M=128) switches to full-114-SM deterministic TopKReduce
    (-1.19 ms/40L uniform, -0.21 ms/40L Zipf).
    """
    raw = os.environ.get(SM89_W13C_FUSED_REDUCE_MAX_M_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return 64 if sm89_w13c_moe_enabled() else 1_000_000
    if raw in ("0", "false", "no", "off"):
        return 0
    val = int(raw)
    if val < 0:
        raise ValueError(
            f"{SM89_W13C_FUSED_REDUCE_MAX_M_ENV} must be >= 0, 'off', or 'auto', got {raw!r}"
        )
    return val


def sm89_w13c_fc1_coalesced_epilogue_enabled() -> bool:
    """Warp-coalesced 32B L2 sector stores for int_fp8 in decode FC1 ``_fc1_epilogue_1n``."""
    raw = os.environ.get(SM89_W13C_FC1_COALESCED_EPILOGUE_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return sm89_w13c_moe_enabled()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_W13C_FC1_COALESCED_EPILOGUE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_w13c_fc1_warps_large_m() -> int | None:
    """Optional warp-count override (2/4/8) for decode FC1 when M >= 16."""
    raw = os.environ.get(SM89_W13C_FC1_WARPS_LARGE_M_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("2", "4", "8"):
        return int(raw)
    raise ValueError(
        f"{SM89_W13C_FC1_WARPS_LARGE_M_ENV} must be 'auto' or in (2, 4, 8), got {raw!r}"
    )


def sm89_w13c_prefill_pipe_enabled() -> bool:
    """Continuous 1-ahead SMEM ld.shared/MMA pipelining for ALL rows in Prefill V2."""
    raw = os.environ.get(SM89_W13C_PREFILL_PIPE_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return sm89_w13c_moe_enabled()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_W13C_PREFILL_PIPE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def _sm89_meta_cols(group_m: int, aligned: bool) -> int:
    """Number of int32 columns per metadata group row (16B-aligned when aligned=True)."""
    raw = 3 + int(group_m)
    return _align_up(raw, 4) if aligned else raw


def sm89_decode_mma_mode() -> str:
    raw = os.environ.get(SM89_DECODE_MMA_ENV, "fp8").strip().lower()
    if raw not in _MMA_MODES:
        raise ValueError(
            f"{SM89_DECODE_MMA_ENV} must be one of {_MMA_MODES}, got {raw!r}"
        )
    return raw


def sm89_nvfp4_decode_mma_mode() -> str:
    """Decode MMA mode for SM89 NVFP4 K16 MoE (default ``f16``: 100% exact K16 scales)."""
    raw = os.environ.get(SM89_NVFP4_DECODE_MMA_ENV, "f16").strip().lower()
    if raw not in _MMA_MODES:
        raise ValueError(
            f"{SM89_NVFP4_DECODE_MMA_ENV} must be one of {_MMA_MODES}, got {raw!r}"
        )
    return raw


def sm89_nvfp4_prefill_mma_mode() -> str:
    """Prefill MMA mode for SM89 NVFP4 K16 MoE (default ``f16``: exact K16, 10-op prescale)."""
    raw = os.environ.get(SM89_NVFP4_PREFILL_MMA_ENV, "f16").strip().lower()
    if raw not in _MMA_MODES:
        raise ValueError(
            f"{SM89_NVFP4_PREFILL_MMA_ENV} must be one of {_MMA_MODES}, got {raw!r}"
        )
    return raw


def sm89_prefill_mma_mode() -> str:
    raw = os.environ.get(SM89_PREFILL_MMA_ENV, "fp8").strip().lower()
    if raw not in _MMA_MODES:
        raise ValueError(
            f"{SM89_PREFILL_MMA_ENV} must be one of {_MMA_MODES}, got {raw!r}"
        )
    return raw


def sm89_prefill_threshold() -> int:
    raw = os.environ.get(SM89_PREFILL_THRESHOLD_ENV, str(_DEFAULT_PREFILL_THRESHOLD))
    value = int(raw.strip()) if raw.strip() else _DEFAULT_PREFILL_THRESHOLD
    return max(1, value)


def sm89_fc1_k_split(
    max_tokens: int,
    hidden_size: int,
    *,
    intermediate_size: int | None = None,
    num_topk: int | None = None,
    sm_count: int | None = None,
) -> int:
    """Select decode FC1 inter-CTA K-split factor (1, 2, 4, or 5) for 114-SM wave fill.

    On 114-SM AD102:
    - M=1, E=256, I=192, topk=8 (48 base CTAs, 40 K128 tiles):
      ks=5 -> 240 CTAs (2.11 CTAs/SM, 8 tiles/CTA = 4/warp with 0 imbalance, all 114 SMs >= 2 CTAs)
    - M=1, E=384, I=288, topk=6 (54 base CTAs, 40 K128 tiles):
      ks=4 -> 216 CTAs (30.3 us vs 37.3 us ks=1, 1.23x faster)
    - M=2 (~96..108 base CTAs): ks=2 -> ~192..216 CTAs
    - M>=3 (144+ base CTAs): ks=1 wins (zero inter-CTA reduction overhead)
    """
    total_k_tiles = ((int(hidden_size) // 32) + 3) // 4
    raw = os.environ.get(SM89_FC1_KSPLIT_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        m = int(max_tokens)
        if m <= 1 and total_k_tiles >= 8:
            # Data-first on 114-SM AD102 (E=256, H=5120, I=192, topk=8):
            # k_split=4 beat k_split=5 at M=1 cap=128 (76.3 vs 84.0 us, 1.10x).
            # Explicit B12X_SM89_MOE_FC1_KSPLIT=5 remains supported below.
            return 4
        if m <= _DEFAULT_FC1_KSPLIT_MAX_TOKENS and total_k_tiles >= 8:
            return 2
        # Data-first gate (measured on RTX 4090 D): k_split=2 at M=3
        # regressed end-to-end MoE from 94.72 to 98.34 us due to the extra
        # split-K reduce launch, while k_split=1 won (94.13 us). Keep ks=1 for M>=3.
        return 1
    if raw == "1":
        return 1
    if raw == "2":
        return 2 if total_k_tiles >= 2 else 1
    if raw == "4":
        return 4 if total_k_tiles >= 4 else (2 if total_k_tiles >= 2 else 1)
    if raw == "5":
        if total_k_tiles >= 5:
            return 5
        return 4 if total_k_tiles >= 4 else (2 if total_k_tiles >= 2 else 1)
    raise ValueError(
        f"{SM89_FC1_KSPLIT_ENV} must be one of ('auto', '1', '2', '4', '5'), got {raw!r}"
    )


def sm89_decode_prefetch2_enabled() -> bool:
    """Use 2-ahead 4-slot static register weight pipeline + weight-before-CSF in decode one_tile.

    Default OFF (data-first on AD102: regressed M=1 cap=128 from 76.3 to 84.0 us).
    """
    raw = os.environ.get(SM89_DECODE_PREFETCH2_ENV, "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "auto", "0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_DECODE_PREFETCH2_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_prefill_fused_cast_enabled() -> bool:
    """Fuse L2-hot arrival-counted FP32->BF16/FP16 cast into prefill FC2 V2/V4.

    Default OFF (data-first on AD102: regressed M=512 0.95x and M=2048 0.94x).
    """
    raw = os.environ.get(SM89_PREFILL_FUSED_CAST_ENV, "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "auto", "0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_PREFILL_FUSED_CAST_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_prefill_v4_enabled(
    max_tokens: int | None = None,
    *,
    num_topk: int | None = None,
    num_experts: int | None = None,
) -> bool:
    """Use Wave 10C Prefill V4 (BM=128, 2M x 4N, acc=(8,4)=32 regs zero-spill, 0% N-pad).

    Default OFF (data-first on AD102 E=256 topk=8: BM=128 regressed M=512 0.69x,
    M=2048 0.74x, M=4096 0.87x vs BM=64 V2).
    """
    raw = os.environ.get(SM89_PREFILL_V4_ENV, "0").strip().lower()
    if raw in ("", "auto", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"{SM89_PREFILL_V4_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_route_group_wide_enabled() -> bool:
    """Use 1024-thread + 4-way banked SMEM histogram in prefill _Sm89RouteGroupKernel.

    Default OFF (data-first on AD102: keep Wave 8 V2 baseline until wide histogram
    is isolated and proven faster across M=512..4096).
    """
    raw = os.environ.get(SM89_ROUTE_GROUP_WIDE_ENV, "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "auto", "0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_ROUTE_GROUP_WIDE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_fc1_warps_override() -> int | None:
    raw = os.environ.get(SM89_FC1_WARPS_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("2", "4", "8"):
        return int(raw)
    raise ValueError(
        f"{SM89_FC1_WARPS_ENV} must be one of ('auto', '2', '4', '8'), got {raw!r}"
    )


def sm89_decode_one_tile_enabled() -> bool:
    raw = os.environ.get(SM89_DECODE_ONE_TILE_ENV, "auto").strip().lower()
    if raw in ("", "auto", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_DECODE_ONE_TILE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_decode_fc2_bn_override() -> int | None:
    raw = os.environ.get(SM89_DECODE_FC2_BN_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("128", "256"):
        return int(raw)
    raise ValueError(
        f"{SM89_DECODE_FC2_BN_ENV} must be one of ('auto', '128', '256'), got {raw!r}"
    )


def sm89_prefill_v2_enabled(max_tokens: int | None = None) -> bool:
    """Use Prefill V2 (BM=64, BN=128, BK=128/64 + L2-pinned FC2) when compute-bound.

    Measured on 114-SM AD102 (300W, E=384, H=5120, I=288, topk=6):
    - M=256/512/1024: V1 beats V2 by 96-150 us (1.07-1.13x; small groups/expert)
    - M=2048: V2 wins (1687.9 vs 1794.6 us, 1.06x)
    - M=4096: V2 wins (2611.3 vs 3255.2 us, 1.25x)
    """
    raw = os.environ.get(SM89_PREFILL_V2_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        if max_tokens is None:
            return True
        return int(max_tokens) >= _DEFAULT_PREFILL_V2_MIN_TOKENS
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_PREFILL_V2_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_prefill_stages_override() -> int | None:
    raw = os.environ.get(SM89_PREFILL_STAGES_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("2", "3"):
        return int(raw)
    raise ValueError(
        f"{SM89_PREFILL_STAGES_ENV} must be one of ('auto', '2', '3'), got {raw!r}"
    )


def sm89_weight_evict_first_enabled() -> bool:
    """Stream W4A8 weights (w13/w2) with L2::evict_first to keep activations/atomics L2-pinned."""
    raw = os.environ.get(SM89_MOE_WEIGHT_EVICT_FIRST_ENV, "1").strip().lower()
    if raw in ("", "auto", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_MOE_WEIGHT_EVICT_FIRST_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_csf_inline_enabled() -> bool:
    """Decode destination-3 MXFP4 CSF scales inline inside SM89 MoE kernels (eliminates nvfp4_csf_Pair)."""
    raw = os.environ.get(SM89_MOE_CSF_INLINE_ENV, "1").strip().lower()
    if raw in ("", "auto", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_MOE_CSF_INLINE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_decode_streamk_enabled() -> bool:
    """Use persistent Stream-K decode FC1 (opt-in; AD102 300W ablation showed +1.5..8.2 us vs k-split)."""
    raw = os.environ.get(SM89_DECODE_STREAMK_ENV, "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "auto", "0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_DECODE_STREAMK_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_decode_streamk_ctas_per_sm() -> int:
    """Resident CTAs per SM for Stream-K decode FC1 (default 2 -> 228 CTAs on 114-SM AD102)."""
    raw = os.environ.get(SM89_DECODE_STREAMK_CTAS_PER_SM_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return _DEFAULT_STREAMK_CTAS_PER_SM
    val = int(raw)
    if val not in (1, 2, 3, 4):
        raise ValueError(
            f"{SM89_DECODE_STREAMK_CTAS_PER_SM_ENV} must be 'auto' or in (1, 2, 3, 4), got {raw!r}"
        )
    return val


def sm89_decode_fused_reduce_enabled() -> bool:
    """Fuse deterministic ascending-slot TopKReduce into decode FC2 via L2 arrival counters."""
    raw = os.environ.get(SM89_DECODE_FUSED_REDUCE_ENV, "1").strip().lower()
    if raw in ("", "auto", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_DECODE_FUSED_REDUCE_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_prefill_v3_enabled(max_tokens: int | None = None) -> bool:
    """Use Prefill V3 (opt-in; AD102 300W ablation showed V2+inline CSF beats V3 by 522 us at M=4096)."""
    raw = os.environ.get(SM89_PREFILL_V3_ENV, "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "auto", "0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_PREFILL_V3_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_prefill_reserve_sms() -> int:
    """Number of SMs reserved for concurrent auxiliary DMA streams during prefill (default 8)."""
    raw = os.environ.get(SM89_PREFILL_RESERVE_SMS_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return _DEFAULT_PREFILL_RESERVE_SMS
    val = int(raw)
    if val < 0:
        raise ValueError(
            f"{SM89_PREFILL_RESERVE_SMS_ENV} must be 'auto' or >= 0, got {raw!r}"
        )
    return val


def sm89_prefill_persistent_ctas(
    sm_count: int, ctas_per_sm: int, reserve_sms: int
) -> int:
    """Return persistent CTA cap ``(sm_count - reserve_sms) * ctas_per_sm`` (0 = non-persistent)."""
    if int(reserve_sms) <= 0:
        return 0
    active_sms = max(1, int(sm_count) - int(reserve_sms))
    return active_sms * max(1, int(ctas_per_sm))


def _sm89_streamk_cta_of(tile_idx: int, base: int, rem: int) -> int:
    """Pure-Python O(1) inverse of Stream-K linear partition ``lo(p) = p*base + min(p, rem)``."""
    split_pt = rem * (base + 1)
    if tile_idx < split_pt:
        return tile_idx // (base + 1)
    return rem + (tile_idx - split_pt) // base


def _sm89_streamk_partition_bounds(total_work: int, eff_ctas: int, cta_id: int) -> tuple[int, int]:
    """Return ``(t_start, t_end)`` linear K-tile range assigned to ``cta_id``."""
    base = total_work // eff_ctas
    rem = total_work % eff_ctas
    t_start = cta_id * base + min(cta_id, rem)
    t_end = (cta_id + 1) * base + min(cta_id + 1, rem)
    return t_start, t_end


def _align_up(value: int, alignment: int = _ALIGN) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


# ---------------------------------------------------------------------------
# Self-contained SM89 PTX helpers (no cross-module edits to _lib/)
# ---------------------------------------------------------------------------


def _asm(result, operands, text, constraints, *, side_effects, loc=None, ip=None):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_stream_v4(addr: Int64, *, loc=None, ip=None):
    """16 weight bytes on the read-only streaming path (no L1 alloc, 128B L2 fetch)."""
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _ld_stream_v4_l2hint(addr: Int64, cache_policy: Uint64, *, loc=None, ip=None):
    """16 weight bytes with L1::no_allocate + L2::cache_hint (evict_first) + 128B L2 fetch."""
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _ld_nc_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_v2(addr: Int64, *, loc=None, ip=None):
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(2)
    )


@dsl_user_op
def _ld_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u16 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u8(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_f32_global(addr: Int64, value: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "red.global.add.f32 [$0], $1;",
        "l,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cg_f32(addr: Int64, value: Float32, *, loc=None, ip=None) -> None:
    """4-byte L2 cache-global FP32 store (bypasses L1 for cross-CTA fused reduce)."""
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """4-byte L2 cache-global FP32 load (bypasses L1 for cross-CTA fused reduce)."""
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_cg_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16-byte L2 cache-global store (bypasses L1 for cross-CTA split-K handoff)."""
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    """16-byte L2 cache-global load (bypasses L1 for cross-CTA split-K handoff)."""
    result = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    _asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_gpu_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_s32_shared(addr: Int32, value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [
                Int32(addr).ir_value(loc=loc, ip=ip),
                Int32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.s32 $0, [$1], $2;",
            "=r,r,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_cg_16(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_l2(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """16-byte async global->shared copy with 128B L2 prefetch hint."""
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16;",
        "r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca_4(smem_addr: Int32, gmem_addr: Int64, *, loc=None, ip=None) -> None:
    """4-byte async global->shared copy (L1-cached, e.g. 4x UE8M0 scale word)."""
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u32(smem_addr: Int32, value: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u32 [$0], $1;",
        "r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    result = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _st_global_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_u32(
    addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Two FP32 values to one bf16x2 word (``lo`` in the low 16 bits)."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Two FP32 values to one f16x2 word (``lo`` in the low 16 bits)."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_commit_group(*, loc=None, ip=None) -> None:
    _asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_group(n: int, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [],
        f"cp.async.wait_group {int(n)};",
        "",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4_u32(
    smem_addr: Int32,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_u32(smem_addr: Int32, *, loc=None, ip=None):
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _st_shared_u8(smem_addr: Int32, value: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u8 [$0], $1;",
        "r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u8(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u8 $0, [$1];",
            "=r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_v2_u32(smem_addr: Int32, *, loc=None, ip=None):
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(2)
    )


@dsl_user_op
def _st_shared_f32(smem_addr: Int32, value: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.f32 [$0], $1;",
        "r,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ffma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fadd_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx(value: Uint32, source_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [
                Uint32(value).ir_value(loc=loc, ip=ip),
                Int32(source_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=r,r,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(value: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 31, -1;",
            "=f,f",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_exclusive_scan_s32(value: Int32, *, loc=None, ip=None):
    """Warp-wide exclusive prefix sum returning ``(exclusive, total)``."""
    result = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(value).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p;
            .reg .s32 x, tmp;
            mov.s32 x, $2;
            shfl.sync.up.b32 tmp|p, x, 1, 0, 0xffffffff;
            @p add.s32 x, x, tmp;
            shfl.sync.up.b32 tmp|p, x, 2, 0, 0xffffffff;
            @p add.s32 x, x, tmp;
            shfl.sync.up.b32 tmp|p, x, 4, 0, 0xffffffff;
            @p add.s32 x, x, tmp;
            shfl.sync.up.b32 tmp|p, x, 8, 0, 0xffffffff;
            @p add.s32 x, x, tmp;
            shfl.sync.up.b32 tmp|p, x, 16, 0, 0xffffffff;
            @p add.s32 x, x, tmp;
            sub.s32 $0, x, $2;
            shfl.sync.idx.b32 $1, x, 31, 31, 0xffffffff;
        }
        """,
        "=&r,=&r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mma_m16n8k32_f32_e4m3(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """SM89 FP8 tensor-core MMA: mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32."""
    result = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(d0).ir_value(loc=loc, ip=ip),
            Float32(d1).ir_value(loc=loc, ip=ip),
            Float32(d2).ir_value(loc=loc, ip=ip),
            Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {$0, $1, $2, $3},
        {$4, $5, $6, $7},
        {$8, $9},
        {$10, $11, $12, $13};
        """,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


def _ue8m0_byte_value(word: Uint32, byte: int) -> Float32:
    """2^(b - 127) for UE8M0 byte ``byte`` of ``word`` in 2 bit-exact INT ops."""
    if byte == 0:
        return u32_as_f32((word & Uint32(255)) << Uint32(23))
    if byte == 1:
        return u32_as_f32((word << Uint32(15)) & Uint32(0x7F800000))
    if byte == 2:
        return u32_as_f32((word << Uint32(7)) & Uint32(0x7F800000))
    return u32_as_f32((word >> Uint32(1)) & Uint32(0x7F800000))


def _ue8m0_u8_to_f32(byte_val: Uint32) -> Float32:
    return u32_as_f32((byte_val & Uint32(255)) << Uint32(23))


def _ue8m0_dyn_byte_value(word: Uint32, byte_idx: Int32) -> Float32:
    """2^(b - 127) for runtime byte index ``byte_idx`` in 0..3 of ``word``."""
    shift = (byte_idx.to(Uint32) & Uint32(3)) << Uint32(3)
    return u32_as_f32(((word >> shift) & Uint32(255)) << Uint32(23))


@dsl_user_op
def _e4m3_pair_to_f32(word: Uint32, pair_idx: int, *, loc=None, ip=None):
    """Exact E4M3FNx2 -> (Float32, Float32) for low (pair_idx=0) or high (pair_idx=1) 16 bits."""
    if int(pair_idx) == 0:
        asm_text = """
        {
            .reg .b16 e4_pair, h0, h1;
            .reg .b32 h2;
            cvt.u16.u32 e4_pair, $2;
            cvt.rn.f16x2.e4m3x2 h2, e4_pair;
            mov.b32 {h0, h1}, h2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """
    else:
        asm_text = """
        {
            .reg .b16 e4_pair, h0, h1;
            .reg .b32 hi32, h2;
            shr.u32 hi32, $2, 16;
            cvt.u16.u32 e4_pair, hi32;
            cvt.rn.f16x2.e4m3x2 h2, e4_pair;
            mov.b32 {h0, h1}, h2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        asm_text,
        "=f,=f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _rcp_approx_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scale_e4m3x4_by_f32(word: Uint32, scale: Float32, *, loc=None, ip=None) -> Uint32:
    """Scale 4 packed E4M3FN bytes by FP32 ``scale`` via F16x2 and re-pack to E4M3FNx4."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Uint32(word).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 b01, b23, o01, o23, sf16;
                .reg .b32 hi32, h01, h23, sf2;
                cvt.rn.f16.f32 sf16, $2;
                mov.b32 sf2, {sf16, sf16};
                cvt.u16.u32 b01, $1;
                shr.u32 hi32, $1, 16;
                cvt.u16.u32 b23, hi32;
                cvt.rn.f16x2.e4m3x2 h01, b01;
                cvt.rn.f16x2.e4m3x2 h23, b23;
                mul.f16x2 h01, h01, sf2;
                mul.f16x2 h23, h23, sf2;
                cvt.rn.satfinite.e4m3x2.f16x2 o01, h01;
                cvt.rn.satfinite.e4m3x2.f16x2 o23, h23;
                mov.b32 $0, {o01, o23};
            }
            """,
            "=r,r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _select_f32_by_k16_lane(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Float32:
    """Select ``v0`` for lanes ``(lane & 3) in {0, 1}`` (k=0..15) or ``v1`` for ``{2, 3}`` (k=16..31)."""
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .u32 lid, bit;
                .reg .pred p;
                mov.u32 lid, %laneid;
                and.b32 bit, lid, 2;
                setp.ne.u32 p, bit, 0;
                selp.f32 $0, $2, $1, p;
            }
            """,
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_f16x2_splat(v: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert FP32 scalar to packed ``{f16(v), f16(v)}``."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 h;
                cvt.rn.f16.f32 h, $1;
                mov.b32 $0, {h, h};
            }
            """,
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_f16x2(x: Uint32, y: Uint32, *, loc=None, ip=None) -> Uint32:
    """Packed FP16x2 multiplication."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Uint32(x).ir_value(loc=loc, ip=ip),
                Uint32(y).ir_value(loc=loc, ip=ip),
            ],
            "mul.f16x2 $0, $1, $2;",
            "=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def _scale_a_f16_k16_lane(
    a_f16,
    s_lo0: Float32,
    s_lo1: Float32,
    s_hi0: Float32,
    s_hi1: Float32,
):
    """Bit-exact K16 NVFP4 prescale of pre-converted F16x2 weight fragments.

    Every lane ``c = lane & 3`` holds 8 consecutive K elements ``8*c..8*c+7``:
    ``c in {0, 1}`` belongs strictly to K16 half 0 (``s0``), and ``c in {2, 3}``
    belongs strictly to K16 half 1 (``s1``). Because E2M1 has 2 mantissa bits
    and E4M3 has 3 mantissa bits (5 <= 10 FP16 mantissa bits) and every nonzero
    product lies in ``[2^-10, 2688]`` (strictly inside FP16 normal range),
    multiplying ``a_f16`` by the lane's K16 scale is 100% bit-exact.
    """
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = a_f16
    s_lo = _f32_to_f16x2_splat(_select_f32_by_k16_lane(s_lo0, s_lo1))
    s_hi = _f32_to_f16x2_splat(_select_f32_by_k16_lane(s_hi0, s_hi1))
    return (
        _mul_f16x2(a0l, s_lo),
        _mul_f16x2(a1l, s_hi),
        _mul_f16x2(a0h, s_lo),
        _mul_f16x2(a1h, s_hi),
        _mul_f16x2(a2l, s_lo),
        _mul_f16x2(a3l, s_hi),
        _mul_f16x2(a2h, s_lo),
        _mul_f16x2(a3h, s_hi),
    )


def _fold_nvfp4_k16_to_e4m3(
    a,
    s_lo0: Float32,
    s_lo1: Float32,
    s_hi0: Float32,
    s_hi1: Float32,
):
    """Fold K16 NVFP4 scales into E4M3 weight fragments for 384 TF/s SM89 FP8 MMA.

    Each lane ``c = lane & 3`` holds 8 consecutive K elements ``8*c..8*c+7`` in
    ``(a0, a2)`` (row g) and ``(a1, a3)`` (row g+8): ``c in {0, 1}`` belongs to
    K16 half 0 (``s0``), and ``c in {2, 3}`` belongs to K16 half 1 (``s1``).
    Scaling each lane's fragments by ``64 * (s_lane / s_max)`` keeps
    ``|w_e2m1 * 64 * ratio| <= 384`` (never saturating E4M3 max 448), preserves
    the dominant K16 half bit-exactly, and gives 6 bits of extra exponent
    headroom to the smaller K16 half.
    """
    a0, a1, a2, a3 = a
    s_lo_max = fmax_f32(s_lo0, s_lo1)
    s_hi_max = fmax_f32(s_hi0, s_hi1)
    s_lo_lane = _select_f32_by_k16_lane(s_lo0, s_lo1)
    s_hi_lane = _select_f32_by_k16_lane(s_hi0, s_hi1)
    # Smallest positive E4M3FN is 2^-9 (~1.95e-3 >> 1e-12). When s_*_max == 0,
    # both half scales are 0 so s_lane * inv == 0.0 without branches or NaNs.
    inv_lo = _fmul_rn(
        Float32(64.0), _rcp_approx_f32(fmax_f32(s_lo_max, Float32(1.0e-12)))
    )
    inv_hi = _fmul_rn(
        Float32(64.0), _rcp_approx_f32(fmax_f32(s_hi_max, Float32(1.0e-12)))
    )
    r_lo = _fmul_rn(s_lo_lane, inv_lo)
    r_hi = _fmul_rn(s_hi_lane, inv_hi)
    f_a0 = _scale_e4m3x4_by_f32(a0, r_lo)
    f_a2 = _scale_e4m3x4_by_f32(a2, r_lo)
    f_a1 = _scale_e4m3x4_by_f32(a1, r_hi)
    f_a3 = _scale_e4m3x4_by_f32(a3, r_hi)
    return (
        (f_a0, f_a1, f_a2, f_a3),
        _fmul_rn(s_lo_max, Float32(0.015625)),
        _fmul_rn(s_hi_max, Float32(0.015625)),
    )


def _relabel_a(a_lo: Uint32, a_hi: Uint32):
    """Expand two packed E2M1 u32 words (rows g, g+8) into 4 E4M3 u32 fragments."""
    a0, a2 = e2m1x8_to_e4m3x8(a_lo)
    a1, a3 = e2m1x8_to_e4m3x8(a_hi)
    return a0, a1, a2, a3


@dsl_user_op
def _ld_nc_v4_u32(addr: Int64, *, loc=None, ip=None):
    """16-byte read-only cached global load returning 4x Uint32."""
    result = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _shfl_idx_f32(value: Float32, source_lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(value).ir_value(loc=loc, ip=ip),
                Int32(source_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any_sync_u32(value: Uint32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide lane bitmask of threads holding the same u32 value (SM70+)."""
    return Uint32(
        _asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lanemask_lt_u32(*, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(value: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(value: Uint32, *, loc=None, ip=None) -> Int32:
    """Count trailing zeros of a non-zero u32 (lowest set bit index in 0..31)."""
    return Int32(
        _asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 rev;
                brev.b32 rev, $1;
                clz.b32 $0, rev;
            }
            """,
            "=r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div6_u32(value: Int32, *, loc=None, ip=None) -> Int32:
    """Exact unsigned/non-negative integer division by 6 via mul.hi.u32 (exact up to 2^31-3)."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "mul.hi.u32 $0, $1, 715827883;",
            "=r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def _div_topk(r: Int32, topk: int) -> Int32:
    """Fast exact non-negative division ``r // topk`` (bit-shift for pow2, mul.hi for 6)."""
    if topk == 1:
        return r
    if (topk & (topk - 1)) == 0:
        return r >> Int32(topk.bit_length() - 1)
    if topk == 6:
        return _div6_u32(r)
    return r // Int32(topk)


@dsl_user_op
def _ue8m0_to_inv_f32_exact(ue8m0_val: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact 2^(127 - ue8m0) via integer ops (0 SFU ex2 latency, bit-exact across 0..255)."""
    return Float32(
        _asm(
            T.f32(),
            [Uint32(ue8m0_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_zero, p_sub, p_255;
                .reg .u32 inv_e, bits;
                setp.eq.u32 p_zero, $1, 0;
                setp.eq.u32 p_sub, $1, 254;
                setp.eq.u32 p_255, $1, 255;
                sub.u32 inv_e, 254, $1;
                shl.b32 bits, inv_e, 23;
                selp.b32 bits, 0x00400000, bits, p_sub;
                selp.b32 bits, 0x00200000, bits, p_255;
                selp.b32 bits, 0, bits, p_zero;
                mov.b32 $0, bits;
            }
            """,
            "=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_f32x2_to_e4m3x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert 2 float32 values to 2 packed E4M3 bytes (lo in [7:0], hi in [15:8])."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 fp8_pair;
                cvt.rn.satfinite.e4m3x2.f32 fp8_pair, $2, $1;
                cvt.u32.u16 $0, fp8_pair;
            }
            """,
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e2m1x8_to_e4m3x8_fast(packed_u32: Uint32, *, loc=None, ip=None):
    """Bit-exact fast E2M1x8 -> E4M3x8 using prmt sign-extension + lop3 (saves 4 ops/relabel)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 hi16, clo, chi, mlo, mhi, slo, shi;
            .reg .b32 tbl_a, tbl_b, c80;
            mov.b32 tbl_a, 0x3C383000;
            mov.b32 tbl_b, 0x4C484440;
            mov.b32 c80, 0x80808080;
            and.b32 clo, $2, 0x00007777;
            shr.u32 hi16, $2, 16;
            and.b32 chi, hi16, 0x00007777;
            prmt.b32 mlo, tbl_a, tbl_b, clo;
            prmt.b32 mhi, tbl_a, tbl_b, chi;
            prmt.b32 slo, c80, c80, $2;
            prmt.b32 shi, c80, c80, hi16;
            shl.b32 slo, slo, 1;
            shl.b32 shi, shi, 1;
            lop3.b32 $0, mlo, slo, c80, 0xF8;
            lop3.b32 $1, mhi, shi, c80, 0xF8;
        }
        """,
        "=r,=r,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


def _relabel_a_fast(a_lo: Uint32, a_hi: Uint32):
    """Fast Wave 12C E2M1x16 -> E4M3x16 fragment relabeling (bit-exact with _relabel_a)."""
    a0, a2 = _e2m1x8_to_e4m3x8_fast(a_lo)
    a1, a3 = _e2m1x8_to_e4m3x8_fast(a_hi)
    return a0, a1, a2, a3


def _promoted_mma_fp8(
    acc,
    n: int,
    m: int,
    a,
    b0: Uint32,
    b1: Uint32,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    zero = Float32(0)
    d0, d1, d2, d3 = _mma_m16n8k32_f32_e4m3(zero, zero, zero, zero, *a, b0, b1)
    acc[n, m, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[n, m, 0])
    acc[n, m, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[n, m, 1])
    acc[n, m, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[n, m, 2])
    acc[n, m, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[n, m, 3])


def _promoted_mma_fp8_1m(
    acc,
    n: int,
    a,
    b0: Uint32,
    b1: Uint32,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Single-m-tile FP8 MMA accumulation into ``acc[n, 0..3]`` (1M x 4N/8N prefill)."""
    zero = Float32(0)
    d0, d1, d2, d3 = _mma_m16n8k32_f32_e4m3(zero, zero, zero, zero, *a, b0, b1)
    acc[n, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[n, 0])
    acc[n, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[n, 1])
    acc[n, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[n, 2])
    acc[n, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[n, 3])


def _promoted_mma_fp8_1n(
    acc,
    m: int,
    a,
    b0: Uint32,
    b1: Uint32,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Single-n-tile FP8 MMA accumulation into ``acc[m, 0..3]`` (one_tile decode)."""
    zero = Float32(0)
    d0, d1, d2, d3 = _mma_m16n8k32_f32_e4m3(zero, zero, zero, zero, *a, b0, b1)
    acc[m, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[m, 0])
    acc[m, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[m, 1])
    acc[m, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[m, 2])
    acc[m, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[m, 3])


def _cvt_b_f16(b0: Uint32, b1: Uint32):
    """Pre-convert an E4M3 activation K32 fragment pair into 4 F16x2 operands."""
    b0l, b0h = cvt_e4m3x2_to_f16x2_pair(b0)
    b1l, b1h = cvt_e4m3x2_to_f16x2_pair(b1)
    return b0l, b0h, b1l, b1h


def _cvt_a_f16(a):
    """Pre-convert a 4-word E4M3 weight fragment into 8 F16x2 MMA operands."""
    a0l, a0h = cvt_e4m3x2_to_f16x2_pair(a[0])
    a1l, a1h = cvt_e4m3x2_to_f16x2_pair(a[1])
    a2l, a2h = cvt_e4m3x2_to_f16x2_pair(a[2])
    a3l, a3h = cvt_e4m3x2_to_f16x2_pair(a[3])
    return a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h


def _promoted_mma_f16_preconv(
    acc,
    n: int,
    m: int,
    a_f16,
    b_f16,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Exact SM89 W4A8 MMA from pre-converted F16x2 A and B fragments."""
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = a_f16
    b0l, b0h, b1l, b1h = b_f16
    zero = Float32(0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h
    )
    acc[n, m, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[n, m, 0])
    acc[n, m, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[n, m, 1])
    acc[n, m, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[n, m, 2])
    acc[n, m, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[n, m, 3])


def _promoted_mma_f16_preconv_1m(
    acc,
    n: int,
    a_f16,
    b_f16,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Single-m-tile exact F16 MMA into ``acc[n, 0..3]`` (1M x 4N/8N prefill)."""
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = a_f16
    b0l, b0h, b1l, b1h = b_f16
    zero = Float32(0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h
    )
    acc[n, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[n, 0])
    acc[n, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[n, 1])
    acc[n, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[n, 2])
    acc[n, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[n, 3])


def _promoted_mma_f16_preconv_1n(
    acc,
    m: int,
    a_f16,
    b_f16,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Single-n-tile exact F16 MMA into ``acc[m, 0..3]`` (one_tile decode)."""
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = a_f16
    b0l, b0h, b1l, b1h = b_f16
    zero = Float32(0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h
    )
    acc[m, 0] = _ffma(d0, _fmul_rn(s_lo, sa0), acc[m, 0])
    acc[m, 1] = _ffma(d1, _fmul_rn(s_lo, sa1), acc[m, 1])
    acc[m, 2] = _ffma(d2, _fmul_rn(s_hi, sa0), acc[m, 2])
    acc[m, 3] = _ffma(d3, _fmul_rn(s_hi, sa1), acc[m, 3])


def _promoted_mma_f16_preconv_k16(
    acc,
    n: int,
    m: int,
    a_f16,
    b_f16,
    s_lo0: Float32,
    s_lo1: Float32,
    s_hi0: Float32,
    s_hi1: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Exact K16-scaled SM89 F16 MMA via bit-exact F16x2 per-lane weight prescaling."""
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = _scale_a_f16_k16_lane(
        a_f16, s_lo0, s_lo1, s_hi0, s_hi1
    )
    b0l, b0h, b1l, b1h = b_f16
    zero = Float32(0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h
    )
    acc[n, m, 0] = _ffma(d0, sa0, acc[n, m, 0])
    acc[n, m, 1] = _ffma(d1, sa1, acc[n, m, 1])
    acc[n, m, 2] = _ffma(d2, sa0, acc[n, m, 2])
    acc[n, m, 3] = _ffma(d3, sa1, acc[n, m, 3])


def _promoted_mma_f16_preconv_k16_1m(
    acc,
    n: int,
    a_f16,
    b_f16,
    s_lo0: Float32,
    s_lo1: Float32,
    s_hi0: Float32,
    s_hi1: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Single-m-tile exact K16 F16 MMA into ``acc[n, 0..3]`` (1M x 8N prefill)."""
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = _scale_a_f16_k16_lane(
        a_f16, s_lo0, s_lo1, s_hi0, s_hi1
    )
    b0l, b0h, b1l, b1h = b_f16
    zero = Float32(0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h
    )
    acc[n, 0] = _ffma(d0, sa0, acc[n, 0])
    acc[n, 1] = _ffma(d1, sa1, acc[n, 1])
    acc[n, 2] = _ffma(d2, sa0, acc[n, 2])
    acc[n, 3] = _ffma(d3, sa1, acc[n, 3])


def _promoted_mma_f16_preconv_k16_1n(
    acc,
    m: int,
    a_f16,
    b_f16,
    s_lo0: Float32,
    s_lo1: Float32,
    s_hi0: Float32,
    s_hi1: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Single-n-tile exact K16 F16 MMA into ``acc[m, 0..3]`` (one_tile decode)."""
    a0l, a1l, a0h, a1h, a2l, a3l, a2h, a3h = _scale_a_f16_k16_lane(
        a_f16, s_lo0, s_lo1, s_hi0, s_hi1
    )
    b0l, b0h, b1l, b1h = b_f16
    zero = Float32(0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        zero, zero, zero, zero, a0l, a1l, a0h, a1h, b0l, b0h
    )
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2l, a3l, a2h, a3h, b1l, b1h
    )
    acc[m, 0] = _ffma(d0, sa0, acc[m, 0])
    acc[m, 1] = _ffma(d1, sa1, acc[m, 1])
    acc[m, 2] = _ffma(d2, sa0, acc[m, 2])
    acc[m, 3] = _ffma(d3, sa1, acc[m, 3])


def _promoted_mma_f16(
    acc,
    n: int,
    m: int,
    a,
    b0: Uint32,
    b1: Uint32,
    s_lo: Float32,
    s_hi: Float32,
    sa0: Float32,
    sa1: Float32,
):
    """Exact SM89 W4A8 MMA via 2x F16 m16n8k16 + FP32 UE8M0 scale promotion."""
    _promoted_mma_f16_preconv(
        acc, n, m, _cvt_a_f16(a), _cvt_b_f16(b0, b1), s_lo, s_hi, sa0, sa1
    )


def _apply_activation_scalar(
    gate: Float32,
    up: Float32,
    *,
    activation: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    fast_math: bool,
) -> Float32:
    if activation == "relu2":
        r = fmax_f32(up, Float32(0.0))
        return _fmul_rn(r, r)
    if activation == SITU:
        # beta * tanh(gate / beta) * sigmoid(gate) * linear_beta * tanh(up / linear_beta)
        inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)
        inv_lbeta = Float32(1.0 / SITU_DEFAULT_LINEAR_BETA)
        gx = fmax_f32(Float32(-20.0), fmin_f32(Float32(20.0), gate * inv_beta))
        ux = fmax_f32(Float32(-20.0), fmin_f32(Float32(20.0), up * inv_lbeta))
        eg = cute.math.exp(Float32(2.0) * gx, fastmath=fast_math)
        eu = cute.math.exp(Float32(2.0) * ux, fastmath=fast_math)
        if fast_math:
            tg = (eg - Float32(1.0)) * cute.arch.rcp_approx(eg + Float32(1.0))
            tu = (eu - Float32(1.0)) * cute.arch.rcp_approx(eu + Float32(1.0))
            sig = cute.arch.rcp_approx(
                Float32(1.0) + cute.math.exp(-gate, fastmath=True)
            )
        else:
            tg = div_rn_f32(eg - Float32(1.0), eg + Float32(1.0))
            tu = div_rn_f32(eu - Float32(1.0), eu + Float32(1.0))
            sig = div_rn_f32(
                Float32(1.0), Float32(1.0) + cute.math.exp(-gate, fastmath=False)
            )
        return (
            Float32(SITU_DEFAULT_BETA)
            * tg
            * sig
            * Float32(SITU_DEFAULT_LINEAR_BETA)
            * tu
        )
    # Default: silu (SwiGLU).
    gv = gate
    uv = up
    if swiglu_clamp_after_silu:
        if fast_math:
            sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv, fastmath=True))
        else:
            sig = div_rn_f32(
                Float32(1.0), Float32(1.0) + cute.math.exp(-gv, fastmath=False)
            )
        g_act = gv * sig
        if swiglu_limit is not None:
            lim = Float32(float(swiglu_limit))
            g_act = fmin_f32(g_act, lim)
            uv = fmax_f32(-lim, fmin_f32(uv, lim))
        return g_act * uv
    if swiglu_limit is not None:
        lim = Float32(float(swiglu_limit))
        gv = fmin_f32(gv, lim)
        uv = fmax_f32(-lim, fmin_f32(uv, lim))
    if fast_math:
        sig = cute.arch.rcp_approx(Float32(1.0) + cute.math.exp(-gv, fastmath=True))
    else:
        sig = div_rn_f32(
            Float32(1.0), Float32(1.0) + cute.math.exp(-gv, fastmath=False)
        )
    return gv * sig * uv


# ---------------------------------------------------------------------------
# Exact Unpadded N32/K32 Plane Addressing (matches _qweight_to_w4a8_n64_kernel
# and _grid_to_w4a8_n64_sfb_kernel / csf_blocks destination == 3 byte-for-byte)
# ---------------------------------------------------------------------------


class _UnpaddedPlane:
    """Byte addressing for exact unpadded 32-aligned W4A8 weights and scales.

    Weights are packed by ``_qweight_to_w4a8_n64_kernel`` (relaxed to 32-row,
    32-col alignment on SM89). Scales are stored in ``destination == 3`` layout
    (``_grid_to_w4a8_n64_sfb_kernel`` and ``CompactBlockStoragePlane``
    ``destination == 3``). Both layouts use the exact unpadded byte count:
    ``rows * (k // 2)`` for weights and ``rows * (k // 32)`` for scales.
    """

    def __init__(self, rows: int, k: int, group_rows: int) -> None:
        rows = int(rows)
        k = int(k)
        group_rows = int(group_rows)
        if rows % 32 != 0 or k % 32 != 0 or group_rows % 32 != 0 or rows % group_rows:
            raise ValueError(
                "SM89 unpadded W4A8 plane requires rows, k, group_rows divisible by 32 "
                f"and rows % group_rows == 0; got rows={rows}, k={k}, group_rows={group_rows}"
            )
        self.rows = rows
        self.k = k
        self.group_rows = group_rows
        self.k_blocks = k // 32
        self.full_k_tiles = self.k_blocks // 4
        self.tail_k_blocks = self.k_blocks % 4
        self.total_k_tiles = (self.k_blocks + 3) // 4
        self.payload_bytes = rows * (k // 2)
        self.group_payload_bytes = group_rows * (k // 2)
        self.scale_bytes = rows * self.k_blocks
        self.group_scale_bytes = group_rows * self.k_blocks

    def tile_n_rows(self, local_row0: Int32) -> Int32:
        nt = local_row0 // Int32(128)
        rem = Int32(self.group_rows) - nt * Int32(128)
        return cutlass.min(Int32(128), rem)

    def chunk_base_and_stride(
        self,
        base: Int64,
        expert: Int64,
        section: int,
        local_row0: Int32,
        lane: Int32,
    ) -> tuple[Int64, Int64]:
        """Return ``(chunk_ptr_k0, k32_byte_stride)`` for one 32-row chunk.

        Within any ``(section, nt)`` tile, ``k_block`` advances by a constant
        stride ``(n_rows // 32) * 512`` across BOTH full K128 tiles and any
        tail K-tile.
        """
        nt = local_row0 // Int32(128)
        n_rows = cutlass.min(Int32(128), Int32(self.group_rows) - nt * Int32(128))
        n32 = (local_row0 % Int32(128)) // Int32(32)
        addr = (
            base
            + expert * Int64(self.payload_bytes)
            + Int64(section * self.group_payload_bytes)
            + Int64(nt) * Int64(128 * (self.k // 2))
            + Int64(n32) * Int64(512)
            + Int64(lane) * Int64(16)
        )
        stride = Int64(n_rows // Int32(32)) * Int64(512)
        return addr, stride

    def scale_tile_addrs(
        self,
        base: Int64,
        expert: Int64,
        section: int,
        local_row: Int32,
    ) -> tuple[Int64, Int64, Int64]:
        """Return ``(k128_tile0_addr, k128_tile_stride, tail_tile_addr)``."""
        nt = local_row // Int32(128)
        n_rows = cutlass.min(Int32(128), Int32(self.group_rows) - nt * Int32(128))
        r_in = local_row % Int32(128)
        nt_base = (
            base
            + expert * Int64(self.scale_bytes)
            + Int64(section * self.group_scale_bytes)
            + Int64(nt) * Int64(128 * self.k_blocks)
        )
        k128_addr = nt_base + Int64(r_in) * Int64(4)
        k128_stride = Int64(n_rows) * Int64(4)
        tail_addr = (
            nt_base
            + Int64(self.full_k_tiles) * k128_stride
            + Int64(r_in) * Int64(max(1, self.tail_k_blocks))
        )
        return k128_addr, k128_stride, tail_addr

    def scale_byte_from_tile_addrs(
        self,
        k128_addr: Int64,
        k128_stride: Int64,
        tail_addr: Int64,
        k_block: Int32,
    ) -> Int64:
        """Exact byte address from precomputed ``scale_tile_addrs(...)``."""
        kt = k_block >> Int32(2)
        c_in = k_block & Int32(3)
        full_addr = k128_addr + Int64(kt) * k128_stride + Int64(c_in)
        if cutlass.const_expr(self.tail_k_blocks == 0):
            return full_addr
        full_limit = Int32(self.full_k_tiles * 4)
        t_addr = tail_addr + Int64(k_block - full_limit)
        is_tail = Int64(Int32(k_block >= full_limit))
        return full_addr + is_tail * (t_addr - full_addr)

    def scale_byte_addr(
        self,
        base: Int64,
        expert: Int64,
        section: int,
        local_row: Int32,
        k_block: Int32,
    ) -> Int64:
        """Exact byte address for a single ``(expert, section, local_row, k_block)``."""
        nt = local_row // Int32(128)
        n_rows = cutlass.min(Int32(128), Int32(self.group_rows) - nt * Int32(128))
        r_in = local_row % Int32(128)
        nt_base = (
            base
            + expert * Int64(self.scale_bytes)
            + Int64(section * self.group_scale_bytes)
            + Int64(nt) * Int64(128 * self.k_blocks)
        )
        full_limit = Int32(self.full_k_tiles * 4)
        kt = k_block >> Int32(2)
        c_in = k_block & Int32(3)
        full_addr = (
            nt_base + Int64(kt) * Int64(n_rows * 4) + Int64(r_in * Int32(4) + c_in)
        )
        if cutlass.const_expr(self.tail_k_blocks == 0):
            return full_addr
        tail_addr = (
            nt_base
            + Int64(self.full_k_tiles) * Int64(n_rows * 4)
            + Int64(r_in) * Int64(self.tail_k_blocks)
            + Int64(k_block - full_limit)
        )
        is_tail = Int64(Int32(k_block >= full_limit))
        return full_addr + is_tail * (tail_addr - full_addr)


class _Nvfp4SwizzledScalePlane:
    """Byte addressing for destination-0 MMA-swizzled NVFP4 E4M3 K16 scales.

    Matches ``swizzle_block_scale`` and ``Nvfp4CsfDecoder`` ``destination == 0``:
    ``[E, align_up(rows, 128) // 128, align_up(k // 16, 4) // 4, 32, 4, 4]``
    where one 32-bit word at ``(e, nt, kt64, r32, n32)`` holds 4 consecutive
    K16 E4M3FN scales for ``k = kt64*64 + {0, 16, 32, 48}``:
      - low 16 bits  (bytes 0, 1) = K32 block ``2*kt64``     (k16_0, k16_1)
      - high 16 bits (bytes 2, 3) = K32 block ``2*kt64 + 1`` (k16_2, k16_3)
    Each successive K64 tile ``kt64`` advances by a constant 512 bytes.
    """

    def __init__(self, rows: int, k: int) -> None:
        self.rows = int(rows)
        self.k = int(k)
        self.rows_padded = _align_up(self.rows, 128)
        self.k_cols = self.k // 16
        self.k_cols_padded = _align_up(self.k_cols, 4)
        self.k_t64 = self.k_cols_padded // 4
        self.nt_stride = self.k_t64 * 512
        self.expert_bytes = (self.rows_padded // 128) * self.nt_stride

    def k64_addr(self, base: Int64, expert: Int64, global_row: Int32) -> Int64:
        nt = global_row >> Int32(7)
        n32 = (global_row >> Int32(5)) & Int32(3)
        r32 = global_row & Int32(31)
        return (
            base
            + expert * Int64(self.expert_bytes)
            + Int64(nt) * Int64(self.nt_stride)
            + Int64(r32) * Int64(16)
            + Int64(n32) * Int64(4)
        )


def _load_tail_scale_word(tail_addr: Int64, tail_k_blocks: int) -> Uint32:
    if tail_k_blocks == 1:
        return _ld_nc_u8(tail_addr)
    if tail_k_blocks == 2:
        return _ld_nc_u16(tail_addr)
    # tail_k_blocks == 3
    b0 = _ld_nc_u8(tail_addr)
    b1 = _ld_nc_u8(tail_addr + Int64(1))
    b2 = _ld_nc_u8(tail_addr + Int64(2))
    return b0 | (b1 << Uint32(8)) | (b2 << Uint32(16))


def _load_act_scale_u32(addr: Int64, row_stride_aligned4: bool) -> Uint32:
    if row_stride_aligned4:
        return _ld_nc_u32(addr)
    b0 = _ld_nc_u8(addr)
    b1 = _ld_nc_u8(addr + Int64(1))
    b2 = _ld_nc_u8(addr + Int64(2))
    b3 = _ld_nc_u8(addr + Int64(3))
    return b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))


def _load_act_scale_tail(addr: Int64, tail_k_blocks: int, row_stride_aligned2: bool = True) -> Uint32:
    if tail_k_blocks == 1:
        return _ld_nc_u8(addr)
    if tail_k_blocks == 2 and row_stride_aligned2:
        return _ld_nc_u16(addr)
    if tail_k_blocks == 2:
        b0 = _ld_nc_u8(addr)
        b1 = _ld_nc_u8(addr + Int64(1))
        return b0 | (b1 << Uint32(8))
    b0 = _ld_nc_u8(addr)
    b1 = _ld_nc_u8(addr + Int64(1))
    b2 = _ld_nc_u8(addr + Int64(2))
    return b0 | (b1 << Uint32(8)) | (b2 << Uint32(16))


def _tile_row_words(entry: Uint32, g: Int32):
    return [_shfl_idx(entry, g * Int32(4) + Int32(q)) for q in range(4)]


class _Sm89CsfPlane:
    """Destination-3 1-bit MXFP4 inline CSF scale geometry and warp-local decoder.

    Matches ``BlockStorageLayout`` + ``CompactBlockStoragePlane`` (``bits=1``,
    ``group_record_bytes=3``, ``native_codes=True``, ``destination=3``)
    byte-for-byte with zero CTA barriers (warp-private 64B or 128B SMEM).
    """

    def __init__(
        self, num_experts: int, rows: int, k: int, group_rows: int
    ) -> None:
        self.num_experts = int(num_experts)
        self.total_rows = int(rows)
        self.k = int(k)
        self.rows = int(group_rows)
        if (
            self.num_experts <= 0
            or self.total_rows % 32 != 0
            or self.k % 32 != 0
            or self.rows % 32 != 0
            or self.total_rows % self.rows != 0
        ):
            raise ValueError(
                "SM89 inline CSF requires positive experts and 32-aligned geometry; "
                f"got E={num_experts}, rows={rows}, k={k}, group_rows={group_rows}"
            )
        self.sections = self.total_rows // self.rows
        self.columns = self.k // 32
        self.source_experts = self.num_experts * self.sections
        self.column_groups = (self.columns + 3) // 4
        self.row_groups = (self.rows + 127) // 128
        self.groups = self.row_groups * self.column_groups
        self.pages = (self.groups + 31) // 32
        self.prefixes = self.groups + self.pages
        self.code_bytes = (self.rows * self.columns) // 8
        self.bases = 1024
        self.codes = _align_up(self.bases + self.source_experts * self.rows, 16)
        self.page_bases = _align_up(
            self.codes + self.source_experts * self.code_bytes, 16
        )
        self.offsets = _align_up(
            self.page_bases + self.source_experts * self.pages * 4, 16
        )
        self.source_records = _align_up(
            self.offsets + self.source_experts * self.prefixes * 2, 16
        )
        self.full_k_tiles = self.columns // 4
        self.tail_k_blocks = self.columns % 4

    def load_value_offset(self, s_base: Int64) -> Int64:
        return _ld_nc_u64(s_base)

    def load_base_u8(
        self, s_base: Int64, source_expert: Int64, local_row: Int32
    ) -> Uint32:
        return _ld_nc_u8(
            s_base
            + Int64(self.bases)
            + source_expert * Int64(self.rows)
            + Int64(local_row)
        )

    @cute.jit
    def _reconstruct_word(
        self,
        codes_group_addr: Int64,
        r_in: Int32,
        base_byte: Uint32,
        nc_const: cutlass.Constexpr,
    ) -> Uint32:
        if cutlass.const_expr(nc_const == 4):
            code_byte = _ld_nc_u8(codes_group_addr + Int64(r_in >> Int32(1)))
            nib = (
                code_byte >> ((r_in & Int32(1)) << Int32(2)).to(Uint32)
            ) & Uint32(15)
            offsets = (nib * Uint32(0x00204081)) & Uint32(0x01010101)
            return base_byte * Uint32(0x01010101) + offsets
        elif cutlass.const_expr(nc_const == 1):
            code_byte = _ld_nc_u8(codes_group_addr + Int64(r_in >> Int32(3)))
            bit = (code_byte >> (r_in & Int32(7)).to(Uint32)) & Uint32(1)
            return base_byte + bit
        elif cutlass.const_expr(nc_const == 2):
            field = r_in << Int32(1)
            code_byte = _ld_nc_u8(codes_group_addr + Int64(field >> Int32(3)))
            bits2 = (code_byte >> (field & Int32(7)).to(Uint32)) & Uint32(3)
            offsets = (bits2 * Uint32(0x00204081)) & Uint32(0x00000101)
            return base_byte * Uint32(0x00000101) + offsets
        else:
            # nc_const == 3
            field = r_in * Int32(3)
            byte_idx = field >> Int32(3)
            sh = field & Int32(7)
            raw = _ld_nc_u8(codes_group_addr + Int64(byte_idx))
            if sh >= Int32(6):
                raw = raw | (
                    _ld_nc_u8(codes_group_addr + Int64(byte_idx + Int32(1)))
                    << Uint32(8)
                )
            bits3 = (raw >> sh.to(Uint32)) & Uint32(7)
            offsets = (bits3 * Uint32(0x00204081)) & Uint32(0x00010101)
            return base_byte * Uint32(0x00010101) + offsets

    @cute.jit
    def _group_bounds_broadcast(
        self,
        s_base: Int64,
        source_expert: Int64,
        row_group: Int32,
        kt: Int32,
        lane: Int32,
    ):
        first = Uint32(0)
        end = Uint32(0)
        if lane == Int32(0):
            grp = row_group * Int32(self.column_groups) + kt
            page = grp >> Int32(5)
            origin = _ld_nc_u32(
                s_base
                + Int64(self.page_bases)
                + (source_expert * Int64(self.pages) + Int64(page)) * Int64(4)
            )
            off_idx = source_expert * Int64(self.prefixes) + Int64(grp + page)
            first = origin + _ld_nc_u16(
                s_base + Int64(self.offsets) + off_idx * Int64(2)
            )
            end = origin + _ld_nc_u16(
                s_base + Int64(self.offsets) + (off_idx + Int64(1)) * Int64(2)
            )
        return _shfl_idx(first, Int32(0)), _shfl_idx(end, Int32(0))

    @cute.jit
    def decode_warp_chunk32(
        self,
        s_base: Int64,
        value_offset: Int64,
        source_expert: Int64,
        row_group: Int32,
        r_chunk0: Int32,
        nr: Int32,
        kt: Int32,
        nc_const: cutlass.Constexpr,
        base_byte: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_smem_base: Int32,
    ) -> Uint32:
        """Decode one warp's 32 rows for K-tile ``kt`` using 128B warp-private SMEM.

        Zero SMEM traffic and zero ``sync_warp()`` when ``first == end`` (no exceptions).
        """
        codes_group_addr = (
            s_base
            + Int64(self.codes)
            + source_expert * Int64(self.code_bytes)
            + Int64(row_group) * Int64(16 * self.columns)
            + ((Int64(kt) * Int64(nr)) >> Int64(1))
        )
        word = self._reconstruct_word(
            codes_group_addr, r_chunk0 + r_local, base_byte, nc_const
        )
        first, end = self._group_bounds_broadcast(
            s_base, source_expert, row_group, kt, lane
        )
        if first < end:
            _st_shared_u32(warp_smem_base + (r_local << Int32(2)), word)
            cute.arch.sync_warp()
            entry = first + lane.to(Uint32)
            while entry < end:
                pos = _ld_nc_u16(
                    s_base + Int64(self.source_records) + entry.to(Int64) * Int64(2)
                ).to(Int32)
                if cutlass.const_expr(nc_const == 4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                elif cutlass.const_expr(nc_const == 1):
                    erow = pos
                    ecol = Int32(0)
                elif cutlass.const_expr(nc_const == 2):
                    erow = pos >> Int32(1)
                    ecol = pos & Int32(1)
                else:
                    erow = pos // Int32(3)
                    ecol = pos - erow * Int32(3)
                lr = erow - r_chunk0
                if lr >= Int32(0) and lr < Int32(32):
                    val = _ld_nc_u8(s_base + value_offset + entry.to(Int64))
                    _st_shared_u8(warp_smem_base + (lr << Int32(2)) + ecol, val)
                entry += Uint32(32)
            cute.arch.sync_warp()
            word = _ld_shared_u32(warp_smem_base + (r_local << Int32(2)))
        return word

    @cute.jit
    def decode_warp_rows16(
        self,
        s_base: Int64,
        value_offset: Int64,
        source_expert: Int64,
        row_group: Int32,
        r_warp0: Int32,
        nr: Int32,
        kt: Int32,
        nc_const: cutlass.Constexpr,
        base_byte: Uint32,
        g: Int32,
        lane: Int32,
        warp_smem_base: Int32,
    ):
        """Decode one warp's 16 rows ``[r_warp0 .. r_warp0+15]`` into 64B warp SMEM.

        Returns ``(sw_lo_w, sw_hi_w)`` for lane group ``g`` (rows ``g`` and ``g+8``)
        using only ``sync_warp()`` (zero CTA barriers).
        """
        codes_group_addr = (
            s_base
            + Int64(self.codes)
            + source_expert * Int64(self.code_bytes)
            + Int64(row_group) * Int64(16 * self.columns)
            + ((Int64(kt) * Int64(nr)) >> Int64(1))
        )
        word = Uint32(0)
        if lane < Int32(16):
            word = self._reconstruct_word(
                codes_group_addr, r_warp0 + lane, base_byte, nc_const
            )
        first, end = self._group_bounds_broadcast(
            s_base, source_expert, row_group, kt, lane
        )
        sw_lo_w = Uint32(0)
        sw_hi_w = Uint32(0)
        if first < end:
            if lane < Int32(16):
                _st_shared_u32(warp_smem_base + (lane << Int32(2)), word)
            cute.arch.sync_warp()
            entry = first + lane.to(Uint32)
            while entry < end:
                pos = _ld_nc_u16(
                    s_base + Int64(self.source_records) + entry.to(Int64) * Int64(2)
                ).to(Int32)
                if cutlass.const_expr(nc_const == 4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                elif cutlass.const_expr(nc_const == 1):
                    erow = pos
                    ecol = Int32(0)
                elif cutlass.const_expr(nc_const == 2):
                    erow = pos >> Int32(1)
                    ecol = pos & Int32(1)
                else:
                    erow = pos // Int32(3)
                    ecol = pos - erow * Int32(3)
                lr = erow - r_warp0
                if lr >= Int32(0) and lr < Int32(16):
                    val = _ld_nc_u8(s_base + value_offset + entry.to(Int64))
                    _st_shared_u8(warp_smem_base + (lr << Int32(2)) + ecol, val)
                entry += Uint32(32)
            cute.arch.sync_warp()
            sw_lo_w = _ld_shared_u32(warp_smem_base + (g << Int32(2)))
            sw_hi_w = _ld_shared_u32(warp_smem_base + ((g + Int32(8)) << Int32(2)))
        else:
            sw_lo_w = _shfl_idx(word, g)
            sw_hi_w = _shfl_idx(word, g + Int32(8))
        return sw_lo_w, sw_hi_w

    @cute.jit
    def prefetch_bounds_lane(
        self,
        s_base: Int64,
        source_expert: Int64,
        row_group: Int32,
        kt_lane: Int32,
        valid_lane,
    ):
        """Wave 12C: warp-parallel coalesced CSF ``(first, end)`` prefetch per lane."""
        first = Uint32(0)
        end = Uint32(0)
        if valid_lane:
            grp = row_group * Int32(self.column_groups) + kt_lane
            page = grp >> Int32(5)
            origin = _ld_nc_u32(
                s_base
                + Int64(self.page_bases)
                + (source_expert * Int64(self.pages) + Int64(page)) * Int64(4)
            )
            off_idx = source_expert * Int64(self.prefixes) + Int64(grp + page)
            first = origin + _ld_nc_u16(
                s_base + Int64(self.offsets) + off_idx * Int64(2)
            )
            end = origin + _ld_nc_u16(
                s_base + Int64(self.offsets) + (off_idx + Int64(1)) * Int64(2)
            )
        return first, end

    @cute.jit
    def decode_warp_chunk32_prefetched(
        self,
        s_base: Int64,
        value_offset: Int64,
        source_expert: Int64,
        row_group: Int32,
        r_chunk0: Int32,
        nr: Int32,
        kt: Int32,
        nc_const: cutlass.Constexpr,
        base_byte: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_smem_base: Int32,
        first: Uint32,
        end: Uint32,
    ) -> Uint32:
        """Wave 12C: chunk32 CSF decode with prefetched bounds and parallel (pos, val) loads."""
        codes_group_addr = (
            s_base
            + Int64(self.codes)
            + source_expert * Int64(self.code_bytes)
            + Int64(row_group) * Int64(16 * self.columns)
            + ((Int64(kt) * Int64(nr)) >> Int64(1))
        )
        word = self._reconstruct_word(
            codes_group_addr, r_chunk0 + r_local, base_byte, nc_const
        )
        if first < end:
            _st_shared_u32(warp_smem_base + (r_local << Int32(2)), word)
            cute.arch.sync_warp()
            entry = first + lane.to(Uint32)
            while entry < end:
                e64 = entry.to(Int64)
                pos = _ld_nc_u16(
                    s_base + Int64(self.source_records) + e64 * Int64(2)
                ).to(Int32)
                val = _ld_nc_u8(s_base + value_offset + e64)
                if cutlass.const_expr(nc_const == 4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                elif cutlass.const_expr(nc_const == 1):
                    erow = pos
                    ecol = Int32(0)
                elif cutlass.const_expr(nc_const == 2):
                    erow = pos >> Int32(1)
                    ecol = pos & Int32(1)
                else:
                    erow = pos // Int32(3)
                    ecol = pos - erow * Int32(3)
                lr = erow - r_chunk0
                if lr >= Int32(0) and lr < Int32(32):
                    _st_shared_u8(warp_smem_base + (lr << Int32(2)) + ecol, val)
                entry += Uint32(32)
            cute.arch.sync_warp()
            word = _ld_shared_u32(warp_smem_base + (r_local << Int32(2)))
        return word

    @cute.jit
    def decode_warp_chunk32_pair_prefetched(
        self,
        s_base: Int64,
        value_offset: Int64,
        src_e0: Int64,
        rg0: Int32,
        nr0: Int32,
        base0: Uint32,
        f0: Uint32,
        e0: Uint32,
        src_e1: Int64,
        rg1: Int32,
        nr1: Int32,
        base1: Uint32,
        f1: Uint32,
        e1: Uint32,
        r_chunk0: Int32,
        kt: Int32,
        nc_const: cutlass.Constexpr,
        r_local: Int32,
        lane: Int32,
        warp_smem_base: Int32,
    ):
        """Wave 12C: fused pair chunk32 CSF decode (up+gate or 2x FC2 chunks) in 256B SMEM.

        Uses a single pair of ``sync_warp()`` calls and issues all 4 exception loads
        ``(pos0, val0, pos1, val1)`` in parallel on the first 32-lane wave.
        """
        codes0 = (
            s_base
            + Int64(self.codes)
            + src_e0 * Int64(self.code_bytes)
            + Int64(rg0) * Int64(16 * self.columns)
            + ((Int64(kt) * Int64(nr0)) >> Int64(1))
        )
        codes1 = (
            s_base
            + Int64(self.codes)
            + src_e1 * Int64(self.code_bytes)
            + Int64(rg1) * Int64(16 * self.columns)
            + ((Int64(kt) * Int64(nr1)) >> Int64(1))
        )
        w0 = self._reconstruct_word(codes0, r_chunk0 + r_local, base0, nc_const)
        w1 = self._reconstruct_word(codes1, r_chunk0 + r_local, base1, nc_const)
        any0 = f0 < e0
        any1 = f1 < e1
        if any0 or any1:
            smem1 = warp_smem_base + Int32(128)
            if any0:
                _st_shared_u32(warp_smem_base + (r_local << Int32(2)), w0)
            if any1:
                _st_shared_u32(smem1 + (r_local << Int32(2)), w1)
            cute.arch.sync_warp()
            ent0 = f0 + lane.to(Uint32)
            ent1 = f1 + lane.to(Uint32)
            has0 = ent0 < e0
            has1 = ent1 < e1
            pos0 = Int32(0)
            val0 = Uint32(0)
            pos1 = Int32(0)
            val1 = Uint32(0)
            if has0:
                e64_0 = ent0.to(Int64)
                pos0 = _ld_nc_u16(
                    s_base + Int64(self.source_records) + e64_0 * Int64(2)
                ).to(Int32)
                val0 = _ld_nc_u8(s_base + value_offset + e64_0)
            if has1:
                e64_1 = ent1.to(Int64)
                pos1 = _ld_nc_u16(
                    s_base + Int64(self.source_records) + e64_1 * Int64(2)
                ).to(Int32)
                val1 = _ld_nc_u8(s_base + value_offset + e64_1)
            if has0:
                if cutlass.const_expr(nc_const == 4):
                    erow0 = pos0 >> Int32(2)
                    ecol0 = pos0 & Int32(3)
                elif cutlass.const_expr(nc_const == 1):
                    erow0 = pos0
                    ecol0 = Int32(0)
                elif cutlass.const_expr(nc_const == 2):
                    erow0 = pos0 >> Int32(1)
                    ecol0 = pos0 & Int32(1)
                else:
                    erow0 = pos0 // Int32(3)
                    ecol0 = pos0 - erow0 * Int32(3)
                lr0 = erow0 - r_chunk0
                if lr0 >= Int32(0) and lr0 < Int32(32):
                    _st_shared_u8(warp_smem_base + (lr0 << Int32(2)) + ecol0, val0)
            if has1:
                if cutlass.const_expr(nc_const == 4):
                    erow1 = pos1 >> Int32(2)
                    ecol1 = pos1 & Int32(3)
                elif cutlass.const_expr(nc_const == 1):
                    erow1 = pos1
                    ecol1 = Int32(0)
                elif cutlass.const_expr(nc_const == 2):
                    erow1 = pos1 >> Int32(1)
                    ecol1 = pos1 & Int32(1)
                else:
                    erow1 = pos1 // Int32(3)
                    ecol1 = pos1 - erow1 * Int32(3)
                lr1 = erow1 - r_chunk0
                if lr1 >= Int32(0) and lr1 < Int32(32):
                    _st_shared_u8(smem1 + (lr1 << Int32(2)) + ecol1, val1)
            if (e0 - f0) > Uint32(32):
                t0 = ent0 + Uint32(32)
                while t0 < e0:
                    t64 = t0.to(Int64)
                    p_t = _ld_nc_u16(
                        s_base + Int64(self.source_records) + t64 * Int64(2)
                    ).to(Int32)
                    v_t = _ld_nc_u8(s_base + value_offset + t64)
                    if cutlass.const_expr(nc_const == 4):
                        er_t = p_t >> Int32(2)
                        ec_t = p_t & Int32(3)
                    elif cutlass.const_expr(nc_const == 1):
                        er_t = p_t
                        ec_t = Int32(0)
                    elif cutlass.const_expr(nc_const == 2):
                        er_t = p_t >> Int32(1)
                        ec_t = p_t & Int32(1)
                    else:
                        er_t = p_t // Int32(3)
                        ec_t = p_t - er_t * Int32(3)
                    lr_t = er_t - r_chunk0
                    if lr_t >= Int32(0) and lr_t < Int32(32):
                        _st_shared_u8(warp_smem_base + (lr_t << Int32(2)) + ec_t, v_t)
                    t0 += Uint32(32)
            if (e1 - f1) > Uint32(32):
                t1 = ent1 + Uint32(32)
                while t1 < e1:
                    t64 = t1.to(Int64)
                    p_t = _ld_nc_u16(
                        s_base + Int64(self.source_records) + t64 * Int64(2)
                    ).to(Int32)
                    v_t = _ld_nc_u8(s_base + value_offset + t64)
                    if cutlass.const_expr(nc_const == 4):
                        er_t = p_t >> Int32(2)
                        ec_t = p_t & Int32(3)
                    elif cutlass.const_expr(nc_const == 1):
                        er_t = p_t
                        ec_t = Int32(0)
                    elif cutlass.const_expr(nc_const == 2):
                        er_t = p_t >> Int32(1)
                        ec_t = p_t & Int32(1)
                    else:
                        er_t = p_t // Int32(3)
                        ec_t = p_t - er_t * Int32(3)
                    lr_t = er_t - r_chunk0
                    if lr_t >= Int32(0) and lr_t < Int32(32):
                        _st_shared_u8(smem1 + (lr_t << Int32(2)) + ec_t, v_t)
                    t1 += Uint32(32)
            cute.arch.sync_warp()
            if any0:
                w0 = _ld_shared_u32(warp_smem_base + (r_local << Int32(2)))
            if any1:
                w1 = _ld_shared_u32(smem1 + (r_local << Int32(2)))
        return w0, w1

    @cute.jit
    def decode_warp_rows16_prefetched(
        self,
        s_base: Int64,
        value_offset: Int64,
        source_expert: Int64,
        row_group: Int32,
        r_warp0: Int32,
        nr: Int32,
        kt: Int32,
        nc_const: cutlass.Constexpr,
        base_byte: Uint32,
        g: Int32,
        lane: Int32,
        warp_smem_base: Int32,
        first: Uint32,
        end: Uint32,
    ):
        """Wave 12C: rows16 CSF decode with prefetched bounds and parallel (pos, val) loads."""
        codes_group_addr = (
            s_base
            + Int64(self.codes)
            + source_expert * Int64(self.code_bytes)
            + Int64(row_group) * Int64(16 * self.columns)
            + ((Int64(kt) * Int64(nr)) >> Int64(1))
        )
        word = Uint32(0)
        if lane < Int32(16):
            word = self._reconstruct_word(
                codes_group_addr, r_warp0 + lane, base_byte, nc_const
            )
        sw_lo_w = Uint32(0)
        sw_hi_w = Uint32(0)
        if first < end:
            if lane < Int32(16):
                _st_shared_u32(warp_smem_base + (lane << Int32(2)), word)
            cute.arch.sync_warp()
            entry = first + lane.to(Uint32)
            while entry < end:
                e64 = entry.to(Int64)
                pos = _ld_nc_u16(
                    s_base + Int64(self.source_records) + e64 * Int64(2)
                ).to(Int32)
                val = _ld_nc_u8(s_base + value_offset + e64)
                if cutlass.const_expr(nc_const == 4):
                    erow = pos >> Int32(2)
                    ecol = pos & Int32(3)
                elif cutlass.const_expr(nc_const == 1):
                    erow = pos
                    ecol = Int32(0)
                elif cutlass.const_expr(nc_const == 2):
                    erow = pos >> Int32(1)
                    ecol = pos & Int32(1)
                else:
                    erow = pos // Int32(3)
                    ecol = pos - erow * Int32(3)
                lr = erow - r_warp0
                if lr >= Int32(0) and lr < Int32(16):
                    _st_shared_u8(warp_smem_base + (lr << Int32(2)) + ecol, val)
                entry += Uint32(32)
            cute.arch.sync_warp()
            sw_lo_w = _ld_shared_u32(warp_smem_base + (g << Int32(2)))
            sw_hi_w = _ld_shared_u32(warp_smem_base + ((g + Int32(8)) << Int32(2)))
        else:
            sw_lo_w = _shfl_idx(word, g)
            sw_hi_w = _shfl_idx(word, g + Int32(8))
        return sw_lo_w, sw_hi_w


# ---------------------------------------------------------------------------
# 1. CUDA-graph-safe Route Grouping Kernel (single CTA, SMEM histogram/prefix)
# ---------------------------------------------------------------------------


class _Sm89RouteGroupKernel:
    """Group active routes by expert into fixed-width tiles (16 or 64).

    Writes ``metadata[g, 0] = expert``, ``metadata[g, 1] = rows_in_group``,
    ``metadata[g, 2] = grouped_route_base``, and
    ``metadata[g, 3 + j] = orig_route_idx`` plus ``active_groups[0]`` and
    ``route_valid[r]``. Zero CPU synchronization; safe inside CUDA graphs.

    Uses a 256-thread (8-warp) warp-shuffle parallel exclusive prefix scan
    over contiguous expert slices instead of a serial thread-0 loop, fuses
    prefix sum with group-header emission, and caches route assignments in
    registers on the decode fast path (``num_routes <= 256``) to avoid a
    second global-memory read and second shared-atomic pass.
    """

    def __init__(
        self,
        num_experts: int,
        group_m: int,
        ids64: bool,
        has_expert_map: bool,
        wide: bool = False,
        w12c: bool = False,
        warp_only: bool = False,
        w13c: bool = False,
    ) -> None:
        self.num_experts = int(num_experts)
        self.group_m = int(group_m)
        self.ids64 = bool(ids64)
        self.has_expert_map = bool(has_expert_map)
        self.wide = bool(wide) and self.group_m >= 64
        self.w12c = bool(w12c)
        self.w13c = bool(w13c) and self.w12c and (not self.wide)
        self.aligned_meta = self.w12c and self.group_m <= 16
        self.warp_only = (
            self.w12c
            and bool(warp_only)
            and self.group_m <= 8
            and self.num_experts <= 512
            and not self.wide
        )
        self.threads = 32 if self.warp_only else (1024 if self.wide else 256)
        self.n_warps = self.threads // 32
        self.hist_banks = 4 if (self.wide and self.num_experts <= 512) else 1
        self.meta_cols = _sm89_meta_cols(self.group_m, self.aligned_meta)
        self.k_per_thread = (self.num_experts + self.threads - 1) // self.threads
        self.counts_pad4 = _align_up(self.hist_banks * self.num_experts, 4)
        self.e_pad4 = _align_up(self.num_experts, 4)
        self.k_warp0 = (self.num_experts + 31) // 32
        self.group_pow2 = self.group_m > 0 and (self.group_m & (self.group_m - 1)) == 0
        self.group_shift = self.group_m.bit_length() - 1 if self.group_pow2 else 0
        self.group_mask = self.group_m - 1

    @cute.jit
    def __call__(
        self,
        topk_ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        route_valid_ptr: cute.Pointer,
        fc1_flags_ptr: cute.Pointer,
        aux_flags_ptr: cute.Pointer,
        num_routes: Int32,
        route_num_experts: Int32,
        num_fc1_flags: Int32,
        num_aux_flags: Int32,
        stream: cuda.CUstream,
    ) -> None:
        ids = cute.make_tensor(topk_ids_ptr, cute.make_layout((num_routes,)))
        emap = cute.make_tensor(
            expert_map_ptr, cute.make_layout((max(1, route_num_experts),))
        )
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        valid = cute.make_tensor(route_valid_ptr, cute.make_layout((num_routes,)))
        fc1_flags = cute.make_tensor(
            fc1_flags_ptr, cute.make_layout((Int64(1) << Int64(24),))
        )
        aux_flags = cute.make_tensor(
            aux_flags_ptr, cute.make_layout((Int64(1) << Int64(24),))
        )
        self.kernel(
            ids,
            emap,
            meta,
            Int64(metadata_ptr.toint()),
            active,
            valid,
            fc1_flags,
            aux_flags,
            num_routes,
            route_num_experts,
            num_fc1_flags,
            num_aux_flags,
        ).launch(grid=(1, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _w12c_warp_path_le32(
        self,
        ids: cute.Tensor,
        emap: cute.Tensor,
        meta: cute.Tensor,
        meta_base: Int64,
        active: cute.Tensor,
        valid: cute.Tensor,
        num_routes: Int32,
        route_num_experts: Int32,
        lane: Int32,
    ) -> None:
        """Wave 12C Path 1 (num_routes <= 32): 0 barriers, 0 SMEM, match.any.sync."""
        my_e = Int32(-1)
        if lane < num_routes:
            raw = ids[lane].to(Int64)
            local = raw
            if cutlass.const_expr(self.has_expert_map):
                local = Int64(-1)
                if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                    local = emap[raw.to(Int32)].to(Int64)
            if local >= Int64(0) and local < Int64(self.num_experts):
                my_e = local.to(Int32)
                valid[lane] = Int32(1)
            else:
                valid[lane] = Int32(0)

        peers = _match_any_sync_u32(my_e.to(Uint32))
        my_pos = _popc_u32(peers & _lanemask_lt_u32())
        is_valid = my_e >= Int32(0)
        is_leader = is_valid and (my_pos == Int32(0))
        c_e = _popc_u32(peers) if is_leader else Int32(0)
        ng_e = Int32(0)
        if is_leader:
            ng_e = (
                (c_e + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                if cutlass.const_expr(self.group_pow2)
                else (c_e + Int32(self.group_m - 1)) // Int32(self.group_m)
            )
        packed = (c_e << Int32(16)) | ng_e
        p_excl, p_tot = _warp_exclusive_scan_s32(packed)
        g_base = p_excl & Int32(0xFFFF)
        r_base = p_excl >> Int32(16)
        total_g = p_tot & Int32(0xFFFF)
        leader_lane = _ctz_u32(peers)
        my_g_base = _shfl_idx(g_base.to(Uint32), leader_lane).to(Int32)

        if lane == Int32(0):
            active[0] = total_g
        if is_leader:
            if cutlass.const_expr(self.aligned_meta):
                if c_e <= Int32(self.group_m):
                    st_global_v4_u32(
                        meta_base + Int64(g_base) * Int64(self.meta_cols * 4),
                        my_e.to(Uint32),
                        c_e.to(Uint32),
                        r_base.to(Uint32),
                        lane.to(Uint32),
                    )
                else:
                    for lg in range(ng_e):
                        rem = c_e - lg * Int32(self.group_m)
                        rows_g = cutlass.min(Int32(self.group_m), rem)
                        base = Int64(g_base + lg) * Int64(self.meta_cols)
                        meta[base] = my_e
                        meta[base + Int64(1)] = rows_g
                        meta[base + Int64(2)] = r_base + lg * Int32(self.group_m)
                    meta[Int64(g_base) * Int64(self.meta_cols) + Int64(3)] = lane
            else:
                for lg in range(ng_e):
                    rem = c_e - lg * Int32(self.group_m)
                    rows_g = cutlass.min(Int32(self.group_m), rem)
                    base = Int64(g_base + lg) * Int64(self.meta_cols)
                    meta[base] = my_e
                    meta[base + Int64(1)] = rows_g
                    meta[base + Int64(2)] = r_base + lg * Int32(self.group_m)
                meta[Int64(g_base) * Int64(self.meta_cols) + Int64(3)] = lane
        elif is_valid:
            g_off = (
                my_pos >> Int32(self.group_shift)
                if cutlass.const_expr(self.group_pow2)
                else my_pos // Int32(self.group_m)
            )
            slot = (
                my_pos & Int32(self.group_mask)
                if cutlass.const_expr(self.group_pow2)
                else my_pos % Int32(self.group_m)
            )
            g_idx = my_g_base + g_off
            meta[Int64(g_idx) * Int64(self.meta_cols) + Int64(3) + Int64(slot)] = lane

    @cute.jit
    def _w12c_warp_path_le64(
        self,
        ids: cute.Tensor,
        emap: cute.Tensor,
        meta: cute.Tensor,
        active: cute.Tensor,
        valid: cute.Tensor,
        counts: cute.Tensor,
        counts_base: Int32,
        num_routes: Int32,
        route_num_experts: Int32,
        lane: Int32,
    ) -> None:
        """Wave 12C Path 2 (32 < num_routes <= 64, E <= 512): 0 CTA barriers, 1-warp SMEM."""
        n_v4 = self.e_pad4 // 4
        vi = lane
        while vi < Int32(n_v4):
            _st_shared_v4_u32(
                counts_base + vi * Int32(16),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            vi += Int32(32)
        cute.arch.sync_warp()

        e0 = Int32(-1)
        pos0 = Int32(0)
        if lane < num_routes:
            raw0 = ids[lane].to(Int64)
            loc0 = raw0
            if cutlass.const_expr(self.has_expert_map):
                loc0 = Int64(-1)
                if raw0 >= Int64(0) and raw0 < route_num_experts.to(Int64):
                    loc0 = emap[raw0.to(Int32)].to(Int64)
            if loc0 >= Int64(0) and loc0 < Int64(self.num_experts):
                e0 = loc0.to(Int32)
                valid[lane] = Int32(1)
                pos0 = _atomic_add_s32_shared(counts_base + e0 * Int32(4), Int32(1))
            else:
                valid[lane] = Int32(0)

        r1 = lane + Int32(32)
        e1 = Int32(-1)
        pos1 = Int32(0)
        if r1 < num_routes:
            raw1 = ids[r1].to(Int64)
            loc1 = raw1
            if cutlass.const_expr(self.has_expert_map):
                loc1 = Int64(-1)
                if raw1 >= Int64(0) and raw1 < route_num_experts.to(Int64):
                    loc1 = emap[raw1.to(Int32)].to(Int64)
            if loc1 >= Int64(0) and loc1 < Int64(self.num_experts):
                e1 = loc1.to(Int32)
                valid[r1] = Int32(1)
                pos1 = _atomic_add_s32_shared(counts_base + e1 * Int32(4), Int32(1))
            else:
                valid[r1] = Int32(0)
        cute.arch.sync_warp()

        c_reg = cute.make_rmem_tensor((self.k_warp0,), Int32)
        local_g = Int32(0)
        local_r = Int32(0)
        e_base = lane * Int32(self.k_warp0)
        if cutlass.const_expr((self.k_warp0 % 4 == 0) and (32 * self.k_warp0 <= self.e_pad4)):
            for q in cutlass.range_constexpr(self.k_warp0 // 4):
                v0, v1, v2, v3 = _ld_shared_v4_u32(
                    counts_base + (e_base + Int32(4 * q)) * Int32(4)
                )
                c_reg[4 * q] = v0.to(Int32)
                c_reg[4 * q + 1] = v1.to(Int32)
                c_reg[4 * q + 2] = v2.to(Int32)
                c_reg[4 * q + 3] = v3.to(Int32)
            for j in cutlass.range_constexpr(self.k_warp0):
                e_j = e_base + Int32(j)
                c_j = Int32(0)
                ng_j = Int32(0)
                if e_j < Int32(self.num_experts):
                    c_j = c_reg[j]
                    if c_j > Int32(0):
                        ng_j = (
                            (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                            if cutlass.const_expr(self.group_pow2)
                            else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                        )
                        local_g += ng_j
                        local_r += c_j
        else:
            for j in cutlass.range_constexpr(self.k_warp0):
                e_j = e_base + Int32(j)
                c_j = Int32(0)
                ng_j = Int32(0)
                if e_j < Int32(self.num_experts):
                    c_j = counts[e_j]
                    if c_j > Int32(0):
                        ng_j = (
                            (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                            if cutlass.const_expr(self.group_pow2)
                            else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                        )
                        local_g += ng_j
                        local_r += c_j
                c_reg[j] = c_j

        p_excl, p_tot = _warp_exclusive_scan_s32((local_r << Int32(16)) | local_g)
        g_cur = p_excl & Int32(0xFFFF)
        r_cur = p_excl >> Int32(16)
        total_g = p_tot & Int32(0xFFFF)
        if lane == Int32(0):
            active[0] = total_g
        cute.arch.sync_warp()

        for j in cutlass.range_constexpr(self.k_warp0):
            e_j = e_base + Int32(j)
            c_j = Int32(0)
            ng_j = Int32(0)
            if e_j < Int32(self.num_experts):
                c_j = c_reg[j]
                counts[e_j] = g_cur
                if c_j > Int32(0):
                    ng_j = (
                        (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                        if cutlass.const_expr(self.group_pow2)
                        else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                    )
                    for lg in range(ng_j):
                        rem = c_j - lg * Int32(self.group_m)
                        rows_g = cutlass.min(Int32(self.group_m), rem)
                        base = Int64(g_cur + lg) * Int64(self.meta_cols)
                        meta[base] = e_j
                        meta[base + Int64(1)] = rows_g
                        meta[base + Int64(2)] = r_cur + lg * Int32(self.group_m)
                    g_cur += ng_j
                    r_cur += c_j
        cute.arch.sync_warp()

        if e0 >= Int32(0):
            g_off0 = (
                pos0 >> Int32(self.group_shift)
                if cutlass.const_expr(self.group_pow2)
                else pos0 // Int32(self.group_m)
            )
            slot0 = (
                pos0 & Int32(self.group_mask)
                if cutlass.const_expr(self.group_pow2)
                else pos0 % Int32(self.group_m)
            )
            g_idx0 = counts[e0] + g_off0
            meta[Int64(g_idx0) * Int64(self.meta_cols) + Int64(3) + Int64(slot0)] = lane
        if e1 >= Int32(0):
            g_off1 = (
                pos1 >> Int32(self.group_shift)
                if cutlass.const_expr(self.group_pow2)
                else pos1 // Int32(self.group_m)
            )
            slot1 = (
                pos1 & Int32(self.group_mask)
                if cutlass.const_expr(self.group_pow2)
                else pos1 % Int32(self.group_m)
            )
            g_idx1 = counts[e1] + g_off1
            meta[Int64(g_idx1) * Int64(self.meta_cols) + Int64(3) + Int64(slot1)] = r1

    @cute.kernel
    def kernel(
        self,
        ids: cute.Tensor,
        emap: cute.Tensor,
        meta: cute.Tensor,
        meta_base: Int64,
        active: cute.Tensor,
        valid: cute.Tensor,
        fc1_flags: cute.Tensor,
        aux_flags: cute.Tensor,
        num_routes: Int32,
        route_num_experts: Int32,
        num_fc1_flags: Int32,
        num_aux_flags: Int32,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        smem = cutlass.utils.SmemAllocator()
        counts = smem.allocate_tensor(
            Int32,
            cute.make_layout(
                (self.e_pad4 if self.warp_only else self.counts_pad4,)
            ),
            byte_alignment=16,
        )
        counts_base = counts.iterator.toint().to(Int32)

        if cutlass.const_expr(self.warp_only):
            # 1-warp decode specialization (num_routes <= 64, E <= 512): 0 CTA barriers.
            f_idx = lane
            while f_idx < num_fc1_flags:
                fc1_flags[f_idx] = Uint32(0)
                f_idx += Int32(32)
            a_idx = lane
            while a_idx < num_aux_flags:
                aux_flags[a_idx] = Uint32(0)
                a_idx += Int32(32)
            if num_routes <= Int32(32):
                self._w12c_warp_path_le32(
                    ids, emap, meta, meta_base, active, valid,
                    num_routes, route_num_experts, lane,
                )
            else:
                self._w12c_warp_path_le64(
                    ids, emap, meta, active, valid, counts, counts_base,
                    num_routes, route_num_experts, lane,
                )
        else:
            group_off = smem.allocate_tensor(
                Int32, cute.make_layout((self.e_pad4,)), byte_alignment=16
            )
            write_pos = smem.allocate_tensor(
                Int32, cute.make_layout((self.e_pad4,)), byte_alignment=16
            )
            warp_g = smem.allocate_tensor(
                Int32, cute.make_layout((self.n_warps,)), byte_alignment=16
            )
            warp_r = smem.allocate_tensor(
                Int32, cute.make_layout((self.n_warps,)), byte_alignment=16
            )
            write_base = write_pos.iterator.toint().to(Int32)

            if cutlass.const_expr(self.w12c):
                # Clear flags across all warps upfront (independent of route grouping).
                f_idx = tid
                while f_idx < num_fc1_flags:
                    fc1_flags[f_idx] = Uint32(0)
                    f_idx += Int32(self.threads)
                a_idx = tid
                while a_idx < num_aux_flags:
                    aux_flags[a_idx] = Uint32(0)
                    a_idx += Int32(self.threads)

                if num_routes <= Int32(32):
                    if warp == Int32(0):
                        self._w12c_warp_path_le32(
                            ids, emap, meta, meta_base, active, valid,
                            num_routes, route_num_experts, lane,
                        )
                elif (
                    (not cutlass.const_expr(self.wide))
                    and cutlass.const_expr(self.num_experts <= 512)
                    and (num_routes <= Int32(64))
                ):
                    if warp == Int32(0):
                        self._w12c_warp_path_le64(
                            ids, emap, meta, active, valid, counts, counts_base,
                            num_routes, route_num_experts, lane,
                        )
                else:
                    fast_path = (not cutlass.const_expr(self.wide)) and (
                        num_routes
                        <= (
                            Int32(1024)
                            if cutlass.const_expr(self.w13c)
                            else Int32(256)
                        )
                    )
                    n_c_v4 = self.counts_pad4 // 4
                    vi = tid
                    while vi < Int32(n_c_v4):
                        _st_shared_v4_u32(
                            counts_base + vi * Int32(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        vi += Int32(self.threads)
                    if not fast_path:
                        n_w_v4 = self.e_pad4 // 4
                        wi = tid
                        while wi < Int32(n_w_v4):
                            _st_shared_v4_u32(
                                write_base + wi * Int32(16),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            wi += Int32(self.threads)
                    cute.arch.sync_threads()

                    my_e = Int32(-1)
                    my_pos = Int32(0)
                    e_reg = cute.make_rmem_tensor((4,), Int32)
                    p_reg = cute.make_rmem_tensor((4,), Int32)
                    if fast_path:
                        if cutlass.const_expr(self.w13c):
                            # Wave 13C: 1-pass register-cached path up to 1024 routes
                            # (covers C16/C32 M=64..128 with 0 write_pos zeroing & 1 global read).
                            for k_r in cutlass.range_constexpr(4):
                                r_k = tid + Int32(k_r * 256)
                                ek = Int32(-1)
                                pk = Int32(0)
                                if r_k < num_routes:
                                    raw = ids[r_k].to(Int64)
                                    local = raw
                                    if cutlass.const_expr(self.has_expert_map):
                                        local = Int64(-1)
                                        if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                            local = emap[raw.to(Int32)].to(Int64)
                                    if local >= Int64(0) and local < Int64(self.num_experts):
                                        ek = local.to(Int32)
                                        valid[r_k] = Int32(1)
                                        pk = _atomic_add_s32_shared(
                                            counts_base + ek * Int32(4), Int32(1)
                                        )
                                    else:
                                        valid[r_k] = Int32(0)
                                e_reg[k_r] = ek
                                p_reg[k_r] = pk
                        else:
                            if tid < num_routes:
                                raw = ids[tid].to(Int64)
                                local = raw
                                if cutlass.const_expr(self.has_expert_map):
                                    local = Int64(-1)
                                    if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                        local = emap[raw.to(Int32)].to(Int64)
                                if local >= Int64(0) and local < Int64(self.num_experts):
                                    e_i = local.to(Int32)
                                    valid[tid] = Int32(1)
                                    my_e = e_i
                                    my_pos = _atomic_add_s32_shared(
                                        counts_base + e_i * Int32(4), Int32(1)
                                    )
                                else:
                                    valid[tid] = Int32(0)
                    else:
                        bank_off = (
                            (warp & Int32(self.hist_banks - 1)) * Int32(self.num_experts)
                            if cutlass.const_expr(self.hist_banks > 1)
                            else Int32(0)
                        )
                        r = tid
                        while r < num_routes:
                            raw = ids[r].to(Int64)
                            local = raw
                            if cutlass.const_expr(self.has_expert_map):
                                local = Int64(-1)
                                if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                    local = emap[raw.to(Int32)].to(Int64)
                            if local >= Int64(0) and local < Int64(self.num_experts):
                                valid[r] = Int32(1)
                                _atomic_add_s32_shared(
                                    counts_base + (bank_off + local.to(Int32)) * Int32(4),
                                    Int32(1),
                                )
                            else:
                                valid[r] = Int32(0)
                            r += Int32(self.threads)
                    cute.arch.sync_threads()

                    if cutlass.const_expr(self.hist_banks > 1):
                        ec = tid
                        while ec < Int32(self.num_experts):
                            ctot = counts[ec]
                            for bk in cutlass.range_constexpr(1, self.hist_banks):
                                ctot += counts[Int32(bk * self.num_experts) + ec]
                            counts[ec] = ctot
                            ec += Int32(self.threads)
                        cute.arch.sync_threads()

                    c_reg = cute.make_rmem_tensor((self.k_per_thread,), Int32)
                    local_g = Int32(0)
                    local_r = Int32(0)
                    e_base = tid * Int32(self.k_per_thread)
                    for j in cutlass.range_constexpr(self.k_per_thread):
                        e_j = e_base + Int32(j)
                        c_j = Int32(0)
                        ng_j = Int32(0)
                        if e_j < Int32(self.num_experts):
                            c_j = counts[e_j]
                            if c_j > Int32(0):
                                ng_j = (
                                    (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                                    if cutlass.const_expr(self.group_pow2)
                                    else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                                )
                                local_g += ng_j
                                local_r += c_j
                        c_reg[j] = c_j

                    g_cur = Int32(0)
                    r_cur = Int32(0)
                    if fast_path:
                        # num_routes <= 1024 -> both local_g and local_r fit in 16 bits.
                        wp_excl, wp_tot = _warp_exclusive_scan_s32(
                            (local_r << Int32(16)) | local_g
                        )
                        if lane == Int32(31):
                            warp_g[warp] = wp_tot
                        cute.arch.sync_threads()
                        if warp == Int32(0):
                            vp = warp_g[lane] if lane < Int32(self.n_warps) else Int32(0)
                            bp_excl, bp_tot = _warp_exclusive_scan_s32(vp)
                            if lane < Int32(self.n_warps):
                                warp_g[lane] = bp_excl
                            if lane == Int32(0):
                                active[0] = bp_tot & Int32(0xFFFF)
                        cute.arch.sync_threads()
                        w_base_p = warp_g[warp]
                        g_cur = (w_base_p & Int32(0xFFFF)) + (wp_excl & Int32(0xFFFF))
                        r_cur = (w_base_p >> Int32(16)) + (wp_excl >> Int32(16))
                    else:
                        wg_excl, wg_tot = _warp_exclusive_scan_s32(local_g)
                        wr_excl, wr_tot = _warp_exclusive_scan_s32(local_r)
                        if lane == Int32(31):
                            warp_g[warp] = wg_tot
                            warp_r[warp] = wr_tot
                        cute.arch.sync_threads()
                        if warp == Int32(0):
                            vg = Int32(0)
                            vr = Int32(0)
                            if lane < Int32(self.n_warps):
                                vg = warp_g[lane]
                                vr = warp_r[lane]
                            bg_excl, total_g = _warp_exclusive_scan_s32(vg)
                            br_excl, _ = _warp_exclusive_scan_s32(vr)
                            if lane < Int32(self.n_warps):
                                warp_g[lane] = bg_excl
                                warp_r[lane] = br_excl
                            if lane == Int32(0):
                                active[0] = total_g
                        cute.arch.sync_threads()
                        g_cur = warp_g[warp] + wg_excl
                        r_cur = warp_r[warp] + wr_excl

                    for j in cutlass.range_constexpr(self.k_per_thread):
                        e_j = e_base + Int32(j)
                        c_j = Int32(0)
                        ng_j = Int32(0)
                        if e_j < Int32(self.num_experts):
                            c_j = c_reg[j]
                            group_off[e_j] = g_cur
                            if c_j > Int32(0):
                                ng_j = (
                                    (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                                    if cutlass.const_expr(self.group_pow2)
                                    else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                                )
                                for lg in range(ng_j):
                                    rem = c_j - lg * Int32(self.group_m)
                                    rows_g = cutlass.min(Int32(self.group_m), rem)
                                    base = Int64(g_cur + lg) * Int64(self.meta_cols)
                                    meta[base] = e_j
                                    meta[base + Int64(1)] = rows_g
                                    meta[base + Int64(2)] = r_cur + lg * Int32(self.group_m)
                                g_cur += ng_j
                                r_cur += c_j
                    cute.arch.sync_threads()

                    if fast_path:
                        if cutlass.const_expr(self.w13c):
                            for k_r in cutlass.range_constexpr(4):
                                ek = e_reg[k_r]
                                if ek >= Int32(0):
                                    pk = p_reg[k_r]
                                    g_off = (
                                        pk >> Int32(self.group_shift)
                                        if cutlass.const_expr(self.group_pow2)
                                        else pk // Int32(self.group_m)
                                    )
                                    slot = (
                                        pk & Int32(self.group_mask)
                                        if cutlass.const_expr(self.group_pow2)
                                        else pk % Int32(self.group_m)
                                    )
                                    g_idx = group_off[ek] + g_off
                                    meta[
                                        Int64(g_idx) * Int64(self.meta_cols)
                                        + Int64(3)
                                        + Int64(slot)
                                    ] = tid + Int32(k_r * 256)
                        elif my_e >= Int32(0):
                            g_off = (
                                my_pos >> Int32(self.group_shift)
                                if cutlass.const_expr(self.group_pow2)
                                else my_pos // Int32(self.group_m)
                            )
                            slot = (
                                my_pos & Int32(self.group_mask)
                                if cutlass.const_expr(self.group_pow2)
                                else my_pos % Int32(self.group_m)
                            )
                            g_idx = group_off[my_e] + g_off
                            meta[
                                Int64(g_idx) * Int64(self.meta_cols)
                                + Int64(3)
                                + Int64(slot)
                            ] = tid
                    else:
                        r = tid
                        while r < num_routes:
                            raw = ids[r].to(Int64)
                            local = raw
                            if cutlass.const_expr(self.has_expert_map):
                                local = Int64(-1)
                                if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                    local = emap[raw.to(Int32)].to(Int64)
                            if local >= Int64(0) and local < Int64(self.num_experts):
                                e_idx = local.to(Int32)
                                pos = _atomic_add_s32_shared(
                                    write_base + e_idx * Int32(4), Int32(1)
                                )
                                g_off = (
                                    pos >> Int32(self.group_shift)
                                    if cutlass.const_expr(self.group_pow2)
                                    else pos // Int32(self.group_m)
                                )
                                slot = (
                                    pos & Int32(self.group_mask)
                                    if cutlass.const_expr(self.group_pow2)
                                    else pos % Int32(self.group_m)
                                )
                                g_idx = group_off[e_idx] + g_off
                                meta[
                                    Int64(g_idx) * Int64(self.meta_cols)
                                    + Int64(3)
                                    + Int64(slot)
                                ] = r
                            r += Int32(self.threads)
            else:
                fast_path = (not cutlass.const_expr(self.wide)) and (
                    num_routes <= Int32(256)
                )

                # Phase 1: zero histogram (only zero write_pos when not fast_path) and
                # clear FC1 split-K / Stream-K flags + aux flags (FC2 fused-reduce/cast
                # arrival flags or persistent prefill tile counters) in-band (0 extra
                # kernel launches, safe across CUDA graph replays).
                e = tid
                while e < Int32(self.hist_banks * self.num_experts):
                    counts[e] = Int32(0)
                    e += Int32(self.threads)
                if not fast_path:
                    ew = tid
                    while ew < Int32(self.num_experts):
                        write_pos[ew] = Int32(0)
                        ew += Int32(self.threads)
                f_idx = tid
                while f_idx < num_fc1_flags:
                    fc1_flags[f_idx] = Uint32(0)
                    f_idx += Int32(self.threads)
                a_idx = tid
                while a_idx < num_aux_flags:
                    aux_flags[a_idx] = Uint32(0)
                    a_idx += Int32(self.threads)
                cute.arch.sync_threads()

                # Phase 2: histogram routes; on decode fast path (<= 256 routes), cache
                # (my_e, my_pos) in registers directly from the histogram atomicAdd.
                my_e = Int32(-1)
                my_pos = Int32(0)
                r = Int32(0)
                if fast_path:
                    if tid < num_routes:
                        raw = ids[tid].to(Int64)
                        local = raw
                        if cutlass.const_expr(self.has_expert_map):
                            local = Int64(-1)
                            if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                local = emap[raw.to(Int32)].to(Int64)
                        if local >= Int64(0) and local < Int64(self.num_experts):
                            e_i = local.to(Int32)
                            valid[tid] = Int32(1)
                            my_e = e_i
                            my_pos = _atomic_add_s32_shared(
                                counts_base + e_i * Int32(4), Int32(1)
                            )
                        else:
                            valid[tid] = Int32(0)
                else:
                    bank_off = (
                        (warp & Int32(self.hist_banks - 1)) * Int32(self.num_experts)
                        if cutlass.const_expr(self.hist_banks > 1)
                        else Int32(0)
                    )
                    r = tid
                    while r < num_routes:
                        raw = ids[r].to(Int64)
                        local = raw
                        if cutlass.const_expr(self.has_expert_map):
                            local = Int64(-1)
                            if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                local = emap[raw.to(Int32)].to(Int64)
                        if local >= Int64(0) and local < Int64(self.num_experts):
                            valid[r] = Int32(1)
                            _atomic_add_s32_shared(
                                counts_base + (bank_off + local.to(Int32)) * Int32(4), Int32(1)
                            )
                        else:
                            valid[r] = Int32(0)
                        r += Int32(self.threads)
                cute.arch.sync_threads()

                if cutlass.const_expr(self.hist_banks > 1):
                    ec = tid
                    while ec < Int32(self.num_experts):
                        ctot = counts[ec]
                        for bk in cutlass.range_constexpr(1, self.hist_banks):
                            ctot += counts[Int32(bk * self.num_experts) + ec]
                        counts[ec] = ctot
                        ec += Int32(self.threads)
                    cute.arch.sync_threads()

                # Phase 3: parallel exclusive prefix scan over contiguous expert slices
                # [tid * k_per_thread, (tid + 1) * k_per_thread).
                local_g = Int32(0)
                local_r = Int32(0)
                e_base = tid * Int32(self.k_per_thread)
                for j in cutlass.range_constexpr(self.k_per_thread):
                    e_j = e_base + Int32(j)
                    c_j = Int32(0)
                    ng_j = Int32(0)
                    if e_j < Int32(self.num_experts):
                        c_j = counts[e_j]
                        if c_j > Int32(0):
                            ng_j = (
                                (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                                if cutlass.const_expr(self.group_pow2)
                                else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                            )
                            local_g += ng_j
                            local_r += c_j

                wg_excl, wg_tot = _warp_exclusive_scan_s32(local_g)
                wr_excl, wr_tot = _warp_exclusive_scan_s32(local_r)
                if lane == Int32(31):
                    warp_g[warp] = wg_tot
                    warp_r[warp] = wr_tot
                cute.arch.sync_threads()

                if warp == Int32(0):
                    vg = Int32(0)
                    vr = Int32(0)
                    if lane < Int32(self.n_warps):
                        vg = warp_g[lane]
                        vr = warp_r[lane]
                    bg_excl, total_g = _warp_exclusive_scan_s32(vg)
                    br_excl, _ = _warp_exclusive_scan_s32(vr)
                    if lane < Int32(self.n_warps):
                        warp_g[lane] = bg_excl
                        warp_r[lane] = br_excl
                    if lane == Int32(0):
                        active[0] = total_g
                cute.arch.sync_threads()

                # Phase 4: write group_off[e] and emit per-group headers in parallel.
                g_cur = warp_g[warp] + wg_excl
                r_cur = warp_r[warp] + wr_excl
                for j in cutlass.range_constexpr(self.k_per_thread):
                    e_j = e_base + Int32(j)
                    c_j = Int32(0)
                    ng_j = Int32(0)
                    if e_j < Int32(self.num_experts):
                        c_j = counts[e_j]
                        group_off[e_j] = g_cur
                        if c_j > Int32(0):
                            ng_j = (
                                (c_j + Int32(self.group_m - 1)) >> Int32(self.group_shift)
                                if cutlass.const_expr(self.group_pow2)
                                else (c_j + Int32(self.group_m - 1)) // Int32(self.group_m)
                            )
                            for lg in range(ng_j):
                                rem = c_j - lg * Int32(self.group_m)
                                rows_g = cutlass.min(Int32(self.group_m), rem)
                                base = Int64(g_cur + lg) * Int64(self.meta_cols)
                                meta[base] = e_j
                                meta[base + Int64(1)] = rows_g
                                meta[base + Int64(2)] = r_cur + lg * Int32(self.group_m)
                            g_cur += ng_j
                            r_cur += c_j
                cute.arch.sync_threads()

                # Phase 5: scatter original route indices into their expert group slots.
                if fast_path:
                    if my_e >= Int32(0):
                        g_off = (
                            my_pos >> Int32(self.group_shift)
                            if cutlass.const_expr(self.group_pow2)
                            else my_pos // Int32(self.group_m)
                        )
                        slot = (
                            my_pos & Int32(self.group_mask)
                            if cutlass.const_expr(self.group_pow2)
                            else my_pos % Int32(self.group_m)
                        )
                        g_idx = group_off[my_e] + g_off
                        meta[
                            Int64(g_idx) * Int64(self.meta_cols) + Int64(3) + Int64(slot)
                        ] = tid
                else:
                    r = tid
                    while r < num_routes:
                        raw = ids[r].to(Int64)
                        local = raw
                        if cutlass.const_expr(self.has_expert_map):
                            local = Int64(-1)
                            if raw >= Int64(0) and raw < route_num_experts.to(Int64):
                                local = emap[raw.to(Int32)].to(Int64)
                        if local >= Int64(0) and local < Int64(self.num_experts):
                            e_idx = local.to(Int32)
                            pos = _atomic_add_s32_shared(
                                write_base + e_idx * Int32(4), Int32(1)
                            )
                            g_off = (
                                pos >> Int32(self.group_shift)
                                if cutlass.const_expr(self.group_pow2)
                                else pos // Int32(self.group_m)
                            )
                            slot = (
                                pos & Int32(self.group_mask)
                                if cutlass.const_expr(self.group_pow2)
                                else pos % Int32(self.group_m)
                            )
                            g_idx = group_off[e_idx] + g_off
                            meta[
                                Int64(g_idx) * Int64(self.meta_cols)
                                + Int64(3)
                                + Int64(slot)
                            ] = r
                        r += Int32(self.threads)


# ---------------------------------------------------------------------------
# 2. Decode / Verify FC1 + FC2 Kernels (1..128 tokens, 16-route groups)
# ---------------------------------------------------------------------------


class _Sm89DecodeFc1Kernel:
    """Decode/verify FC1 + fused activation + MXFP8 requantization.

    Supports:
    - Persistent Stream-K scheduling (``stream_k=True``): divides total active
      K128 tiles ``active_groups * blocks_i * total_k_tiles`` evenly across
      ``P = sm_count * ctas_per_sm`` resident CTAs (eliminating wave-tail
      imbalance on AD102 114 SMs) with collision-free ``2 * P`` L2-hot partial
      buffers and bit-deterministic ascending-CTA reduction.
    - Legacy inter-CTA ``k_split`` (1, 2, or 4) when ``stream_k=False``.
    - Lock-free inline destination-3 MXFP4 CSF scale decoding (``csf_inline=True``)
      using 128 B warp-private SMEM (0 CTA syncs, 0 SMEM traffic when 0 exceptions).
    - ``L2::evict_first`` streaming weight loads (``weight_evict_first=True``).
    - ``one_tile=True`` specialization (``group_m=8``, ``rows <= 8``).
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
        one_tile: bool = False,
        warps_override: int | None = None,
        num_experts: int = 1,
        csf_inline: bool = False,
        weight_evict_first: bool = True,
        stream_k: bool = False,
        stream_k_max_ctas: int = 0,
        prefetch2: bool = False,
        w12c: bool = False,
        w13c_coalesced_epilogue: bool = False,
        nvfp4_k16: bool = False,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.mma = mma
        self.one_tile = bool(one_tile)
        self.num_experts = int(num_experts)
        self.nvfp4_k16 = bool(nvfp4_k16)
        self.csf_inline = False if self.nvfp4_k16 else bool(csf_inline)
        self.weight_evict_first = bool(weight_evict_first)
        self.stream_k = bool(stream_k)
        self.stream_k_max_ctas = int(stream_k_max_ctas)
        self.prefetch2 = bool(prefetch2) and self.one_tile
        self.w12c = bool(w12c)
        self.w13c_coalesced_epilogue = bool(w13c_coalesced_epilogue) and self.w12c
        if self.stream_k and self.stream_k_max_ctas <= 0:
            raise ValueError("stream_k=True requires stream_k_max_ctas > 0")
        self.blocks_i = self.intermediate // 32
        self.int_scale_stride = _align_up(self.blocks_i, 4)
        self.n_w_chunks = 2 if self.is_gated else 1
        w1_rows = (2 * self.intermediate) if self.is_gated else self.intermediate
        self.plane = _UnpaddedPlane(w1_rows, self.hidden, self.intermediate)
        self.nvfp4_scale = (
            _Nvfp4SwizzledScalePlane(w1_rows, self.hidden) if self.nvfp4_k16 else None
        )
        self.csf = (
            _Sm89CsfPlane(self.num_experts, w1_rows, self.hidden, self.intermediate)
            if self.csf_inline
            else None
        )
        total_tiles = self.plane.total_k_tiles
        self.k_split = 1 if self.stream_k else int(k_split)
        if self.k_split not in (1, 2, 4, 5) or total_tiles < self.k_split:
            raise ValueError(
                f"invalid FC1 k_split={self.k_split} for total_k_tiles={total_tiles}"
            )
        self.split_base_tiles = total_tiles // self.k_split
        self.split_long_parts = total_tiles % self.k_split
        if (
            warps_override is not None
            and int(warps_override) in (2, 4, 8)
            and self.split_base_tiles >= int(warps_override)
        ):
            self.warps = int(warps_override)
        elif self.k_split in (4, 5) and self.split_base_tiles >= 2:
            self.warps = 2
        elif self.split_base_tiles >= 4:
            self.warps = 4
        elif self.split_base_tiles >= 2:
            self.warps = 2
        else:
            self.warps = 1
        self.threads = 32 * self.warps
        self.group_m = _DECODE_GROUP_M_ONE_TILE if self.one_tile else _DECODE_GROUP_M
        self.aligned_meta = self.w12c
        self.meta_cols = _sm89_meta_cols(self.group_m, self.aligned_meta)
        self.csf_smem_per_warp = (
            256 if (self.w12c and self.csf_inline and self.is_gated) else 128
        )
        self.csf_prefetch_bounds = (
            self.w12c
            and self.csf_inline
            and ((total_tiles + self.warps - 1) // self.warps <= 32)
        )

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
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
        if cutlass.const_expr(self.stream_k):
            grid_x = cutlass.min(
                Int32(self.stream_k_max_ctas),
                max_groups * Int32(self.blocks_i * self.plane.total_k_tiles),
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid_x = Int32(self.blocks_i * self.k_split)
            grid = (grid_x, max_groups, Int32(1))
        self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_ptr.toint()),
            alpha1,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            Int64(metadata_ptr.toint()),
            active,
            Int64(split_scratch_ptr.toint()),
            Int64(split_flags_ptr.toint()),
            grid_x,
        ).launch(
            grid=grid,
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _fc1_load_full_scales_1n(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        up_src_e: Int64,
        gt_src_e: Int64,
        row_group: Int32,
        r_chunk0: Int32,
        nr: Int32,
        up_base_u8: Uint32,
        gt_base_u8: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        up_s_addr: Int64,
        up_s_stride: Int64,
        gate_s_addr: Int64,
        gate_s_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            scale_entries[0] = self.csf.decode_warp_chunk32(
                s_base,
                csf_vo,
                up_src_e,
                row_group,
                r_chunk0,
                nr,
                kt_val,
                4,
                up_base_u8,
                r_local,
                lane,
                warp_csf_smem,
            )
            if cutlass.const_expr(self.is_gated):
                scale_entries[1] = self.csf.decode_warp_chunk32(
                    s_base,
                    csf_vo,
                    gt_src_e,
                    row_group,
                    r_chunk0,
                    nr,
                    kt_val,
                    4,
                    gt_base_u8,
                    r_local,
                    lane,
                    warp_csf_smem,
                )
        else:
            scale_entries[0] = _ld_nc_u32(up_s_addr + Int64(kt_val) * up_s_stride)
            if cutlass.const_expr(self.is_gated):
                scale_entries[1] = _ld_nc_u32(
                    gate_s_addr + Int64(kt_val) * gate_s_stride
                )
        aligned_k4 = self.plane.k_blocks % 4 == 0
        col_words[0] = _load_act_scale_u32(a0_0 + Int64(kt_val) * Int64(4), aligned_k4)
        col_words[1] = _load_act_scale_u32(a0_1 + Int64(kt_val) * Int64(4), aligned_k4)

    @cute.jit
    def _fc1_load_k32_1n(
        self,
        weights,
        acts,
        up_chunk: Int64,
        up_kstride: Int64,
        gate_chunk: Int64,
        gate_kstride: Int64,
        b0: Int64,
        slot: int,
        kb_val: Int32,
        w_l2_policy: Uint64,
    ):
        kb_abs = Int64(kb_val)
        if cutlass.const_expr(self.weight_evict_first):
            up_w = _ld_stream_v4_l2hint(up_chunk + kb_abs * up_kstride, w_l2_policy)
        else:
            up_w = _ld_stream_v4(up_chunk + kb_abs * up_kstride)
        for i in cutlass.range_constexpr(4):
            weights[slot, i] = up_w[i]
        if cutlass.const_expr(self.is_gated):
            if cutlass.const_expr(self.weight_evict_first):
                gt_w = _ld_stream_v4_l2hint(
                    gate_chunk + kb_abs * gate_kstride, w_l2_policy
                )
            else:
                gt_w = _ld_stream_v4(gate_chunk + kb_abs * gate_kstride)
            for i in cutlass.range_constexpr(4):
                weights[slot, 4 + i] = gt_w[i]
        lo = _ld_nc_v2(b0 + kb_abs * Int64(32))
        acts[slot, 0] = lo[0]
        acts[slot, 1] = lo[1]

    @cute.jit
    def _fc1_load_full_scales_w12c_1n(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        up_src_e: Int64,
        gt_src_e: Int64,
        row_group: Int32,
        r_chunk0: Int32,
        nr: Int32,
        up_base_u8: Uint32,
        gt_base_u8: Uint32,
        up_f_reg: Uint32,
        up_e_reg: Uint32,
        gt_f_reg: Uint32,
        gt_e_reg: Uint32,
        t_off_val: Int32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        up_s_addr: Int64,
        up_s_stride: Int64,
        gate_s_addr: Int64,
        gate_s_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            if cutlass.const_expr(self.csf_prefetch_bounds):
                up_f = _shfl_idx(up_f_reg, t_off_val)
                up_e = _shfl_idx(up_e_reg, t_off_val)
            else:
                up_f, up_e = self.csf._group_bounds_broadcast(
                    s_base, up_src_e, row_group, kt_val, lane
                )
            if cutlass.const_expr(self.is_gated):
                if cutlass.const_expr(self.csf_prefetch_bounds):
                    gt_f = _shfl_idx(gt_f_reg, t_off_val)
                    gt_e = _shfl_idx(gt_e_reg, t_off_val)
                else:
                    gt_f, gt_e = self.csf._group_bounds_broadcast(
                        s_base, gt_src_e, row_group, kt_val, lane
                    )
                w0, w1 = self.csf.decode_warp_chunk32_pair_prefetched(
                    s_base, csf_vo,
                    up_src_e, row_group, nr, up_base_u8, up_f, up_e,
                    gt_src_e, row_group, nr, gt_base_u8, gt_f, gt_e,
                    r_chunk0, kt_val, 4, r_local, lane, warp_csf_smem,
                )
                scale_entries[0] = w0
                scale_entries[1] = w1
            else:
                scale_entries[0] = self.csf.decode_warp_chunk32_prefetched(
                    s_base, csf_vo, up_src_e, row_group, r_chunk0, nr,
                    kt_val, 4, up_base_u8, r_local, lane, warp_csf_smem, up_f, up_e,
                )
        else:
            scale_entries[0] = _ld_nc_u32(up_s_addr + Int64(kt_val) * up_s_stride)
            if cutlass.const_expr(self.is_gated):
                scale_entries[1] = _ld_nc_u32(
                    gate_s_addr + Int64(kt_val) * gate_s_stride
                )
        aligned_k4 = self.plane.k_blocks % 4 == 0
        col_words[0] = _load_act_scale_u32(a0_0 + Int64(kt_val) * Int64(4), aligned_k4)
        col_words[1] = _load_act_scale_u32(a0_1 + Int64(kt_val) * Int64(4), aligned_k4)

    @cute.jit
    def _fc1_load_full_scales_w12c(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        up_src_e: Int64,
        gt_src_e: Int64,
        row_group: Int32,
        r_chunk0: Int32,
        nr: Int32,
        up_base_u8: Uint32,
        gt_base_u8: Uint32,
        up_f_reg: Uint32,
        up_e_reg: Uint32,
        gt_f_reg: Uint32,
        gt_e_reg: Uint32,
        t_off_val: Int32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        up_s_addr: Int64,
        up_s_stride: Int64,
        gate_s_addr: Int64,
        gate_s_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            if cutlass.const_expr(self.csf_prefetch_bounds):
                up_f = _shfl_idx(up_f_reg, t_off_val)
                up_e = _shfl_idx(up_e_reg, t_off_val)
            else:
                up_f, up_e = self.csf._group_bounds_broadcast(
                    s_base, up_src_e, row_group, kt_val, lane
                )
            if cutlass.const_expr(self.is_gated):
                if cutlass.const_expr(self.csf_prefetch_bounds):
                    gt_f = _shfl_idx(gt_f_reg, t_off_val)
                    gt_e = _shfl_idx(gt_e_reg, t_off_val)
                else:
                    gt_f, gt_e = self.csf._group_bounds_broadcast(
                        s_base, gt_src_e, row_group, kt_val, lane
                    )
                w0, w1 = self.csf.decode_warp_chunk32_pair_prefetched(
                    s_base, csf_vo,
                    up_src_e, row_group, nr, up_base_u8, up_f, up_e,
                    gt_src_e, row_group, nr, gt_base_u8, gt_f, gt_e,
                    r_chunk0, kt_val, 4, r_local, lane, warp_csf_smem,
                )
                scale_entries[0] = w0
                scale_entries[1] = w1
            else:
                scale_entries[0] = self.csf.decode_warp_chunk32_prefetched(
                    s_base, csf_vo, up_src_e, row_group, r_chunk0, nr,
                    kt_val, 4, up_base_u8, r_local, lane, warp_csf_smem, up_f, up_e,
                )
        else:
            scale_entries[0] = _ld_nc_u32(up_s_addr + Int64(kt_val) * up_s_stride)
            if cutlass.const_expr(self.is_gated):
                scale_entries[1] = _ld_nc_u32(
                    gate_s_addr + Int64(kt_val) * gate_s_stride
                )
        aligned_k4 = self.plane.k_blocks % 4 == 0
        col_words[0, 0] = _load_act_scale_u32(a0_0 + Int64(kt_val) * Int64(4), aligned_k4)
        col_words[0, 1] = _load_act_scale_u32(a0_1 + Int64(kt_val) * Int64(4), aligned_k4)
        if two:
            col_words[1, 0] = _load_act_scale_u32(a1_0 + Int64(kt_val) * Int64(4), aligned_k4)
            col_words[1, 1] = _load_act_scale_u32(a1_1 + Int64(kt_val) * Int64(4), aligned_k4)

    @cute.jit
    def _fc1_reload_nvfp4_hi_scales(
        self,
        row_words,
        up_s_addr: Int64,
        gate_s_addr: Int64,
        byte_off: Int64,
        g: Int32,
    ):
        se0 = _ld_nc_u32(up_s_addr + byte_off)
        up_w = _tile_row_words(se0, g)
        for q in cutlass.range_constexpr(4):
            row_words[q] = up_w[q]
        if cutlass.const_expr(self.is_gated):
            se1 = _ld_nc_u32(gate_s_addr + byte_off)
            gt_w = _tile_row_words(se1, g)
            for q in cutlass.range_constexpr(4):
                row_words[4 + q] = gt_w[q]

    @cute.jit
    def _fc1_compute_k32_1n(
        self,
        acc,
        weights,
        acts,
        row_words,
        slot: int,
        u_idx: int,
        sa0: Float32,
        sa1: Float32,
    ):
        n_m_tiles = 4 if self.is_gated else 2
        b0_0 = acts[slot, 0]
        b0_1 = acts[slot, 1]
        if cutlass.const_expr(self.nvfp4_k16):
            pair_idx = u_idx & 1
            if cutlass.const_expr(self.mma == "f16"):
                b0_f16 = _cvt_b_f16(b0_0, b0_1)
                for m in cutlass.range_constexpr(n_m_tiles):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                    s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                    _promoted_mma_f16_preconv_k16_1n(
                        acc, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                    )
            else:
                for m in cutlass.range_constexpr(n_m_tiles):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                    s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                    a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                        a, s_lo0, s_lo1, s_hi0, s_hi1
                    )
                    _promoted_mma_fp8_1n(acc, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
        elif cutlass.const_expr(self.mma == "f16"):
            b0_f16 = _cvt_b_f16(b0_0, b0_1)
            for m in cutlass.range_constexpr(n_m_tiles):
                a = (
                    _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    if cutlass.const_expr(self.w12c)
                    else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                )
                a_f16 = _cvt_a_f16(a)
                s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                _promoted_mma_f16_preconv_1n(acc, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
        else:
            for m in cutlass.range_constexpr(n_m_tiles):
                a = (
                    _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    if cutlass.const_expr(self.w12c)
                    else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                )
                s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                _promoted_mma_fp8_1n(acc, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)

    @cute.jit
    def _fc1_epilogue_1n(
        self,
        acc,
        alpha1,
        expert,
        rows: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        route_base: Int64,
        int_fp8_base: Int64,
        int_scale_base: Int64,
    ):
        a1 = alpha1[expert.to(Int32)]
        h = cute.make_rmem_tensor((2, 4), Float32)
        for mm in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(4):
                row = Int32(2) * c + Int32(e % 2)
                val = Float32(0.0)
                if row < rows:
                    uv = _fmul_rn(acc[mm, e], a1)
                    gv = (
                        _fmul_rn(acc[2 + mm, e], a1)
                        if cutlass.const_expr(self.is_gated)
                        else uv
                    )
                    act_f32 = _apply_activation_scalar(
                        gv,
                        uv,
                        activation=self.activation,
                        swiglu_limit=self.swiglu_limit,
                        swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                        fast_math=self.fast_math,
                    )
                    val = act_f32.to(BFloat16).to(Float32)
                h[mm, e] = val
        if cutlass.const_expr(self.w13c_coalesced_epilogue):
            # Wave 13C: warp-coalesced 32-byte L2 sector stores for int_fp8 (1 shuffle +
            # 1 contiguous st.u8 per active row instead of 4 scattered 8-byte stores).
            lane = (g << Int32(2)) | c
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
                        _, byte = pow2_ceil_ue8m0(
                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        inverse = _ue8m0_to_inv_f32_exact(byte)
                    p0 = _cvt_f32x2_to_e4m3x2(
                        h[0, i] * inverse, h[0, 2 + i] * inverse
                    )
                    p1 = _cvt_f32x2_to_e4m3x2(
                        h[1, i] * inverse, h[1, 2 + i] * inverse
                    )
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
        else:
            for i in cutlass.range_constexpr(2):
                amax = fmax_f32(
                    fmax_f32(fabs_f32(h[0, i]), fabs_f32(h[0, 2 + i])),
                    fmax_f32(fabs_f32(h[1, i]), fabs_f32(h[1, 2 + i])),
                )
                for mask in (4, 8, 16):
                    amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
                row = Int32(2) * c + Int32(i)
                if row < rows:
                    byte = Uint32(0)
                    inverse = Float32(0.0)
                    if amax > Float32(0.0):
                        _, byte = pow2_ceil_ue8m0(
                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        inverse = (
                            _ue8m0_to_inv_f32_exact(byte)
                            if cutlass.const_expr(self.w12c)
                            else ue8m0_to_output_scale(byte)
                        )
                    route = route_base + Int64(row)
                    out = (
                        int_fp8_base
                        + route * Int64(self.intermediate)
                        + Int64(block * Int32(32))
                        + Int64(g)
                    )
                    if cutlass.const_expr(self.w12c):
                        for mm in cutlass.range_constexpr(2):
                            p = _cvt_f32x2_to_e4m3x2(
                                h[mm, i] * inverse, h[mm, 2 + i] * inverse
                            )
                            _st_u8(out + Int64(16 * mm), p)
                            _st_u8(out + Int64(16 * mm + 8), p >> Uint32(8))
                    else:
                        for mm in cutlass.range_constexpr(2):
                            for half in cutlass.range_constexpr(2):
                                _st_u8(
                                    out + Int64(16 * mm + 8 * half),
                                    cvt_f32_to_e4m3(h[mm, 2 * half + i] * inverse),
                                )
                    if g == Int32(0):
                        _st_u8(
                            int_scale_base
                            + route * Int64(self.int_scale_stride)
                            + Int64(block),
                            byte,
                        )

    @cute.jit
    def _fc1_load_full_scales(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        up_src_e: Int64,
        gt_src_e: Int64,
        row_group: Int32,
        r_chunk0: Int32,
        nr: Int32,
        up_base_u8: Uint32,
        gt_base_u8: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        up_s_addr: Int64,
        up_s_stride: Int64,
        gate_s_addr: Int64,
        gate_s_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            scale_entries[0] = self.csf.decode_warp_chunk32(
                s_base,
                csf_vo,
                up_src_e,
                row_group,
                r_chunk0,
                nr,
                kt_val,
                4,
                up_base_u8,
                r_local,
                lane,
                warp_csf_smem,
            )
            if cutlass.const_expr(self.is_gated):
                scale_entries[1] = self.csf.decode_warp_chunk32(
                    s_base,
                    csf_vo,
                    gt_src_e,
                    row_group,
                    r_chunk0,
                    nr,
                    kt_val,
                    4,
                    gt_base_u8,
                    r_local,
                    lane,
                    warp_csf_smem,
                )
        else:
            scale_entries[0] = _ld_nc_u32(up_s_addr + Int64(kt_val) * up_s_stride)
            if cutlass.const_expr(self.is_gated):
                scale_entries[1] = _ld_nc_u32(
                    gate_s_addr + Int64(kt_val) * gate_s_stride
                )
        aligned_k4 = self.plane.k_blocks % 4 == 0
        col_words[0, 0] = _load_act_scale_u32(a0_0 + Int64(kt_val) * Int64(4), aligned_k4)
        col_words[0, 1] = _load_act_scale_u32(a0_1 + Int64(kt_val) * Int64(4), aligned_k4)
        if two:
            col_words[1, 0] = _load_act_scale_u32(a1_0 + Int64(kt_val) * Int64(4), aligned_k4)
            col_words[1, 1] = _load_act_scale_u32(a1_1 + Int64(kt_val) * Int64(4), aligned_k4)

    @cute.jit
    def _fc1_load_k32(
        self,
        weights,
        acts,
        up_chunk: Int64,
        up_kstride: Int64,
        gate_chunk: Int64,
        gate_kstride: Int64,
        b0: Int64,
        b1: Int64,
        two,
        slot: int,
        kb_val: Int32,
        w_l2_policy: Uint64,
    ):
        kb_abs = Int64(kb_val)
        if cutlass.const_expr(self.weight_evict_first):
            up_w = _ld_stream_v4_l2hint(up_chunk + kb_abs * up_kstride, w_l2_policy)
        else:
            up_w = _ld_stream_v4(up_chunk + kb_abs * up_kstride)
        for i in cutlass.range_constexpr(4):
            weights[slot, i] = up_w[i]
        if cutlass.const_expr(self.is_gated):
            if cutlass.const_expr(self.weight_evict_first):
                gt_w = _ld_stream_v4_l2hint(
                    gate_chunk + kb_abs * gate_kstride, w_l2_policy
                )
            else:
                gt_w = _ld_stream_v4(gate_chunk + kb_abs * gate_kstride)
            for i in cutlass.range_constexpr(4):
                weights[slot, 4 + i] = gt_w[i]
        byte_off = kb_abs * Int64(32)
        lo = _ld_nc_v2(b0 + byte_off)
        acts[slot, 0, 0] = lo[0]
        acts[slot, 0, 1] = lo[1]
        if two:
            hi = _ld_nc_v2(b1 + byte_off)
            acts[slot, 1, 0] = hi[0]
            acts[slot, 1, 1] = hi[1]

    @cute.jit
    def _fc1_compute_k32(
        self,
        acc,
        weights,
        acts,
        row_words,
        two,
        slot: int,
        u_idx: int,
        sa0: Float32,
        sa1: Float32,
        sb0: Float32,
        sb1: Float32,
    ):
        n_m_tiles = 4 if self.is_gated else 2
        b0_0 = acts[slot, 0, 0]
        b0_1 = acts[slot, 0, 1]
        if cutlass.const_expr(self.nvfp4_k16):
            pair_idx = u_idx & 1
            if cutlass.const_expr(self.mma == "f16"):
                b0_f16 = _cvt_b_f16(b0_0, b0_1)
                if not two:
                    for m in cutlass.range_constexpr(n_m_tiles):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        a_f16 = _cvt_a_f16(a)
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        _promoted_mma_f16_preconv_k16(
                            acc, 0, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                        )
                else:
                    b1_f16 = _cvt_b_f16(acts[slot, 1, 0], acts[slot, 1, 1])
                    for m in cutlass.range_constexpr(n_m_tiles):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        a_f16 = _cvt_a_f16(a)
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        _promoted_mma_f16_preconv_k16(
                            acc, 0, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                        )
                        _promoted_mma_f16_preconv_k16(
                            acc, 1, m, a_f16, b1_f16, s_lo0, s_lo1, s_hi0, s_hi1, sb0, sb1
                        )
            else:
                if not two:
                    for m in cutlass.range_constexpr(n_m_tiles):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                            a, s_lo0, s_lo1, s_hi0, s_hi1
                        )
                        _promoted_mma_fp8(acc, 0, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                else:
                    b1_0 = acts[slot, 1, 0]
                    b1_1 = acts[slot, 1, 1]
                    for m in cutlass.range_constexpr(n_m_tiles):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                            a, s_lo0, s_lo1, s_hi0, s_hi1
                        )
                        _promoted_mma_fp8(acc, 0, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                        _promoted_mma_fp8(acc, 1, m, a_f, b1_0, b1_1, s_lo, s_hi, sb0, sb1)
        elif cutlass.const_expr(self.mma == "f16"):
            b0_f16 = _cvt_b_f16(b0_0, b0_1)
            if not two:
                for m in cutlass.range_constexpr(n_m_tiles):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_f16_preconv(acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
            else:
                b1_f16 = _cvt_b_f16(acts[slot, 1, 0], acts[slot, 1, 1])
                for m in cutlass.range_constexpr(n_m_tiles):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_f16_preconv(acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
                    _promoted_mma_f16_preconv(acc, 1, m, a_f16, b1_f16, s_lo, s_hi, sb0, sb1)
        else:
            if not two:
                for m in cutlass.range_constexpr(n_m_tiles):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_fp8(acc, 0, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
            else:
                b1_0 = acts[slot, 1, 0]
                b1_1 = acts[slot, 1, 1]
                for m in cutlass.range_constexpr(n_m_tiles):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_fp8(acc, 0, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                    _promoted_mma_fp8(acc, 1, m, a, b1_0, b1_1, s_lo, s_hi, sb0, sb1)

    @cute.jit
    def _fc1_epilogue(
        self,
        acc,
        alpha1,
        expert,
        rows: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        route_base: Int64,
        int_fp8_base: Int64,
        int_scale_base: Int64,
    ):
        a1 = alpha1[expert.to(Int32)]
        for n in cutlass.range_constexpr(2):
            if Int32(8 * n) < rows:
                h = cute.make_rmem_tensor((2, 4), Float32)
                for mm in cutlass.range_constexpr(2):
                    for e in cutlass.range_constexpr(4):
                        row = Int32(8 * n) + Int32(2) * c + Int32(e % 2)
                        val = Float32(0.0)
                        if row < rows:
                            uv = _fmul_rn(acc[n, mm, e], a1)
                            gv = (
                                _fmul_rn(acc[n, 2 + mm, e], a1)
                                if cutlass.const_expr(self.is_gated)
                                else uv
                            )
                            act_f32 = _apply_activation_scalar(
                                gv,
                                uv,
                                activation=self.activation,
                                swiglu_limit=self.swiglu_limit,
                                swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                fast_math=self.fast_math,
                            )
                            val = act_f32.to(BFloat16).to(Float32)
                        h[mm, e] = val
                for i in cutlass.range_constexpr(2):
                    amax = fmax_f32(
                        fmax_f32(fabs_f32(h[0, i]), fabs_f32(h[0, 2 + i])),
                        fmax_f32(fabs_f32(h[1, i]), fabs_f32(h[1, 2 + i])),
                    )
                    for mask in (4, 8, 16):
                        amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
                    row = Int32(8 * n) + Int32(2) * c + Int32(i)
                    if row < rows:
                        byte = Uint32(0)
                        inverse = Float32(0.0)
                        if amax > Float32(0.0):
                            _, byte = pow2_ceil_ue8m0(
                                amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                            )
                            inverse = (
                                _ue8m0_to_inv_f32_exact(byte)
                                if cutlass.const_expr(self.w12c)
                                else ue8m0_to_output_scale(byte)
                            )
                        route = route_base + Int64(row)
                        out = (
                            int_fp8_base
                            + route * Int64(self.intermediate)
                            + Int64(block * Int32(32))
                            + Int64(g)
                        )
                        if cutlass.const_expr(self.w12c):
                            for mm in cutlass.range_constexpr(2):
                                p = _cvt_f32x2_to_e4m3x2(
                                    h[mm, i] * inverse, h[mm, 2 + i] * inverse
                                )
                                _st_u8(out + Int64(16 * mm), p)
                                _st_u8(out + Int64(16 * mm + 8), p >> Uint32(8))
                        else:
                            for mm in cutlass.range_constexpr(2):
                                for half in cutlass.range_constexpr(2):
                                    _st_u8(
                                        out + Int64(16 * mm + 8 * half),
                                        cvt_f32_to_e4m3(h[mm, 2 * half + i] * inverse),
                                    )
                        if g == Int32(0):
                            _st_u8(
                                int_scale_base
                                + route * Int64(self.int_scale_stride)
                                + Int64(block),
                                byte,
                            )

    @cute.jit
    def _load_token_idx(
        self,
        meta: cute.Tensor,
        m_base: Int64,
        rows: Int32,
        orig_route0: Int32,
        row_idx: Int32,
    ) -> Int32:
        safe = row_idx if row_idx < rows else Int32(0)
        if cutlass.const_expr(self.w12c):
            r_val = (
                orig_route0
                if (cutlass.const_expr(self.aligned_meta) and safe == Int32(0))
                else Int32(meta[m_base + Int64(3) + Int64(safe)])
            )
            return _div_topk(r_val, self.topk)
        return Int32(meta[m_base + Int64(3) + Int64(safe)]) // Int32(self.topk)

    @cute.jit
    def _run_pair_segment(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        meta_base: Int64,
        split_scratch_base: Int64,
        split_flags_base: Int64,
        fold,
        warp_csf_smem: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        group: Int32,
        block: Int32,
        cta_first_tile: Int32,
        cta_tiles: Int32,
        is_full_pair,
        p_first: Int32,
        p_last: Int32,
        cta_id: Int32,
        grid_ctas: Int32,
        k_split_idx: Int32,
    ) -> None:
        n_m_tiles = 4 if self.is_gated else 2
        m_base = Int64(group) * Int64(self.meta_cols)
        orig_route0 = Int32(0)
        if cutlass.const_expr(self.aligned_meta):
            h0, h1, h2, h3 = _ld_nc_v4_u32(meta_base + m_base * Int64(4))
            expert = h0.to(Int32).to(Int64)
            rows = h1.to(Int32)
            route_base = h2.to(Int32).to(Int64)
            orig_route0 = h3.to(Int32)
        else:
            expert = Int64(meta[m_base])
            rows = Int32(meta[m_base + Int64(1)])
            route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            tok0_fast = (
                _div_topk(orig_route0, self.topk)
                if cutlass.const_expr(self.aligned_meta)
                else Int32(0)
            )

            plane = self.plane
            row0 = block * Int32(32)
            up_chunk, up_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row0, lane
            )
            r_local = c * Int32(8) + g
            own_row = row0 + r_local
            row_group = row0 >> Int32(7)
            r_chunk0 = row0 & Int32(127)
            nr = plane.tile_n_rows(row0)
            if cutlass.const_expr(self.csf_inline):
                up_src_e = expert * Int64(self.csf.sections)
                up_base_u8 = self.csf.load_base_u8(s_base, up_src_e, own_row)
                up_s_addr, up_s_stride, up_s_tail = Int64(0), Int64(0), Int64(0)
            elif cutlass.const_expr(self.nvfp4_k16):
                up_src_e = Int64(0)
                up_base_u8 = Uint32(0)
                up_s_addr = self.nvfp4_scale.k64_addr(s_base, expert, own_row)
                up_s_stride = Int64(1024)
                up_s_tail = up_s_addr + Int64(plane.full_k_tiles) * Int64(1024)
            else:
                up_src_e = Int64(0)
                up_base_u8 = Uint32(0)
                up_s_addr, up_s_stride, up_s_tail = plane.scale_tile_addrs(
                    s_base, expert, 0, own_row
                )
            if cutlass.const_expr(self.is_gated):
                gate_chunk, gate_kstride = plane.chunk_base_and_stride(
                    w_base, expert, 1, row0, lane
                )
                if cutlass.const_expr(self.csf_inline):
                    gt_src_e = up_src_e + Int64(1)
                    gt_base_u8 = self.csf.load_base_u8(s_base, gt_src_e, own_row)
                    gate_s_addr, gate_s_stride, gate_s_tail = (
                        Int64(0),
                        Int64(0),
                        Int64(0),
                    )
                elif cutlass.const_expr(self.nvfp4_k16):
                    gt_src_e = Int64(0)
                    gt_base_u8 = Uint32(0)
                    gate_s_addr = self.nvfp4_scale.k64_addr(
                        s_base, expert, Int32(self.intermediate) + own_row
                    )
                    gate_s_stride = Int64(1024)
                    gate_s_tail = gate_s_addr + Int64(plane.full_k_tiles) * Int64(1024)
                else:
                    gt_src_e = Int64(0)
                    gt_base_u8 = Uint32(0)
                    gate_s_addr, gate_s_stride, gate_s_tail = plane.scale_tile_addrs(
                        s_base, expert, 1, own_row
                    )
            else:
                gate_chunk, gate_kstride = up_chunk, up_kstride
                gt_src_e = up_src_e
                gt_base_u8 = up_base_u8
                gate_s_addr, gate_s_stride, gate_s_tail = (
                    up_s_addr,
                    up_s_stride,
                    up_s_tail,
                )

            w_base_tiles = cta_tiles // Int32(self.warps)
            w_rem_tiles = cta_tiles % Int32(self.warps)
            first_tile = (
                cta_first_tile
                + warp * w_base_tiles
                + cutlass.min(warp, w_rem_tiles)
            )
            n_tiles = w_base_tiles + Int32(warp < w_rem_tiles)

            full_end = cutlass.min(first_tile + n_tiles, Int32(plane.full_k_tiles))
            n_full = cutlass.max(Int32(0), full_end - first_tile)
            has_tail = (n_tiles > Int32(0)) and (
                (first_tile + n_tiles) > Int32(plane.full_k_tiles)
            )

            up_f_reg = Uint32(0)
            up_e_reg = Uint32(0)
            gt_f_reg = Uint32(0)
            gt_e_reg = Uint32(0)

            if cutlass.const_expr(self.one_tile):
                b0 = Int64(0)
                a0_0 = Int64(0)
                a0_1 = Int64(0)
                if cutlass.const_expr(self.aligned_meta):
                    if rows == Int32(1):
                        b0 = x_base + Int64(tok0_fast) * Int64(self.hidden) + Int64(c * Int32(8))
                        a0_0 = xs_base + Int64(tok0_fast) * Int64(plane.k_blocks)
                        a0_1 = a0_0
                    else:
                        b0 = x_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, g)) * Int64(self.hidden) + Int64(c * Int32(8))
                        a0_0 = xs_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, Int32(2) * c)) * Int64(plane.k_blocks)
                        a0_1 = xs_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, Int32(2) * c + Int32(1))) * Int64(
                            plane.k_blocks
                        )
                else:
                    b0 = x_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, g)) * Int64(self.hidden) + Int64(c * Int32(8))
                    a0_0 = xs_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, Int32(2) * c)) * Int64(plane.k_blocks)
                    a0_1 = xs_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, Int32(2) * c + Int32(1))) * Int64(
                        plane.k_blocks
                    )

                acc = cute.make_rmem_tensor((n_m_tiles, 4), Float32)
                acc.fill(0)
                n_slots = 4 if self.prefetch2 else 2
                weights = cute.make_rmem_tensor((n_slots, 8 if self.is_gated else 4), Uint32)
                acts = cute.make_rmem_tensor((n_slots, 2), Uint32)
                scale_entries = cute.make_rmem_tensor((2,), Uint32)
                row_words = cute.make_rmem_tensor((8 if self.is_gated else 4,), Uint32)
                col_words = cute.make_rmem_tensor((2,), Uint32)

                if n_full > Int32(0):
                    if cutlass.const_expr(self.prefetch2):
                        # Wave 10C: launch 2x K32 weight loads BEFORE CSF scale decode
                        # so GDDR6X fetches overlap CSF latency and sustain 2-ahead MLP.
                        self._fc1_load_k32_1n(
                            weights, acts, up_chunk, up_kstride,
                            gate_chunk, gate_kstride, b0, 0, first_tile * Int32(4),
                            w_l2_policy,
                        )
                        self._fc1_load_k32_1n(
                            weights, acts, up_chunk, up_kstride,
                            gate_chunk, gate_kstride, b0, 1,
                            first_tile * Int32(4) + Int32(1), w_l2_policy,
                        )
                        self._fc1_load_full_scales_1n(
                            scale_entries, col_words,
                            s_base, csf_vo, up_src_e, gt_src_e, row_group, r_chunk0, nr,
                            up_base_u8, gt_base_u8, r_local, lane, warp_csf_smem,
                            up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                            a0_0, a0_1, first_tile,
                        )

                        for t_off in range(n_full):
                            kt = first_tile + t_off
                            k_block0 = kt * Int32(4)

                            up_w_list = _tile_row_words(scale_entries[0], g)
                            for q in cutlass.range_constexpr(4):
                                row_words[q] = up_w_list[q]
                            if cutlass.const_expr(self.is_gated):
                                gt_w_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[4 + q] = gt_w_list[q]

                            for u in cutlass.range_constexpr(2):
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, u + 2,
                                    k_block0 + Int32(u + 2), w_l2_policy,
                                )
                                sa0 = _ue8m0_byte_value(col_words[0], u)
                                sa1 = _ue8m0_byte_value(col_words[1], u)
                                self._fc1_compute_k32_1n(
                                    acc, weights, acts, row_words, u, u, sa0, sa1
                                )

                            nxt_kt = kt + Int32(1)
                            if t_off + Int32(1) < n_full:
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, 0,
                                    nxt_kt * Int32(4), w_l2_policy,
                                )
                            if cutlass.const_expr(self.nvfp4_k16):
                                self._fc1_reload_nvfp4_hi_scales(
                                    row_words,
                                    up_s_addr,
                                    gate_s_addr,
                                    Int64(kt) * Int64(1024) + Int64(512),
                                    g,
                                )
                            sa0_2 = _ue8m0_byte_value(col_words[0], 2)
                            sa1_2 = _ue8m0_byte_value(col_words[1], 2)
                            self._fc1_compute_k32_1n(
                                acc, weights, acts, row_words, 2, 2, sa0_2, sa1_2
                            )

                            sa0_3 = _ue8m0_byte_value(col_words[0], 3)
                            sa1_3 = _ue8m0_byte_value(col_words[1], 3)
                            if t_off + Int32(1) < n_full:
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, 1,
                                    nxt_kt * Int32(4) + Int32(1), w_l2_policy,
                                )
                                self._fc1_load_full_scales_1n(
                                    scale_entries, col_words,
                                    s_base, csf_vo, up_src_e, gt_src_e, row_group,
                                    r_chunk0, nr, up_base_u8, gt_base_u8, r_local,
                                    lane, warp_csf_smem,
                                    up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                                    a0_0, a0_1, nxt_kt,
                                )
                            self._fc1_compute_k32_1n(
                                acc, weights, acts, row_words, 3, 3, sa0_3, sa1_3
                            )
                    elif cutlass.const_expr(self.w12c):
                        # Wave 12C: weight-first 2-slot pipelining (0 extra weight regs) +
                        # parallel CSF bounds prefetch + fused up/gate CSF decode.
                        self._fc1_load_k32_1n(
                            weights, acts, up_chunk, up_kstride,
                            gate_chunk, gate_kstride, b0, 0, first_tile * Int32(4),
                            w_l2_policy,
                        )
                        if cutlass.const_expr(self.csf_prefetch_bounds):
                            v_lane = lane < n_tiles
                            up_f_reg, up_e_reg = self.csf.prefetch_bounds_lane(
                                s_base, up_src_e, row_group, first_tile + lane, v_lane
                            )
                            if cutlass.const_expr(self.is_gated):
                                gt_f_reg, gt_e_reg = self.csf.prefetch_bounds_lane(
                                    s_base, gt_src_e, row_group, first_tile + lane, v_lane
                                )
                        self._fc1_load_full_scales_w12c_1n(
                            scale_entries, col_words,
                            s_base, csf_vo, up_src_e, gt_src_e, row_group, r_chunk0, nr,
                            up_base_u8, gt_base_u8,
                            up_f_reg, up_e_reg, gt_f_reg, gt_e_reg, Int32(0),
                            r_local, lane, warp_csf_smem,
                            up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                            a0_0, a0_1, first_tile,
                        )

                        for t_off in range(n_full):
                            kt = first_tile + t_off
                            k_block0 = kt * Int32(4)

                            up_w_list = _tile_row_words(scale_entries[0], g)
                            for q in cutlass.range_constexpr(4):
                                row_words[q] = up_w_list[q]
                            if cutlass.const_expr(self.is_gated):
                                gt_w_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[4 + q] = gt_w_list[q]

                            for u in cutlass.range_constexpr(3):
                                cur_s = u & 1
                                nxt_s = cur_s ^ 1
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, nxt_s,
                                    k_block0 + Int32(u + 1), w_l2_policy,
                                )
                                if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                    self._fc1_reload_nvfp4_hi_scales(
                                        row_words,
                                        up_s_addr,
                                        gate_s_addr,
                                        Int64(kt) * Int64(1024) + Int64(512),
                                        g,
                                    )
                                sa0 = _ue8m0_byte_value(col_words[0], u)
                                sa1 = _ue8m0_byte_value(col_words[1], u)
                                self._fc1_compute_k32_1n(
                                    acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                )

                            sa0_3 = _ue8m0_byte_value(col_words[0], 3)
                            sa1_3 = _ue8m0_byte_value(col_words[1], 3)
                            has_next_full = (t_off + Int32(1)) < n_full
                            if has_next_full:
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, 0,
                                    (kt + Int32(1)) * Int32(4), w_l2_policy,
                                )
                            self._fc1_compute_k32_1n(
                                acc, weights, acts, row_words, 1, 3, sa0_3, sa1_3
                            )
                            if has_next_full:
                                self._fc1_load_full_scales_w12c_1n(
                                    scale_entries, col_words,
                                    s_base, csf_vo, up_src_e, gt_src_e, row_group,
                                    r_chunk0, nr, up_base_u8, gt_base_u8,
                                    up_f_reg, up_e_reg, gt_f_reg, gt_e_reg,
                                    t_off + Int32(1), r_local, lane, warp_csf_smem,
                                    up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                                    a0_0, a0_1, kt + Int32(1),
                                )
                    else:
                        self._fc1_load_full_scales_1n(
                            scale_entries, col_words,
                            s_base, csf_vo, up_src_e, gt_src_e, row_group, r_chunk0, nr,
                            up_base_u8, gt_base_u8, r_local, lane, warp_csf_smem,
                            up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                            a0_0, a0_1, first_tile,
                        )
                        self._fc1_load_k32_1n(
                            weights, acts, up_chunk, up_kstride,
                            gate_chunk, gate_kstride, b0, 0, first_tile * Int32(4),
                            w_l2_policy,
                        )

                        for t_off in range(n_full):
                            kt = first_tile + t_off
                            k_block0 = kt * Int32(4)

                            up_w_list = _tile_row_words(scale_entries[0], g)
                            for q in cutlass.range_constexpr(4):
                                row_words[q] = up_w_list[q]
                            if cutlass.const_expr(self.is_gated):
                                gt_w_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[4 + q] = gt_w_list[q]

                            for u in cutlass.range_constexpr(3):
                                cur_s = u & 1
                                nxt_s = cur_s ^ 1
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, nxt_s,
                                    k_block0 + Int32(u + 1), w_l2_policy,
                                )
                                if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                    self._fc1_reload_nvfp4_hi_scales(
                                        row_words,
                                        up_s_addr,
                                        gate_s_addr,
                                        Int64(kt) * Int64(1024) + Int64(512),
                                        g,
                                    )
                                sa0 = _ue8m0_byte_value(col_words[0], u)
                                sa1 = _ue8m0_byte_value(col_words[1], u)
                                self._fc1_compute_k32_1n(
                                    acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                )

                            sa0_3 = _ue8m0_byte_value(col_words[0], 3)
                            sa1_3 = _ue8m0_byte_value(col_words[1], 3)
                            if t_off + Int32(1) < n_full:
                                nxt_kt = kt + Int32(1)
                                self._fc1_load_full_scales_1n(
                                    scale_entries, col_words,
                                    s_base, csf_vo, up_src_e, gt_src_e, row_group,
                                    r_chunk0, nr, up_base_u8, gt_base_u8, r_local,
                                    lane, warp_csf_smem,
                                    up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                                    a0_0, a0_1, nxt_kt,
                                )
                                self._fc1_load_k32_1n(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, 0, nxt_kt * Int32(4),
                                    w_l2_policy,
                                )
                            self._fc1_compute_k32_1n(
                                acc, weights, acts, row_words, 1, 3, sa0_3, sa1_3
                            )

                if cutlass.const_expr(plane.tail_k_blocks > 0):
                    if has_tail:
                        tb = plane.tail_k_blocks
                        k_block0 = Int32(plane.full_k_tiles * 4)
                        if cutlass.const_expr(self.csf_inline):
                            if cutlass.const_expr(self.w12c and self.is_gated):
                                up_f, up_e = self.csf._group_bounds_broadcast(
                                    s_base, up_src_e, row_group, Int32(plane.full_k_tiles), lane
                                )
                                gt_f, gt_e = self.csf._group_bounds_broadcast(
                                    s_base, gt_src_e, row_group, Int32(plane.full_k_tiles), lane
                                )
                                up_entry, gt_entry = self.csf.decode_warp_chunk32_pair_prefetched(
                                    s_base, csf_vo,
                                    up_src_e, row_group, nr, up_base_u8, up_f, up_e,
                                    gt_src_e, row_group, nr, gt_base_u8, gt_f, gt_e,
                                    r_chunk0, Int32(plane.full_k_tiles), tb, r_local, lane,
                                    warp_csf_smem,
                                )
                            else:
                                up_entry = self.csf.decode_warp_chunk32(
                                    s_base, csf_vo, up_src_e, row_group, r_chunk0, nr,
                                    Int32(plane.full_k_tiles), tb, up_base_u8,
                                    r_local, lane, warp_csf_smem,
                                )
                                gt_entry = (
                                    self.csf.decode_warp_chunk32(
                                        s_base, csf_vo, gt_src_e, row_group, r_chunk0, nr,
                                        Int32(plane.full_k_tiles), tb, gt_base_u8,
                                        r_local, lane, warp_csf_smem,
                                    )
                                    if cutlass.const_expr(self.is_gated)
                                    else Uint32(0)
                                )
                        elif cutlass.const_expr(self.nvfp4_k16):
                            up_entry = _ld_nc_u32(up_s_tail)
                            gt_entry = (
                                _ld_nc_u32(gate_s_tail)
                                if cutlass.const_expr(self.is_gated)
                                else Uint32(0)
                            )
                        else:
                            up_entry = _load_tail_scale_word(up_s_tail, tb)
                            gt_entry = (
                                _load_tail_scale_word(gate_s_tail, tb)
                                if cutlass.const_expr(self.is_gated)
                                else Uint32(0)
                            )
                        up_w_list = _tile_row_words(up_entry, g)
                        for q in cutlass.range_constexpr(4):
                            row_words[q] = up_w_list[q]
                        if cutlass.const_expr(self.is_gated):
                            gt_w_list = _tile_row_words(gt_entry, g)
                            for q in cutlass.range_constexpr(4):
                                row_words[4 + q] = gt_w_list[q]
                        col_words[0] = _load_act_scale_tail(
                            a0_0 + Int64(k_block0), tb, plane.k_blocks % 2 == 0
                        )
                        col_words[1] = _load_act_scale_tail(
                            a0_1 + Int64(k_block0), tb, plane.k_blocks % 2 == 0
                        )
                        for u in cutlass.range_constexpr(tb):
                            self._fc1_load_k32_1n(
                                weights, acts, up_chunk, up_kstride,
                                gate_chunk, gate_kstride, b0, 0, k_block0 + Int32(u),
                                w_l2_policy,
                            )
                            if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                self._fc1_reload_nvfp4_hi_scales(
                                    row_words, up_s_tail, gate_s_tail, Int64(512), g
                                )
                            sa0 = _ue8m0_byte_value(col_words[0], u)
                            sa1 = _ue8m0_byte_value(col_words[1], u)
                            self._fc1_compute_k32_1n(
                                acc, weights, acts, row_words, 0, u, sa0, sa1
                            )

                if cutlass.const_expr(self.warps > 1):
                    per_warp = n_m_tiles * 4
                    if warp > Int32(0):
                        for m in cutlass.range_constexpr(n_m_tiles):
                            for e in cutlass.range_constexpr(4):
                                idx = (
                                    (warp - Int32(1)) * Int32(per_warp)
                                    + Int32(m * 4 + e)
                                ) * Int32(32) + lane
                                fold[idx] = acc[m, e]
                    cute.arch.sync_threads()
                    if warp == Int32(0):
                        for w_i in cutlass.range_constexpr(self.warps - 1):
                            for m in cutlass.range_constexpr(n_m_tiles):
                                for e in cutlass.range_constexpr(4):
                                    idx = (
                                        Int32(w_i * per_warp) + Int32(m * 4 + e)
                                    ) * Int32(32) + lane
                                    acc[m, e] = _fadd_rn(acc[m, e], fold[idx])

                if warp == Int32(0):
                    if cutlass.const_expr(self.stream_k):
                        if is_full_pair:
                            self._fc1_epilogue_1n(
                                acc, alpha1, expert, rows, g, c, block,
                                route_base, int_fp8_base, int_scale_base,
                            )
                        else:
                            slot_bytes = n_m_tiles * 4 * 32 * 4
                            pair_id = Int64(group) * Int64(self.blocks_i) + Int64(block)
                            my_buf_idx = (
                                (grid_ctas + cta_id)
                                if (cta_id == p_first)
                                else cta_id
                            )
                            my_slot = split_scratch_base + Int64(my_buf_idx) * Int64(
                                slot_bytes
                            )
                            for m in cutlass.range_constexpr(n_m_tiles):
                                v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                _st_global_cg_v4_f32(
                                    my_slot + v_off,
                                    acc[m, 0],
                                    acc[m, 1],
                                    acc[m, 2],
                                    acc[m, 3],
                                )
                            _fence_acq_rel_gpu()
                            cute.arch.sync_warp()
                            arrived = Uint32(0)
                            if lane == Int32(0):
                                arrived = _atomic_add_gpu_u32(
                                    split_flags_base + pair_id * Int64(4), Uint32(1)
                                )
                            arrived = _shfl_idx(arrived, Int32(0))
                            if arrived == (p_last - p_first).to(Uint32):
                                _fence_acq_rel_gpu()
                                p_cur = p_first
                                while p_cur <= p_last:
                                    b_idx = (
                                        (grid_ctas + p_cur)
                                        if (p_cur == p_first)
                                        else p_cur
                                    )
                                    slot_p = split_scratch_base + Int64(b_idx) * Int64(
                                        slot_bytes
                                    )
                                    for m in cutlass.range_constexpr(n_m_tiles):
                                        v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                        p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                            slot_p + v_off
                                        )
                                        if p_cur == p_first:
                                            acc[m, 0] = p0
                                            acc[m, 1] = p1
                                            acc[m, 2] = p2
                                            acc[m, 3] = p3
                                        else:
                                            acc[m, 0] = _fadd_rn(acc[m, 0], p0)
                                            acc[m, 1] = _fadd_rn(acc[m, 1], p1)
                                            acc[m, 2] = _fadd_rn(acc[m, 2], p2)
                                            acc[m, 3] = _fadd_rn(acc[m, 3], p3)
                                    p_cur += Int32(1)
                                self._fc1_epilogue_1n(
                                    acc, alpha1, expert, rows, g, c, block,
                                    route_base, int_fp8_base, int_scale_base,
                                )
                    elif cutlass.const_expr(self.k_split == 1):
                        self._fc1_epilogue_1n(
                            acc, alpha1, expert, rows, g, c, block,
                            route_base, int_fp8_base, int_scale_base,
                        )
                    else:
                        slot_bytes = n_m_tiles * 4 * 32 * 4
                        pair_id = Int64(group) * Int64(self.blocks_i) + Int64(block)
                        pair_base = (
                            split_scratch_base
                            + pair_id * Int64(self.k_split * slot_bytes)
                        )
                        my_slot = pair_base + Int64(k_split_idx) * Int64(slot_bytes)
                        for m in cutlass.range_constexpr(n_m_tiles):
                            v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                            _st_global_cg_v4_f32(
                                my_slot + v_off,
                                acc[m, 0],
                                acc[m, 1],
                                acc[m, 2],
                                acc[m, 3],
                            )
                        _fence_acq_rel_gpu()
                        cute.arch.sync_warp()
                        arrived = Uint32(0)
                        if lane == Int32(0):
                            arrived = _atomic_add_gpu_u32(
                                split_flags_base + pair_id * Int64(4), Uint32(1)
                            )
                        arrived = _shfl_idx(arrived, Int32(0))
                        if arrived == Uint32(self.k_split - 1):
                            _fence_acq_rel_gpu()
                            if cutlass.const_expr(self.k_split == 2):
                                peer_split = Int32(1) - k_split_idx
                                peer_slot = pair_base + Int64(peer_split) * Int64(
                                    slot_bytes
                                )
                                for m in cutlass.range_constexpr(n_m_tiles):
                                    v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                    p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                        peer_slot + v_off
                                    )
                                    acc[m, 0] = _fadd_rn(acc[m, 0], p0)
                                    acc[m, 1] = _fadd_rn(acc[m, 1], p1)
                                    acc[m, 2] = _fadd_rn(acc[m, 2], p2)
                                    acc[m, 3] = _fadd_rn(acc[m, 3], p3)
                                self._fc1_epilogue_1n(
                                    acc, alpha1, expert, rows, g, c, block,
                                    route_base, int_fp8_base, int_scale_base,
                                )
                            else:
                                tot = cute.make_rmem_tensor((n_m_tiles, 4), Float32)
                                for s_i in cutlass.range_constexpr(self.k_split):
                                    slot_s = pair_base + Int64(s_i * slot_bytes)
                                    is_me = k_split_idx == Int32(s_i)
                                    for m in cutlass.range_constexpr(n_m_tiles):
                                        v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                        v0 = Float32(0.0)
                                        v1 = Float32(0.0)
                                        v2 = Float32(0.0)
                                        v3 = Float32(0.0)
                                        if is_me:
                                            v0 = acc[m, 0]
                                            v1 = acc[m, 1]
                                            v2 = acc[m, 2]
                                            v3 = acc[m, 3]
                                        else:
                                            p_v = _ld_global_cg_v4_f32(slot_s + v_off)
                                            v0 = p_v[0]
                                            v1 = p_v[1]
                                            v2 = p_v[2]
                                            v3 = p_v[3]
                                        if cutlass.const_expr(s_i == 0):
                                            tot[m, 0] = v0
                                            tot[m, 1] = v1
                                            tot[m, 2] = v2
                                            tot[m, 3] = v3
                                        else:
                                            tot[m, 0] = _fadd_rn(tot[m, 0], v0)
                                            tot[m, 1] = _fadd_rn(tot[m, 1], v1)
                                            tot[m, 2] = _fadd_rn(tot[m, 2], v2)
                                            tot[m, 3] = _fadd_rn(tot[m, 3], v3)
                                self._fc1_epilogue_1n(
                                    tot, alpha1, expert, rows, g, c, block,
                                    route_base, int_fp8_base, int_scale_base,
                                )
            else:
                two = rows > Int32(8)
                b_rows = [
                    x_base + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, g)) * Int64(self.hidden) + Int64(c * Int32(8)),
                    x_base
                    + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, g + Int32(8))) * Int64(self.hidden)
                    + Int64(c * Int32(8)),
                ]
                a_rows = [
                    [
                        xs_base
                        + Int64(self._load_token_idx(meta, m_base, rows, orig_route0, Int32(8 * n) + Int32(2) * c + Int32(i)))
                        * Int64(plane.k_blocks)
                        for i in range(2)
                    ]
                    for n in range(2)
                ]

                acc = cute.make_rmem_tensor((2, n_m_tiles, 4), Float32)
                acc.fill(0)

                weights = cute.make_rmem_tensor((2, 8 if self.is_gated else 4), Uint32)
                acts = cute.make_rmem_tensor((2, 2, 2), Uint32)
                scale_entries = cute.make_rmem_tensor((2,), Uint32)
                row_words = cute.make_rmem_tensor((8 if self.is_gated else 4,), Uint32)
                col_words = cute.make_rmem_tensor((2, 2), Uint32)

                a0_0, a0_1 = a_rows[0][0], a_rows[0][1]
                a1_0, a1_1 = a_rows[1][0], a_rows[1][1]
                b0, b1 = b_rows[0], b_rows[1]
                if n_full > Int32(0):
                    if cutlass.const_expr(self.w12c):
                        self._fc1_load_k32(
                            weights, acts, up_chunk, up_kstride,
                            gate_chunk, gate_kstride, b0, b1, two, 0,
                            first_tile * Int32(4), w_l2_policy,
                        )
                        if cutlass.const_expr(self.csf_prefetch_bounds):
                            v_lane = lane < n_tiles
                            up_f_reg, up_e_reg = self.csf.prefetch_bounds_lane(
                                s_base, up_src_e, row_group, first_tile + lane, v_lane
                            )
                            if cutlass.const_expr(self.is_gated):
                                gt_f_reg, gt_e_reg = self.csf.prefetch_bounds_lane(
                                    s_base, gt_src_e, row_group, first_tile + lane, v_lane
                                )
                        self._fc1_load_full_scales_w12c(
                            scale_entries, col_words,
                            s_base, csf_vo, up_src_e, gt_src_e, row_group, r_chunk0, nr,
                            up_base_u8, gt_base_u8,
                            up_f_reg, up_e_reg, gt_f_reg, gt_e_reg, Int32(0),
                            r_local, lane, warp_csf_smem,
                            up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                            a0_0, a0_1, a1_0, a1_1, two, first_tile,
                        )

                        for t_off in range(n_full):
                            kt = first_tile + t_off
                            k_block0 = kt * Int32(4)

                            up_w_list = _tile_row_words(scale_entries[0], g)
                            for q in cutlass.range_constexpr(4):
                                row_words[q] = up_w_list[q]
                            if cutlass.const_expr(self.is_gated):
                                gt_w_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[4 + q] = gt_w_list[q]

                            for u in cutlass.range_constexpr(3):
                                cur_s = u & 1
                                nxt_s = cur_s ^ 1
                                self._fc1_load_k32(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, b1, two, nxt_s,
                                    k_block0 + Int32(u + 1), w_l2_policy,
                                )
                                if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                    self._fc1_reload_nvfp4_hi_scales(
                                        row_words,
                                        up_s_addr,
                                        gate_s_addr,
                                        Int64(kt) * Int64(1024) + Int64(512),
                                        g,
                                    )
                                sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                sb0 = Float32(0.0)
                                sb1 = Float32(0.0)
                                if two:
                                    sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                    sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                self._fc1_compute_k32(
                                    acc, weights, acts, row_words, two, cur_s, u,
                                    sa0, sa1, sb0, sb1,
                                )

                            sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                            sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                            sb0_3 = Float32(0.0)
                            sb1_3 = Float32(0.0)
                            if two:
                                sb0_3 = _ue8m0_byte_value(col_words[1, 0], 3)
                                sb1_3 = _ue8m0_byte_value(col_words[1, 1], 3)
                            has_next_full = (t_off + Int32(1)) < n_full
                            if has_next_full:
                                self._fc1_load_k32(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, b1, two, 0,
                                    (kt + Int32(1)) * Int32(4), w_l2_policy,
                                )
                            self._fc1_compute_k32(
                                acc, weights, acts, row_words, two, 1, 3,
                                sa0_3, sa1_3, sb0_3, sb1_3,
                            )
                            if has_next_full:
                                self._fc1_load_full_scales_w12c(
                                    scale_entries, col_words,
                                    s_base, csf_vo, up_src_e, gt_src_e, row_group,
                                    r_chunk0, nr, up_base_u8, gt_base_u8,
                                    up_f_reg, up_e_reg, gt_f_reg, gt_e_reg,
                                    t_off + Int32(1), r_local, lane, warp_csf_smem,
                                    up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                                    a0_0, a0_1, a1_0, a1_1, two, kt + Int32(1),
                                )
                    else:
                        self._fc1_load_full_scales(
                            scale_entries, col_words,
                            s_base, csf_vo, up_src_e, gt_src_e, row_group, r_chunk0, nr,
                            up_base_u8, gt_base_u8, r_local, lane, warp_csf_smem,
                            up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                            a0_0, a0_1, a1_0, a1_1, two, first_tile,
                        )
                        self._fc1_load_k32(
                            weights, acts, up_chunk, up_kstride,
                            gate_chunk, gate_kstride, b0, b1, two, 0,
                            first_tile * Int32(4), w_l2_policy,
                        )

                        for t_off in range(n_full):
                            kt = first_tile + t_off
                            k_block0 = kt * Int32(4)

                            up_w_list = _tile_row_words(scale_entries[0], g)
                            for q in cutlass.range_constexpr(4):
                                row_words[q] = up_w_list[q]
                            if cutlass.const_expr(self.is_gated):
                                gt_w_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[4 + q] = gt_w_list[q]

                            for u in cutlass.range_constexpr(3):
                                cur_s = u & 1
                                nxt_s = cur_s ^ 1
                                self._fc1_load_k32(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, b1, two, nxt_s,
                                    k_block0 + Int32(u + 1), w_l2_policy,
                                )
                                if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                    self._fc1_reload_nvfp4_hi_scales(
                                        row_words,
                                        up_s_addr,
                                        gate_s_addr,
                                        Int64(kt) * Int64(1024) + Int64(512),
                                        g,
                                    )
                                sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                sb0 = Float32(0.0)
                                sb1 = Float32(0.0)
                                if two:
                                    sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                    sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                self._fc1_compute_k32(
                                    acc, weights, acts, row_words, two, cur_s, u,
                                    sa0, sa1, sb0, sb1,
                                )

                            sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                            sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                            sb0_3 = Float32(0.0)
                            sb1_3 = Float32(0.0)
                            if two:
                                sb0_3 = _ue8m0_byte_value(col_words[1, 0], 3)
                                sb1_3 = _ue8m0_byte_value(col_words[1, 1], 3)
                            if t_off + Int32(1) < n_full:
                                nxt_kt = kt + Int32(1)
                                self._fc1_load_full_scales(
                                    scale_entries, col_words,
                                    s_base, csf_vo, up_src_e, gt_src_e, row_group,
                                    r_chunk0, nr, up_base_u8, gt_base_u8, r_local,
                                    lane, warp_csf_smem,
                                    up_s_addr, up_s_stride, gate_s_addr, gate_s_stride,
                                    a0_0, a0_1, a1_0, a1_1, two, nxt_kt,
                                )
                                self._fc1_load_k32(
                                    weights, acts, up_chunk, up_kstride,
                                    gate_chunk, gate_kstride, b0, b1, two, 0,
                                    nxt_kt * Int32(4), w_l2_policy,
                                )
                            self._fc1_compute_k32(
                                acc, weights, acts, row_words, two, 1, 3,
                                sa0_3, sa1_3, sb0_3, sb1_3,
                            )

                if cutlass.const_expr(plane.tail_k_blocks > 0):
                    if has_tail:
                        tb = plane.tail_k_blocks
                        k_block0 = Int32(plane.full_k_tiles * 4)
                        if cutlass.const_expr(self.csf_inline):
                            if cutlass.const_expr(self.w12c and self.is_gated):
                                up_f, up_e = self.csf._group_bounds_broadcast(
                                    s_base, up_src_e, row_group, Int32(plane.full_k_tiles), lane
                                )
                                gt_f, gt_e = self.csf._group_bounds_broadcast(
                                    s_base, gt_src_e, row_group, Int32(plane.full_k_tiles), lane
                                )
                                up_entry, gt_entry = self.csf.decode_warp_chunk32_pair_prefetched(
                                    s_base, csf_vo,
                                    up_src_e, row_group, nr, up_base_u8, up_f, up_e,
                                    gt_src_e, row_group, nr, gt_base_u8, gt_f, gt_e,
                                    r_chunk0, Int32(plane.full_k_tiles), tb, r_local, lane,
                                    warp_csf_smem,
                                )
                            else:
                                up_entry = self.csf.decode_warp_chunk32(
                                    s_base, csf_vo, up_src_e, row_group, r_chunk0, nr,
                                    Int32(plane.full_k_tiles), tb, up_base_u8,
                                    r_local, lane, warp_csf_smem,
                                )
                                gt_entry = (
                                    self.csf.decode_warp_chunk32(
                                        s_base, csf_vo, gt_src_e, row_group, r_chunk0, nr,
                                        Int32(plane.full_k_tiles), tb, gt_base_u8,
                                        r_local, lane, warp_csf_smem,
                                    )
                                    if cutlass.const_expr(self.is_gated)
                                    else Uint32(0)
                                )
                        elif cutlass.const_expr(self.nvfp4_k16):
                            up_entry = _ld_nc_u32(up_s_tail)
                            gt_entry = (
                                _ld_nc_u32(gate_s_tail)
                                if cutlass.const_expr(self.is_gated)
                                else Uint32(0)
                            )
                        else:
                            up_entry = _load_tail_scale_word(up_s_tail, tb)
                            gt_entry = (
                                _load_tail_scale_word(gate_s_tail, tb)
                                if cutlass.const_expr(self.is_gated)
                                else Uint32(0)
                            )
                        up_w_list = _tile_row_words(up_entry, g)
                        for q in cutlass.range_constexpr(4):
                            row_words[q] = up_w_list[q]
                        if cutlass.const_expr(self.is_gated):
                            gt_w_list = _tile_row_words(gt_entry, g)
                            for q in cutlass.range_constexpr(4):
                                row_words[4 + q] = gt_w_list[q]
                        for i in cutlass.range_constexpr(2):
                            col_words[0, i] = _load_act_scale_tail(
                                a_rows[0][i] + Int64(k_block0),
                                tb,
                                plane.k_blocks % 2 == 0,
                            )
                        if two:
                            for i in cutlass.range_constexpr(2):
                                col_words[1, i] = _load_act_scale_tail(
                                    a_rows[1][i] + Int64(k_block0),
                                    tb,
                                    plane.k_blocks % 2 == 0,
                                )
                        for u in cutlass.range_constexpr(tb):
                            self._fc1_load_k32(
                                weights, acts, up_chunk, up_kstride,
                                gate_chunk, gate_kstride, b0, b1, two, 0,
                                k_block0 + Int32(u), w_l2_policy,
                            )
                            if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                self._fc1_reload_nvfp4_hi_scales(
                                    row_words, up_s_tail, gate_s_tail, Int64(512), g
                                )
                            sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                            sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                            sb0 = Float32(0.0)
                            sb1 = Float32(0.0)
                            if two:
                                sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                            self._fc1_compute_k32(
                                acc, weights, acts, row_words, two, 0, u,
                                sa0, sa1, sb0, sb1,
                            )

                if cutlass.const_expr(self.warps > 1):
                    per_warp = n_m_tiles * 4
                    if warp > Int32(0):
                        for m in cutlass.range_constexpr(n_m_tiles):
                            for e in cutlass.range_constexpr(4):
                                idx = (
                                    (warp - Int32(1)) * Int32(per_warp)
                                    + Int32(m * 4 + e)
                                ) * Int32(32) + lane
                                fold[idx] = acc[0, m, e]
                    cute.arch.sync_threads()
                    if warp == Int32(0):
                        for w_i in cutlass.range_constexpr(self.warps - 1):
                            for m in cutlass.range_constexpr(n_m_tiles):
                                for e in cutlass.range_constexpr(4):
                                    idx = (
                                        Int32(w_i * per_warp) + Int32(m * 4 + e)
                                    ) * Int32(32) + lane
                                    acc[0, m, e] = _fadd_rn(acc[0, m, e], fold[idx])
                    if two:
                        cute.arch.sync_threads()
                        if warp > Int32(0):
                            for m in cutlass.range_constexpr(n_m_tiles):
                                for e in cutlass.range_constexpr(4):
                                    idx = (
                                        (warp - Int32(1)) * Int32(per_warp)
                                        + Int32(m * 4 + e)
                                    ) * Int32(32) + lane
                                    fold[idx] = acc[1, m, e]
                        cute.arch.sync_threads()
                        if warp == Int32(0):
                            for w_i in cutlass.range_constexpr(self.warps - 1):
                                for m in cutlass.range_constexpr(n_m_tiles):
                                    for e in cutlass.range_constexpr(4):
                                        idx = (
                                            Int32(w_i * per_warp) + Int32(m * 4 + e)
                                        ) * Int32(32) + lane
                                        acc[1, m, e] = _fadd_rn(acc[1, m, e], fold[idx])

                if warp == Int32(0):
                    if cutlass.const_expr(self.stream_k):
                        if is_full_pair:
                            self._fc1_epilogue(
                                acc, alpha1, expert, rows, g, c, block,
                                route_base, int_fp8_base, int_scale_base,
                            )
                        else:
                            slot_bytes = 2 * n_m_tiles * 4 * 32 * 4
                            pair_id = Int64(group) * Int64(self.blocks_i) + Int64(block)
                            my_buf_idx = (
                                (grid_ctas + cta_id)
                                if (cta_id == p_first)
                                else cta_id
                            )
                            my_slot = split_scratch_base + Int64(my_buf_idx) * Int64(
                                slot_bytes
                            )
                            for m in cutlass.range_constexpr(n_m_tiles):
                                v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                _st_global_cg_v4_f32(
                                    my_slot + v_off,
                                    acc[0, m, 0],
                                    acc[0, m, 1],
                                    acc[0, m, 2],
                                    acc[0, m, 3],
                                )
                            if two:
                                for m in cutlass.range_constexpr(n_m_tiles):
                                    v_off = (
                                        Int64((n_m_tiles + m) * 32) + Int64(lane)
                                    ) * Int64(16)
                                    _st_global_cg_v4_f32(
                                        my_slot + v_off,
                                        acc[1, m, 0],
                                        acc[1, m, 1],
                                        acc[1, m, 2],
                                        acc[1, m, 3],
                                    )
                            _fence_acq_rel_gpu()
                            cute.arch.sync_warp()
                            arrived = Uint32(0)
                            if lane == Int32(0):
                                arrived = _atomic_add_gpu_u32(
                                    split_flags_base + pair_id * Int64(4), Uint32(1)
                                )
                            arrived = _shfl_idx(arrived, Int32(0))
                            if arrived == (p_last - p_first).to(Uint32):
                                _fence_acq_rel_gpu()
                                p_cur = p_first
                                while p_cur <= p_last:
                                    b_idx = (
                                        (grid_ctas + p_cur)
                                        if (p_cur == p_first)
                                        else p_cur
                                    )
                                    slot_p = split_scratch_base + Int64(b_idx) * Int64(
                                        slot_bytes
                                    )
                                    for m in cutlass.range_constexpr(n_m_tiles):
                                        v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                        p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                            slot_p + v_off
                                        )
                                        if p_cur == p_first:
                                            acc[0, m, 0] = p0
                                            acc[0, m, 1] = p1
                                            acc[0, m, 2] = p2
                                            acc[0, m, 3] = p3
                                        else:
                                            acc[0, m, 0] = _fadd_rn(acc[0, m, 0], p0)
                                            acc[0, m, 1] = _fadd_rn(acc[0, m, 1], p1)
                                            acc[0, m, 2] = _fadd_rn(acc[0, m, 2], p2)
                                            acc[0, m, 3] = _fadd_rn(acc[0, m, 3], p3)
                                    if two:
                                        for m in cutlass.range_constexpr(n_m_tiles):
                                            v_off = (
                                                Int64((n_m_tiles + m) * 32)
                                                + Int64(lane)
                                            ) * Int64(16)
                                            p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                                slot_p + v_off
                                            )
                                            if p_cur == p_first:
                                                acc[1, m, 0] = p0
                                                acc[1, m, 1] = p1
                                                acc[1, m, 2] = p2
                                                acc[1, m, 3] = p3
                                            else:
                                                acc[1, m, 0] = _fadd_rn(
                                                    acc[1, m, 0], p0
                                                )
                                                acc[1, m, 1] = _fadd_rn(
                                                    acc[1, m, 1], p1
                                                )
                                                acc[1, m, 2] = _fadd_rn(
                                                    acc[1, m, 2], p2
                                                )
                                                acc[1, m, 3] = _fadd_rn(
                                                    acc[1, m, 3], p3
                                                )
                                    p_cur += Int32(1)
                                self._fc1_epilogue(
                                    acc, alpha1, expert, rows, g, c, block,
                                    route_base, int_fp8_base, int_scale_base,
                                )
                    elif cutlass.const_expr(self.k_split == 1):
                        self._fc1_epilogue(
                            acc, alpha1, expert, rows, g, c, block,
                            route_base, int_fp8_base, int_scale_base,
                        )
                    else:
                        slot_bytes = 2 * n_m_tiles * 4 * 32 * 4
                        pair_id = Int64(group) * Int64(self.blocks_i) + Int64(block)
                        pair_base = (
                            split_scratch_base
                            + pair_id * Int64(self.k_split * slot_bytes)
                        )
                        my_slot = pair_base + Int64(k_split_idx) * Int64(slot_bytes)
                        for m in cutlass.range_constexpr(n_m_tiles):
                            v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                            _st_global_cg_v4_f32(
                                my_slot + v_off,
                                acc[0, m, 0],
                                acc[0, m, 1],
                                acc[0, m, 2],
                                acc[0, m, 3],
                            )
                        if two:
                            for m in cutlass.range_constexpr(n_m_tiles):
                                v_off = (
                                    Int64((n_m_tiles + m) * 32) + Int64(lane)
                                ) * Int64(16)
                                _st_global_cg_v4_f32(
                                    my_slot + v_off,
                                    acc[1, m, 0],
                                    acc[1, m, 1],
                                    acc[1, m, 2],
                                    acc[1, m, 3],
                                )
                        _fence_acq_rel_gpu()
                        cute.arch.sync_warp()
                        arrived = Uint32(0)
                        if lane == Int32(0):
                            arrived = _atomic_add_gpu_u32(
                                split_flags_base + pair_id * Int64(4), Uint32(1)
                            )
                        arrived = _shfl_idx(arrived, Int32(0))
                        if arrived == Uint32(self.k_split - 1):
                            _fence_acq_rel_gpu()
                            if cutlass.const_expr(self.k_split == 2):
                                peer_split = Int32(1) - k_split_idx
                                peer_slot = pair_base + Int64(peer_split) * Int64(
                                    slot_bytes
                                )
                                for m in cutlass.range_constexpr(n_m_tiles):
                                    v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                    p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                        peer_slot + v_off
                                    )
                                    acc[0, m, 0] = _fadd_rn(acc[0, m, 0], p0)
                                    acc[0, m, 1] = _fadd_rn(acc[0, m, 1], p1)
                                    acc[0, m, 2] = _fadd_rn(acc[0, m, 2], p2)
                                    acc[0, m, 3] = _fadd_rn(acc[0, m, 3], p3)
                                if two:
                                    for m in cutlass.range_constexpr(n_m_tiles):
                                        v_off = (
                                            Int64((n_m_tiles + m) * 32) + Int64(lane)
                                        ) * Int64(16)
                                        p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                            peer_slot + v_off
                                        )
                                        acc[1, m, 0] = _fadd_rn(acc[1, m, 0], p0)
                                        acc[1, m, 1] = _fadd_rn(acc[1, m, 1], p1)
                                        acc[1, m, 2] = _fadd_rn(acc[1, m, 2], p2)
                                        acc[1, m, 3] = _fadd_rn(acc[1, m, 3], p3)
                                self._fc1_epilogue(
                                    acc, alpha1, expert, rows, g, c, block,
                                    route_base, int_fp8_base, int_scale_base,
                                )
                            else:
                                tot = cute.make_rmem_tensor((2, n_m_tiles, 4), Float32)
                                for s_i in cutlass.range_constexpr(self.k_split):
                                    slot_s = pair_base + Int64(s_i * slot_bytes)
                                    is_me = k_split_idx == Int32(s_i)
                                    for m in cutlass.range_constexpr(n_m_tiles):
                                        v_off = (Int64(m * 32) + Int64(lane)) * Int64(16)
                                        v0 = Float32(0.0)
                                        v1 = Float32(0.0)
                                        v2 = Float32(0.0)
                                        v3 = Float32(0.0)
                                        if is_me:
                                            v0 = acc[0, m, 0]
                                            v1 = acc[0, m, 1]
                                            v2 = acc[0, m, 2]
                                            v3 = acc[0, m, 3]
                                        else:
                                            p_v = _ld_global_cg_v4_f32(slot_s + v_off)
                                            v0 = p_v[0]
                                            v1 = p_v[1]
                                            v2 = p_v[2]
                                            v3 = p_v[3]
                                        if cutlass.const_expr(s_i == 0):
                                            tot[0, m, 0] = v0
                                            tot[0, m, 1] = v1
                                            tot[0, m, 2] = v2
                                            tot[0, m, 3] = v3
                                        else:
                                            tot[0, m, 0] = _fadd_rn(tot[0, m, 0], v0)
                                            tot[0, m, 1] = _fadd_rn(tot[0, m, 1], v1)
                                            tot[0, m, 2] = _fadd_rn(tot[0, m, 2], v2)
                                            tot[0, m, 3] = _fadd_rn(tot[0, m, 3], v3)
                                    if two:
                                        for m in cutlass.range_constexpr(n_m_tiles):
                                            v_off = (
                                                Int64((n_m_tiles + m) * 32)
                                                + Int64(lane)
                                            ) * Int64(16)
                                            v0 = Float32(0.0)
                                            v1 = Float32(0.0)
                                            v2 = Float32(0.0)
                                            v3 = Float32(0.0)
                                            if is_me:
                                                v0 = acc[1, m, 0]
                                                v1 = acc[1, m, 1]
                                                v2 = acc[1, m, 2]
                                                v3 = acc[1, m, 3]
                                            else:
                                                p_v = _ld_global_cg_v4_f32(
                                                    slot_s + v_off
                                                )
                                                v0 = p_v[0]
                                                v1 = p_v[1]
                                                v2 = p_v[2]
                                                v3 = p_v[3]
                                            if cutlass.const_expr(s_i == 0):
                                                tot[1, m, 0] = v0
                                                tot[1, m, 1] = v1
                                                tot[1, m, 2] = v2
                                                tot[1, m, 3] = v3
                                            else:
                                                tot[1, m, 0] = _fadd_rn(
                                                    tot[1, m, 0], v0
                                                )
                                                tot[1, m, 1] = _fadd_rn(
                                                    tot[1, m, 1], v1
                                                )
                                                tot[1, m, 2] = _fadd_rn(
                                                    tot[1, m, 2], v2
                                                )
                                                tot[1, m, 3] = _fadd_rn(
                                                    tot[1, m, 3], v3
                                                )
                                self._fc1_epilogue(
                                    tot, alpha1, expert, rows, g, c, block,
                                    route_base, int_fp8_base, int_scale_base,
                                )

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        meta_base: Int64,
        active: cute.Tensor,
        split_scratch_base: Int64,
        split_flags_base: Int64,
        grid_ctas: Int32,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g = lane // Int32(4)
        c = lane % Int32(4)
        n_m_tiles = 4 if self.is_gated else 2
        fold = None
        warp_csf_smem = Int32(0)
        if cutlass.const_expr(self.warps > 1 or self.csf_inline):
            smem = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(self.warps > 1):
                fold_elems = (self.warps - 1) * n_m_tiles * 4 * 32
                fold = smem.allocate_tensor(
                    Float32, cute.make_layout((fold_elems,)), byte_alignment=16
                )
            if cutlass.const_expr(self.csf_inline):
                csf_buf = smem.allocate_tensor(
                    Uint8,
                    cute.make_layout((self.warps * self.csf_smem_per_warp,)),
                    byte_alignment=16,
                )
                warp_csf_smem = csf_buf.iterator.toint().to(Int32) + warp * Int32(
                    self.csf_smem_per_warp
                )

        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.stream_k):
            cta_id = Int32(cute.arch.block_idx()[0])
            if active_g > Int32(0):
                k_tiles = Int32(self.plane.total_k_tiles)
                total_work = active_g * Int32(self.blocks_i) * k_tiles
                eff_p = cutlass.min(grid_ctas, total_work)
                if cta_id < eff_p:
                    base_w = total_work // eff_p
                    rem_w = total_work - base_w * eff_p
                    split_pt = rem_w * (base_w + Int32(1))
                    t_start = cta_id * base_w + cutlass.min(cta_id, rem_w)
                    t_end = (cta_id + Int32(1)) * base_w + cutlass.min(
                        cta_id + Int32(1), rem_w
                    )
                    cur_t = t_start
                    while cur_t < t_end:
                        pair_id = cur_t // k_tiles
                        pair_start_t = pair_id * k_tiles
                        pair_end_t = pair_start_t + k_tiles
                        seg_end_t = cutlass.min(t_end, pair_end_t)
                        k_begin = cur_t - pair_start_t
                        seg_tiles = seg_end_t - cur_t
                        group = pair_id // Int32(self.blocks_i)
                        block = pair_id - group * Int32(self.blocks_i)
                        is_full_pair = (k_begin == Int32(0)) and (seg_tiles == k_tiles)
                        p_first = (
                            pair_start_t // (base_w + Int32(1))
                            if pair_start_t < split_pt
                            else rem_w + (pair_start_t - split_pt) // base_w
                        )
                        last_t = pair_end_t - Int32(1)
                        p_last = (
                            last_t // (base_w + Int32(1))
                            if last_t < split_pt
                            else rem_w + (last_t - split_pt) // base_w
                        )
                        self._run_pair_segment(
                            x_base, xs_base, w_base, s_base, csf_vo, w_l2_policy,
                            alpha1, int_fp8_base, int_scale_base, meta, meta_base,
                            split_scratch_base, split_flags_base, fold, warp_csf_smem,
                            warp, lane, g, c, group, block, k_begin, seg_tiles,
                            is_full_pair, p_first, p_last, cta_id, grid_ctas, Int32(0),
                        )
                        cute.arch.sync_threads()
                        cur_t = seg_end_t
        else:
            bid_x = Int32(cute.arch.block_idx()[0])
            if cutlass.const_expr(self.k_split == 1):
                block = bid_x
                k_split_idx = Int32(0)
            elif cutlass.const_expr(self.k_split == 2):
                block = bid_x >> Int32(1)
                k_split_idx = bid_x & Int32(1)
            elif cutlass.const_expr(self.k_split == 4):
                block = bid_x >> Int32(2)
                k_split_idx = bid_x & Int32(3)
            else:
                block = bid_x // Int32(self.k_split)
                k_split_idx = bid_x - block * Int32(self.k_split)
            group = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                if cutlass.const_expr(self.k_split == 1):
                    cta_first_tile = Int32(0)
                    cta_tiles = Int32(self.plane.total_k_tiles)
                else:
                    cta_longer = Int32(k_split_idx < Int32(self.split_long_parts))
                    cta_first_tile = k_split_idx * Int32(
                        self.split_base_tiles
                    ) + cutlass.min(k_split_idx, Int32(self.split_long_parts))
                    cta_tiles = Int32(self.split_base_tiles) + cta_longer
                self._run_pair_segment(
                    x_base, xs_base, w_base, s_base, csf_vo, w_l2_policy,
                    alpha1, int_fp8_base, int_scale_base, meta, meta_base,
                    split_scratch_base, split_flags_base, fold, warp_csf_smem,
                    warp, lane, g, c, group, block, cta_first_tile, cta_tiles,
                    cutlass.Boolean(True), Int32(0), Int32(0), Int32(0),
                    grid_ctas, k_split_idx,
                )


class _Sm89DecodeFc2Kernel:
    """Decode/verify FC2 writing ordered FP32 route partials [R, H] or fused TopKReduce.

    Wave 8B upgrades:
    - Inline destination-3 MXFP4 CSF scale decoding (``csf_inline=True``, 128 B
      warp-private SMEM, 0 CTA syncs).
    - ``L2::evict_first`` streaming W2 weight loads (``weight_evict_first=True``).
    - Fused arrival-counted deterministic ascending-slot TopKReduce
      (``fused_reduce=True``): group-inner grid ``(max_groups, blocks_h)``,
      L2-coherent ``st.global.cg.f32`` partials + 40-counter ``atom.acq_rel.gpu``
      handoff so the last active CTA per ``block`` performs vec4 ``ld.global.cg``
      reduction straight to BF16/FP16 ``final_out`` (eliminating the standalone
      ``_Sm89TopKReduceKernel`` launch at 0-ULP parity).
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        mma: str,
        one_tile: bool = False,
        bn_override: int | None = None,
        num_experts: int = 1,
        topk: int = 1,
        csf_inline: bool = False,
        weight_evict_first: bool = True,
        fused_reduce: bool = False,
        output_dtype: str = "bfloat16",
        prefetch2: bool = False,
        w12c: bool = False,
        w13c_coalesced_store: bool = False,
        nvfp4_k16: bool = False,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.mma = mma
        self.one_tile = bool(one_tile)
        self.num_experts = int(num_experts)
        self.topk = int(topk)
        self.nvfp4_k16 = bool(nvfp4_k16)
        self.csf_inline = False if self.nvfp4_k16 else bool(csf_inline)
        self.weight_evict_first = bool(weight_evict_first)
        self.fused_reduce = bool(fused_reduce)
        self.output_dtype = str(output_dtype)
        self.prefetch2 = bool(prefetch2) and self.one_tile
        self.w12c = bool(w12c)
        self.w13c_coalesced_store = bool(w13c_coalesced_store) and self.w12c
        self.plane = _UnpaddedPlane(self.hidden, self.intermediate, self.hidden)
        self.nvfp4_scale = (
            _Nvfp4SwizzledScalePlane(self.hidden, self.intermediate)
            if self.nvfp4_k16
            else None
        )
        self.csf = (
            _Sm89CsfPlane(self.num_experts, self.hidden, self.intermediate, self.hidden)
            if self.csf_inline
            else None
        )
        self.int_scale_stride = _align_up(self.plane.k_blocks, 4)
        total_tiles = self.plane.total_k_tiles
        use_bn256 = (
            self.hidden % 256 == 0
            and total_tiles < 4
            and bn_override == 256
        )
        if use_bn256:
            self.k_split = 1
            self.chunks = 4
            self.chunks_per_warp = 2
            self.warps = 4
        elif self.hidden % 128 == 0 and total_tiles < 4:
            self.k_split = 1
            self.chunks = 4
            self.chunks_per_warp = 1
            self.warps = 4
        elif self.hidden % 64 == 0 and total_tiles >= 4:
            self.k_split = 2
            self.chunks = 2
            self.chunks_per_warp = 1
            self.warps = 4
        elif self.hidden % 64 == 0:
            self.k_split = 1
            self.chunks = 2
            self.chunks_per_warp = 1
            self.warps = 2
        else:
            self.k_split = 1
            self.chunks = 1
            self.chunks_per_warp = 1
            self.warps = 1
        self.threads = 32 * self.warps
        self.rows_per_cta = 32 * self.chunks * self.chunks_per_warp
        self.blocks_h = self.hidden // self.rows_per_cta
        self.part_tiles = total_tiles // self.k_split
        self.long_parts = total_tiles % self.k_split
        self.group_m = _DECODE_GROUP_M_ONE_TILE if self.one_tile else _DECODE_GROUP_M
        self.aligned_meta = self.w12c
        self.meta_cols = _sm89_meta_cols(self.group_m, self.aligned_meta)
        self.csf_smem_per_warp = (
            256 if (self.w12c and self.csf_inline and self.chunks_per_warp == 2) else 128
        )
        self.csf_prefetch_bounds = self.w12c and self.csf_inline and (total_tiles <= 32)
        self.vh_cta = self.rows_per_cta // 4
        self.vh_pow2 = self.vh_cta > 0 and (self.vh_cta & (self.vh_cta - 1)) == 0
        self.vh_shift = self.vh_cta.bit_length() - 1 if self.vh_pow2 else 0
        self.vh_mask = self.vh_cta - 1

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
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
        out = cute.make_tensor(out_ptr, cute.make_layout((Int64(1) << Int64(34),)))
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
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            out,
            Int64(out_ptr.toint()),
            topk_w,
            route_v,
            Int64(final_out_ptr.toint()),
            Int64(fc2_flags_ptr.toint()),
            meta,
            Int64(metadata_ptr.toint()),
            active,
            num_tokens,
        ).launch(
            grid=grid,
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _fc2_load_full_scales_2c(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        rg1: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        nr1: Int32,
        base0_u8: Uint32,
        base1_u8: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s0_addr: Int64,
        s0_stride: Int64,
        s1_addr: Int64,
        s1_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            scale_entries[0] = self.csf.decode_warp_chunk32(
                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                kt_val, 4, base0_u8, r_local, lane, warp_csf_smem,
            )
            scale_entries[1] = self.csf.decode_warp_chunk32(
                s_base, csf_vo, expert, rg1, r_chunk0, nr1,
                kt_val, 4, base1_u8, r_local, lane, warp_csf_smem,
            )
        else:
            scale_entries[0] = _ld_nc_u32(s0_addr + Int64(kt_val) * s0_stride)
            scale_entries[1] = _ld_nc_u32(s1_addr + Int64(kt_val) * s1_stride)
        col_words[0, 0] = _ld_nc_u32(a0_0 + Int64(kt_val) * Int64(4))
        col_words[0, 1] = _ld_nc_u32(a0_1 + Int64(kt_val) * Int64(4))
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _ld_nc_u32(a1_0 + Int64(kt_val) * Int64(4))
                col_words[1, 1] = _ld_nc_u32(a1_1 + Int64(kt_val) * Int64(4))

    @cute.jit
    def _fc2_load_tail_scales_2c(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        rg1: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        nr1: Int32,
        base0_u8: Uint32,
        base1_u8: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s0_tail: Int64,
        s1_tail: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        k_block0: Int32,
        tb: int,
    ):
        if cutlass.const_expr(self.csf_inline):
            kt_tail = Int32(self.plane.full_k_tiles)
            scale_entries[0] = self.csf.decode_warp_chunk32(
                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                kt_tail, tb, base0_u8, r_local, lane, warp_csf_smem,
            )
            scale_entries[1] = self.csf.decode_warp_chunk32(
                s_base, csf_vo, expert, rg1, r_chunk0, nr1,
                kt_tail, tb, base1_u8, r_local, lane, warp_csf_smem,
            )
        elif cutlass.const_expr(self.nvfp4_k16):
            scale_entries[0] = _ld_nc_u32(s0_tail)
            scale_entries[1] = _ld_nc_u32(s1_tail)
        else:
            scale_entries[0] = _load_tail_scale_word(s0_tail, tb)
            scale_entries[1] = _load_tail_scale_word(s1_tail, tb)
        col_words[0, 0] = _load_act_scale_tail(a0_0 + Int64(k_block0), tb, True)
        col_words[0, 1] = _load_act_scale_tail(a0_1 + Int64(k_block0), tb, True)
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _load_act_scale_tail(a1_0 + Int64(k_block0), tb, True)
                col_words[1, 1] = _load_act_scale_tail(a1_1 + Int64(k_block0), tb, True)

    @cute.jit
    def _fc2_load_k32_2c(
        self,
        weights,
        acts,
        c0_chunk: Int64,
        c0_kstride: Int64,
        c1_chunk: Int64,
        c1_kstride: Int64,
        b0: Int64,
        b1: Int64,
        two,
        slot: int,
        kb_val: Int32,
        w_l2_policy: Uint64,
    ):
        kb_abs = Int64(kb_val)
        if cutlass.const_expr(self.weight_evict_first):
            w0 = _ld_stream_v4_l2hint(c0_chunk + kb_abs * c0_kstride, w_l2_policy)
            w1 = _ld_stream_v4_l2hint(c1_chunk + kb_abs * c1_kstride, w_l2_policy)
        else:
            w0 = _ld_stream_v4(c0_chunk + kb_abs * c0_kstride)
            w1 = _ld_stream_v4(c1_chunk + kb_abs * c1_kstride)
        for i in cutlass.range_constexpr(4):
            weights[slot, i] = w0[i]
            weights[slot, 4 + i] = w1[i]
        byte_off = kb_abs * Int64(32)
        lo = _ld_nc_v2(b0 + byte_off)
        acts[slot, 0, 0] = lo[0]
        acts[slot, 0, 1] = lo[1]
        if not cutlass.const_expr(self.one_tile):
            if two:
                hi = _ld_nc_v2(b1 + byte_off)
                acts[slot, 1, 0] = hi[0]
                acts[slot, 1, 1] = hi[1]

    @cute.jit
    def _fc2_load_full_scales_w12c_2c(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        rg1: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        nr1: Int32,
        base0_u8: Uint32,
        base1_u8: Uint32,
        f0_reg: Uint32,
        e0_reg: Uint32,
        f1_reg: Uint32,
        e1_reg: Uint32,
        t_off_val: Int32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s0_addr: Int64,
        s0_stride: Int64,
        s1_addr: Int64,
        s1_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            if cutlass.const_expr(self.csf_prefetch_bounds):
                f0 = _shfl_idx(f0_reg, t_off_val)
                e0 = _shfl_idx(e0_reg, t_off_val)
                f1 = _shfl_idx(f1_reg, t_off_val)
                e1 = _shfl_idx(e1_reg, t_off_val)
            else:
                f0, e0 = self.csf._group_bounds_broadcast(s_base, expert, rg0, kt_val, lane)
                f1, e1 = self.csf._group_bounds_broadcast(s_base, expert, rg1, kt_val, lane)
            w0, w1 = self.csf.decode_warp_chunk32_pair_prefetched(
                s_base, csf_vo,
                expert, rg0, nr0, base0_u8, f0, e0,
                expert, rg1, nr1, base1_u8, f1, e1,
                r_chunk0, kt_val, 4, r_local, lane, warp_csf_smem,
            )
            scale_entries[0] = w0
            scale_entries[1] = w1
        else:
            scale_entries[0] = _ld_nc_u32(s0_addr + Int64(kt_val) * s0_stride)
            scale_entries[1] = _ld_nc_u32(s1_addr + Int64(kt_val) * s1_stride)
        col_words[0, 0] = _ld_nc_u32(a0_0 + Int64(kt_val) * Int64(4))
        col_words[0, 1] = _ld_nc_u32(a0_1 + Int64(kt_val) * Int64(4))
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _ld_nc_u32(a1_0 + Int64(kt_val) * Int64(4))
                col_words[1, 1] = _ld_nc_u32(a1_1 + Int64(kt_val) * Int64(4))

    @cute.jit
    def _fc2_load_tail_scales_w12c_2c(
        self,
        scale_entries,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        rg1: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        nr1: Int32,
        base0_u8: Uint32,
        base1_u8: Uint32,
        f0_reg: Uint32,
        e0_reg: Uint32,
        f1_reg: Uint32,
        e1_reg: Uint32,
        t_off_val: Int32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s0_tail: Int64,
        s1_tail: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        k_block0: Int32,
        tb: int,
    ):
        if cutlass.const_expr(self.csf_inline):
            kt_tail = Int32(self.plane.full_k_tiles)
            if cutlass.const_expr(self.csf_prefetch_bounds):
                f0 = _shfl_idx(f0_reg, t_off_val)
                e0 = _shfl_idx(e0_reg, t_off_val)
                f1 = _shfl_idx(f1_reg, t_off_val)
                e1 = _shfl_idx(e1_reg, t_off_val)
            else:
                f0, e0 = self.csf._group_bounds_broadcast(s_base, expert, rg0, kt_tail, lane)
                f1, e1 = self.csf._group_bounds_broadcast(s_base, expert, rg1, kt_tail, lane)
            w0, w1 = self.csf.decode_warp_chunk32_pair_prefetched(
                s_base, csf_vo,
                expert, rg0, nr0, base0_u8, f0, e0,
                expert, rg1, nr1, base1_u8, f1, e1,
                r_chunk0, kt_tail, tb, r_local, lane, warp_csf_smem,
            )
            scale_entries[0] = w0
            scale_entries[1] = w1
        elif cutlass.const_expr(self.nvfp4_k16):
            scale_entries[0] = _ld_nc_u32(s0_tail)
            scale_entries[1] = _ld_nc_u32(s1_tail)
        else:
            scale_entries[0] = _load_tail_scale_word(s0_tail, tb)
            scale_entries[1] = _load_tail_scale_word(s1_tail, tb)
        col_words[0, 0] = _load_act_scale_tail(a0_0 + Int64(k_block0), tb, True)
        col_words[0, 1] = _load_act_scale_tail(a0_1 + Int64(k_block0), tb, True)
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _load_act_scale_tail(a1_0 + Int64(k_block0), tb, True)
                col_words[1, 1] = _load_act_scale_tail(a1_1 + Int64(k_block0), tb, True)

    @cute.jit
    def _fc2_load_full_scales_w12c(
        self,
        scale_entry,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        base0_u8: Uint32,
        f0_reg: Uint32,
        e0_reg: Uint32,
        t_off_val: Int32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s_addr: Int64,
        s_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            if cutlass.const_expr(self.csf_prefetch_bounds):
                f0 = _shfl_idx(f0_reg, t_off_val)
                e0 = _shfl_idx(e0_reg, t_off_val)
            else:
                f0, e0 = self.csf._group_bounds_broadcast(s_base, expert, rg0, kt_val, lane)
            scale_entry[0] = self.csf.decode_warp_chunk32_prefetched(
                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                kt_val, 4, base0_u8, r_local, lane, warp_csf_smem, f0, e0,
            )
        else:
            scale_entry[0] = _ld_nc_u32(s_addr + Int64(kt_val) * s_stride)
        col_words[0, 0] = _ld_nc_u32(a0_0 + Int64(kt_val) * Int64(4))
        col_words[0, 1] = _ld_nc_u32(a0_1 + Int64(kt_val) * Int64(4))
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _ld_nc_u32(a1_0 + Int64(kt_val) * Int64(4))
                col_words[1, 1] = _ld_nc_u32(a1_1 + Int64(kt_val) * Int64(4))

    @cute.jit
    def _fc2_load_tail_scales_w12c(
        self,
        scale_entry,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        base0_u8: Uint32,
        f0_reg: Uint32,
        e0_reg: Uint32,
        t_off_val: Int32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s_tail: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        k_block0: Int32,
        tb: int,
    ):
        if cutlass.const_expr(self.csf_inline):
            kt_tail = Int32(self.plane.full_k_tiles)
            if cutlass.const_expr(self.csf_prefetch_bounds):
                f0 = _shfl_idx(f0_reg, t_off_val)
                e0 = _shfl_idx(e0_reg, t_off_val)
            else:
                f0, e0 = self.csf._group_bounds_broadcast(s_base, expert, rg0, kt_tail, lane)
            scale_entry[0] = self.csf.decode_warp_chunk32_prefetched(
                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                kt_tail, tb, base0_u8, r_local, lane, warp_csf_smem, f0, e0,
            )
        elif cutlass.const_expr(self.nvfp4_k16):
            scale_entry[0] = _ld_nc_u32(s_tail)
        else:
            scale_entry[0] = _load_tail_scale_word(s_tail, tb)
        col_words[0, 0] = _load_act_scale_tail(a0_0 + Int64(k_block0), tb, True)
        col_words[0, 1] = _load_act_scale_tail(a0_1 + Int64(k_block0), tb, True)
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _load_act_scale_tail(a1_0 + Int64(k_block0), tb, True)
                col_words[1, 1] = _load_act_scale_tail(a1_1 + Int64(k_block0), tb, True)

    @cute.jit
    def _fc2_reload_nvfp4_hi_scales_2c(
        self,
        row_words,
        s0_addr: Int64,
        s1_addr: Int64,
        byte_off: Int64,
        g: Int32,
    ):
        w0 = _tile_row_words(_ld_nc_u32(s0_addr + byte_off), g)
        w1 = _tile_row_words(_ld_nc_u32(s1_addr + byte_off), g)
        for q in cutlass.range_constexpr(4):
            row_words[q] = w0[q]
            row_words[4 + q] = w1[q]

    @cute.jit
    def _fc2_reload_nvfp4_hi_scales(
        self,
        row_words,
        s_addr: Int64,
        byte_off: Int64,
        g: Int32,
    ):
        w = _tile_row_words(_ld_nc_u32(s_addr + byte_off), g)
        for q in cutlass.range_constexpr(4):
            row_words[q] = w[q]

    @cute.jit
    def _fc2_compute_k32_2c_1n(
        self,
        acc,
        weights,
        acts,
        row_words,
        slot: int,
        u_idx: int,
        sa0: Float32,
        sa1: Float32,
    ):
        b0_0 = acts[slot, 0, 0]
        b0_1 = acts[slot, 0, 1]
        if cutlass.const_expr(self.nvfp4_k16):
            pair_idx = u_idx & 1
            if cutlass.const_expr(self.mma == "f16"):
                b0_f16 = _cvt_b_f16(b0_0, b0_1)
                for m in cutlass.range_constexpr(4):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                    s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                    _promoted_mma_f16_preconv_k16_1n(
                        acc, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                    )
            else:
                for m in cutlass.range_constexpr(4):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                    s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                    a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                        a, s_lo0, s_lo1, s_hi0, s_hi1
                    )
                    _promoted_mma_fp8_1n(acc, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
        elif cutlass.const_expr(self.mma == "f16"):
            b0_f16 = _cvt_b_f16(b0_0, b0_1)
            for m in cutlass.range_constexpr(4):
                a = (
                    _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    if cutlass.const_expr(self.w12c)
                    else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                )
                a_f16 = _cvt_a_f16(a)
                s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                _promoted_mma_f16_preconv_1n(acc, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
        else:
            for m in cutlass.range_constexpr(4):
                a = (
                    _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    if cutlass.const_expr(self.w12c)
                    else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                )
                s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                _promoted_mma_fp8_1n(acc, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)

    @cute.jit
    def _fc2_compute_k32_2c_2n(
        self,
        acc,
        weights,
        acts,
        row_words,
        two,
        slot: int,
        u_idx: int,
        sa0: Float32,
        sa1: Float32,
        sb0: Float32,
        sb1: Float32,
    ):
        b0_0 = acts[slot, 0, 0]
        b0_1 = acts[slot, 0, 1]
        if cutlass.const_expr(self.nvfp4_k16):
            pair_idx = u_idx & 1
            if cutlass.const_expr(self.mma == "f16"):
                b0_f16 = _cvt_b_f16(b0_0, b0_1)
                if not two:
                    for m in cutlass.range_constexpr(4):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        a_f16 = _cvt_a_f16(a)
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        _promoted_mma_f16_preconv_k16(
                            acc, 0, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                        )
                else:
                    b1_f16 = _cvt_b_f16(acts[slot, 1, 0], acts[slot, 1, 1])
                    for m in cutlass.range_constexpr(4):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        a_f16 = _cvt_a_f16(a)
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        _promoted_mma_f16_preconv_k16(
                            acc, 0, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                        )
                        _promoted_mma_f16_preconv_k16(
                            acc, 1, m, a_f16, b1_f16, s_lo0, s_lo1, s_hi0, s_hi1, sb0, sb1
                        )
            else:
                if not two:
                    for m in cutlass.range_constexpr(4):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                            a, s_lo0, s_lo1, s_hi0, s_hi1
                        )
                        _promoted_mma_fp8(acc, 0, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                else:
                    b1_0 = acts[slot, 1, 0]
                    b1_1 = acts[slot, 1, 1]
                    for m in cutlass.range_constexpr(4):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                            a, s_lo0, s_lo1, s_hi0, s_hi1
                        )
                        _promoted_mma_fp8(acc, 0, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                        _promoted_mma_fp8(acc, 1, m, a_f, b1_0, b1_1, s_lo, s_hi, sb0, sb1)
        elif cutlass.const_expr(self.mma == "f16"):
            b0_f16 = _cvt_b_f16(b0_0, b0_1)
            if not two:
                for m in cutlass.range_constexpr(4):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_f16_preconv(acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
            else:
                b1_f16 = _cvt_b_f16(acts[slot, 1, 0], acts[slot, 1, 1])
                for m in cutlass.range_constexpr(4):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_f16_preconv(acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
                    _promoted_mma_f16_preconv(acc, 1, m, a_f16, b1_f16, s_lo, s_hi, sb0, sb1)
        else:
            if not two:
                for m in cutlass.range_constexpr(4):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_fp8(acc, 0, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
            else:
                b1_0 = acts[slot, 1, 0]
                b1_1 = acts[slot, 1, 1]
                for m in cutlass.range_constexpr(4):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_fp8(acc, 0, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                    _promoted_mma_fp8(acc, 1, m, a, b1_0, b1_1, s_lo, s_hi, sb0, sb1)

    @cute.jit
    def _fc2_load_full_scales(
        self,
        scale_entry,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        base0_u8: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s_addr: Int64,
        s_stride: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        kt_val: Int32,
    ):
        if cutlass.const_expr(self.csf_inline):
            scale_entry[0] = self.csf.decode_warp_chunk32(
                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                kt_val, 4, base0_u8, r_local, lane, warp_csf_smem,
            )
        else:
            scale_entry[0] = _ld_nc_u32(s_addr + Int64(kt_val) * s_stride)
        col_words[0, 0] = _ld_nc_u32(a0_0 + Int64(kt_val) * Int64(4))
        col_words[0, 1] = _ld_nc_u32(a0_1 + Int64(kt_val) * Int64(4))
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _ld_nc_u32(a1_0 + Int64(kt_val) * Int64(4))
                col_words[1, 1] = _ld_nc_u32(a1_1 + Int64(kt_val) * Int64(4))

    @cute.jit
    def _fc2_load_tail_scales(
        self,
        scale_entry,
        col_words,
        s_base: Int64,
        csf_vo: Int64,
        expert: Int64,
        rg0: Int32,
        r_chunk0: Int32,
        nr0: Int32,
        base0_u8: Uint32,
        r_local: Int32,
        lane: Int32,
        warp_csf_smem: Int32,
        s_tail: Int64,
        a0_0: Int64,
        a0_1: Int64,
        a1_0: Int64,
        a1_1: Int64,
        two,
        k_block0: Int32,
        tb: int,
    ):
        if cutlass.const_expr(self.csf_inline):
            kt_tail = Int32(self.plane.full_k_tiles)
            scale_entry[0] = self.csf.decode_warp_chunk32(
                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                kt_tail, tb, base0_u8, r_local, lane, warp_csf_smem,
            )
        elif cutlass.const_expr(self.nvfp4_k16):
            scale_entry[0] = _ld_nc_u32(s_tail)
        else:
            scale_entry[0] = _load_tail_scale_word(s_tail, tb)
        col_words[0, 0] = _load_act_scale_tail(a0_0 + Int64(k_block0), tb, True)
        col_words[0, 1] = _load_act_scale_tail(a0_1 + Int64(k_block0), tb, True)
        if not cutlass.const_expr(self.one_tile):
            if two:
                col_words[1, 0] = _load_act_scale_tail(a1_0 + Int64(k_block0), tb, True)
                col_words[1, 1] = _load_act_scale_tail(a1_1 + Int64(k_block0), tb, True)

    @cute.jit
    def _fc2_load_k32(
        self,
        weights,
        acts,
        chunk: Int64,
        kstride: Int64,
        b0: Int64,
        b1: Int64,
        two,
        slot: int,
        kb_val: Int32,
        w_l2_policy: Uint64,
    ):
        kb_abs = Int64(kb_val)
        if cutlass.const_expr(self.weight_evict_first):
            w = _ld_stream_v4_l2hint(chunk + kb_abs * kstride, w_l2_policy)
        else:
            w = _ld_stream_v4(chunk + kb_abs * kstride)
        for i in cutlass.range_constexpr(4):
            weights[slot, i] = w[i]
        byte_off = kb_abs * Int64(32)
        lo = _ld_nc_v2(b0 + byte_off)
        acts[slot, 0, 0] = lo[0]
        acts[slot, 0, 1] = lo[1]
        if not cutlass.const_expr(self.one_tile):
            if two:
                hi = _ld_nc_v2(b1 + byte_off)
                acts[slot, 1, 0] = hi[0]
                acts[slot, 1, 1] = hi[1]

    @cute.jit
    def _fc2_compute_k32_1n(
        self,
        acc,
        weights,
        acts,
        row_words,
        slot: int,
        u_idx: int,
        sa0: Float32,
        sa1: Float32,
    ):
        b0_0 = acts[slot, 0, 0]
        b0_1 = acts[slot, 0, 1]
        if cutlass.const_expr(self.nvfp4_k16):
            pair_idx = u_idx & 1
            if cutlass.const_expr(self.mma == "f16"):
                b0_f16 = _cvt_b_f16(b0_0, b0_1)
                for m in cutlass.range_constexpr(2):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                    s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                    _promoted_mma_f16_preconv_k16_1n(
                        acc, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                    )
            else:
                for m in cutlass.range_constexpr(2):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                    s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                    a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                        a, s_lo0, s_lo1, s_hi0, s_hi1
                    )
                    _promoted_mma_fp8_1n(acc, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
        elif cutlass.const_expr(self.mma == "f16"):
            b0_f16 = _cvt_b_f16(b0_0, b0_1)
            for m in cutlass.range_constexpr(2):
                a = (
                    _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    if cutlass.const_expr(self.w12c)
                    else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                )
                a_f16 = _cvt_a_f16(a)
                s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                _promoted_mma_f16_preconv_1n(acc, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
        else:
            for m in cutlass.range_constexpr(2):
                a = (
                    _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    if cutlass.const_expr(self.w12c)
                    else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                )
                s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                _promoted_mma_fp8_1n(acc, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)

    @cute.jit
    def _fc2_compute_k32(
        self,
        acc,
        weights,
        acts,
        row_words,
        two,
        slot: int,
        u_idx: int,
        sa0: Float32,
        sa1: Float32,
        sb0: Float32,
        sb1: Float32,
    ):
        b0_0 = acts[slot, 0, 0]
        b0_1 = acts[slot, 0, 1]
        if cutlass.const_expr(self.nvfp4_k16):
            pair_idx = u_idx & 1
            if cutlass.const_expr(self.mma == "f16"):
                b0_f16 = _cvt_b_f16(b0_0, b0_1)
                if not two:
                    for m in cutlass.range_constexpr(2):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        a_f16 = _cvt_a_f16(a)
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        _promoted_mma_f16_preconv_k16(
                            acc, 0, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                        )
                else:
                    b1_f16 = _cvt_b_f16(acts[slot, 1, 0], acts[slot, 1, 1])
                    for m in cutlass.range_constexpr(2):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        a_f16 = _cvt_a_f16(a)
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        _promoted_mma_f16_preconv_k16(
                            acc, 0, m, a_f16, b0_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
                        )
                        _promoted_mma_f16_preconv_k16(
                            acc, 1, m, a_f16, b1_f16, s_lo0, s_lo1, s_hi0, s_hi1, sb0, sb1
                        )
            else:
                if not two:
                    for m in cutlass.range_constexpr(2):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                            a, s_lo0, s_lo1, s_hi0, s_hi1
                        )
                        _promoted_mma_fp8(acc, 0, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                else:
                    b1_0 = acts[slot, 1, 0]
                    b1_1 = acts[slot, 1, 1]
                    for m in cutlass.range_constexpr(2):
                        a = (
                            _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                            if cutlass.const_expr(self.w12c)
                            else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        )
                        s_lo0, s_lo1 = _e4m3_pair_to_f32(row_words[2 * m], pair_idx)
                        s_hi0, s_hi1 = _e4m3_pair_to_f32(row_words[2 * m + 1], pair_idx)
                        a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(
                            a, s_lo0, s_lo1, s_hi0, s_hi1
                        )
                        _promoted_mma_fp8(acc, 0, m, a_f, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                        _promoted_mma_fp8(acc, 1, m, a_f, b1_0, b1_1, s_lo, s_hi, sb0, sb1)
        elif cutlass.const_expr(self.mma == "f16"):
            b0_f16 = _cvt_b_f16(b0_0, b0_1)
            if not two:
                for m in cutlass.range_constexpr(2):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_f16_preconv(acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
            else:
                b1_f16 = _cvt_b_f16(acts[slot, 1, 0], acts[slot, 1, 1])
                for m in cutlass.range_constexpr(2):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    a_f16 = _cvt_a_f16(a)
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_f16_preconv(acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1)
                    _promoted_mma_f16_preconv(acc, 1, m, a_f16, b1_f16, s_lo, s_hi, sb0, sb1)
        else:
            if not two:
                for m in cutlass.range_constexpr(2):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_fp8(acc, 0, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
            else:
                b1_0 = acts[slot, 1, 0]
                b1_1 = acts[slot, 1, 1]
                for m in cutlass.range_constexpr(2):
                    a = (
                        _relabel_a_fast(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                        if cutlass.const_expr(self.w12c)
                        else _relabel_a(weights[slot, 2 * m], weights[slot, 2 * m + 1])
                    )
                    s_lo = _ue8m0_byte_value(row_words[2 * m], u_idx)
                    s_hi = _ue8m0_byte_value(row_words[2 * m + 1], u_idx)
                    _promoted_mma_fp8(acc, 0, m, a, b0_0, b0_1, s_lo, s_hi, sa0, sa1)
                    _promoted_mma_fp8(acc, 1, m, a, b1_0, b1_1, s_lo, s_hi, sb0, sb1)

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        out: cute.Tensor,
        out_base: Int64,
        topk_weights: cute.Tensor,
        route_valid: cute.Tensor,
        final_out_base: Int64,
        fc2_flags_base: Int64,
        meta: cute.Tensor,
        meta_base: Int64,
        active: cute.Tensor,
        num_tokens: Int32,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g = lane // Int32(4)
        c = lane % Int32(4)
        if cutlass.const_expr(self.fused_reduce):
            group = Int32(cute.arch.block_idx()[0])
            block = Int32(cute.arch.block_idx()[1])
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])

        fold = None
        warp_csf_smem = Int32(0)
        arrived_smem = Int32(0)
        if cutlass.const_expr(
            self.k_split > 1 or self.csf_inline or self.fused_reduce
        ):
            smem = cutlass.utils.SmemAllocator()
            if cutlass.const_expr(self.k_split > 1):
                fold = smem.allocate_tensor(
                    Float32,
                    cute.make_layout(((self.k_split - 1) * self.chunks * 8 * 32,)),
                    byte_alignment=16,
                )
            if cutlass.const_expr(self.csf_inline):
                csf_buf = smem.allocate_tensor(
                    Uint8,
                    cute.make_layout((self.warps * self.csf_smem_per_warp,)),
                    byte_alignment=16,
                )
                warp_csf_smem = csf_buf.iterator.toint().to(Int32) + warp * Int32(
                    self.csf_smem_per_warp
                )
            if cutlass.const_expr(self.fused_reduce):
                arr_buf = smem.allocate_tensor(
                    Uint32, cute.make_layout((4,)), byte_alignment=16
                )
                arrived_smem = arr_buf.iterator.toint().to(Int32)

        active_g = active[0]
        if cutlass.const_expr(self.fused_reduce):
            if active_g == Int32(0):
                if group == Int32(0):
                    vh_cta = Int32(self.rows_per_cta // 4)
                    total_v = Int64(num_tokens) * Int64(vh_cta)
                    h_out_bytes = Int64(self.hidden * 2)
                    col_out_base = Int64(block * Int32(self.rows_per_cta) * Int32(2))
                    idx = Int64(tid)
                    while idx < total_v:
                        if cutlass.const_expr(self.w12c and self.vh_pow2):
                            tok = idx >> Int64(self.vh_shift)
                            vcol = idx & Int64(self.vh_mask)
                        else:
                            tok = idx // Int64(vh_cta)
                            vcol = idx % Int64(vh_cta)
                        _st_global_v2_u32(
                            final_out_base
                            + tok * h_out_bytes
                            + col_out_base
                            + vcol * Int64(8),
                            Uint32(0),
                            Uint32(0),
                        )
                        idx += Int64(self.threads)

        if group < active_g:
            m_base = Int64(group) * Int64(self.meta_cols)
            orig_route0 = Int64(0)
            if cutlass.const_expr(self.aligned_meta):
                h0, h1, h2, h3 = _ld_nc_v4_u32(meta_base + m_base * Int64(4))
                expert = h0.to(Int32).to(Int64)
                rows = h1.to(Int32)
                route_base = h2.to(Int32).to(Int64)
                orig_route0 = h3.to(Int32).to(Int64)
            else:
                expert = Int64(meta[m_base])
                rows = Int32(meta[m_base + Int64(1)])
                route_base = Int64(meta[m_base + Int64(2)])
            if rows > Int32(0):
                chunk_id = warp % Int32(self.chunks)
                half = warp // Int32(self.chunks)
                row0 = block * Int32(self.rows_per_cta) + chunk_id * Int32(32)
                two = (
                    cutlass.Boolean(False)
                    if cutlass.const_expr(self.one_tile)
                    else (rows > Int32(8))
                )

                b0 = Int64(0)
                a0_0 = Int64(0)
                a0_1 = Int64(0)
                if cutlass.const_expr(self.w12c):
                    if rows == Int32(1):
                        b0 = (
                            int_fp8_base
                            + route_base * Int64(self.intermediate)
                            + Int64(c * Int32(8))
                        )
                        a0_0 = int_scale_base + route_base * Int64(self.int_scale_stride)
                        a0_1 = a0_0
                    else:
                        gr_g = route_base + Int64(g if g < rows else Int32(0))
                        gr_2c = route_base + Int64(Int32(2) * c if (Int32(2) * c) < rows else Int32(0))
                        gr_2c1 = route_base + Int64((Int32(2) * c + Int32(1)) if (Int32(2) * c + Int32(1)) < rows else Int32(0))
                        b0 = (
                            int_fp8_base
                            + gr_g * Int64(self.intermediate)
                            + Int64(c * Int32(8))
                        )
                        a0_0 = (
                            int_scale_base
                            + gr_2c * Int64(self.int_scale_stride)
                        )
                        a0_1 = (
                            int_scale_base
                            + gr_2c1 * Int64(self.int_scale_stride)
                        )
                else:
                    gr_g = route_base + Int64(g if g < rows else Int32(0))
                    gr_2c = route_base + Int64(Int32(2) * c if (Int32(2) * c) < rows else Int32(0))
                    gr_2c1 = route_base + Int64((Int32(2) * c + Int32(1)) if (Int32(2) * c + Int32(1)) < rows else Int32(0))
                    b0 = (
                        int_fp8_base
                        + gr_g * Int64(self.intermediate)
                        + Int64(c * Int32(8))
                    )
                    a0_0 = (
                        int_scale_base
                        + gr_2c * Int64(self.int_scale_stride)
                    )
                    a0_1 = (
                        int_scale_base
                        + gr_2c1 * Int64(self.int_scale_stride)
                    )
                b1 = b0
                a1_0 = a0_0
                a1_1 = a0_1
                if cutlass.const_expr(not self.one_tile):
                    if two:
                        gr_g8 = route_base + Int64((g + Int32(8)) if (g + Int32(8)) < rows else Int32(0))
                        gr_8_2c = route_base + Int64((Int32(8) + Int32(2) * c) if (Int32(8) + Int32(2) * c) < rows else Int32(0))
                        gr_9_2c = route_base + Int64((Int32(9) + Int32(2) * c) if (Int32(9) + Int32(2) * c) < rows else Int32(0))
                        b1 = (
                            int_fp8_base
                            + gr_g8 * Int64(self.intermediate)
                            + Int64(c * Int32(8))
                        )
                        a1_0 = (
                            int_scale_base
                            + gr_8_2c * Int64(self.int_scale_stride)
                        )
                        a1_1 = (
                            int_scale_base
                            + gr_9_2c * Int64(self.int_scale_stride)
                        )

                plane = self.plane
                longer = Int32(half < Int32(self.long_parts))
                first_tile = half * Int32(self.part_tiles) + cutlass.min(
                    half, Int32(self.long_parts)
                )
                n_tiles = Int32(self.part_tiles) + longer

                full_end = cutlass.min(first_tile + n_tiles, Int32(plane.full_k_tiles))
                n_full = cutlass.max(Int32(0), full_end - first_tile)
                has_tail = (n_tiles > Int32(0)) and (
                    (first_tile + n_tiles) > Int32(plane.full_k_tiles)
                )

                w_l2_policy = (
                    create_l2_evict_first_policy()
                    if cutlass.const_expr(self.weight_evict_first)
                    else Uint64(0)
                )
                csf_vo = (
                    self.csf.load_value_offset(s_base)
                    if cutlass.const_expr(self.csf_inline)
                    else Int64(0)
                )
                r_local = c * Int32(8) + g
                rg0 = row0 // Int32(128)
                r_chunk0 = row0 % Int32(128)
                nr0 = cutlass.min(Int32(128), Int32(self.hidden) - rg0 * Int32(128))

                if cutlass.const_expr(self.chunks_per_warp == 2):
                    # BN=256 (2 full 128-row nt tiles / CTA, 2 chunks / warp, k_split=1):
                    # halves CTAs (40 -> 20), 2x W2 MLP/warp, 2x act/scale reuse,
                    # plus pipelined tail K32 prefetch (zero stall on kb=8 for I=288).
                    row1 = row0 + Int32(128)
                    c0_chunk, c0_kstride = plane.chunk_base_and_stride(
                        w_base, expert, 0, row0, lane
                    )
                    c1_chunk, c1_kstride = plane.chunk_base_and_stride(
                        w_base, expert, 0, row1, lane
                    )
                    own_row0 = row0 + r_local
                    own_row1 = row1 + r_local
                    if cutlass.const_expr(self.csf_inline):
                        s0_addr, s0_stride, s0_tail = Int64(0), Int64(0), Int64(0)
                        s1_addr, s1_stride, s1_tail = Int64(0), Int64(0), Int64(0)
                    elif cutlass.const_expr(self.nvfp4_k16):
                        s0_addr = self.nvfp4_scale.k64_addr(s_base, expert, own_row0)
                        s0_stride = Int64(1024)
                        s0_tail = s0_addr + Int64(plane.full_k_tiles) * Int64(1024)
                        s1_addr = self.nvfp4_scale.k64_addr(s_base, expert, own_row1)
                        s1_stride = Int64(1024)
                        s1_tail = s1_addr + Int64(plane.full_k_tiles) * Int64(1024)
                    else:
                        s0_addr, s0_stride, s0_tail = plane.scale_tile_addrs(
                            s_base, expert, 0, own_row0
                        )
                        s1_addr, s1_stride, s1_tail = plane.scale_tile_addrs(
                            s_base, expert, 0, own_row1
                        )
                    rg1 = row1 // Int32(128)
                    nr1 = cutlass.min(Int32(128), Int32(self.hidden) - rg1 * Int32(128))
                    base0_u8 = (
                        self.csf.load_base_u8(s_base, expert, own_row0)
                        if cutlass.const_expr(self.csf_inline)
                        else Uint32(0)
                    )
                    base1_u8 = (
                        self.csf.load_base_u8(s_base, expert, own_row1)
                        if cutlass.const_expr(self.csf_inline)
                        else Uint32(0)
                    )

                    n_slots_fc2 = 4 if self.prefetch2 else 2
                    weights = cute.make_rmem_tensor((n_slots_fc2, 8), Uint32)
                    acts = cute.make_rmem_tensor(
                        (n_slots_fc2, 1 if self.one_tile else 2, 2), Uint32
                    )
                    scale_entries = cute.make_rmem_tensor((2,), Uint32)
                    row_words = cute.make_rmem_tensor((8,), Uint32)
                    col_words = cute.make_rmem_tensor(
                        (1 if self.one_tile else 2, 2), Uint32
                    )

                    if cutlass.const_expr(self.one_tile):
                        acc = cute.make_rmem_tensor((4, 4), Float32)
                    else:
                        acc = cute.make_rmem_tensor((2, 4, 4), Float32)
                    acc.fill(0)

                    if cutlass.const_expr(self.prefetch2):
                        if n_full > Int32(0):
                            self._fc2_load_k32_2c(
                                weights, acts, c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                                b0, b1, two, 0, first_tile * Int32(4), w_l2_policy,
                            )
                            self._fc2_load_k32_2c(
                                weights, acts, c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                                b0, b1, two, 1, first_tile * Int32(4) + Int32(1),
                                w_l2_policy,
                            )
                            self._fc2_load_full_scales_2c(
                                scale_entries, col_words,
                                s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                s0_addr, s0_stride, s1_addr, s1_stride,
                                a0_0, a0_1, a1_0, a1_1, two, first_tile,
                            )

                            for t_off in range(n_full):
                                kt = first_tile + t_off
                                k_block0 = kt * Int32(4)

                                w0_list = _tile_row_words(scale_entries[0], g)
                                w1_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w0_list[q]
                                    row_words[4 + q] = w1_list[q]

                                for u in cutlass.range_constexpr(2):
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two,
                                        u + 2, k_block0 + Int32(u + 2), w_l2_policy,
                                    )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    self._fc2_compute_k32_2c_1n(
                                        acc, weights, acts, row_words, u, u, sa0, sa1
                                    )

                                nxt_kt = kt + Int32(1)
                                tail_kb0 = Int32(plane.full_k_tiles * 4)
                                if t_off + Int32(1) < n_full:
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        nxt_kt * Int32(4), w_l2_policy,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    if has_tail:
                                        self._fc2_load_k32_2c(
                                            weights, acts, c0_chunk, c0_kstride,
                                            c1_chunk, c1_kstride, b0, b1, two, 0,
                                            tail_kb0, w_l2_policy,
                                        )
                                sa0_2 = _ue8m0_byte_value(col_words[0, 0], 2)
                                sa1_2 = _ue8m0_byte_value(col_words[0, 1], 2)
                                self._fc2_compute_k32_2c_1n(
                                    acc, weights, acts, row_words, 2, 2, sa0_2, sa1_2
                                )

                                sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                                sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                                if t_off + Int32(1) < n_full:
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 1,
                                        nxt_kt * Int32(4) + Int32(1), w_l2_policy,
                                    )
                                    self._fc2_load_full_scales_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                        s0_addr, s0_stride, s1_addr, s1_stride,
                                        a0_0, a0_1, a1_0, a1_1, two, nxt_kt,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    if has_tail:
                                        if cutlass.const_expr(plane.tail_k_blocks >= 2):
                                            self._fc2_load_k32_2c(
                                                weights, acts, c0_chunk, c0_kstride,
                                                c1_chunk, c1_kstride, b0, b1, two, 1,
                                                tail_kb0 + Int32(1), w_l2_policy,
                                            )
                                        self._fc2_load_tail_scales_2c(
                                            scale_entries, col_words,
                                            s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                            base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                            s0_tail, s1_tail,
                                            a0_0, a0_1, a1_0, a1_1, two,
                                            tail_kb0, plane.tail_k_blocks,
                                        )
                                self._fc2_compute_k32_2c_1n(
                                    acc, weights, acts, row_words, 3, 3, sa0_3, sa1_3
                                )

                        if cutlass.const_expr(plane.tail_k_blocks > 0):
                            if has_tail:
                                tb = plane.tail_k_blocks
                                k_block0 = Int32(plane.full_k_tiles * 4)
                                if n_full == Int32(0):
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        k_block0, w_l2_policy,
                                    )
                                    if cutlass.const_expr(tb >= 2):
                                        self._fc2_load_k32_2c(
                                            weights, acts, c0_chunk, c0_kstride,
                                            c1_chunk, c1_kstride, b0, b1, two, 1,
                                            k_block0 + Int32(1), w_l2_policy,
                                        )
                                    self._fc2_load_tail_scales_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                        s0_tail, s1_tail,
                                        a0_0, a0_1, a1_0, a1_1, two, k_block0, tb,
                                    )
                                w0_list = _tile_row_words(scale_entries[0], g)
                                w1_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w0_list[q]
                                    row_words[4 + q] = w1_list[q]
                                for u in cutlass.range_constexpr(tb):
                                    if cutlass.const_expr(u + 2 < tb):
                                        self._fc2_load_k32_2c(
                                            weights, acts, c0_chunk, c0_kstride,
                                            c1_chunk, c1_kstride, b0, b1, two,
                                            u + 2, k_block0 + Int32(u + 2), w_l2_policy,
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    self._fc2_compute_k32_2c_1n(
                                        acc, weights, acts, row_words, u, u, sa0, sa1
                                    )
                    elif cutlass.const_expr(self.w12c):
                        # Wave 12C: weight-first 2-slot pipelining + parallel CSF bounds prefetch
                        # + paired chunk32 CSF decode (0 extra weight regs).
                        f0_reg = Uint32(0)
                        e0_reg = Uint32(0)
                        f1_reg = Uint32(0)
                        e1_reg = Uint32(0)
                        if n_full > Int32(0):
                            self._fc2_load_k32_2c(
                                weights, acts, c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                                b0, b1, two, 0, first_tile * Int32(4), w_l2_policy,
                            )
                            if cutlass.const_expr(self.csf_prefetch_bounds):
                                v_lane = lane < n_tiles
                                f0_reg, e0_reg = self.csf.prefetch_bounds_lane(
                                    s_base, expert, rg0, first_tile + lane, v_lane
                                )
                                f1_reg, e1_reg = self.csf.prefetch_bounds_lane(
                                    s_base, expert, rg1, first_tile + lane, v_lane
                                )
                            self._fc2_load_full_scales_w12c_2c(
                                scale_entries, col_words,
                                s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                base0_u8, base1_u8, f0_reg, e0_reg, f1_reg, e1_reg,
                                Int32(0), r_local, lane, warp_csf_smem,
                                s0_addr, s0_stride, s1_addr, s1_stride,
                                a0_0, a0_1, a1_0, a1_1, two, first_tile,
                            )

                            for t_off in range(n_full):
                                kt = first_tile + t_off
                                k_block0 = kt * Int32(4)

                                w0_list = _tile_row_words(scale_entries[0], g)
                                w1_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w0_list[q]
                                    row_words[4 + q] = w1_list[q]

                                for u in cutlass.range_constexpr(3):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two,
                                        nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                    )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales_2c(
                                            row_words,
                                            s0_addr,
                                            s1_addr,
                                            Int64(kt) * Int64(1024) + Int64(512),
                                            g,
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_2c_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32_2c_2n(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )

                                sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                                sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                                sb0_3 = Float32(0.0)
                                sb1_3 = Float32(0.0)
                                if not cutlass.const_expr(self.one_tile):
                                    if two:
                                        sb0_3 = _ue8m0_byte_value(col_words[1, 0], 3)
                                        sb1_3 = _ue8m0_byte_value(col_words[1, 1], 3)
                                has_next_full = (t_off + Int32(1)) < n_full
                                go_tail = (
                                    (not has_next_full)
                                    and cutlass.const_expr(plane.tail_k_blocks > 0)
                                    and has_tail
                                )
                                tail_kb0 = Int32(plane.full_k_tiles * 4)
                                if has_next_full:
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        (kt + Int32(1)) * Int32(4), w_l2_policy,
                                    )
                                elif go_tail:
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        tail_kb0, w_l2_policy,
                                    )
                                if cutlass.const_expr(self.one_tile):
                                    self._fc2_compute_k32_2c_1n(
                                        acc, weights, acts, row_words, 1, 3, sa0_3, sa1_3
                                    )
                                else:
                                    self._fc2_compute_k32_2c_2n(
                                        acc, weights, acts, row_words, two,
                                        1, 3, sa0_3, sa1_3, sb0_3, sb1_3,
                                    )
                                if has_next_full:
                                    self._fc2_load_full_scales_w12c_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, f0_reg, e0_reg, f1_reg, e1_reg,
                                        t_off + Int32(1), r_local, lane, warp_csf_smem,
                                        s0_addr, s0_stride, s1_addr, s1_stride,
                                        a0_0, a0_1, a1_0, a1_1, two, kt + Int32(1),
                                    )
                                elif go_tail:
                                    self._fc2_load_tail_scales_w12c_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, f0_reg, e0_reg, f1_reg, e1_reg,
                                        t_off + Int32(1), r_local, lane, warp_csf_smem,
                                        s0_tail, s1_tail,
                                        a0_0, a0_1, a1_0, a1_1, two,
                                        tail_kb0, plane.tail_k_blocks,
                                    )

                        if cutlass.const_expr(plane.tail_k_blocks > 0):
                            if has_tail:
                                tb = plane.tail_k_blocks
                                k_block0 = Int32(plane.full_k_tiles * 4)
                                if n_full == Int32(0):
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        k_block0, w_l2_policy,
                                    )
                                    if cutlass.const_expr(self.csf_prefetch_bounds):
                                        v0_lane = lane == Int32(0)
                                        f0_reg, e0_reg = self.csf.prefetch_bounds_lane(
                                            s_base, expert, rg0, first_tile, v0_lane
                                        )
                                        f1_reg, e1_reg = self.csf.prefetch_bounds_lane(
                                            s_base, expert, rg1, first_tile, v0_lane
                                        )
                                    self._fc2_load_tail_scales_w12c_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, f0_reg, e0_reg, f1_reg, e1_reg,
                                        Int32(0), r_local, lane, warp_csf_smem,
                                        s0_tail, s1_tail,
                                        a0_0, a0_1, a1_0, a1_1, two, k_block0, tb,
                                    )
                                w0_list = _tile_row_words(scale_entries[0], g)
                                w1_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w0_list[q]
                                    row_words[4 + q] = w1_list[q]
                                for u in cutlass.range_constexpr(tb):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    if cutlass.const_expr(u + 1 < tb):
                                        self._fc2_load_k32_2c(
                                            weights, acts, c0_chunk, c0_kstride,
                                            c1_chunk, c1_kstride, b0, b1, two,
                                            nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                        )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales_2c(
                                            row_words, s0_tail, s1_tail, Int64(512), g
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_2c_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32_2c_2n(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )
                    else:
                        if n_full > Int32(0):
                            self._fc2_load_full_scales_2c(
                                scale_entries, col_words,
                                s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                s0_addr, s0_stride, s1_addr, s1_stride,
                                a0_0, a0_1, a1_0, a1_1, two, first_tile,
                            )
                            self._fc2_load_k32_2c(
                                weights, acts, c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                                b0, b1, two, 0, first_tile * Int32(4), w_l2_policy,
                            )

                            for t_off in range(n_full):
                                kt = first_tile + t_off
                                k_block0 = kt * Int32(4)

                                w0_list = _tile_row_words(scale_entries[0], g)
                                w1_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w0_list[q]
                                    row_words[4 + q] = w1_list[q]

                                for u in cutlass.range_constexpr(3):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two,
                                        nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                    )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales_2c(
                                            row_words,
                                            s0_addr,
                                            s1_addr,
                                            Int64(kt) * Int64(1024) + Int64(512),
                                            g,
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_2c_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32_2c_2n(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )

                                sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                                sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                                sb0_3 = Float32(0.0)
                                sb1_3 = Float32(0.0)
                                if not cutlass.const_expr(self.one_tile):
                                    if two:
                                        sb0_3 = _ue8m0_byte_value(col_words[1, 0], 3)
                                        sb1_3 = _ue8m0_byte_value(col_words[1, 1], 3)
                                if t_off + Int32(1) < n_full:
                                    nxt_kt = kt + Int32(1)
                                    self._fc2_load_full_scales_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                        s0_addr, s0_stride, s1_addr, s1_stride,
                                        a0_0, a0_1, a1_0, a1_1, two, nxt_kt,
                                    )
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        nxt_kt * Int32(4), w_l2_policy,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    if has_tail:
                                        tail_kb0 = Int32(plane.full_k_tiles * 4)
                                        self._fc2_load_tail_scales_2c(
                                            scale_entries, col_words,
                                            s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                            base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                            s0_tail, s1_tail,
                                            a0_0, a0_1, a1_0, a1_1, two,
                                            tail_kb0, plane.tail_k_blocks,
                                        )
                                        self._fc2_load_k32_2c(
                                            weights, acts, c0_chunk, c0_kstride,
                                            c1_chunk, c1_kstride, b0, b1, two, 0,
                                            tail_kb0, w_l2_policy,
                                        )
                                if cutlass.const_expr(self.one_tile):
                                    self._fc2_compute_k32_2c_1n(
                                        acc, weights, acts, row_words, 1, 3, sa0_3, sa1_3
                                    )
                                else:
                                    self._fc2_compute_k32_2c_2n(
                                        acc, weights, acts, row_words, two,
                                        1, 3, sa0_3, sa1_3, sb0_3, sb1_3,
                                    )

                        if cutlass.const_expr(plane.tail_k_blocks > 0):
                            if has_tail:
                                tb = plane.tail_k_blocks
                                k_block0 = Int32(plane.full_k_tiles * 4)
                                if n_full == Int32(0):
                                    self._fc2_load_tail_scales_2c(
                                        scale_entries, col_words,
                                        s_base, csf_vo, expert, rg0, rg1, r_chunk0, nr0, nr1,
                                        base0_u8, base1_u8, r_local, lane, warp_csf_smem,
                                        s0_tail, s1_tail,
                                        a0_0, a0_1, a1_0, a1_1, two, k_block0, tb,
                                    )
                                    self._fc2_load_k32_2c(
                                        weights, acts, c0_chunk, c0_kstride,
                                        c1_chunk, c1_kstride, b0, b1, two, 0,
                                        k_block0, w_l2_policy,
                                    )
                                w0_list = _tile_row_words(scale_entries[0], g)
                                w1_list = _tile_row_words(scale_entries[1], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w0_list[q]
                                    row_words[4 + q] = w1_list[q]
                                for u in cutlass.range_constexpr(tb):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    if cutlass.const_expr(u + 1 < tb):
                                        self._fc2_load_k32_2c(
                                            weights, acts, c0_chunk, c0_kstride,
                                            c1_chunk, c1_kstride, b0, b1, two,
                                            nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                        )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales_2c(
                                            row_words, s0_tail, s1_tail, Int64(512), g
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_2c_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32_2c_2n(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )

                    a2 = alpha2[expert.to(Int32)]
                    if cutlass.const_expr(self.one_tile):
                        if cutlass.const_expr(self.w13c_coalesced_store):
                            # Wave 13C: warp-coalesced 128B L2 burst stores for ALL rows 1..8
                            # (0 SMEM, 0 barriers, 0-ULP bit-exact, 4x fewer L2 write sectors).
                            lane_lo = (lane & Int32(7)) << Int32(2)
                            q_sel = lane >> Int32(3)
                            for r_in8 in cutlass.range_constexpr(8):
                                if Int32(r_in8) < rows:
                                    src_l = lane_lo | Int32(r_in8 >> 1)
                                    e0 = r_in8 & 1
                                    e1 = 2 + e0
                                    v0_0 = _shfl_idx_f32(acc[0, e0], src_l)
                                    v0_1 = _shfl_idx_f32(acc[0, e1], src_l)
                                    v0_2 = _shfl_idx_f32(acc[1, e0], src_l)
                                    v0_3 = _shfl_idx_f32(acc[1, e1], src_l)
                                    v1_0 = _shfl_idx_f32(acc[2, e0], src_l)
                                    v1_1 = _shfl_idx_f32(acc[2, e1], src_l)
                                    v1_2 = _shfl_idx_f32(acc[3, e0], src_l)
                                    v1_3 = _shfl_idx_f32(acc[3, e1], src_l)
                                    m0 = _fmul_rn(
                                        (v0_0 if q_sel == Int32(0) else v0_1)
                                        if q_sel < Int32(2)
                                        else (v0_2 if q_sel == Int32(2) else v0_3),
                                        a2,
                                    )
                                    m1 = _fmul_rn(
                                        (v1_0 if q_sel == Int32(0) else v1_1)
                                        if q_sel < Int32(2)
                                        else (v1_2 if q_sel == Int32(2) else v1_3),
                                        a2,
                                    )
                                    orig_route = (
                                        orig_route0
                                        if cutlass.const_expr(
                                            r_in8 == 0 and self.aligned_meta
                                        )
                                        else Int64(meta[m_base + Int64(3 + r_in8)])
                                    )
                                    route_row_off = orig_route * Int64(self.hidden)
                                    if cutlass.const_expr(self.fused_reduce):
                                        _st_global_cg_f32(
                                            out_base
                                            + (route_row_off + Int64(row0 + lane))
                                            * Int64(4),
                                            m0,
                                        )
                                        _st_global_cg_f32(
                                            out_base
                                            + (route_row_off + Int64(row1 + lane))
                                            * Int64(4),
                                            m1,
                                        )
                                    else:
                                        out[route_row_off + Int64(row0 + lane)] = m0
                                        out[route_row_off + Int64(row1 + lane)] = m1
                        elif cutlass.const_expr(self.w12c) and rows == Int32(1):
                            # Wave 12C: warp-coalesced 128B L2 burst stores for rows == 1.
                            src_l = (lane & Int32(7)) << Int32(2)
                            q_sel = lane >> Int32(3)
                            v0_0 = _shfl_idx_f32(acc[0, 0], src_l)
                            v0_1 = _shfl_idx_f32(acc[0, 2], src_l)
                            v0_2 = _shfl_idx_f32(acc[1, 0], src_l)
                            v0_3 = _shfl_idx_f32(acc[1, 2], src_l)
                            v1_0 = _shfl_idx_f32(acc[2, 0], src_l)
                            v1_1 = _shfl_idx_f32(acc[2, 2], src_l)
                            v1_2 = _shfl_idx_f32(acc[3, 0], src_l)
                            v1_3 = _shfl_idx_f32(acc[3, 2], src_l)
                            m0 = _fmul_rn(
                                (v0_0 if q_sel == Int32(0) else v0_1)
                                if q_sel < Int32(2)
                                else (v0_2 if q_sel == Int32(2) else v0_3),
                                a2,
                            )
                            m1 = _fmul_rn(
                                (v1_0 if q_sel == Int32(0) else v1_1)
                                if q_sel < Int32(2)
                                else (v1_2 if q_sel == Int32(2) else v1_3),
                                a2,
                            )
                            route_row_off = orig_route0 * Int64(self.hidden)
                            if cutlass.const_expr(self.fused_reduce):
                                _st_global_cg_f32(
                                    out_base
                                    + (route_row_off + Int64(row0 + lane)) * Int64(4),
                                    m0,
                                )
                                _st_global_cg_f32(
                                    out_base
                                    + (route_row_off + Int64(row1 + lane)) * Int64(4),
                                    m1,
                                )
                            else:
                                out[route_row_off + Int64(row0 + lane)] = m0
                                out[route_row_off + Int64(row1 + lane)] = m1
                        else:
                            for i in cutlass.range_constexpr(2):
                                row = Int32(2) * c + Int32(i)
                                if row < rows:
                                    orig_route = Int64(
                                        meta[m_base + Int64(3) + Int64(row)]
                                    )
                                    route_row_off = orig_route * Int64(self.hidden)
                                    for half_e in cutlass.range_constexpr(2):
                                        e = 2 * half_e + i
                                        for m in cutlass.range_constexpr(2):
                                            col0 = row0 + Int32(16 * m + 8 * half_e) + g
                                            col1 = row1 + Int32(16 * m + 8 * half_e) + g
                                            v0 = _fmul_rn(acc[m, e], a2)
                                            v1 = _fmul_rn(acc[2 + m, e], a2)
                                            if cutlass.const_expr(self.fused_reduce):
                                                _st_global_cg_f32(
                                                    out_base
                                                    + (route_row_off + Int64(col0))
                                                    * Int64(4),
                                                    v0,
                                                )
                                                _st_global_cg_f32(
                                                    out_base
                                                    + (route_row_off + Int64(col1))
                                                    * Int64(4),
                                                    v1,
                                                )
                                            else:
                                                out[route_row_off + Int64(col0)] = v0
                                                out[route_row_off + Int64(col1)] = v1
                    elif cutlass.const_expr(self.w13c_coalesced_store):
                        lane_lo = (lane & Int32(7)) << Int32(2)
                        q_sel = lane >> Int32(3)
                        for n in cutlass.range_constexpr(2):
                            if Int32(8 * n) < rows:
                                for r_in8 in cutlass.range_constexpr(8):
                                    row_t = Int32(8 * n + r_in8)
                                    if row_t < rows:
                                        src_l = lane_lo | Int32(r_in8 >> 1)
                                        e0 = r_in8 & 1
                                        e1 = 2 + e0
                                        v0_0 = _shfl_idx_f32(acc[n, 0, e0], src_l)
                                        v0_1 = _shfl_idx_f32(acc[n, 0, e1], src_l)
                                        v0_2 = _shfl_idx_f32(acc[n, 1, e0], src_l)
                                        v0_3 = _shfl_idx_f32(acc[n, 1, e1], src_l)
                                        v1_0 = _shfl_idx_f32(acc[n, 2, e0], src_l)
                                        v1_1 = _shfl_idx_f32(acc[n, 2, e1], src_l)
                                        v1_2 = _shfl_idx_f32(acc[n, 3, e0], src_l)
                                        v1_3 = _shfl_idx_f32(acc[n, 3, e1], src_l)
                                        m0 = _fmul_rn(
                                            (v0_0 if q_sel == Int32(0) else v0_1)
                                            if q_sel < Int32(2)
                                            else (v0_2 if q_sel == Int32(2) else v0_3),
                                            a2,
                                        )
                                        m1 = _fmul_rn(
                                            (v1_0 if q_sel == Int32(0) else v1_1)
                                            if q_sel < Int32(2)
                                            else (v1_2 if q_sel == Int32(2) else v1_3),
                                            a2,
                                        )
                                        orig_route = (
                                            orig_route0
                                            if cutlass.const_expr(
                                                n == 0 and r_in8 == 0 and self.aligned_meta
                                            )
                                            else Int64(meta[m_base + Int64(3 + 8 * n + r_in8)])
                                        )
                                        route_row_off = orig_route * Int64(self.hidden)
                                        if cutlass.const_expr(self.fused_reduce):
                                            _st_global_cg_f32(
                                                out_base
                                                + (route_row_off + Int64(row0 + lane))
                                                * Int64(4),
                                                m0,
                                            )
                                            _st_global_cg_f32(
                                                out_base
                                                + (route_row_off + Int64(row1 + lane))
                                                * Int64(4),
                                                m1,
                                            )
                                        else:
                                            out[route_row_off + Int64(row0 + lane)] = m0
                                            out[route_row_off + Int64(row1 + lane)] = m1
                    else:
                        for n in cutlass.range_constexpr(2):
                            if Int32(8 * n) < rows:
                                for i in cutlass.range_constexpr(2):
                                    row = Int32(8 * n) + Int32(2) * c + Int32(i)
                                    if row < rows:
                                        orig_route = Int64(
                                            meta[m_base + Int64(3) + Int64(row)]
                                        )
                                        route_row_off = orig_route * Int64(self.hidden)
                                        for half_e in cutlass.range_constexpr(2):
                                            e = 2 * half_e + i
                                            for m in cutlass.range_constexpr(2):
                                                col0 = (
                                                    row0 + Int32(16 * m + 8 * half_e) + g
                                                )
                                                col1 = (
                                                    row1 + Int32(16 * m + 8 * half_e) + g
                                                )
                                                v0 = _fmul_rn(acc[n, m, e], a2)
                                                v1 = _fmul_rn(acc[n, 2 + m, e], a2)
                                                if cutlass.const_expr(self.fused_reduce):
                                                    _st_global_cg_f32(
                                                        out_base
                                                        + (route_row_off + Int64(col0))
                                                        * Int64(4),
                                                        v0,
                                                    )
                                                    _st_global_cg_f32(
                                                        out_base
                                                        + (route_row_off + Int64(col1))
                                                        * Int64(4),
                                                        v1,
                                                    )
                                                else:
                                                    out[route_row_off + Int64(col0)] = v0
                                                    out[route_row_off + Int64(col1)] = v1
                else:
                    chunk, kstride = plane.chunk_base_and_stride(
                        w_base, expert, 0, row0, lane
                    )
                    own_row = row0 + r_local
                    if cutlass.const_expr(self.csf_inline):
                        s_addr, s_stride, s_tail = Int64(0), Int64(0), Int64(0)
                    elif cutlass.const_expr(self.nvfp4_k16):
                        s_addr = self.nvfp4_scale.k64_addr(s_base, expert, own_row)
                        s_stride = Int64(1024)
                        s_tail = s_addr + Int64(plane.full_k_tiles) * Int64(1024)
                    else:
                        s_addr, s_stride, s_tail = plane.scale_tile_addrs(
                            s_base, expert, 0, own_row
                        )
                    base0_u8 = (
                        self.csf.load_base_u8(s_base, expert, own_row)
                        if cutlass.const_expr(self.csf_inline)
                        else Uint32(0)
                    )

                    if cutlass.const_expr(self.one_tile):
                        acc = cute.make_rmem_tensor((2, 4), Float32)
                    else:
                        acc = cute.make_rmem_tensor((2, 2, 4), Float32)
                    acc.fill(0)

                    n_slots_fc2 = 4 if self.prefetch2 else 2
                    weights = cute.make_rmem_tensor((n_slots_fc2, 4), Uint32)
                    acts = cute.make_rmem_tensor(
                        (n_slots_fc2, 1 if self.one_tile else 2, 2), Uint32
                    )
                    scale_entry = cute.make_rmem_tensor((1,), Uint32)
                    row_words = cute.make_rmem_tensor((4,), Uint32)
                    col_words = cute.make_rmem_tensor(
                        (1 if self.one_tile else 2, 2), Uint32
                    )

                    if cutlass.const_expr(self.prefetch2):
                        if n_full > Int32(0):
                            self._fc2_load_k32(
                                weights, acts, chunk, kstride, b0, b1, two, 0,
                                first_tile * Int32(4), w_l2_policy,
                            )
                            self._fc2_load_k32(
                                weights, acts, chunk, kstride, b0, b1, two, 1,
                                first_tile * Int32(4) + Int32(1), w_l2_policy,
                            )
                            self._fc2_load_full_scales(
                                scale_entry, col_words,
                                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                base0_u8, r_local, lane, warp_csf_smem,
                                s_addr, s_stride,
                                a0_0, a0_1, a1_0, a1_1, two, first_tile,
                            )

                            for t_off in range(n_full):
                                kt = first_tile + t_off
                                k_block0 = kt * Int32(4)

                                w_list = _tile_row_words(scale_entry[0], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]

                                for u in cutlass.range_constexpr(2):
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two,
                                        u + 2, k_block0 + Int32(u + 2), w_l2_policy,
                                    )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    self._fc2_compute_k32_1n(
                                        acc, weights, acts, row_words, u, u, sa0, sa1
                                    )

                                nxt_kt = kt + Int32(1)
                                tail_kb0 = Int32(plane.full_k_tiles * 4)
                                if t_off + Int32(1) < n_full:
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        nxt_kt * Int32(4), w_l2_policy,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    if has_tail:
                                        self._fc2_load_k32(
                                            weights, acts, chunk, kstride, b0, b1, two, 0,
                                            tail_kb0, w_l2_policy,
                                        )
                                sa0_2 = _ue8m0_byte_value(col_words[0, 0], 2)
                                sa1_2 = _ue8m0_byte_value(col_words[0, 1], 2)
                                self._fc2_compute_k32_1n(
                                    acc, weights, acts, row_words, 2, 2, sa0_2, sa1_2
                                )

                                sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                                sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                                if t_off + Int32(1) < n_full:
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 1,
                                        nxt_kt * Int32(4) + Int32(1), w_l2_policy,
                                    )
                                    self._fc2_load_full_scales(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, r_local, lane, warp_csf_smem,
                                        s_addr, s_stride,
                                        a0_0, a0_1, a1_0, a1_1, two, nxt_kt,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    if has_tail:
                                        if cutlass.const_expr(plane.tail_k_blocks >= 2):
                                            self._fc2_load_k32(
                                                weights, acts, chunk, kstride, b0, b1, two, 1,
                                                tail_kb0 + Int32(1), w_l2_policy,
                                            )
                                        self._fc2_load_tail_scales(
                                            scale_entry, col_words,
                                            s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                            base0_u8, r_local, lane, warp_csf_smem,
                                            s_tail,
                                            a0_0, a0_1, a1_0, a1_1, two,
                                            tail_kb0, plane.tail_k_blocks,
                                        )
                                self._fc2_compute_k32_1n(
                                    acc, weights, acts, row_words, 3, 3, sa0_3, sa1_3
                                )

                        if cutlass.const_expr(plane.tail_k_blocks > 0):
                            if has_tail:
                                tb = plane.tail_k_blocks
                                k_block0 = Int32(plane.full_k_tiles * 4)
                                if n_full == Int32(0):
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        k_block0, w_l2_policy,
                                    )
                                    if cutlass.const_expr(tb >= 2):
                                        self._fc2_load_k32(
                                            weights, acts, chunk, kstride, b0, b1, two, 1,
                                            k_block0 + Int32(1), w_l2_policy,
                                        )
                                    self._fc2_load_tail_scales(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, r_local, lane, warp_csf_smem,
                                        s_tail,
                                        a0_0, a0_1, a1_0, a1_1, two, k_block0, tb,
                                    )
                                w_list = _tile_row_words(scale_entry[0], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]
                                for u in cutlass.range_constexpr(tb):
                                    if cutlass.const_expr(u + 2 < tb):
                                        self._fc2_load_k32(
                                            weights, acts, chunk, kstride, b0, b1, two,
                                            u + 2, k_block0 + Int32(u + 2), w_l2_policy,
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    self._fc2_compute_k32_1n(
                                        acc, weights, acts, row_words, u, u, sa0, sa1
                                    )
                    elif cutlass.const_expr(self.w12c):
                        # Wave 12C: weight-first 2-slot pipelining + parallel CSF bounds prefetch
                        # + tail K32 overlap (0 extra weight regs).
                        f0_reg = Uint32(0)
                        e0_reg = Uint32(0)
                        if n_full > Int32(0):
                            self._fc2_load_k32(
                                weights, acts, chunk, kstride, b0, b1, two, 0,
                                first_tile * Int32(4), w_l2_policy,
                            )
                            if cutlass.const_expr(self.csf_prefetch_bounds):
                                f0_reg, e0_reg = self.csf.prefetch_bounds_lane(
                                    s_base, expert, rg0, first_tile + lane, lane < n_tiles
                                )
                            self._fc2_load_full_scales_w12c(
                                scale_entry, col_words,
                                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                base0_u8, f0_reg, e0_reg, Int32(0),
                                r_local, lane, warp_csf_smem,
                                s_addr, s_stride,
                                a0_0, a0_1, a1_0, a1_1, two, first_tile,
                            )

                            for t_off in range(n_full):
                                kt = first_tile + t_off
                                k_block0 = kt * Int32(4)

                                w_list = _tile_row_words(scale_entry[0], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]

                                for u in cutlass.range_constexpr(3):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two,
                                        nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                    )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales(
                                            row_words,
                                            s_addr,
                                            Int64(kt) * Int64(1024) + Int64(512),
                                            g,
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )

                                sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                                sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                                sb0_3 = Float32(0.0)
                                sb1_3 = Float32(0.0)
                                if not cutlass.const_expr(self.one_tile):
                                    if two:
                                        sb0_3 = _ue8m0_byte_value(col_words[1, 0], 3)
                                        sb1_3 = _ue8m0_byte_value(col_words[1, 1], 3)
                                has_next_full = (t_off + Int32(1)) < n_full
                                go_tail = (
                                    (not has_next_full)
                                    and cutlass.const_expr(plane.tail_k_blocks > 0)
                                    and has_tail
                                )
                                tail_kb0 = Int32(plane.full_k_tiles * 4)
                                if has_next_full:
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        (kt + Int32(1)) * Int32(4), w_l2_policy,
                                    )
                                elif go_tail:
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        tail_kb0, w_l2_policy,
                                    )
                                if cutlass.const_expr(self.one_tile):
                                    self._fc2_compute_k32_1n(
                                        acc, weights, acts, row_words, 1, 3, sa0_3, sa1_3
                                    )
                                else:
                                    self._fc2_compute_k32(
                                        acc, weights, acts, row_words, two,
                                        1, 3, sa0_3, sa1_3, sb0_3, sb1_3,
                                    )
                                if has_next_full:
                                    self._fc2_load_full_scales_w12c(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, f0_reg, e0_reg, t_off + Int32(1),
                                        r_local, lane, warp_csf_smem,
                                        s_addr, s_stride,
                                        a0_0, a0_1, a1_0, a1_1, two, kt + Int32(1),
                                    )
                                elif go_tail:
                                    self._fc2_load_tail_scales_w12c(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, f0_reg, e0_reg, t_off + Int32(1),
                                        r_local, lane, warp_csf_smem,
                                        s_tail,
                                        a0_0, a0_1, a1_0, a1_1, two,
                                        tail_kb0, plane.tail_k_blocks,
                                    )

                        if cutlass.const_expr(plane.tail_k_blocks > 0):
                            if has_tail:
                                tb = plane.tail_k_blocks
                                k_block0 = Int32(plane.full_k_tiles * 4)
                                if n_full == Int32(0):
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        k_block0, w_l2_policy,
                                    )
                                    if cutlass.const_expr(self.csf_prefetch_bounds):
                                        f0_reg, e0_reg = self.csf.prefetch_bounds_lane(
                                            s_base, expert, rg0, first_tile, lane == Int32(0)
                                        )
                                    self._fc2_load_tail_scales_w12c(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, f0_reg, e0_reg, Int32(0),
                                        r_local, lane, warp_csf_smem,
                                        s_tail,
                                        a0_0, a0_1, a1_0, a1_1, two, k_block0, tb,
                                    )
                                w_list = _tile_row_words(scale_entry[0], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]
                                for u in cutlass.range_constexpr(tb):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    if cutlass.const_expr(u + 1 < tb):
                                        self._fc2_load_k32(
                                            weights, acts, chunk, kstride, b0, b1, two,
                                            nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                        )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales(
                                            row_words, s_tail, Int64(512), g
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )
                    else:
                        if n_full > Int32(0):
                            self._fc2_load_full_scales(
                                scale_entry, col_words,
                                s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                base0_u8, r_local, lane, warp_csf_smem,
                                s_addr, s_stride,
                                a0_0, a0_1, a1_0, a1_1, two, first_tile,
                            )
                            self._fc2_load_k32(
                                weights, acts, chunk, kstride, b0, b1, two, 0,
                                first_tile * Int32(4), w_l2_policy,
                            )

                            for t_off in range(n_full):
                                kt = first_tile + t_off
                                k_block0 = kt * Int32(4)

                                w_list = _tile_row_words(scale_entry[0], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]

                                for u in cutlass.range_constexpr(3):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two,
                                        nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                    )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales(
                                            row_words,
                                            s_addr,
                                            Int64(kt) * Int64(1024) + Int64(512),
                                            g,
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )

                                sa0_3 = _ue8m0_byte_value(col_words[0, 0], 3)
                                sa1_3 = _ue8m0_byte_value(col_words[0, 1], 3)
                                sb0_3 = Float32(0.0)
                                sb1_3 = Float32(0.0)
                                if not cutlass.const_expr(self.one_tile):
                                    if two:
                                        sb0_3 = _ue8m0_byte_value(col_words[1, 0], 3)
                                        sb1_3 = _ue8m0_byte_value(col_words[1, 1], 3)
                                if t_off + Int32(1) < n_full:
                                    nxt_kt = kt + Int32(1)
                                    self._fc2_load_full_scales(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, r_local, lane, warp_csf_smem,
                                        s_addr, s_stride,
                                        a0_0, a0_1, a1_0, a1_1, two, nxt_kt,
                                    )
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        nxt_kt * Int32(4), w_l2_policy,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    if has_tail:
                                        tail_kb0 = Int32(plane.full_k_tiles * 4)
                                        self._fc2_load_tail_scales(
                                            scale_entry, col_words,
                                            s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                            base0_u8, r_local, lane, warp_csf_smem,
                                            s_tail,
                                            a0_0, a0_1, a1_0, a1_1, two,
                                            tail_kb0, plane.tail_k_blocks,
                                        )
                                        self._fc2_load_k32(
                                            weights, acts, chunk, kstride, b0, b1, two, 0,
                                            tail_kb0, w_l2_policy,
                                        )
                                if cutlass.const_expr(self.one_tile):
                                    self._fc2_compute_k32_1n(
                                        acc, weights, acts, row_words, 1, 3, sa0_3, sa1_3
                                    )
                                else:
                                    self._fc2_compute_k32(
                                        acc, weights, acts, row_words, two,
                                        1, 3, sa0_3, sa1_3, sb0_3, sb1_3,
                                    )

                        if cutlass.const_expr(plane.tail_k_blocks > 0):
                            if has_tail:
                                tb = plane.tail_k_blocks
                                k_block0 = Int32(plane.full_k_tiles * 4)
                                if n_full == Int32(0):
                                    self._fc2_load_tail_scales(
                                        scale_entry, col_words,
                                        s_base, csf_vo, expert, rg0, r_chunk0, nr0,
                                        base0_u8, r_local, lane, warp_csf_smem,
                                        s_tail,
                                        a0_0, a0_1, a1_0, a1_1, two, k_block0, tb,
                                    )
                                    self._fc2_load_k32(
                                        weights, acts, chunk, kstride, b0, b1, two, 0,
                                        k_block0, w_l2_policy,
                                    )
                                w_list = _tile_row_words(scale_entry[0], g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]
                                for u in cutlass.range_constexpr(tb):
                                    cur_s = u & 1
                                    nxt_s = cur_s ^ 1
                                    if cutlass.const_expr(u + 1 < tb):
                                        self._fc2_load_k32(
                                            weights, acts, chunk, kstride, b0, b1, two,
                                            nxt_s, k_block0 + Int32(u + 1), w_l2_policy,
                                        )
                                    if cutlass.const_expr(self.nvfp4_k16 and u == 2):
                                        self._fc2_reload_nvfp4_hi_scales(
                                            row_words, s_tail, Int64(512), g
                                        )
                                    sa0 = _ue8m0_byte_value(col_words[0, 0], u)
                                    sa1 = _ue8m0_byte_value(col_words[0, 1], u)
                                    if cutlass.const_expr(self.one_tile):
                                        self._fc2_compute_k32_1n(
                                            acc, weights, acts, row_words, cur_s, u, sa0, sa1
                                        )
                                    else:
                                        sb0 = Float32(0.0)
                                        sb1 = Float32(0.0)
                                        if two:
                                            sb0 = _ue8m0_byte_value(col_words[1, 0], u)
                                            sb1 = _ue8m0_byte_value(col_words[1, 1], u)
                                        self._fc2_compute_k32(
                                            acc, weights, acts, row_words, two,
                                            cur_s, u, sa0, sa1, sb0, sb1,
                                        )

                    if cutlass.const_expr(self.k_split > 1):
                        if cutlass.const_expr(self.one_tile):
                            if half > Int32(0):
                                for m in cutlass.range_constexpr(2):
                                    for e in cutlass.range_constexpr(4):
                                        fold[
                                            (
                                                (
                                                    (half - Int32(1)) * Int32(self.chunks)
                                                    + chunk_id
                                                )
                                                * Int32(8)
                                                + Int32(m * 4 + e)
                                            )
                                            * Int32(32)
                                            + lane
                                        ] = acc[m, e]
                            cute.arch.sync_threads()
                            if half == Int32(0):
                                for part in cutlass.range_constexpr(self.k_split - 1):
                                    for m in cutlass.range_constexpr(2):
                                        for e in cutlass.range_constexpr(4):
                                            acc[m, e] = _fadd_rn(
                                                acc[m, e],
                                                fold[
                                                    (
                                                        (
                                                            Int32(part * self.chunks)
                                                            + chunk_id
                                                        )
                                                        * Int32(8)
                                                        + Int32(m * 4 + e)
                                                    )
                                                    * Int32(32)
                                                    + lane
                                                ],
                                            )
                        else:
                            if half > Int32(0):
                                for m in cutlass.range_constexpr(2):
                                    for e in cutlass.range_constexpr(4):
                                        fold[
                                            (
                                                (
                                                    (half - Int32(1)) * Int32(self.chunks)
                                                    + chunk_id
                                                )
                                                * Int32(8)
                                                + Int32(m * 4 + e)
                                            )
                                            * Int32(32)
                                            + lane
                                        ] = acc[0, m, e]
                            cute.arch.sync_threads()
                            if half == Int32(0):
                                for part in cutlass.range_constexpr(self.k_split - 1):
                                    for m in cutlass.range_constexpr(2):
                                        for e in cutlass.range_constexpr(4):
                                            acc[0, m, e] = _fadd_rn(
                                                acc[0, m, e],
                                                fold[
                                                    (
                                                        (
                                                            Int32(part * self.chunks)
                                                            + chunk_id
                                                        )
                                                        * Int32(8)
                                                        + Int32(m * 4 + e)
                                                    )
                                                    * Int32(32)
                                                    + lane
                                                ],
                                            )
                            if two:
                                cute.arch.sync_threads()
                                if half > Int32(0):
                                    for m in cutlass.range_constexpr(2):
                                        for e in cutlass.range_constexpr(4):
                                            fold[
                                                (
                                                    (
                                                        (half - Int32(1)) * Int32(self.chunks)
                                                        + chunk_id
                                                    )
                                                    * Int32(8)
                                                    + Int32(m * 4 + e)
                                                )
                                                * Int32(32)
                                                + lane
                                            ] = acc[1, m, e]
                                cute.arch.sync_threads()
                                if half == Int32(0):
                                    for part in cutlass.range_constexpr(self.k_split - 1):
                                        for m in cutlass.range_constexpr(2):
                                            for e in cutlass.range_constexpr(4):
                                                acc[1, m, e] = _fadd_rn(
                                                    acc[1, m, e],
                                                    fold[
                                                        (
                                                            (
                                                                Int32(part * self.chunks)
                                                                + chunk_id
                                                            )
                                                            * Int32(8)
                                                            + Int32(m * 4 + e)
                                                        )
                                                        * Int32(32)
                                                        + lane
                                                    ],
                                                )

                    if half == Int32(0):
                        a2 = alpha2[expert.to(Int32)]
                        if cutlass.const_expr(self.one_tile):
                            if cutlass.const_expr(self.w13c_coalesced_store):
                                # Wave 13C: warp-coalesced 128B L2 burst stores for ALL rows 1..8.
                                lane_lo = (lane & Int32(7)) << Int32(2)
                                q_sel = lane >> Int32(3)
                                for r_in8 in cutlass.range_constexpr(8):
                                    if Int32(r_in8) < rows:
                                        src_l = lane_lo | Int32(r_in8 >> 1)
                                        e0 = r_in8 & 1
                                        e1 = 2 + e0
                                        v0 = _shfl_idx_f32(acc[0, e0], src_l)
                                        v1 = _shfl_idx_f32(acc[0, e1], src_l)
                                        v2 = _shfl_idx_f32(acc[1, e0], src_l)
                                        v3 = _shfl_idx_f32(acc[1, e1], src_l)
                                        v_mine = _fmul_rn(
                                            (v0 if q_sel == Int32(0) else v1)
                                            if q_sel < Int32(2)
                                            else (v2 if q_sel == Int32(2) else v3),
                                            a2,
                                        )
                                        orig_route = (
                                            orig_route0
                                            if cutlass.const_expr(
                                                r_in8 == 0 and self.aligned_meta
                                            )
                                            else Int64(meta[m_base + Int64(3 + r_in8)])
                                        )
                                        route_row_off = orig_route * Int64(self.hidden)
                                        if cutlass.const_expr(self.fused_reduce):
                                            _st_global_cg_f32(
                                                out_base
                                                + (route_row_off + Int64(row0 + lane))
                                                * Int64(4),
                                                v_mine,
                                            )
                                        else:
                                            out[route_row_off + Int64(row0 + lane)] = (
                                                v_mine
                                            )
                            elif cutlass.const_expr(self.w12c) and rows == Int32(1):
                                # Wave 12C: warp-coalesced 128B L2 burst store for rows == 1.
                                src_l = (lane & Int32(7)) << Int32(2)
                                q_sel = lane >> Int32(3)
                                v0 = _shfl_idx_f32(acc[0, 0], src_l)
                                v1 = _shfl_idx_f32(acc[0, 2], src_l)
                                v2 = _shfl_idx_f32(acc[1, 0], src_l)
                                v3 = _shfl_idx_f32(acc[1, 2], src_l)
                                v_mine = _fmul_rn(
                                    (v0 if q_sel == Int32(0) else v1)
                                    if q_sel < Int32(2)
                                    else (v2 if q_sel == Int32(2) else v3),
                                    a2,
                                )
                                route_row_off = orig_route0 * Int64(self.hidden)
                                if cutlass.const_expr(self.fused_reduce):
                                    _st_global_cg_f32(
                                        out_base
                                        + (route_row_off + Int64(row0 + lane))
                                        * Int64(4),
                                        v_mine,
                                    )
                                else:
                                    out[route_row_off + Int64(row0 + lane)] = v_mine
                            else:
                                for i in cutlass.range_constexpr(2):
                                    row = Int32(2) * c + Int32(i)
                                    if row < rows:
                                        orig_route = Int64(
                                            meta[m_base + Int64(3) + Int64(row)]
                                        )
                                        route_row_off = orig_route * Int64(self.hidden)
                                        for half_e in cutlass.range_constexpr(2):
                                            e = 2 * half_e + i
                                            for m in cutlass.range_constexpr(2):
                                                col = (
                                                    row0
                                                    + Int32(16 * m + 8 * half_e)
                                                    + g
                                                )
                                                v = _fmul_rn(acc[m, e], a2)
                                                if cutlass.const_expr(self.fused_reduce):
                                                    _st_global_cg_f32(
                                                        out_base
                                                        + (route_row_off + Int64(col))
                                                        * Int64(4),
                                                        v,
                                                    )
                                                else:
                                                    out[
                                                        route_row_off + Int64(col)
                                                    ] = v
                        elif cutlass.const_expr(self.w13c_coalesced_store):
                            lane_lo = (lane & Int32(7)) << Int32(2)
                            q_sel = lane >> Int32(3)
                            for n in cutlass.range_constexpr(2):
                                if Int32(8 * n) < rows:
                                    for r_in8 in cutlass.range_constexpr(8):
                                        row_t = Int32(8 * n + r_in8)
                                        if row_t < rows:
                                            src_l = lane_lo | Int32(r_in8 >> 1)
                                            e0 = r_in8 & 1
                                            e1 = 2 + e0
                                            v0 = _shfl_idx_f32(acc[n, 0, e0], src_l)
                                            v1 = _shfl_idx_f32(acc[n, 0, e1], src_l)
                                            v2 = _shfl_idx_f32(acc[n, 1, e0], src_l)
                                            v3 = _shfl_idx_f32(acc[n, 1, e1], src_l)
                                            v_mine = _fmul_rn(
                                                (v0 if q_sel == Int32(0) else v1)
                                                if q_sel < Int32(2)
                                                else (v2 if q_sel == Int32(2) else v3),
                                                a2,
                                            )
                                            orig_route = (
                                                orig_route0
                                                if cutlass.const_expr(
                                                    n == 0
                                                    and r_in8 == 0
                                                    and self.aligned_meta
                                                )
                                                else Int64(
                                                    meta[
                                                        m_base
                                                        + Int64(3 + 8 * n + r_in8)
                                                    ]
                                                )
                                            )
                                            route_row_off = orig_route * Int64(
                                                self.hidden
                                            )
                                            if cutlass.const_expr(self.fused_reduce):
                                                _st_global_cg_f32(
                                                    out_base
                                                    + (
                                                        route_row_off
                                                        + Int64(row0 + lane)
                                                    )
                                                    * Int64(4),
                                                    v_mine,
                                                )
                                            else:
                                                out[
                                                    route_row_off + Int64(row0 + lane)
                                                ] = v_mine
                        else:
                            for n in cutlass.range_constexpr(2):
                                if Int32(8 * n) < rows:
                                    for i in cutlass.range_constexpr(2):
                                        row = Int32(8 * n) + Int32(2) * c + Int32(i)
                                        if row < rows:
                                            orig_route = Int64(
                                                meta[m_base + Int64(3) + Int64(row)]
                                            )
                                            route_row_off = orig_route * Int64(self.hidden)
                                            for half_e in cutlass.range_constexpr(2):
                                                e = 2 * half_e + i
                                                for m in cutlass.range_constexpr(2):
                                                    col = (
                                                        row0
                                                        + Int32(16 * m + 8 * half_e)
                                                        + g
                                                    )
                                                    v = _fmul_rn(acc[n, m, e], a2)
                                                    if cutlass.const_expr(
                                                        self.fused_reduce
                                                    ):
                                                        _st_global_cg_f32(
                                                            out_base
                                                            + (
                                                                route_row_off
                                                                + Int64(col)
                                                            )
                                                            * Int64(4),
                                                            v,
                                                        )
                                                    else:
                                                        out[
                                                            route_row_off + Int64(col)
                                                        ] = v

            if cutlass.const_expr(self.fused_reduce):
                if cutlass.const_expr(self.w12c):
                    _fence_acq_rel_gpu()
                    cute.arch.sync_threads()
                else:
                    cute.arch.sync_threads()
                    _fence_acq_rel_gpu()
                if tid == Int32(0):
                    prev = _atomic_add_gpu_u32(
                        fc2_flags_base + Int64(block) * Int64(4), Uint32(1)
                    )
                    _st_shared_u32(arrived_smem, prev)
                cute.arch.sync_threads()
                arrived = _ld_shared_u32(arrived_smem)
                if arrived == (active_g - Int32(1)).to(Uint32):
                    _fence_acq_rel_gpu()
                    vh_cta = Int32(self.rows_per_cta // 4)
                    total_v = Int64(num_tokens) * Int64(vh_cta)
                    h64 = Int64(self.hidden)
                    row_bytes = h64 * Int64(4)
                    out_row_bytes = h64 * Int64(2)
                    col0_f32_bytes = Int64(block * Int32(self.rows_per_cta) * Int32(4))
                    col0_out_bytes = Int64(block * Int32(self.rows_per_cta) * Int32(2))
                    idx = Int64(tid)
                    while idx < total_v:
                        if cutlass.const_expr(self.w12c and self.vh_pow2):
                            tok = idx >> Int64(self.vh_shift)
                            vcol = idx & Int64(self.vh_mask)
                        else:
                            tok = idx // Int64(vh_cta)
                            vcol = idx % Int64(vh_cta)
                        c_f32 = col0_f32_bytes + vcol * Int64(16)
                        a0 = Float32(0.0)
                        a1 = Float32(0.0)
                        a2_v = Float32(0.0)
                        a3 = Float32(0.0)
                        base_route = tok * Int64(self.topk)
                        for s in cutlass.range_constexpr(self.topk):
                            r = base_route + Int64(s)
                            if route_valid[r] != Int32(0):
                                wr = topk_weights[r]
                                p0, p1, p2, p3 = _ld_global_cg_v4_f32(
                                    out_base + r * row_bytes + c_f32
                                )
                                a0 = _ffma(p0, wr, a0)
                                a1 = _ffma(p1, wr, a1)
                                a2_v = _ffma(p2, wr, a2_v)
                                a3 = _ffma(p3, wr, a3)
                        if cutlass.const_expr(self.output_dtype == "bfloat16"):
                            pk0 = _pack_bf16x2(a0, a1)
                            pk1 = _pack_bf16x2(a2_v, a3)
                        else:
                            pk0 = _pack_f16x2(a0, a1)
                            pk1 = _pack_f16x2(a2_v, a3)
                        _st_global_v2_u32(
                            final_out_base
                            + tok * out_row_bytes
                            + col0_out_bytes
                            + vcol * Int64(8),
                            pk0,
                            pk1,
                        )
                        idx += Int64(self.threads)


# ---------------------------------------------------------------------------
# 3. Prefill Tiled 2D Grouped GEMM Kernels (BM=64, BN=64, BK=32, 3-stage cp.async)
# ---------------------------------------------------------------------------


class _Sm89PrefillFc1Kernel:
    """Tiled 2D MoE grouped FC1 + fused activation + MXFP8 requantization.

    One 128-thread (4-warp) CTA processes ``(BM=64 routes, 32 up + 32 gate)``
    with a 3-stage ``Sm80CpAsyncPipeline`` over K32 blocks into ~12.6 KiB SMEM.
    For gated activations, uses a ``1M x 4N`` warp layout (each warp owns one
    16-col output tile: warps 0-1 up, warps 2-3 gate) so all 4 warps stay 100%
    active for every ``rows >= 1``, cutting weight dequant 4x and skipping
    empty 8-row tiles CTA-uniformly without divergence. The epilogue reuses the
    dead ``sA`` SMEM (8 KiB gate + 512 B amax) with zero extra SMEM.

    Wave 8B adds lock-free inline destination-3 CSF scale decoding
    (``csf_inline=True``) and a persistent tile-queue cap
    (``persistent_max_ctas > 0``) to reserve SMs for concurrent auxiliary DMA.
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
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.mma = mma
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.csf_inline = bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.blocks_i = self.intermediate // 32
        self.int_scale_stride = _align_up(self.blocks_i, 4)
        self.n_w_chunks = 2 if self.is_gated else 1
        w1_rows = (2 * self.intermediate) if self.is_gated else self.intermediate
        self.plane = _UnpaddedPlane(w1_rows, self.hidden, self.intermediate)
        self.csf = (
            _Sm89CsfPlane(self.num_experts, w1_rows, self.hidden, self.intermediate)
            if self.csf_inline
            else None
        )
        self.meta_cols = 3 + _PREFILL_GROUP_M

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_i)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid = (Int32(self.blocks_i), max_groups, Int32(1))
        self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_ptr.toint()),
            alpha1,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
        ).launch(
            grid=grid,
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_stage(
        self,
        kb_val: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        sW_sc_base: Int32,
        tid: Int32,
        load_r: Int32,
        load_h: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src_row: Int64,
        a_sc_row: Int64,
        w_ch: Int32,
        w_lane: Int32,
        up_chunk: Int64,
        up_kstride: Int64,
        gate_chunk: Int64,
        gate_kstride: Int64,
        up_s_addr: Int64,
        up_s_stride: Int64,
        up_s_tail: Int64,
        gate_s_addr: Int64,
        gate_s_stride: Int64,
        gate_s_tail: Int64,
        w_l2_policy: Uint64,
    ) -> None:
        sa_dst = (
            sA_base
            + (st_idx * Int32(_PREFILL_GROUP_M) + load_r) * Int32(_SA_STRIDE)
            + load_h * Int32(16)
        )
        if load_r < rows:
            _cp_async_cg_16(sa_dst, a_src_row + Int64(kb_val) * Int64(32))
        elif load_r < padded_rows:
            _st_shared_v4_u32(sa_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        if tid < Int32(_PREFILL_GROUP_M):
            sa_sc_dst = sA_sc_base + st_idx * Int32(_PREFILL_GROUP_M) + tid
            if tid < rows:
                _st_shared_u8(sa_sc_dst, _ld_nc_u8(a_sc_row + Int64(kb_val)))
            elif tid < padded_rows:
                _st_shared_u8(sa_sc_dst, Uint32(0))
        if tid < Int32(self.n_w_chunks * 32):
            sw_dst = (
                sW_base
                + (st_idx * Int32(self.n_w_chunks) + w_ch) * Int32(512)
                + w_lane * Int32(16)
            )
            if w_ch == Int32(0):
                if cutlass.const_expr(self.weight_evict_first):
                    cp_async4_shared_global_l2hint(
                        sw_dst, up_chunk + Int64(kb_val) * up_kstride, w_l2_policy
                    )
                else:
                    _cp_async_cg_16(sw_dst, up_chunk + Int64(kb_val) * up_kstride)
                if not cutlass.const_expr(self.csf_inline):
                    _st_shared_u8(
                        sW_sc_base + st_idx * Int32(self.n_w_chunks * 32) + w_lane,
                        _ld_nc_u8(
                            self.plane.scale_byte_from_tile_addrs(
                                up_s_addr, up_s_stride, up_s_tail, kb_val
                            )
                        ),
                    )
            elif cutlass.const_expr(self.is_gated):
                if cutlass.const_expr(self.weight_evict_first):
                    cp_async4_shared_global_l2hint(
                        sw_dst, gate_chunk + Int64(kb_val) * gate_kstride, w_l2_policy
                    )
                else:
                    _cp_async_cg_16(sw_dst, gate_chunk + Int64(kb_val) * gate_kstride)
                if not cutlass.const_expr(self.csf_inline):
                    _st_shared_u8(
                        sW_sc_base
                        + st_idx * Int32(self.n_w_chunks * 32)
                        + Int32(32)
                        + w_lane,
                        _ld_nc_u8(
                            self.plane.scale_byte_from_tile_addrs(
                                gate_s_addr, gate_s_stride, gate_s_tail, kb_val
                            )
                        ),
                    )
        _cp_async_commit_group()

    @cute.jit
    def _run_tile(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        sW_sc_base: Int32,
        s_tok,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            topk = Int32(self.topk)
            if tid < Int32(_PREFILL_GROUP_M):
                safe = tid if tid < rows else Int32(0)
                s_tok[tid] = Int32(meta[m_base + Int64(3) + Int64(safe)]) // topk
            cute.arch.sync_threads()

            plane = self.plane
            row0 = block * Int32(32)
            load_r = tid >> Int32(1)
            load_h = tid & Int32(1)
            load_tok = s_tok[load_r]
            a_src_row = (
                x_base + Int64(load_tok) * Int64(self.hidden) + Int64(load_h * Int32(16))
            )
            a_sc_tok = s_tok[tid & Int32(_PREFILL_GROUP_M - 1)]
            a_sc_row = xs_base + Int64(a_sc_tok) * Int64(plane.k_blocks)

            w_ch = tid >> Int32(5)
            w_lane = tid & Int32(31)
            up_chunk, up_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row0, w_lane
            )
            up_s_addr, up_s_stride, up_s_tail = plane.scale_tile_addrs(
                s_base, expert, 0, row0 + w_lane
            )
            if cutlass.const_expr(self.is_gated):
                gate_chunk, gate_kstride = plane.chunk_base_and_stride(
                    w_base, expert, 1, row0, w_lane
                )
                gate_s_addr, gate_s_stride, gate_s_tail = plane.scale_tile_addrs(
                    s_base, expert, 1, row0 + w_lane
                )
            else:
                gate_chunk, gate_kstride = up_chunk, up_kstride
                gate_s_addr, gate_s_stride, gate_s_tail = (
                    up_s_addr,
                    up_s_stride,
                    up_s_tail,
                )

            k_blocks = plane.k_blocks

            # Prologue: prefetch up to NUM_STAGES - 1 stages.
            prefetch_init = min(_PREFILL_STAGES - 1, k_blocks)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base, sW_sc_base,
                    tid, load_r, load_h, rows, padded_rows, a_src_row, a_sc_row,
                    w_ch, w_lane, up_chunk, up_kstride, gate_chunk, gate_kstride,
                    up_s_addr, up_s_stride, up_s_tail,
                    gate_s_addr, gate_s_stride, gate_s_tail,
                    w_l2_policy,
                )
            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.is_gated):
                acc = cute.make_rmem_tensor((8, 4), Float32)
                acc.fill(0)
                w_ch_warp = warp >> Int32(1)
                w_half_warp = warp & Int32(1)
                w_smem_lane_off = (
                    w_ch_warp * Int32(512)
                    + lane * Int32(16)
                    + w_half_warp * Int32(8)
                )
                sc_w_lane_off = warp * Int32(16) + g
                sw_words = cute.make_rmem_tensor((2,), Uint32)
                sw_words.fill(0)
                rg_csf = row0 // Int32(128)
                r_warp0_csf = (row0 % Int32(128)) + w_half_warp * Int32(16)
                nr_csf = cutlass.min(
                    Int32(128), Int32(self.intermediate) - rg_csf * Int32(128)
                )
                src_e_csf = expert * Int64(2) + Int64(w_ch_warp)
                base_u8_csf = Uint32(0)
                if cutlass.const_expr(self.csf_inline):
                    if lane < Int32(16):
                        base_u8_csf = self.csf.load_base_u8(
                            s_base, src_e_csf, row0 + w_half_warp * Int32(16) + lane
                        )

                for kb in range(k_blocks):
                    cur = kb % Int32(_PREFILL_STAGES)
                    nxt_kb = kb + Int32(_PREFILL_STAGES - 1)
                    if nxt_kb < Int32(k_blocks):
                        self._issue_stage(
                            nxt_kb, nxt_kb % Int32(_PREFILL_STAGES),
                            sA_base, sW_base, sA_sc_base, sW_sc_base,
                            tid, load_r, load_h, rows, padded_rows,
                            a_src_row, a_sc_row,
                            w_ch, w_lane,
                            up_chunk, up_kstride, gate_chunk, gate_kstride,
                            up_s_addr, up_s_stride, up_s_tail,
                            gate_s_addr, gate_s_stride, gate_s_tail,
                            w_l2_policy,
                        )

                    w_pair = _ld_shared_v2_u32(
                        sW_base + cur * Int32(1024) + w_smem_lane_off
                    )
                    a = _relabel_a(w_pair[0], w_pair[1])
                    if cutlass.const_expr(self.csf_inline):
                        if (kb & Int32(3)) == Int32(0):
                            kt_csf = kb >> Int32(2)
                            if kt_csf < Int32(plane.full_k_tiles):
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                                    nr_csf, kt_csf, 4, base_u8_csf, g, lane,
                                    warp_csf_smem,
                                )
                            elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                                    nr_csf, kt_csf, plane.tail_k_blocks, base_u8_csf,
                                    g, lane, warp_csf_smem,
                                )
                        u_b = kb & Int32(3)
                        s_lo = _ue8m0_dyn_byte_value(sw_words[0], u_b)
                        s_hi = _ue8m0_dyn_byte_value(sw_words[1], u_b)
                    else:
                        sc_w_off = sW_sc_base + cur * Int32(64)
                        s_lo = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_w_off + sc_w_lane_off)
                        )
                        s_hi = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_w_off + sc_w_lane_off + Int32(8))
                        )
                    sa_stage = sA_base + cur * Int32(_PREFILL_GROUP_M * _SA_STRIDE)
                    sc_a_off = sA_sc_base + cur * Int32(_PREFILL_GROUP_M)

                    if cutlass.const_expr(self.mma == "f16"):
                        a_f16 = _cvt_a_f16(a)
                        for n in cutlass.range_constexpr(8):
                            if Int32(8 * n) < rows:
                                b_v = _ld_shared_v2_u32(
                                    sa_stage
                                    + (Int32(8 * n) + g) * Int32(_SA_STRIDE)
                                    + c * Int32(8)
                                )
                                sa0 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off + Int32(8 * n) + Int32(2) * c
                                    )
                                )
                                sa1 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off
                                        + Int32(8 * n)
                                        + Int32(2) * c
                                        + Int32(1)
                                    )
                                )
                                _promoted_mma_f16_preconv_1m(
                                    acc,
                                    n,
                                    a_f16,
                                    _cvt_b_f16(b_v[0], b_v[1]),
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )
                    else:
                        for n in cutlass.range_constexpr(8):
                            if Int32(8 * n) < rows:
                                b_v = _ld_shared_v2_u32(
                                    sa_stage
                                    + (Int32(8 * n) + g) * Int32(_SA_STRIDE)
                                    + c * Int32(8)
                                )
                                sa0 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off + Int32(8 * n) + Int32(2) * c
                                    )
                                )
                                sa1 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off
                                        + Int32(8 * n)
                                        + Int32(2) * c
                                        + Int32(1)
                                    )
                                )
                                _promoted_mma_fp8_1m(
                                    acc,
                                    n,
                                    a,
                                    b_v[0],
                                    b_v[1],
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )

                    if nxt_kb < Int32(k_blocks):
                        _cp_async_wait_group(_PREFILL_STAGES - 2)
                        cute.arch.sync_threads()
                    elif kb + Int32(1) < Int32(k_blocks):
                        _cp_async_wait_group(0)
                        cute.arch.sync_threads()

                # Epilogue: reuse dead sA SMEM (9,216 B >= 8,192 B gate + 512 B amax).
                cute.arch.sync_threads()
                a1 = alpha1[expert.to(Int32)]
                if warp >= Int32(2):
                    hw = warp - Int32(2)
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            for e in cutlass.range_constexpr(4):
                                g_off = (
                                    (hw * Int32(8) + Int32(n)) * Int32(4) + Int32(e)
                                ) * Int32(32) + lane
                                _st_shared_f32(
                                    sA_base + g_off * Int32(4),
                                    _fmul_rn(acc[n, e], a1),
                                )
                cute.arch.sync_threads()
                s_amax_base = sA_base + Int32(8192)
                if warp < Int32(2):
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            for e in cutlass.range_constexpr(4):
                                row = Int32(8 * n) + Int32(2) * c + Int32(e % 2)
                                val = Float32(0.0)
                                if row < rows:
                                    g_off = (
                                        (warp * Int32(8) + Int32(n)) * Int32(4)
                                        + Int32(e)
                                    ) * Int32(32) + lane
                                    gv = _ld_shared_f32(sA_base + g_off * Int32(4))
                                    uv = _fmul_rn(acc[n, e], a1)
                                    act_f32 = _apply_activation_scalar(
                                        gv,
                                        uv,
                                        activation=self.activation,
                                        swiglu_limit=self.swiglu_limit,
                                        swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                        fast_math=self.fast_math,
                                    )
                                    val = act_f32.to(BFloat16).to(Float32)
                                acc[n, e] = val
                            for i in cutlass.range_constexpr(2):
                                amax = fmax_f32(
                                    fabs_f32(acc[n, i]), fabs_f32(acc[n, 2 + i])
                                )
                                for mask in (4, 8, 16):
                                    amax = fmax_f32(
                                        amax, _shfl_xor_f32(amax, mask)
                                    )
                                row = Int32(8 * n) + Int32(2) * c + Int32(i)
                                if g == Int32(0) and row < rows:
                                    _st_shared_f32(
                                        s_amax_base
                                        + (row * Int32(2) + warp) * Int32(4),
                                        amax,
                                    )
                cute.arch.sync_threads()
                if warp < Int32(2):
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            for i in cutlass.range_constexpr(2):
                                row = Int32(8 * n) + Int32(2) * c + Int32(i)
                                if row < rows:
                                    a0_m = _ld_shared_f32(
                                        s_amax_base + (row * Int32(2)) * Int32(4)
                                    )
                                    a1_m = _ld_shared_f32(
                                        s_amax_base
                                        + (row * Int32(2) + Int32(1)) * Int32(4)
                                    )
                                    amax = fmax_f32(a0_m, a1_m)
                                    byte = Uint32(0)
                                    inverse = Float32(0.0)
                                    if amax > Float32(0.0):
                                        _, byte = pow2_ceil_ue8m0(
                                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                        )
                                        inverse = ue8m0_to_output_scale(byte)
                                    route = route_base + Int64(row)
                                    out = (
                                        int_fp8_base
                                        + route * Int64(self.intermediate)
                                        + Int64(block * Int32(32))
                                        + Int64(warp * Int32(16))
                                        + Int64(g)
                                    )
                                    for half in cutlass.range_constexpr(2):
                                        _st_u8(
                                            out + Int64(8 * half),
                                            cvt_f32_to_e4m3(
                                                acc[n, 2 * half + i] * inverse
                                            ),
                                        )
                                    if warp == Int32(0) and g == Int32(0):
                                        _st_u8(
                                            int_scale_base
                                            + route * Int64(self.int_scale_stride)
                                            + Int64(block),
                                            byte,
                                        )
            else:
                # Non-gated fallback (relu2): 2 m-tiles, 4M x 1N warp layout.
                n_m_tiles = 2
                acc = cute.make_rmem_tensor((2, n_m_tiles, 4), Float32)
                acc.fill(0)
                warp_r0 = warp * Int32(16)
                warp_live = warp_r0 < rows
                warp_two = (warp_r0 + Int32(8)) < rows
                row_words = cute.make_rmem_tensor((4,), Uint32)
                row_words.fill(0)
                r_local_csf = c * Int32(8) + g
                rg_csf = row0 // Int32(128)
                r_chunk0_csf = row0 % Int32(128)
                nr_csf = cutlass.min(
                    Int32(128), Int32(self.intermediate) - rg_csf * Int32(128)
                )
                base_u8_csf = (
                    self.csf.load_base_u8(s_base, expert, row0 + r_local_csf)
                    if cutlass.const_expr(self.csf_inline)
                    else Uint32(0)
                )

                for kb in range(k_blocks):
                    cur = kb % Int32(_PREFILL_STAGES)
                    nxt_kb = kb + Int32(_PREFILL_STAGES - 1)
                    if nxt_kb < Int32(k_blocks):
                        self._issue_stage(
                            nxt_kb, nxt_kb % Int32(_PREFILL_STAGES),
                            sA_base, sW_base, sA_sc_base, sW_sc_base,
                            tid, load_r, load_h, rows, padded_rows,
                            a_src_row, a_sc_row,
                            w_ch, w_lane,
                            up_chunk, up_kstride, gate_chunk, gate_kstride,
                            up_s_addr, up_s_stride, up_s_tail,
                            gate_s_addr, gate_s_stride, gate_s_tail,
                            w_l2_policy,
                        )
                    if warp_live:
                        if cutlass.const_expr(self.csf_inline):
                            if (kb & Int32(3)) == Int32(0):
                                kt_csf = kb >> Int32(2)
                                if kt_csf < Int32(plane.full_k_tiles):
                                    sc_entry = self.csf.decode_warp_chunk32(
                                        s_base, csf_vo, expert, rg_csf, r_chunk0_csf,
                                        nr_csf, kt_csf, 4, base_u8_csf, r_local_csf,
                                        lane, warp_csf_smem,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    sc_entry = self.csf.decode_warp_chunk32(
                                        s_base, csf_vo, expert, rg_csf, r_chunk0_csf,
                                        nr_csf, kt_csf, plane.tail_k_blocks,
                                        base_u8_csf, r_local_csf, lane, warp_csf_smem,
                                    )
                                else:
                                    sc_entry = Uint32(0)
                                w_list = _tile_row_words(sc_entry, g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]
                        u_b = kb & Int32(3)
                        w_up = _ld_shared_v4_u32(
                            sW_base
                            + cur * Int32(self.n_w_chunks * 512)
                            + lane * Int32(16)
                        )
                        w_pairs = (
                            (w_up[0], w_up[1]),
                            (w_up[2], w_up[3]),
                        )
                        sc_w_off = sW_sc_base + cur * Int32(self.n_w_chunks * 32)
                        sa_stage = sA_base + cur * Int32(
                            _PREFILL_GROUP_M * _SA_STRIDE
                        )
                        sc_a_off = sA_sc_base + cur * Int32(_PREFILL_GROUP_M) + warp_r0
                        b_lo = _ld_shared_v2_u32(
                            sa_stage
                            + (warp_r0 + g) * Int32(_SA_STRIDE)
                            + c * Int32(8)
                        )
                        sa0 = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_a_off + Int32(2) * c)
                        )
                        sa1 = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_a_off + Int32(2) * c + Int32(1))
                        )
                        b_hi_0 = Uint32(0)
                        b_hi_1 = Uint32(0)
                        sb0 = Float32(0.0)
                        sb1 = Float32(0.0)
                        if warp_two:
                            b_hi = _ld_shared_v2_u32(
                                sa_stage
                                + (warp_r0 + Int32(8) + g) * Int32(_SA_STRIDE)
                                + c * Int32(8)
                            )
                            b_hi_0 = b_hi[0]
                            b_hi_1 = b_hi[1]
                            sb0 = _ue8m0_u8_to_f32(
                                _ld_shared_u8(sc_a_off + Int32(8) + Int32(2) * c)
                            )
                            sb1 = _ue8m0_u8_to_f32(
                                _ld_shared_u8(sc_a_off + Int32(9) + Int32(2) * c)
                            )
                        if cutlass.const_expr(self.mma == "f16"):
                            b0_f16 = _cvt_b_f16(b_lo[0], b_lo[1])
                            b1_0l = Uint32(0)
                            b1_0h = Uint32(0)
                            b1_1l = Uint32(0)
                            b1_1h = Uint32(0)
                            if warp_two:
                                b1_0l, b1_0h, b1_1l, b1_1h = _cvt_b_f16(
                                    b_hi_0, b_hi_1
                                )
                            b1_f16 = (b1_0l, b1_0h, b1_1l, b1_1h)
                            for m in cutlass.range_constexpr(n_m_tiles):
                                a = _relabel_a(w_pairs[m][0], w_pairs[m][1])
                                a_f16 = _cvt_a_f16(a)
                                if cutlass.const_expr(self.csf_inline):
                                    s_lo = _ue8m0_dyn_byte_value(row_words[2 * m], u_b)
                                    s_hi = _ue8m0_dyn_byte_value(
                                        row_words[2 * m + 1], u_b
                                    )
                                else:
                                    s_lo = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m) + g)
                                    )
                                    s_hi = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m + 8) + g)
                                    )
                                _promoted_mma_f16_preconv(
                                    acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1
                                )
                                if warp_two:
                                    _promoted_mma_f16_preconv(
                                        acc,
                                        1,
                                        m,
                                        a_f16,
                                        b1_f16,
                                        s_lo,
                                        s_hi,
                                        sb0,
                                        sb1,
                                    )
                        else:
                            for m in cutlass.range_constexpr(n_m_tiles):
                                a = _relabel_a(w_pairs[m][0], w_pairs[m][1])
                                if cutlass.const_expr(self.csf_inline):
                                    s_lo = _ue8m0_dyn_byte_value(row_words[2 * m], u_b)
                                    s_hi = _ue8m0_dyn_byte_value(
                                        row_words[2 * m + 1], u_b
                                    )
                                else:
                                    s_lo = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m) + g)
                                    )
                                    s_hi = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m + 8) + g)
                                    )
                                _promoted_mma_fp8(
                                    acc,
                                    0,
                                    m,
                                    a,
                                    b_lo[0],
                                    b_lo[1],
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )
                                if warp_two:
                                    _promoted_mma_fp8(
                                        acc,
                                        1,
                                        m,
                                        a,
                                        b_hi_0,
                                        b_hi_1,
                                        s_lo,
                                        s_hi,
                                        sb0,
                                        sb1,
                                    )

                    if nxt_kb < Int32(k_blocks):
                        _cp_async_wait_group(_PREFILL_STAGES - 2)
                        cute.arch.sync_threads()
                    elif kb + Int32(1) < Int32(k_blocks):
                        _cp_async_wait_group(0)
                        cute.arch.sync_threads()

                if warp_live:
                    a1 = alpha1[expert.to(Int32)]
                    for n in cutlass.range_constexpr(2):
                        if warp_r0 + Int32(8 * n) < rows:
                            h = cute.make_rmem_tensor((2, 4), Float32)
                            for mm in cutlass.range_constexpr(2):
                                for e in cutlass.range_constexpr(4):
                                    row = (
                                        warp_r0
                                        + Int32(8 * n)
                                        + Int32(2) * c
                                        + Int32(e % 2)
                                    )
                                    val = Float32(0.0)
                                    if row < rows:
                                        uv = _fmul_rn(acc[n, mm, e], a1)
                                        act_f32 = _apply_activation_scalar(
                                            uv,
                                            uv,
                                            activation=self.activation,
                                            swiglu_limit=self.swiglu_limit,
                                            swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                            fast_math=self.fast_math,
                                        )
                                        val = act_f32.to(BFloat16).to(Float32)
                                    h[mm, e] = val
                            for i in cutlass.range_constexpr(2):
                                amax = fmax_f32(
                                    fmax_f32(
                                        fabs_f32(h[0, i]), fabs_f32(h[0, 2 + i])
                                    ),
                                    fmax_f32(
                                        fabs_f32(h[1, i]), fabs_f32(h[1, 2 + i])
                                    ),
                                )
                                for mask in (4, 8, 16):
                                    amax = fmax_f32(
                                        amax, _shfl_xor_f32(amax, mask)
                                    )
                                row = warp_r0 + Int32(8 * n) + Int32(2) * c + Int32(i)
                                if row < rows:
                                    byte = Uint32(0)
                                    inverse = Float32(0.0)
                                    if amax > Float32(0.0):
                                        _, byte = pow2_ceil_ue8m0(
                                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                        )
                                        inverse = ue8m0_to_output_scale(byte)
                                    route = route_base + Int64(row)
                                    out = (
                                        int_fp8_base
                                        + route * Int64(self.intermediate)
                                        + Int64(block * Int32(32))
                                        + Int64(g)
                                    )
                                    for mm in cutlass.range_constexpr(2):
                                        for half in cutlass.range_constexpr(2):
                                            _st_u8(
                                                out + Int64(16 * mm + 8 * half),
                                                cvt_f32_to_e4m3(
                                                    h[mm, 2 * half + i] * inverse
                                                ),
                                            )
                                    if g == Int32(0):
                                        _st_u8(
                                            int_scale_base
                                            + route * Int64(self.int_scale_stride)
                                            + Int64(block),
                                            byte,
                                        )

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g = lane // Int32(4)
        c = lane % Int32(4)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(
            Uint8,
            cute.make_layout((_PREFILL_STAGES * _PREFILL_GROUP_M * _SA_STRIDE,)),
            byte_alignment=16,
        )
        n_w_chunks = 2 if self.is_gated else 1
        sW = smem.allocate_tensor(
            Uint8,
            cute.make_layout((_PREFILL_STAGES * n_w_chunks * 512,)),
            byte_alignment=16,
        )
        sA_sc = smem.allocate_tensor(
            Uint8,
            cute.make_layout((_PREFILL_STAGES * _PREFILL_GROUP_M,)),
            byte_alignment=16,
        )
        sW_sc_base = Int32(0)
        warp_csf_smem = Int32(0)
        if cutlass.const_expr(self.csf_inline):
            per_warp_csf = 64 if self.is_gated else 128
            s_csf = smem.allocate_tensor(
                Uint8, cute.make_layout((4 * per_warp_csf,)), byte_alignment=16
            )
            warp_csf_smem = s_csf.iterator.toint().to(Int32) + warp * Int32(
                per_warp_csf
            )
        else:
            sW_sc = smem.allocate_tensor(
                Uint8,
                cute.make_layout((_PREFILL_STAGES * n_w_chunks * 32,)),
                byte_alignment=16,
            )
            sW_sc_base = sW_sc.iterator.toint().to(Int32)
        s_tok = smem.allocate_tensor(
            Int32, cute.make_layout((_PREFILL_GROUP_M,)), byte_alignment=16
        )
        s_tile_base = Int32(0)
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            s_tile = smem.allocate_tensor(
                Uint32, cute.make_layout((4,)), byte_alignment=16
            )
            s_tile_base = s_tile.iterator.toint().to(Int32)
        sA_base = sA.iterator.toint().to(Int32)
        sW_base = sW.iterator.toint().to(Int32)
        sA_sc_base = sA_sc.iterator.toint().to(Int32)
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            total_tiles = active_g * Int32(self.blocks_i)
            if tid == Int32(0):
                _st_shared_u32(
                    s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
            while tile_idx < total_tiles:
                group = tile_idx // Int32(self.blocks_i)
                block = tile_idx % Int32(self.blocks_i)
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    sA_base, sW_base, sA_sc_base, sW_sc_base, s_tok,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    sA_base, sW_base, sA_sc_base, sW_sc_base, s_tok,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )


class _Sm89PrefillFc2Kernel:
    """Tiled 2D MoE grouped FC2 (BM=64, BN=64, BK=32, 3-stage cp.async).

    Output modes:
      - ``scatter_mode="atomic_f32"``: multiplies by ``topk_weights[orig_route]``
        and atomically adds into FP32 ``out[token, h]`` (compact scratch for 8K prefill).
      - ``scatter_mode="route_bf16"`` / ``"route_fp16"``: writes per-route output
        ``out[orig_route, h]`` in BF16/FP16 for deterministic reduction or
        ``output_layout == "routes"``.

    Wave 8B adds lock-free inline destination-3 CSF scale decoding
    (``csf_inline=True``) and a persistent tile-queue cap
    (``persistent_max_ctas > 0``) reserving SMs for auxiliary DMA streams.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        mma: str,
        scatter_mode: str,
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.mma = mma
        self.scatter_mode = str(scatter_mode)
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.csf_inline = bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.plane = _UnpaddedPlane(self.hidden, self.intermediate, self.hidden)
        self.csf = (
            _Sm89CsfPlane(self.num_experts, self.hidden, self.intermediate, self.hidden)
            if self.csf_inline
            else None
        )
        self.int_scale_stride = _align_up(self.plane.k_blocks, 4)
        self.rows_per_cta = 64 if self.hidden % 64 == 0 else 32
        self.n_w_chunks = self.rows_per_cta // 32
        self.blocks_h = self.hidden // self.rows_per_cta
        self.meta_cols = 3 + _PREFILL_GROUP_M

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        weights = cute.make_tensor(
            weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        out = cute.make_tensor(out_ptr, cute.make_layout((Int64(1) << Int64(34),)))
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_h)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid = (Int32(self.blocks_h), max_groups, Int32(1))
        self.kernel(
            Int64(w2_ptr.toint()),
            Int64(s2_ptr.toint()),
            alpha2,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            weights,
            out,
            Int64(out_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
        ).launch(
            grid=grid,
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_stage(
        self,
        kb_val: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        sW_sc_base: Int32,
        tid: Int32,
        load_r: Int32,
        load_h: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src_row: Int64,
        a_sc_row: Int64,
        w_ch: Int32,
        w_lane: Int32,
        c0_chunk: Int64,
        c0_kstride: Int64,
        c1_chunk: Int64,
        c1_kstride: Int64,
        c0_s_addr: Int64,
        c0_s_stride: Int64,
        c0_s_tail: Int64,
        c1_s_addr: Int64,
        c1_s_stride: Int64,
        c1_s_tail: Int64,
        w_l2_policy: Uint64,
    ) -> None:
        sa_dst = (
            sA_base
            + (st_idx * Int32(_PREFILL_GROUP_M) + load_r) * Int32(_SA_STRIDE)
            + load_h * Int32(16)
        )
        if load_r < rows:
            _cp_async_cg_16(sa_dst, a_src_row + Int64(kb_val) * Int64(32))
        elif load_r < padded_rows:
            _st_shared_v4_u32(sa_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        if tid < Int32(_PREFILL_GROUP_M):
            sa_sc_dst = sA_sc_base + st_idx * Int32(_PREFILL_GROUP_M) + tid
            if tid < rows:
                _st_shared_u8(sa_sc_dst, _ld_nc_u8(a_sc_row + Int64(kb_val)))
            elif tid < padded_rows:
                _st_shared_u8(sa_sc_dst, Uint32(0))
        if tid < Int32(self.n_w_chunks * 32):
            sw_dst = (
                sW_base
                + (st_idx * Int32(self.n_w_chunks) + w_ch) * Int32(512)
                + w_lane * Int32(16)
            )
            if w_ch == Int32(0):
                if cutlass.const_expr(self.weight_evict_first):
                    cp_async4_shared_global_l2hint(
                        sw_dst, c0_chunk + Int64(kb_val) * c0_kstride, w_l2_policy
                    )
                else:
                    _cp_async_cg_16(sw_dst, c0_chunk + Int64(kb_val) * c0_kstride)
                if not cutlass.const_expr(self.csf_inline):
                    _st_shared_u8(
                        sW_sc_base + st_idx * Int32(self.n_w_chunks * 32) + w_lane,
                        _ld_nc_u8(
                            self.plane.scale_byte_from_tile_addrs(
                                c0_s_addr, c0_s_stride, c0_s_tail, kb_val
                            )
                        ),
                    )
            elif cutlass.const_expr(self.n_w_chunks == 2):
                if cutlass.const_expr(self.weight_evict_first):
                    cp_async4_shared_global_l2hint(
                        sw_dst, c1_chunk + Int64(kb_val) * c1_kstride, w_l2_policy
                    )
                else:
                    _cp_async_cg_16(sw_dst, c1_chunk + Int64(kb_val) * c1_kstride)
                if not cutlass.const_expr(self.csf_inline):
                    _st_shared_u8(
                        sW_sc_base
                        + st_idx * Int32(self.n_w_chunks * 32)
                        + Int32(32)
                        + w_lane,
                        _ld_nc_u8(
                            self.plane.scale_byte_from_tile_addrs(
                                c1_s_addr, c1_s_stride, c1_s_tail, kb_val
                            )
                        ),
                    )
        _cp_async_commit_group()

    @cute.jit
    def _run_tile(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out: cute.Tensor,
        out_base: Int64,
        meta: cute.Tensor,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        sW_sc_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            plane = self.plane
            row0 = block * Int32(self.rows_per_cta)
            load_r = tid >> Int32(1)
            load_h = tid & Int32(1)
            a_src_row = (
                int_fp8_base
                + (route_base + Int64(load_r)) * Int64(self.intermediate)
                + Int64(load_h * Int32(16))
            )
            a_sc_row = (
                int_scale_base
                + (route_base + Int64(tid)) * Int64(self.int_scale_stride)
            )

            w_ch = tid >> Int32(5)
            w_lane = tid & Int32(31)
            c0_chunk, c0_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row0, w_lane
            )
            c0_s_addr, c0_s_stride, c0_s_tail = plane.scale_tile_addrs(
                s_base, expert, 0, row0 + w_lane
            )
            if cutlass.const_expr(self.n_w_chunks == 2):
                c1_chunk, c1_kstride = plane.chunk_base_and_stride(
                    w_base, expert, 0, row0 + Int32(32), w_lane
                )
                c1_s_addr, c1_s_stride, c1_s_tail = plane.scale_tile_addrs(
                    s_base, expert, 0, row0 + Int32(32) + w_lane
                )
            else:
                c1_chunk, c1_kstride = c0_chunk, c0_kstride
                c1_s_addr, c1_s_stride, c1_s_tail = (
                    c0_s_addr,
                    c0_s_stride,
                    c0_s_tail,
                )

            k_blocks = plane.k_blocks
            prefetch_init = min(_PREFILL_STAGES - 1, k_blocks)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base, sW_sc_base,
                    tid, load_r, load_h, rows, padded_rows, a_src_row, a_sc_row,
                    w_ch, w_lane, c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                    c0_s_addr, c0_s_stride, c0_s_tail,
                    c1_s_addr, c1_s_stride, c1_s_tail,
                    w_l2_policy,
                )
            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            if cutlass.const_expr(self.n_w_chunks == 2):
                acc = cute.make_rmem_tensor((8, 4), Float32)
                acc.fill(0)
                w_ch_warp = warp >> Int32(1)
                w_half_warp = warp & Int32(1)
                w_smem_lane_off = (
                    w_ch_warp * Int32(512)
                    + lane * Int32(16)
                    + w_half_warp * Int32(8)
                )
                sc_w_lane_off = warp * Int32(16) + g
                sw_words = cute.make_rmem_tensor((2,), Uint32)
                sw_words.fill(0)
                rg_csf = row0 // Int32(128)
                r_warp0_csf = (row0 % Int32(128)) + warp * Int32(16)
                nr_csf = cutlass.min(
                    Int32(128), Int32(self.hidden) - rg_csf * Int32(128)
                )
                base_u8_csf = Uint32(0)
                if cutlass.const_expr(self.csf_inline):
                    if lane < Int32(16):
                        base_u8_csf = self.csf.load_base_u8(
                            s_base, expert, row0 + warp * Int32(16) + lane
                        )

                for kb in range(k_blocks):
                    cur = kb % Int32(_PREFILL_STAGES)
                    nxt_kb = kb + Int32(_PREFILL_STAGES - 1)
                    if nxt_kb < Int32(k_blocks):
                        self._issue_stage(
                            nxt_kb, nxt_kb % Int32(_PREFILL_STAGES),
                            sA_base, sW_base, sA_sc_base, sW_sc_base,
                            tid, load_r, load_h, rows, padded_rows,
                            a_src_row, a_sc_row,
                            w_ch, w_lane,
                            c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                            c0_s_addr, c0_s_stride, c0_s_tail,
                            c1_s_addr, c1_s_stride, c1_s_tail,
                            w_l2_policy,
                        )

                    w_pair = _ld_shared_v2_u32(
                        sW_base + cur * Int32(1024) + w_smem_lane_off
                    )
                    a = _relabel_a(w_pair[0], w_pair[1])
                    if cutlass.const_expr(self.csf_inline):
                        if (kb & Int32(3)) == Int32(0):
                            kt_csf = kb >> Int32(2)
                            if kt_csf < Int32(plane.full_k_tiles):
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, expert, rg_csf, r_warp0_csf,
                                    nr_csf, kt_csf, 4, base_u8_csf, g, lane,
                                    warp_csf_smem,
                                )
                            elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, expert, rg_csf, r_warp0_csf,
                                    nr_csf, kt_csf, plane.tail_k_blocks, base_u8_csf,
                                    g, lane, warp_csf_smem,
                                )
                        u_b = kb & Int32(3)
                        s_lo = _ue8m0_dyn_byte_value(sw_words[0], u_b)
                        s_hi = _ue8m0_dyn_byte_value(sw_words[1], u_b)
                    else:
                        sc_w_off = sW_sc_base + cur * Int32(64)
                        s_lo = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_w_off + sc_w_lane_off)
                        )
                        s_hi = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_w_off + sc_w_lane_off + Int32(8))
                        )
                    sa_stage = sA_base + cur * Int32(_PREFILL_GROUP_M * _SA_STRIDE)
                    sc_a_off = sA_sc_base + cur * Int32(_PREFILL_GROUP_M)

                    if cutlass.const_expr(self.mma == "f16"):
                        a_f16 = _cvt_a_f16(a)
                        for n in cutlass.range_constexpr(8):
                            if Int32(8 * n) < rows:
                                b_v = _ld_shared_v2_u32(
                                    sa_stage
                                    + (Int32(8 * n) + g) * Int32(_SA_STRIDE)
                                    + c * Int32(8)
                                )
                                sa0 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off + Int32(8 * n) + Int32(2) * c
                                    )
                                )
                                sa1 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off
                                        + Int32(8 * n)
                                        + Int32(2) * c
                                        + Int32(1)
                                    )
                                )
                                _promoted_mma_f16_preconv_1m(
                                    acc,
                                    n,
                                    a_f16,
                                    _cvt_b_f16(b_v[0], b_v[1]),
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )
                    else:
                        for n in cutlass.range_constexpr(8):
                            if Int32(8 * n) < rows:
                                b_v = _ld_shared_v2_u32(
                                    sa_stage
                                    + (Int32(8 * n) + g) * Int32(_SA_STRIDE)
                                    + c * Int32(8)
                                )
                                sa0 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off + Int32(8 * n) + Int32(2) * c
                                    )
                                )
                                sa1 = _ue8m0_u8_to_f32(
                                    _ld_shared_u8(
                                        sc_a_off
                                        + Int32(8 * n)
                                        + Int32(2) * c
                                        + Int32(1)
                                    )
                                )
                                _promoted_mma_fp8_1m(
                                    acc,
                                    n,
                                    a,
                                    b_v[0],
                                    b_v[1],
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )

                    if nxt_kb < Int32(k_blocks):
                        _cp_async_wait_group(_PREFILL_STAGES - 2)
                        cute.arch.sync_threads()
                    elif kb + Int32(1) < Int32(k_blocks):
                        _cp_async_wait_group(0)
                        cute.arch.sync_threads()

                a2 = alpha2[expert.to(Int32)]
                topk_i = Int32(self.topk)
                col_lo = row0 + warp * Int32(16) + g
                for n in cutlass.range_constexpr(8):
                    if Int32(8 * n) < rows:
                        for i in cutlass.range_constexpr(2):
                            row = Int32(8 * n) + Int32(2) * c + Int32(i)
                            if row < rows:
                                orig_route_i32 = Int32(
                                    meta[m_base + Int64(3) + Int64(row)]
                                )
                                orig_route = Int64(orig_route_i32)
                                if cutlass.const_expr(
                                    self.scatter_mode == "atomic_f32"
                                ):
                                    rw = topk_weights[orig_route]
                                    scale = _fmul_rn(a2, rw)
                                    tok = Int64(orig_route_i32 // topk_i)
                                    tok_base = out_base + tok * Int64(
                                        self.hidden * 4
                                    )
                                    for half_e in cutlass.range_constexpr(2):
                                        e = 2 * half_e + i
                                        col = col_lo + Int32(8 * half_e)
                                        addr = tok_base + Int64(col) * Int64(4)
                                        _atomic_add_f32_global(
                                            addr, _fmul_rn(acc[n, e], scale)
                                        )
                                else:
                                    route_row_off = orig_route * Int64(self.hidden)
                                    for half_e in cutlass.range_constexpr(2):
                                        e = 2 * half_e + i
                                        col = col_lo + Int32(8 * half_e)
                                        val = _fmul_rn(acc[n, e], a2)
                                        idx = route_row_off + Int64(col)
                                        if cutlass.const_expr(
                                            self.scatter_mode == "route_bf16"
                                        ):
                                            out[idx] = val.to(BFloat16)
                                        else:
                                            out[idx] = val.to(Float16)
            else:
                # Single 32-row chunk fallback (hidden % 64 != 0).
                n_m_tiles = 2
                acc = cute.make_rmem_tensor((2, n_m_tiles, 4), Float32)
                acc.fill(0)
                warp_r0 = warp * Int32(16)
                warp_live = warp_r0 < rows
                warp_two = (warp_r0 + Int32(8)) < rows
                row_words = cute.make_rmem_tensor((4,), Uint32)
                row_words.fill(0)
                r_local_csf = c * Int32(8) + g
                rg_csf = row0 // Int32(128)
                r_chunk0_csf = row0 % Int32(128)
                nr_csf = cutlass.min(
                    Int32(128), Int32(self.hidden) - rg_csf * Int32(128)
                )
                base_u8_csf = (
                    self.csf.load_base_u8(s_base, expert, row0 + r_local_csf)
                    if cutlass.const_expr(self.csf_inline)
                    else Uint32(0)
                )

                for kb in range(k_blocks):
                    cur = kb % Int32(_PREFILL_STAGES)
                    nxt_kb = kb + Int32(_PREFILL_STAGES - 1)
                    if nxt_kb < Int32(k_blocks):
                        self._issue_stage(
                            nxt_kb, nxt_kb % Int32(_PREFILL_STAGES),
                            sA_base, sW_base, sA_sc_base, sW_sc_base,
                            tid, load_r, load_h, rows, padded_rows,
                            a_src_row, a_sc_row,
                            w_ch, w_lane,
                            c0_chunk, c0_kstride, c1_chunk, c1_kstride,
                            c0_s_addr, c0_s_stride, c0_s_tail,
                            c1_s_addr, c1_s_stride, c1_s_tail,
                            w_l2_policy,
                        )
                    if warp_live:
                        if cutlass.const_expr(self.csf_inline):
                            if (kb & Int32(3)) == Int32(0):
                                kt_csf = kb >> Int32(2)
                                if kt_csf < Int32(plane.full_k_tiles):
                                    sc_entry = self.csf.decode_warp_chunk32(
                                        s_base, csf_vo, expert, rg_csf, r_chunk0_csf,
                                        nr_csf, kt_csf, 4, base_u8_csf, r_local_csf,
                                        lane, warp_csf_smem,
                                    )
                                elif cutlass.const_expr(plane.tail_k_blocks > 0):
                                    sc_entry = self.csf.decode_warp_chunk32(
                                        s_base, csf_vo, expert, rg_csf, r_chunk0_csf,
                                        nr_csf, kt_csf, plane.tail_k_blocks,
                                        base_u8_csf, r_local_csf, lane, warp_csf_smem,
                                    )
                                else:
                                    sc_entry = Uint32(0)
                                w_list = _tile_row_words(sc_entry, g)
                                for q in cutlass.range_constexpr(4):
                                    row_words[q] = w_list[q]
                        u_b = kb & Int32(3)
                        w0 = _ld_shared_v4_u32(
                            sW_base
                            + cur * Int32(self.n_w_chunks * 512)
                            + lane * Int32(16)
                        )
                        w_pairs = (
                            (w0[0], w0[1]),
                            (w0[2], w0[3]),
                        )
                        sc_w_off = sW_sc_base + cur * Int32(self.n_w_chunks * 32)
                        sa_stage = sA_base + cur * Int32(
                            _PREFILL_GROUP_M * _SA_STRIDE
                        )
                        sc_a_off = sA_sc_base + cur * Int32(_PREFILL_GROUP_M) + warp_r0
                        b_lo = _ld_shared_v2_u32(
                            sa_stage
                            + (warp_r0 + g) * Int32(_SA_STRIDE)
                            + c * Int32(8)
                        )
                        sa0 = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_a_off + Int32(2) * c)
                        )
                        sa1 = _ue8m0_u8_to_f32(
                            _ld_shared_u8(sc_a_off + Int32(2) * c + Int32(1))
                        )
                        b_hi_0 = Uint32(0)
                        b_hi_1 = Uint32(0)
                        sb0 = Float32(0.0)
                        sb1 = Float32(0.0)
                        if warp_two:
                            b_hi = _ld_shared_v2_u32(
                                sa_stage
                                + (warp_r0 + Int32(8) + g) * Int32(_SA_STRIDE)
                                + c * Int32(8)
                            )
                            b_hi_0 = b_hi[0]
                            b_hi_1 = b_hi[1]
                            sb0 = _ue8m0_u8_to_f32(
                                _ld_shared_u8(sc_a_off + Int32(8) + Int32(2) * c)
                            )
                            sb1 = _ue8m0_u8_to_f32(
                                _ld_shared_u8(sc_a_off + Int32(9) + Int32(2) * c)
                            )
                        if cutlass.const_expr(self.mma == "f16"):
                            b0_f16 = _cvt_b_f16(b_lo[0], b_lo[1])
                            b1_0l = Uint32(0)
                            b1_0h = Uint32(0)
                            b1_1l = Uint32(0)
                            b1_1h = Uint32(0)
                            if warp_two:
                                b1_0l, b1_0h, b1_1l, b1_1h = _cvt_b_f16(
                                    b_hi_0, b_hi_1
                                )
                            b1_f16 = (b1_0l, b1_0h, b1_1l, b1_1h)
                            for m in cutlass.range_constexpr(n_m_tiles):
                                a = _relabel_a(w_pairs[m][0], w_pairs[m][1])
                                a_f16 = _cvt_a_f16(a)
                                if cutlass.const_expr(self.csf_inline):
                                    s_lo = _ue8m0_dyn_byte_value(row_words[2 * m], u_b)
                                    s_hi = _ue8m0_dyn_byte_value(
                                        row_words[2 * m + 1], u_b
                                    )
                                else:
                                    s_lo = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m) + g)
                                    )
                                    s_hi = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m + 8) + g)
                                    )
                                _promoted_mma_f16_preconv(
                                    acc, 0, m, a_f16, b0_f16, s_lo, s_hi, sa0, sa1
                                )
                                if warp_two:
                                    _promoted_mma_f16_preconv(
                                        acc,
                                        1,
                                        m,
                                        a_f16,
                                        b1_f16,
                                        s_lo,
                                        s_hi,
                                        sb0,
                                        sb1,
                                    )
                        else:
                            for m in cutlass.range_constexpr(n_m_tiles):
                                a = _relabel_a(w_pairs[m][0], w_pairs[m][1])
                                if cutlass.const_expr(self.csf_inline):
                                    s_lo = _ue8m0_dyn_byte_value(row_words[2 * m], u_b)
                                    s_hi = _ue8m0_dyn_byte_value(
                                        row_words[2 * m + 1], u_b
                                    )
                                else:
                                    s_lo = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m) + g)
                                    )
                                    s_hi = _ue8m0_u8_to_f32(
                                        _ld_shared_u8(sc_w_off + Int32(16 * m + 8) + g)
                                    )
                                _promoted_mma_fp8(
                                    acc,
                                    0,
                                    m,
                                    a,
                                    b_lo[0],
                                    b_lo[1],
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )
                                if warp_two:
                                    _promoted_mma_fp8(
                                        acc,
                                        1,
                                        m,
                                        a,
                                        b_hi_0,
                                        b_hi_1,
                                        s_lo,
                                        s_hi,
                                        sb0,
                                        sb1,
                                    )

                    if nxt_kb < Int32(k_blocks):
                        _cp_async_wait_group(_PREFILL_STAGES - 2)
                        cute.arch.sync_threads()
                    elif kb + Int32(1) < Int32(k_blocks):
                        _cp_async_wait_group(0)
                        cute.arch.sync_threads()

                if warp_live:
                    a2 = alpha2[expert.to(Int32)]
                    topk_i = Int32(self.topk)
                    for n in cutlass.range_constexpr(2):
                        if warp_r0 + Int32(8 * n) < rows:
                            for i in cutlass.range_constexpr(2):
                                row = warp_r0 + Int32(8 * n) + Int32(2) * c + Int32(i)
                                if row < rows:
                                    orig_route_i32 = Int32(
                                        meta[m_base + Int64(3) + Int64(row)]
                                    )
                                    orig_route = Int64(orig_route_i32)
                                    if cutlass.const_expr(
                                        self.scatter_mode == "atomic_f32"
                                    ):
                                        rw = topk_weights[orig_route]
                                        scale = _fmul_rn(a2, rw)
                                        tok = Int64(orig_route_i32 // topk_i)
                                        tok_base = out_base + tok * Int64(
                                            self.hidden * 4
                                        )
                                        for half_e in cutlass.range_constexpr(2):
                                            e = 2 * half_e + i
                                            for m in cutlass.range_constexpr(
                                                n_m_tiles
                                            ):
                                                col = (
                                                    row0
                                                    + Int32(16 * m + 8 * half_e)
                                                    + g
                                                )
                                                addr = tok_base + Int64(col) * Int64(
                                                    4
                                                )
                                                _atomic_add_f32_global(
                                                    addr,
                                                    _fmul_rn(acc[n, m, e], scale),
                                                )
                                    else:
                                        route_row_off = orig_route * Int64(
                                            self.hidden
                                        )
                                        for half_e in cutlass.range_constexpr(2):
                                            e = 2 * half_e + i
                                            for m in cutlass.range_constexpr(
                                                n_m_tiles
                                            ):
                                                col = (
                                                    row0
                                                    + Int32(16 * m + 8 * half_e)
                                                    + g
                                                )
                                                val = _fmul_rn(acc[n, m, e], a2)
                                                idx = route_row_off + Int64(col)
                                                if cutlass.const_expr(
                                                    self.scatter_mode == "route_bf16"
                                                ):
                                                    out[idx] = val.to(BFloat16)
                                                else:
                                                    out[idx] = val.to(Float16)

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out: cute.Tensor,
        out_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        g = lane // Int32(4)
        c = lane % Int32(4)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(
            Uint8,
            cute.make_layout((_PREFILL_STAGES * _PREFILL_GROUP_M * _SA_STRIDE,)),
            byte_alignment=16,
        )
        sW = smem.allocate_tensor(
            Uint8,
            cute.make_layout((_PREFILL_STAGES * self.n_w_chunks * 512,)),
            byte_alignment=16,
        )
        sA_sc = smem.allocate_tensor(
            Uint8,
            cute.make_layout((_PREFILL_STAGES * _PREFILL_GROUP_M,)),
            byte_alignment=16,
        )
        sW_sc_base = Int32(0)
        warp_csf_smem = Int32(0)
        if cutlass.const_expr(self.csf_inline):
            per_warp_csf = 64 if self.n_w_chunks == 2 else 128
            s_csf = smem.allocate_tensor(
                Uint8, cute.make_layout((4 * per_warp_csf,)), byte_alignment=16
            )
            warp_csf_smem = s_csf.iterator.toint().to(Int32) + warp * Int32(
                per_warp_csf
            )
        else:
            sW_sc = smem.allocate_tensor(
                Uint8,
                cute.make_layout((_PREFILL_STAGES * self.n_w_chunks * 32,)),
                byte_alignment=16,
            )
            sW_sc_base = sW_sc.iterator.toint().to(Int32)
        s_tile_base = Int32(0)
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            s_tile = smem.allocate_tensor(
                Uint32, cute.make_layout((4,)), byte_alignment=16
            )
            s_tile_base = s_tile.iterator.toint().to(Int32)
        sA_base = sA.iterator.toint().to(Int32)
        sW_base = sW.iterator.toint().to(Int32)
        sA_sc_base = sA_sc.iterator.toint().to(Int32)
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            total_tiles = active_g * Int32(self.blocks_h)
            if tid == Int32(0):
                _st_shared_u32(
                    s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
            while tile_idx < total_tiles:
                block = tile_idx // active_g
                group = tile_idx % active_g
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out, out_base, meta,
                    sA_base, sW_base, sA_sc_base, sW_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out, out_base, meta,
                    sA_base, sW_base, sA_sc_base, sW_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )


class _Sm89PrefillFc1V2Kernel:
    """Wave 6C Prefill FC1: BM=64, BN=128 (64 up + 64 gate), BK=128, 8 warps (1M x 8N).

    Wave 8B adds lock-free inline destination-3 CSF scale decoding
    (``csf_inline=True``, reusing dead ``s_tok`` tail SMEM so total SMEM stays
    33,792 B = 3 CTAs/SM on AD102 100 KiB) and a persistent tile-queue cap
    (``persistent_max_ctas > 0``, reusing ``buf_base`` before ``s_tok`` sync)
    reserving SMs for concurrent auxiliary DMA streams.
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
        stages: int = 2,
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
        w12c: bool = False,
        w13c_pipe: bool = False,
        nvfp4_k16: bool = False,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        if not self.is_gated or self.hidden % 128 != 0:
            raise ValueError(
                "_Sm89PrefillFc1V2Kernel requires gated activation and hidden % 128 == 0"
            )
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.mma = mma
        self.stages = 3 if int(stages) == 3 else 2
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.nvfp4_k16 = bool(nvfp4_k16)
        self.csf_inline = False if self.nvfp4_k16 else bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.w12c = bool(w12c)
        self.w13c_pipe = bool(w13c_pipe) and self.w12c
        self.has_tail32 = self.w12c and (self.intermediate % 64 != 0)
        self.blocks_i = (self.intermediate + 63) // 64
        self.int_scale_stride = _align_up(self.intermediate // 32, 4)
        self.plane = _UnpaddedPlane(2 * self.intermediate, self.hidden, self.intermediate)
        self.nvfp4_scale = (
            _Nvfp4SwizzledScalePlane(2 * self.intermediate, self.hidden)
            if self.nvfp4_k16
            else None
        )
        self.csf = (
            _Sm89CsfPlane(
                self.num_experts, 2 * self.intermediate, self.hidden, self.intermediate
            )
            if self.csf_inline
            else None
        )
        self.csf_bchunks = (self.plane.full_k_tiles + 31) // 32
        self.csf_prefetch_bounds = (
            self.w12c and self.csf_inline and (self.csf_bchunks <= 2)
        )
        self.meta_cols = 3 + _PREFILL_GROUP_M
        self.sA_bytes = self.stages * 8192
        self.sW_bytes = self.stages * 8192
        self.sA_sc_bytes = self.stages * 256
        # s_tok (256 B) is read into registers before prologue barrier; s_csf (512 B)
        # reuses the same tail region during the K-loop (total 33,792 B -> 3 CTAs/SM).
        self.tail_smem_bytes = 512 if self.csf_inline else 256
        self.total_smem_bytes = (
            self.sA_bytes + self.sW_bytes + self.sA_sc_bytes + self.tail_smem_bytes
        )

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_i)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid = (Int32(self.blocks_i), max_groups, Int32(1))
        self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_ptr.toint()),
            alpha1,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
        ).launch(
            grid=grid,
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_stage(
        self,
        kt: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        tid: Int32,
        r0: Int32,
        r1: Int32,
        sa_off0: Int32,
        sa_off1: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src0: Int64,
        a_src1: Int64,
        a_sc_row: Int64,
        w_ksub: Int32,
        sw0_off: Int32,
        w0_chunk: Int64,
        w0_kstride: Int64,
        w1_chunk: Int64,
        w1_kstride: Int64,
        has_hi32,
        w_l2_policy: Uint64,
        use_evict,
    ) -> None:
        stage_sA = sA_base + st_idx * Int32(8192)
        stage_sW = sW_base + st_idx * Int32(8192)
        stage_sA_sc = sA_sc_base + st_idx * Int32(256)
        k_byte = Int64(kt) * Int64(128)
        if r0 < rows:
            _cp_async_cg_16(stage_sA + sa_off0, a_src0 + k_byte)
        elif r0 < padded_rows:
            _st_shared_v4_u32(
                stage_sA + sa_off0, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )
        if r1 < rows:
            _cp_async_cg_16(stage_sA + sa_off1, a_src1 + k_byte)
        elif r1 < padded_rows:
            _st_shared_v4_u32(
                stage_sA + sa_off1, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )
        if tid < Int32(_PREFILL_GROUP_M):
            dst_sc = stage_sA_sc + tid * Int32(4)
            if tid < rows:
                _cp_async_ca_4(dst_sc, a_sc_row + Int64(kt) * Int64(4))
            elif tid < padded_rows:
                _st_shared_u32(dst_sc, Uint32(0))
        kb = kt * Int32(4) + w_ksub
        if cutlass.const_expr(self.weight_evict_first):
            if use_evict:
                cp_async4_shared_global_l2hint(
                    stage_sW + sw0_off, w0_chunk + Int64(kb) * w0_kstride, w_l2_policy
                )
                if has_hi32:
                    cp_async4_shared_global_l2hint(
                        stage_sW + sw0_off + Int32(2048),
                        w1_chunk + Int64(kb) * w1_kstride,
                        w_l2_policy,
                    )
            else:
                _cp_async_cg_16_l2(stage_sW + sw0_off, w0_chunk + Int64(kb) * w0_kstride)
                if has_hi32:
                    _cp_async_cg_16_l2(
                        stage_sW + sw0_off + Int32(2048),
                        w1_chunk + Int64(kb) * w1_kstride,
                    )
        else:
            _cp_async_cg_16_l2(stage_sW + sw0_off, w0_chunk + Int64(kb) * w0_kstride)
            if has_hi32:
                _cp_async_cg_16_l2(
                    stage_sW + sw0_off + Int32(2048), w1_chunk + Int64(kb) * w1_kstride
                )
        _cp_async_commit_group()

    def _prep_k32_scales(self, a, sw_lo_w, sw_hi_w, sw_lo_w1, sw_hi_w1, u: int):
        if cutlass.const_expr(self.nvfp4_k16):
            w_lo = sw_lo_w if cutlass.const_expr(u < 2) else sw_lo_w1
            w_hi = sw_hi_w if cutlass.const_expr(u < 2) else sw_hi_w1
            pair_u = u & 1
            s_lo0, s_lo1 = _e4m3_pair_to_f32(w_lo, pair_u)
            s_hi0, s_hi1 = _e4m3_pair_to_f32(w_hi, pair_u)
            if cutlass.const_expr(self.mma == "f16"):
                return a, Float32(0.0), Float32(0.0), s_lo0, s_lo1, s_hi0, s_hi1
            a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(a, s_lo0, s_lo1, s_hi0, s_hi1)
            return a_f, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1
        s_lo = _ue8m0_byte_value(sw_lo_w, u)
        s_hi = _ue8m0_byte_value(sw_hi_w, u)
        z = Float32(0.0)
        return a, s_lo, s_hi, z, z, z, z

    def _mma_f16_1m(
        self, acc, n: int, a_f16, b_f16, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
    ):
        if cutlass.const_expr(self.nvfp4_k16):
            _promoted_mma_f16_preconv_k16_1m(
                acc, n, a_f16, b_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
            )
        else:
            _promoted_mma_f16_preconv_1m(acc, n, a_f16, b_f16, s_lo, s_hi, sa0, sa1)

    @cute.jit
    def _run_tile(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        buf_base: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        s_tok_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
        active_g: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            use_evict = cutlass.Boolean(self.weight_evict_first)
            if cutlass.const_expr(self.w12c and self.weight_evict_first):
                if (group + Int32(1)) < active_g:
                    next_e = Int64(
                        meta[Int64(group + Int32(1)) * Int64(self.meta_cols)]
                    )
                    if next_e == expert:
                        use_evict = cutlass.Boolean(False)
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            topk = Int32(self.topk)
            if tid < Int32(_PREFILL_GROUP_M):
                safe = tid if tid < rows else Int32(0)
                orig_r = Int32(meta[m_base + Int64(3) + Int64(safe)])
                tok_v = (
                    _div_topk(orig_r, self.topk)
                    if cutlass.const_expr(self.w12c)
                    else (orig_r // topk)
                )
                _st_shared_u32(s_tok_base + tid * Int32(4), tok_v.to(Uint32))
            cute.arch.sync_threads()

            plane = self.plane
            row0 = block * Int32(64)
            has_hi32 = (row0 + Int32(32)) < Int32(self.intermediate)
            tail_2m = cutlass.const_expr(self.has_tail32) and (not has_hi32)

            r0 = tid >> Int32(3)
            r1 = r0 + Int32(32)
            ch = tid & Int32(7)
            sa_off0 = r0 * Int32(128) + (
                (ch ^ ((r0 & Int32(3)) << Int32(1))) << Int32(4)
            )
            sa_off1 = r1 * Int32(128) + (
                (ch ^ ((r1 & Int32(3)) << Int32(1))) << Int32(4)
            )
            tok0 = _ld_shared_u32(s_tok_base + r0 * Int32(4)).to(Int32)
            tok1 = _ld_shared_u32(s_tok_base + r1 * Int32(4)).to(Int32)
            a_src0 = (
                x_base + Int64(tok0) * Int64(self.hidden) + Int64(ch * Int32(16))
            )
            a_src1 = (
                x_base + Int64(tok1) * Int64(self.hidden) + Int64(ch * Int32(16))
            )
            sc_tok = _ld_shared_u32(
                s_tok_base + (tid & Int32(_PREFILL_GROUP_M - 1)) * Int32(4)
            ).to(Int32)
            a_sc_row = xs_base + Int64(sc_tok) * Int64(plane.k_blocks)

            w_sec = tid >> Int32(7)
            w_ksub = (tid >> Int32(5)) & Int32(3)
            w_lane = tid & Int32(31)
            sw0_off = (
                w_sec * Int32(4096) + w_ksub * Int32(512) + w_lane * Int32(16)
            )
            w0_base, w0_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row0, w_lane
            )
            w0_chunk = w0_base + Int64(w_sec) * Int64(plane.group_payload_bytes)
            row_hi_safe = (row0 + Int32(32)) if has_hi32 else row0
            w1_base, w1_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row_hi_safe, w_lane
            )
            w1_chunk = w1_base + Int64(w_sec) * Int64(plane.group_payload_bytes)

            k_tiles = plane.full_k_tiles
            prefetch_init = min(self.stages - 1, k_tiles)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base,
                    tid, r0, r1, sa_off0, sa_off1, rows, padded_rows,
                    a_src0, a_src1, a_sc_row, w_ksub, sw0_off,
                    w0_chunk, w0_kstride, w1_chunk, w1_kstride, has_hi32,
                    w_l2_policy, use_evict,
                )

            acc = cute.make_rmem_tensor((8, 4), Float32)
            acc.fill(0)
            sa_w = cute.make_rmem_tensor((8, 2), Uint32)
            sa_w.fill(0)

            w_sec_w = warp >> Int32(2)
            w_ch_w = (warp >> Int32(1)) & Int32(1)
            w_half_w = warp & Int32(1)
            eff_w_ch = Int32(0) if tail_2m else w_ch_w
            ch_valid = (
                cutlass.Boolean(True)
                if tail_2m
                else ((w_ch_w == Int32(0)) or has_hi32)
            )
            w_smem_warp_off = (
                (w_sec_w * Int32(2) + eff_w_ch) * Int32(2048)
                + lane * Int32(16)
                + w_half_w * Int32(8)
            )
            row0_warp = row0 + eff_w_ch * Int32(32) + w_half_w * Int32(16)
            safe_row0_warp = row0_warp if ch_valid else Int32(0)
            if cutlass.const_expr(self.csf_inline):
                sw_lo_addr, sw_lo_stride = Int64(0), Int64(0)
                sw_hi_addr, sw_hi_stride = Int64(0), Int64(0)
            elif cutlass.const_expr(self.nvfp4_k16):
                own_row_lo = row0_warp + g
                safe_row_lo = own_row_lo if ch_valid else Int32(0)
                safe_row_hi = (own_row_lo + Int32(8)) if ch_valid else Int32(0)
                sec_row_off = Int32(w_sec_w) * Int32(self.intermediate)
                sw_lo_addr = self.nvfp4_scale.k64_addr(
                    s_base, expert, sec_row_off + safe_row_lo
                )
                sw_hi_addr = self.nvfp4_scale.k64_addr(
                    s_base, expert, sec_row_off + safe_row_hi
                )
                sw_lo_stride = Int64(1024)
                sw_hi_stride = Int64(1024)
            else:
                own_row_lo = row0_warp + g
                safe_row_lo = own_row_lo if ch_valid else Int32(0)
                safe_row_hi = (own_row_lo + Int32(8)) if ch_valid else Int32(0)
                sw_lo_0, sw_lo_stride, _ = plane.scale_tile_addrs(
                    s_base, expert, 0, safe_row_lo
                )
                sw_hi_0, sw_hi_stride, _ = plane.scale_tile_addrs(
                    s_base, expert, 0, safe_row_hi
                )
                sec_scale_off = Int64(w_sec_w) * Int64(plane.group_scale_bytes)
                sw_lo_addr = sw_lo_0 + sec_scale_off
                sw_hi_addr = sw_hi_0 + sec_scale_off

            rg_csf = safe_row0_warp // Int32(128)
            r_warp0_csf = safe_row0_warp % Int32(128)
            nr_csf = cutlass.min(
                Int32(128), Int32(self.intermediate) - rg_csf * Int32(128)
            )
            src_e_csf = expert * Int64(2) + Int64(w_sec_w)
            base_u8_csf = Uint32(0)
            csf_f0 = Uint32(0)
            csf_e0 = Uint32(0)
            csf_f1 = Uint32(0)
            csf_e1 = Uint32(0)
            if cutlass.const_expr(self.csf_inline):
                if ch_valid and lane < Int32(16):
                    base_u8_csf = self.csf.load_base_u8(
                        s_base, src_e_csf, safe_row0_warp + lane
                    )
                if cutlass.const_expr(self.csf_prefetch_bounds):
                    if ch_valid:
                        csf_f0, csf_e0 = self.csf.prefetch_bounds_lane(
                            s_base, src_e_csf, rg_csf, lane, lane < Int32(k_tiles)
                        )
                        if cutlass.const_expr(self.csf_bchunks == 2):
                            kt_b1 = lane + Int32(32)
                            csf_f1, csf_e1 = self.csf.prefetch_bounds_lane(
                                s_base, src_e_csf, rg_csf, kt_b1, kt_b1 < Int32(k_tiles)
                            )
                # Ensure all warps have finished reading s_tok before warp_csf_smem
                # reuses that tail SMEM region while prologue cp.async is in flight.
                cute.arch.sync_threads()

            # Overlap kt=0 scale/CSF decode behind prologue cp.async wait.
            sw_lo_w = Uint32(0)
            sw_hi_w = Uint32(0)
            sw_lo_w1 = Uint32(0)
            sw_hi_w1 = Uint32(0)
            if ch_valid and k_tiles > 0:
                if cutlass.const_expr(self.csf_inline):
                    if cutlass.const_expr(self.csf_prefetch_bounds):
                        f_init = _shfl_idx(csf_f0, Int32(0))
                        e_init = _shfl_idx(csf_e0, Int32(0))
                        sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16_prefetched(
                            s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                            nr_csf, Int32(0), 4, base_u8_csf, g, lane, warp_csf_smem,
                            f_init, e_init,
                        )
                    else:
                        sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16(
                            s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                            nr_csf, Int32(0), 4, base_u8_csf, g, lane, warp_csf_smem,
                        )
                else:
                    sw_lo_w = _ld_nc_u32(sw_lo_addr)
                    sw_hi_w = _ld_nc_u32(sw_hi_addr)
                    if cutlass.const_expr(self.nvfp4_k16):
                        sw_lo_w1 = _ld_nc_u32(sw_lo_addr + Int64(512))
                        sw_hi_w1 = _ld_nc_u32(sw_hi_addr + Int64(512))

            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            g_swz = (g & Int32(3)) << Int32(1)
            c_hi = c >> Int32(1)
            sub8 = (c & Int32(1)) << Int32(3)
            g_row_off = g * Int32(128)
            full_rows = rows > Int32(56)

            for kt in range(k_tiles):
                cur = kt % Int32(self.stages)
                nxt_kt = kt + Int32(self.stages - 1)
                if nxt_kt < Int32(k_tiles):
                    self._issue_stage(
                        nxt_kt, nxt_kt % Int32(self.stages),
                        sA_base, sW_base, sA_sc_base,
                        tid, r0, r1, sa_off0, sa_off1, rows, padded_rows,
                        a_src0, a_src1, a_sc_row, w_ksub, sw0_off,
                        w0_chunk, w0_kstride, w1_chunk, w1_kstride, has_hi32,
                        w_l2_policy, use_evict,
                    )
                if ch_valid:
                    sa_sc_stage = sA_sc_base + cur * Int32(256)
                    sa_stage = sA_base + cur * Int32(8192) + g_row_off
                    sw_stage = sW_base + cur * Int32(8192) + w_smem_warp_off

                    if cutlass.const_expr(self.has_tail32) and tail_2m:
                        # Wave 12C: 2M x 4N split on tail 32-col block (all 8 warps active!).
                        m_r0 = w_ch_w * Int32(32)
                        sa_stage_h = sa_stage + w_ch_w * Int32(4096)
                        half_full = rows > (m_r0 + Int32(24))
                        if half_full:
                            for n_loc in cutlass.range_constexpr(4):
                                r_sc = m_r0 + Int32(8 * n_loc) + Int32(2) * c
                                sa_w[n_loc, 0] = _ld_shared_u32(
                                    sa_sc_stage + r_sc * Int32(4)
                                )
                                sa_w[n_loc, 1] = _ld_shared_u32(
                                    sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                )
                        else:
                            for n_loc in cutlass.range_constexpr(4):
                                if (m_r0 + Int32(8 * n_loc)) < rows:
                                    r_sc = m_r0 + Int32(8 * n_loc) + Int32(2) * c
                                    sa_w[n_loc, 0] = _ld_shared_u32(
                                        sa_sc_stage + r_sc * Int32(4)
                                    )
                                    sa_w[n_loc, 1] = _ld_shared_u32(
                                        sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                    )
                        w_cur = _ld_shared_v2_u32(sw_stage)
                        for u in cutlass.range_constexpr(4):
                            w_nxt = (
                                _ld_shared_v2_u32(sw_stage + Int32((u + 1) * 512))
                                if cutlass.const_expr(u < 3)
                                else w_cur
                            )
                            a = _relabel_a_fast(w_cur[0], w_cur[1])
                            a, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1 = (
                                self._prep_k32_scales(
                                    a, sw_lo_w, sw_hi_w, sw_lo_w1, sw_hi_w1, u
                                )
                            )
                            swz_col = (
                                ((Int32(2 * u) + c_hi) ^ g_swz) << Int32(4)
                            ) + sub8
                            sa_u_base = sa_stage_h + swz_col
                            if cutlass.const_expr(self.mma == "f16"):
                                a_f16 = _cvt_a_f16(a)
                                if cutlass.const_expr(self.w13c_pipe):
                                    if half_full:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n_loc in cutlass.range_constexpr(4):
                                            bv_n0 = Uint32(0)
                                            bv_n1 = Uint32(0)
                                            if cutlass.const_expr(n_loc < 3):
                                                bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                    sa_u_base + Int32((n_loc + 1) * 1024)
                                                )
                                            self._mma_f16_1m(
                                                acc, n_loc, a_f16,
                                                _cvt_b_f16(bv_c0, bv_c1),
                                                s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                _ue8m0_byte_value(sa_w[n_loc, 0], u),
                                                _ue8m0_byte_value(sa_w[n_loc, 1], u),
                                            )
                                            if cutlass.const_expr(n_loc < 3):
                                                bv_c0 = bv_n0
                                                bv_c1 = bv_n1
                                    elif m_r0 < rows:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n_loc in cutlass.range_constexpr(4):
                                            if (m_r0 + Int32(8 * n_loc)) < rows:
                                                bv_n0 = Uint32(0)
                                                bv_n1 = Uint32(0)
                                                if cutlass.const_expr(n_loc < 3):
                                                    if (m_r0 + Int32(8 * (n_loc + 1))) < rows:
                                                        bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                            sa_u_base + Int32((n_loc + 1) * 1024)
                                                        )
                                                self._mma_f16_1m(
                                                    acc, n_loc, a_f16,
                                                    _cvt_b_f16(bv_c0, bv_c1),
                                                    s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                    _ue8m0_byte_value(sa_w[n_loc, 0], u),
                                                    _ue8m0_byte_value(sa_w[n_loc, 1], u),
                                                )
                                                if cutlass.const_expr(n_loc < 3):
                                                    bv_c0 = bv_n0
                                                    bv_c1 = bv_n1
                                elif half_full:
                                    for p in cutlass.range_constexpr(2):
                                        n0 = 2 * p
                                        n1 = n0 + 1
                                        bv0 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n0 * 1024)
                                        )
                                        bv1 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n1 * 1024)
                                        )
                                        self._mma_f16_1m(
                                            acc, n0, a_f16, _cvt_b_f16(bv0[0], bv0[1]),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n0, 0], u),
                                            _ue8m0_byte_value(sa_w[n0, 1], u),
                                        )
                                        self._mma_f16_1m(
                                            acc, n1, a_f16, _cvt_b_f16(bv1[0], bv1[1]),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n1, 0], u),
                                            _ue8m0_byte_value(sa_w[n1, 1], u),
                                        )
                                else:
                                    for n_loc in cutlass.range_constexpr(4):
                                        if (m_r0 + Int32(8 * n_loc)) < rows:
                                            b_v = _ld_shared_v2_u32(
                                                sa_u_base + Int32(n_loc * 1024)
                                            )
                                            self._mma_f16_1m(
                                                acc, n_loc, a_f16,
                                                _cvt_b_f16(b_v[0], b_v[1]),
                                                s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                _ue8m0_byte_value(sa_w[n_loc, 0], u),
                                                _ue8m0_byte_value(sa_w[n_loc, 1], u),
                                            )
                            else:
                                if cutlass.const_expr(self.w13c_pipe):
                                    if half_full:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n_loc in cutlass.range_constexpr(4):
                                            bv_n0 = Uint32(0)
                                            bv_n1 = Uint32(0)
                                            if cutlass.const_expr(n_loc < 3):
                                                bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                    sa_u_base + Int32((n_loc + 1) * 1024)
                                                )
                                            _promoted_mma_fp8_1m(
                                                acc, n_loc, a, bv_c0, bv_c1, s_lo, s_hi,
                                                _ue8m0_byte_value(sa_w[n_loc, 0], u),
                                                _ue8m0_byte_value(sa_w[n_loc, 1], u),
                                            )
                                            if cutlass.const_expr(n_loc < 3):
                                                bv_c0 = bv_n0
                                                bv_c1 = bv_n1
                                    elif m_r0 < rows:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n_loc in cutlass.range_constexpr(4):
                                            if (m_r0 + Int32(8 * n_loc)) < rows:
                                                bv_n0 = Uint32(0)
                                                bv_n1 = Uint32(0)
                                                if cutlass.const_expr(n_loc < 3):
                                                    if (m_r0 + Int32(8 * (n_loc + 1))) < rows:
                                                        bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                            sa_u_base + Int32((n_loc + 1) * 1024)
                                                        )
                                                _promoted_mma_fp8_1m(
                                                    acc, n_loc, a, bv_c0, bv_c1, s_lo, s_hi,
                                                    _ue8m0_byte_value(sa_w[n_loc, 0], u),
                                                    _ue8m0_byte_value(sa_w[n_loc, 1], u),
                                                )
                                                if cutlass.const_expr(n_loc < 3):
                                                    bv_c0 = bv_n0
                                                    bv_c1 = bv_n1
                                elif half_full:
                                    for p in cutlass.range_constexpr(2):
                                        n0 = 2 * p
                                        n1 = n0 + 1
                                        bv0 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n0 * 1024)
                                        )
                                        bv1 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n1 * 1024)
                                        )
                                        _promoted_mma_fp8_1m(
                                            acc, n0, a, bv0[0], bv0[1], s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n0, 0], u),
                                            _ue8m0_byte_value(sa_w[n0, 1], u),
                                        )
                                        _promoted_mma_fp8_1m(
                                            acc, n1, a, bv1[0], bv1[1], s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n1, 0], u),
                                            _ue8m0_byte_value(sa_w[n1, 1], u),
                                        )
                                else:
                                    for n_loc in cutlass.range_constexpr(4):
                                        if (m_r0 + Int32(8 * n_loc)) < rows:
                                            b_v = _ld_shared_v2_u32(
                                                sa_u_base + Int32(n_loc * 1024)
                                            )
                                            _promoted_mma_fp8_1m(
                                                acc, n_loc, a, b_v[0], b_v[1],
                                                s_lo, s_hi,
                                                _ue8m0_byte_value(sa_w[n_loc, 0], u),
                                                _ue8m0_byte_value(sa_w[n_loc, 1], u),
                                            )
                            if cutlass.const_expr(u < 3):
                                w_cur = w_nxt
                    elif cutlass.const_expr(self.w12c):
                        # Wave 12C / 13C: zero-branch full-rows fast path + continuous 1-ahead
                        # ld.shared/MMA pipelining for ALL rows + sW double-buffering + fast relabel.
                        if full_rows:
                            for n in cutlass.range_constexpr(8):
                                r_sc = Int32(8 * n) + Int32(2) * c
                                sa_w[n, 0] = _ld_shared_u32(
                                    sa_sc_stage + r_sc * Int32(4)
                                )
                                sa_w[n, 1] = _ld_shared_u32(
                                    sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                )
                        else:
                            for n in cutlass.range_constexpr(8):
                                if Int32(8 * n) < rows:
                                    r_sc = Int32(8 * n) + Int32(2) * c
                                    sa_w[n, 0] = _ld_shared_u32(
                                        sa_sc_stage + r_sc * Int32(4)
                                    )
                                    sa_w[n, 1] = _ld_shared_u32(
                                        sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                    )
                        w_cur = _ld_shared_v2_u32(sw_stage)
                        for u in cutlass.range_constexpr(4):
                            w_nxt = (
                                _ld_shared_v2_u32(sw_stage + Int32((u + 1) * 512))
                                if cutlass.const_expr(u < 3)
                                else w_cur
                            )
                            a = _relabel_a_fast(w_cur[0], w_cur[1])
                            a, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1 = (
                                self._prep_k32_scales(
                                    a, sw_lo_w, sw_hi_w, sw_lo_w1, sw_hi_w1, u
                                )
                            )
                            swz_col = (
                                ((Int32(2 * u) + c_hi) ^ g_swz) << Int32(4)
                            ) + sub8
                            sa_u_base = sa_stage + swz_col
                            if cutlass.const_expr(self.mma == "f16"):
                                a_f16 = _cvt_a_f16(a)
                                if cutlass.const_expr(self.w13c_pipe):
                                    if full_rows:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n in cutlass.range_constexpr(8):
                                            bv_n0 = Uint32(0)
                                            bv_n1 = Uint32(0)
                                            if cutlass.const_expr(n < 7):
                                                bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                    sa_u_base + Int32((n + 1) * 1024)
                                                )
                                            self._mma_f16_1m(
                                                acc, n, a_f16,
                                                _cvt_b_f16(bv_c0, bv_c1),
                                                s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                _ue8m0_byte_value(sa_w[n, 0], u),
                                                _ue8m0_byte_value(sa_w[n, 1], u),
                                            )
                                            if cutlass.const_expr(n < 7):
                                                bv_c0 = bv_n0
                                                bv_c1 = bv_n1
                                    else:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n in cutlass.range_constexpr(8):
                                            if Int32(8 * n) < rows:
                                                bv_n0 = Uint32(0)
                                                bv_n1 = Uint32(0)
                                                if cutlass.const_expr(n < 7):
                                                    if Int32(8 * (n + 1)) < rows:
                                                        bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                            sa_u_base + Int32((n + 1) * 1024)
                                                        )
                                                self._mma_f16_1m(
                                                    acc, n, a_f16,
                                                    _cvt_b_f16(bv_c0, bv_c1),
                                                    s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                    _ue8m0_byte_value(sa_w[n, 0], u),
                                                    _ue8m0_byte_value(sa_w[n, 1], u),
                                                )
                                                if cutlass.const_expr(n < 7):
                                                    bv_c0 = bv_n0
                                                    bv_c1 = bv_n1
                                elif full_rows:
                                    for p in cutlass.range_constexpr(4):
                                        n0 = 2 * p
                                        n1 = n0 + 1
                                        bv0 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n0 * 1024)
                                        )
                                        bv1 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n1 * 1024)
                                        )
                                        self._mma_f16_1m(
                                            acc, n0, a_f16, _cvt_b_f16(bv0[0], bv0[1]),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n0, 0], u),
                                            _ue8m0_byte_value(sa_w[n0, 1], u),
                                        )
                                        self._mma_f16_1m(
                                            acc, n1, a_f16, _cvt_b_f16(bv1[0], bv1[1]),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n1, 0], u),
                                            _ue8m0_byte_value(sa_w[n1, 1], u),
                                        )
                                else:
                                    for n in cutlass.range_constexpr(8):
                                        if Int32(8 * n) < rows:
                                            b_v = _ld_shared_v2_u32(
                                                sa_u_base + Int32(n * 1024)
                                            )
                                            self._mma_f16_1m(
                                                acc, n, a_f16,
                                                _cvt_b_f16(b_v[0], b_v[1]),
                                                s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                _ue8m0_byte_value(sa_w[n, 0], u),
                                                _ue8m0_byte_value(sa_w[n, 1], u),
                                            )
                            else:
                                if cutlass.const_expr(self.w13c_pipe):
                                    if full_rows:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n in cutlass.range_constexpr(8):
                                            bv_n0 = Uint32(0)
                                            bv_n1 = Uint32(0)
                                            if cutlass.const_expr(n < 7):
                                                bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                    sa_u_base + Int32((n + 1) * 1024)
                                                )
                                            _promoted_mma_fp8_1m(
                                                acc, n, a, bv_c0, bv_c1, s_lo, s_hi,
                                                _ue8m0_byte_value(sa_w[n, 0], u),
                                                _ue8m0_byte_value(sa_w[n, 1], u),
                                            )
                                            if cutlass.const_expr(n < 7):
                                                bv_c0 = bv_n0
                                                bv_c1 = bv_n1
                                    else:
                                        bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                        for n in cutlass.range_constexpr(8):
                                            if Int32(8 * n) < rows:
                                                bv_n0 = Uint32(0)
                                                bv_n1 = Uint32(0)
                                                if cutlass.const_expr(n < 7):
                                                    if Int32(8 * (n + 1)) < rows:
                                                        bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                            sa_u_base + Int32((n + 1) * 1024)
                                                        )
                                                _promoted_mma_fp8_1m(
                                                    acc, n, a, bv_c0, bv_c1, s_lo, s_hi,
                                                    _ue8m0_byte_value(sa_w[n, 0], u),
                                                    _ue8m0_byte_value(sa_w[n, 1], u),
                                                )
                                                if cutlass.const_expr(n < 7):
                                                    bv_c0 = bv_n0
                                                    bv_c1 = bv_n1
                                elif full_rows:
                                    for p in cutlass.range_constexpr(4):
                                        n0 = 2 * p
                                        n1 = n0 + 1
                                        bv0 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n0 * 1024)
                                        )
                                        bv1 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n1 * 1024)
                                        )
                                        _promoted_mma_fp8_1m(
                                            acc, n0, a, bv0[0], bv0[1], s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n0, 0], u),
                                            _ue8m0_byte_value(sa_w[n0, 1], u),
                                        )
                                        _promoted_mma_fp8_1m(
                                            acc, n1, a, bv1[0], bv1[1], s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n1, 0], u),
                                            _ue8m0_byte_value(sa_w[n1, 1], u),
                                        )
                                else:
                                    for n in cutlass.range_constexpr(8):
                                        if Int32(8 * n) < rows:
                                            b_v = _ld_shared_v2_u32(
                                                sa_u_base + Int32(n * 1024)
                                            )
                                            _promoted_mma_fp8_1m(
                                                acc, n, a, b_v[0], b_v[1], s_lo, s_hi,
                                                _ue8m0_byte_value(sa_w[n, 0], u),
                                                _ue8m0_byte_value(sa_w[n, 1], u),
                                            )
                            if cutlass.const_expr(u < 3):
                                w_cur = w_nxt
                    else:
                        for n in cutlass.range_constexpr(8):
                            if Int32(8 * n) < rows:
                                r_sc = Int32(8 * n) + Int32(2) * c
                                sa_w[n, 0] = _ld_shared_u32(
                                    sa_sc_stage + r_sc * Int32(4)
                                )
                                sa_w[n, 1] = _ld_shared_u32(
                                    sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                )
                        for u in cutlass.range_constexpr(4):
                            w_pair = _ld_shared_v2_u32(sw_stage + Int32(u * 512))
                            a = _relabel_a(w_pair[0], w_pair[1])
                            a, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1 = (
                                self._prep_k32_scales(
                                    a, sw_lo_w, sw_hi_w, sw_lo_w1, sw_hi_w1, u
                                )
                            )
                            swz_col = (
                                ((Int32(2 * u) + c_hi) ^ g_swz) << Int32(4)
                            ) + sub8
                            sa_u_base = sa_stage + swz_col
                            if cutlass.const_expr(self.mma == "f16"):
                                a_f16 = _cvt_a_f16(a)
                                for n in cutlass.range_constexpr(8):
                                    if Int32(8 * n) < rows:
                                        b_v = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n * 1024)
                                        )
                                        sa0 = _ue8m0_byte_value(sa_w[n, 0], u)
                                        sa1 = _ue8m0_byte_value(sa_w[n, 1], u)
                                        self._mma_f16_1m(
                                            acc,
                                            n,
                                            a_f16,
                                            _cvt_b_f16(b_v[0], b_v[1]),
                                            s_lo,
                                            s_hi,
                                            s_lo0,
                                            s_lo1,
                                            s_hi0,
                                            s_hi1,
                                            sa0,
                                            sa1,
                                        )
                            else:
                                for n in cutlass.range_constexpr(8):
                                    if Int32(8 * n) < rows:
                                        b_v = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n * 1024)
                                        )
                                        sa0 = _ue8m0_byte_value(sa_w[n, 0], u)
                                        sa1 = _ue8m0_byte_value(sa_w[n, 1], u)
                                        _promoted_mma_fp8_1m(
                                            acc,
                                            n,
                                            a,
                                            b_v[0],
                                            b_v[1],
                                            s_lo,
                                            s_hi,
                                            sa0,
                                            sa1,
                                        )

                    # Prefetch kt+1 scale/CSF before cp.async wait so latency hides.
                    if kt + Int32(1) < Int32(k_tiles):
                        kt_p1 = kt + Int32(1)
                        if cutlass.const_expr(self.csf_inline):
                            if cutlass.const_expr(self.csf_prefetch_bounds):
                                if cutlass.const_expr(self.csf_bchunks == 1):
                                    f_p1 = _shfl_idx(csf_f0, kt_p1)
                                    e_p1 = _shfl_idx(csf_e0, kt_p1)
                                else:
                                    in_hi = kt_p1 >= Int32(32)
                                    f_src = csf_f1 if in_hi else csf_f0
                                    e_src = csf_e1 if in_hi else csf_e0
                                    f_p1 = _shfl_idx(f_src, kt_p1 & Int32(31))
                                    e_p1 = _shfl_idx(e_src, kt_p1 & Int32(31))
                                sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16_prefetched(
                                    s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                                    nr_csf, kt_p1, 4, base_u8_csf, g, lane, warp_csf_smem,
                                    f_p1, e_p1,
                                )
                            else:
                                sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                                    nr_csf, kt_p1, 4, base_u8_csf, g, lane, warp_csf_smem,
                                )
                        else:
                            sw_lo_w = _ld_nc_u32(sw_lo_addr + Int64(kt_p1) * sw_lo_stride)
                            sw_hi_w = _ld_nc_u32(sw_hi_addr + Int64(kt_p1) * sw_hi_stride)
                            if cutlass.const_expr(self.nvfp4_k16):
                                sw_lo_w1 = _ld_nc_u32(
                                    sw_lo_addr + Int64(kt_p1) * sw_lo_stride + Int64(512)
                                )
                                sw_hi_w1 = _ld_nc_u32(
                                    sw_hi_addr + Int64(kt_p1) * sw_hi_stride + Int64(512)
                                )

                if nxt_kt < Int32(k_tiles):
                    _cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                elif kt + Int32(1) < Int32(k_tiles):
                    _cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # Epilogue: reuse dead sA + sW SMEM (>= 32 KiB):
            #   [0 .. 16384): gate FP32 (4 warps x 8 n x 4 e x 32 lanes)
            #   [16384 .. 17408): per-warp amax FP32 (64 rows x 4 warps)
            #   [17408 .. 21504): quantized E4M3 sQ[64, 64] uint8
            cute.arch.sync_threads()
            a1 = alpha1[expert.to(Int32)]
            s_amax_base = buf_base + Int32(16384)
            sQ_base = buf_base + Int32(17408)
            if cutlass.const_expr(self.has_tail32) and tail_2m:
                m_r0 = w_ch_w * Int32(32)
                if warp >= Int32(4):
                    hw = warp - Int32(4)
                    for n_loc in cutlass.range_constexpr(4):
                        if (m_r0 + Int32(8 * n_loc)) < rows:
                            for e in cutlass.range_constexpr(4):
                                g_off = (
                                    (hw * Int32(8) + Int32(n_loc)) * Int32(4) + Int32(e)
                                ) * Int32(32) + lane
                                _st_shared_f32(
                                    buf_base + g_off * Int32(4),
                                    _fmul_rn(acc[n_loc, e], a1),
                                )
                cute.arch.sync_threads()
                if warp < Int32(4):
                    for n_loc in cutlass.range_constexpr(4):
                        if (m_r0 + Int32(8 * n_loc)) < rows:
                            for e in cutlass.range_constexpr(4):
                                row = m_r0 + Int32(8 * n_loc) + Int32(2) * c + Int32(e % 2)
                                val = Float32(0.0)
                                if row < rows:
                                    g_off = (
                                        (warp * Int32(8) + Int32(n_loc)) * Int32(4)
                                        + Int32(e)
                                    ) * Int32(32) + lane
                                    gv = _ld_shared_f32(buf_base + g_off * Int32(4))
                                    uv = _fmul_rn(acc[n_loc, e], a1)
                                    act_f32 = _apply_activation_scalar(
                                        gv,
                                        uv,
                                        activation=self.activation,
                                        swiglu_limit=self.swiglu_limit,
                                        swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                        fast_math=self.fast_math,
                                    )
                                    val = act_f32.to(BFloat16).to(Float32)
                                acc[n_loc, e] = val
                            for i in cutlass.range_constexpr(2):
                                amax = fmax_f32(
                                    fabs_f32(acc[n_loc, i]), fabs_f32(acc[n_loc, 2 + i])
                                )
                                for mask in (4, 8, 16):
                                    amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
                                row = m_r0 + Int32(8 * n_loc) + Int32(2) * c + Int32(i)
                                if g == Int32(0) and row < rows:
                                    _st_shared_f32(
                                        s_amax_base
                                        + (row * Int32(4) + warp) * Int32(4),
                                        amax,
                                    )
                cute.arch.sync_threads()
                if warp < Int32(4):
                    pair_base = w_ch_w * Int32(2)
                    blk_idx = block * Int32(2)
                    for n_loc in cutlass.range_constexpr(4):
                        if (m_r0 + Int32(8 * n_loc)) < rows:
                            for i in cutlass.range_constexpr(2):
                                row = m_r0 + Int32(8 * n_loc) + Int32(2) * c + Int32(i)
                                if row < rows:
                                    a0_m = _ld_shared_f32(
                                        s_amax_base
                                        + (row * Int32(4) + pair_base) * Int32(4)
                                    )
                                    a1_m = _ld_shared_f32(
                                        s_amax_base
                                        + (row * Int32(4) + pair_base + Int32(1))
                                        * Int32(4)
                                    )
                                    amax = fmax_f32(a0_m, a1_m)
                                    byte = Uint32(0)
                                    inverse = Float32(0.0)
                                    if amax > Float32(0.0):
                                        _, byte = pow2_ceil_ue8m0(
                                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                        )
                                        inverse = _ue8m0_to_inv_f32_exact(byte)
                                    q_row_base = (
                                        sQ_base
                                        + row * Int32(64)
                                        + w_half_w * Int32(16)
                                        + g
                                    )
                                    pk = _cvt_f32x2_to_e4m3x2(
                                        acc[n_loc, i] * inverse,
                                        acc[n_loc, 2 + i] * inverse,
                                    )
                                    _st_shared_u8(q_row_base, pk)
                                    _st_shared_u8(
                                        q_row_base + Int32(8), pk >> Uint32(8)
                                    )
                                    if w_half_w == Int32(0) and g == Int32(0):
                                        route = route_base + Int64(row)
                                        _st_u8(
                                            int_scale_base
                                            + route * Int64(self.int_scale_stride)
                                            + Int64(blk_idx),
                                            byte,
                                        )
                cute.arch.sync_threads()
            else:
                if warp >= Int32(4) and ch_valid:
                    hw = warp - Int32(4)
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            for e in cutlass.range_constexpr(4):
                                g_off = (
                                    (hw * Int32(8) + Int32(n)) * Int32(4) + Int32(e)
                                ) * Int32(32) + lane
                                _st_shared_f32(
                                    buf_base + g_off * Int32(4),
                                    _fmul_rn(acc[n, e], a1),
                                )
                cute.arch.sync_threads()
                if warp < Int32(4) and ch_valid:
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            for e in cutlass.range_constexpr(4):
                                row = Int32(8 * n) + Int32(2) * c + Int32(e % 2)
                                val = Float32(0.0)
                                if row < rows:
                                    g_off = (
                                        (warp * Int32(8) + Int32(n)) * Int32(4)
                                        + Int32(e)
                                    ) * Int32(32) + lane
                                    gv = _ld_shared_f32(buf_base + g_off * Int32(4))
                                    uv = _fmul_rn(acc[n, e], a1)
                                    act_f32 = _apply_activation_scalar(
                                        gv,
                                        uv,
                                        activation=self.activation,
                                        swiglu_limit=self.swiglu_limit,
                                        swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                        fast_math=self.fast_math,
                                    )
                                    val = act_f32.to(BFloat16).to(Float32)
                                acc[n, e] = val
                            for i in cutlass.range_constexpr(2):
                                amax = fmax_f32(
                                    fabs_f32(acc[n, i]), fabs_f32(acc[n, 2 + i])
                                )
                                for mask in (4, 8, 16):
                                    amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
                                row = Int32(8 * n) + Int32(2) * c + Int32(i)
                                if g == Int32(0) and row < rows:
                                    _st_shared_f32(
                                        s_amax_base
                                        + (row * Int32(4) + warp) * Int32(4),
                                        amax,
                                    )
                cute.arch.sync_threads()
                if warp < Int32(4) and ch_valid:
                    pair_base = w_ch_w * Int32(2)
                    blk_idx = block * Int32(2) + w_ch_w
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            for i in cutlass.range_constexpr(2):
                                row = Int32(8 * n) + Int32(2) * c + Int32(i)
                                if row < rows:
                                    a0_m = _ld_shared_f32(
                                        s_amax_base
                                        + (row * Int32(4) + pair_base) * Int32(4)
                                    )
                                    a1_m = _ld_shared_f32(
                                        s_amax_base
                                        + (row * Int32(4) + pair_base + Int32(1))
                                        * Int32(4)
                                    )
                                    amax = fmax_f32(a0_m, a1_m)
                                    byte = Uint32(0)
                                    inverse = Float32(0.0)
                                    if amax > Float32(0.0):
                                        _, byte = pow2_ceil_ue8m0(
                                            amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                        )
                                        inverse = (
                                            _ue8m0_to_inv_f32_exact(byte)
                                            if cutlass.const_expr(self.w12c)
                                            else ue8m0_to_output_scale(byte)
                                        )
                                    q_row_base = (
                                        sQ_base
                                        + row * Int32(64)
                                        + w_ch_w * Int32(32)
                                        + w_half_w * Int32(16)
                                        + g
                                    )
                                    if cutlass.const_expr(self.w12c):
                                        pk = _cvt_f32x2_to_e4m3x2(
                                            acc[n, i] * inverse,
                                            acc[n, 2 + i] * inverse,
                                        )
                                        _st_shared_u8(q_row_base, pk)
                                        _st_shared_u8(
                                            q_row_base + Int32(8), pk >> Uint32(8)
                                        )
                                    else:
                                        for half in cutlass.range_constexpr(2):
                                            _st_shared_u8(
                                                q_row_base + Int32(8 * half),
                                                cvt_f32_to_e4m3(
                                                    acc[n, 2 * half + i] * inverse
                                                ),
                                            )
                                    if w_half_w == Int32(0) and g == Int32(0):
                                        route = route_base + Int64(row)
                                        _st_u8(
                                            int_scale_base
                                            + route * Int64(self.int_scale_stride)
                                            + Int64(blk_idx),
                                            byte,
                                        )
                cute.arch.sync_threads()
            # All 256 threads stream coalesced 16B v4 stores (64 rows x 4 chunks = 256 threads).
            n_v4 = Int32(4) if has_hi32 else Int32(2)
            q_r_out = tid >> Int32(2)
            q_v4 = tid & Int32(3)
            if q_r_out < rows and q_v4 < n_v4:
                v0, v1, v2, v3 = _ld_shared_v4_u32(
                    sQ_base + q_r_out * Int32(64) + q_v4 * Int32(16)
                )
                route = route_base + Int64(q_r_out)
                st_global_v4_u32(
                    int_fp8_base
                    + route * Int64(self.intermediate)
                    + Int64(row0 + q_v4 * Int32(16)),
                    v0,
                    v1,
                    v2,
                    v3,
                )

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.total_smem_bytes,)), byte_alignment=16
        )
        buf_base = smem_buf.iterator.toint().to(Int32)
        sA_base = buf_base
        sW_base = buf_base + Int32(self.sA_bytes)
        sA_sc_base = sW_base + Int32(self.sW_bytes)
        s_tok_base = sA_sc_base + Int32(self.sA_sc_bytes)
        warp_csf_smem = (
            s_tok_base + warp * Int32(64)
            if cutlass.const_expr(self.csf_inline)
            else Int32(0)
        )
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.persistent_max_ctas > 0):
            total_tiles = active_g * Int32(self.blocks_i)
            if tid == Int32(0):
                _st_shared_u32(
                    buf_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(buf_base).to(Int32)
            while tile_idx < total_tiles:
                group = tile_idx // Int32(self.blocks_i)
                block = tile_idx % Int32(self.blocks_i)
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base, s_tok_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group, active_g,
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        buf_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(buf_base).to(Int32)
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base, s_tok_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group, active_g,
                )


class _Sm89PrefillFc2V2Kernel:
    """Wave 6C Prefill FC2: BM=64, BN=128 (full nt tile), BK=64, 8 warps (1M x 8N).

    Wave 8B adds lock-free inline destination-3 CSF scale decoding
    (``csf_inline=True``) and a persistent tile-queue cap
    (``persistent_max_ctas > 0``) reserving SMs for concurrent auxiliary DMA.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        mma: str,
        scatter_mode: str,
        stages: int = 3,
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
        fused_cast: bool = False,
        output_dtype: str = "bfloat16",
        w12c: bool = False,
        w13c_pipe: bool = False,
        nvfp4_k16: bool = False,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.mma = mma
        self.scatter_mode = str(scatter_mode)
        if self.hidden % 128 != 0:
            raise ValueError("_Sm89PrefillFc2V2Kernel requires hidden % 128 == 0")
        self.stages = 2 if int(stages) == 2 else 3
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.nvfp4_k16 = bool(nvfp4_k16)
        self.csf_inline = False if self.nvfp4_k16 else bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.fused_cast = bool(fused_cast) and (self.scatter_mode == "atomic_f32")
        self.output_dtype = str(output_dtype)
        self.w12c = bool(w12c)
        self.w13c_pipe = bool(w13c_pipe) and self.w12c
        self.plane = _UnpaddedPlane(self.hidden, self.intermediate, self.hidden)
        self.nvfp4_scale = (
            _Nvfp4SwizzledScalePlane(self.hidden, self.intermediate)
            if self.nvfp4_k16
            else None
        )
        self.csf = (
            _Sm89CsfPlane(self.num_experts, self.hidden, self.intermediate, self.hidden)
            if self.csf_inline
            else None
        )
        self.csf_prefetch_bounds = (
            self.w12c and self.csf_inline and (self.plane.total_k_tiles <= 32)
        )
        self.int_scale_stride = _align_up(self.plane.k_blocks, 4)
        self.rows_per_cta = 128
        self.blocks_h = self.hidden // 128
        self.meta_cols = 3 + _PREFILL_GROUP_M
        self.sA_bytes = self.stages * 4096
        self.sW_bytes = self.stages * 4096
        self.sA_sc_bytes = self.stages * 256
        # Guarantee >= 16,896 B for dead-SMEM epilogue sOut[32, 132] float32,
        # placing s_csf and s_tile/s_arr strictly after it.
        self.main_smem_bytes = max(
            16896, self.sA_bytes + self.sW_bytes + self.sA_sc_bytes
        )
        self.csf_smem_bytes = 512 if self.csf_inline else 0
        self.tile_smem_bytes = (
            16 if (self.persistent_max_ctas > 0 or self.fused_cast) else 0
        )
        self.total_smem_bytes = (
            self.main_smem_bytes + self.csf_smem_bytes + self.tile_smem_bytes
        )

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        final_out_ptr: cute.Pointer,
        cast_flags_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        weights = cute.make_tensor(
            weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        grid_x = Int32(0)
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_h)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            # Group-inner, h-block-outer grid pins the 1-2 MiB output slice in L2.
            grid_x = max_groups
            grid = (max_groups, Int32(self.blocks_h), Int32(1))
        self.kernel(
            Int64(w2_ptr.toint()),
            Int64(s2_ptr.toint()),
            alpha2,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            weights,
            Int64(out_ptr.toint()),
            Int64(final_out_ptr.toint()),
            Int64(cast_flags_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
            num_tokens,
            grid_x,
        ).launch(
            grid=grid,
            block=(256, 1, 1),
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
        # Each block owns 128 hidden cols = 16 packs of 8 floats (32B read -> 16B write).
        total_v8 = Int64(num_tokens) * Int64(16)
        acc_col_off = Int64(block * Int32(128)) * Int64(4)
        out_col_off = Int64(block * Int32(128)) * Int64(2)
        h_acc_bytes = Int64(self.hidden * 4)
        h_out_bytes = Int64(self.hidden * 2)
        idx = Int64(tid)
        while idx < total_v8:
            tok = idx >> Int64(4)
            vcol = idx & Int64(15)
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
        total_v8 = Int64(num_tokens) * Int64(16)
        out_col_off = Int64(block * Int32(128)) * Int64(2)
        h_out_bytes = Int64(self.hidden * 2)
        idx = Int64(tid)
        while idx < total_v8:
            tok = idx >> Int64(4)
            vcol = idx & Int64(15)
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
        ks_idx: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        tid: Int32,
        load_r: Int32,
        load_ch: Int32,
        sa_off: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src_row: Int64,
        a_sc_row: Int64,
        w_nt_tid_base: Int64,
        w_l2_policy: Uint64,
        use_evict,
    ) -> None:
        kb0 = ks_idx * Int32(2)
        has_second_k = (kb0 + Int32(1)) < Int32(self.plane.k_blocks)
        stage_sA = sA_base + st_idx * Int32(4096)
        stage_sW = sW_base + st_idx * Int32(4096)
        stage_sA_sc = sA_sc_base + st_idx * Int32(256)

        in_k = (load_ch < Int32(2)) or has_second_k
        if in_k:
            if load_r < rows:
                _cp_async_cg_16(stage_sA + sa_off, a_src_row + Int64(kb0) * Int64(32))
            elif load_r < padded_rows:
                _st_shared_v4_u32(
                    stage_sA + sa_off, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
        if (not cutlass.const_expr(self.w12c)) or ((ks_idx & Int32(1)) == Int32(0)):
            if tid < Int32(_PREFILL_GROUP_M):
                kt = kb0 >> Int32(2)
                dst_sc = stage_sA_sc + tid * Int32(4)
                if tid < rows:
                    _cp_async_ca_4(dst_sc, a_sc_row + Int64(kt) * Int64(4))
                elif tid < padded_rows:
                    _st_shared_u32(dst_sc, Uint32(0))
        if (tid < Int32(128)) or has_second_k:
            if cutlass.const_expr(self.weight_evict_first):
                if use_evict:
                    cp_async4_shared_global_l2hint(
                        stage_sW + tid * Int32(16),
                        w_nt_tid_base + Int64(kb0) * Int64(2048),
                        w_l2_policy,
                    )
                else:
                    _cp_async_cg_16_l2(
                        stage_sW + tid * Int32(16),
                        w_nt_tid_base + Int64(kb0) * Int64(2048),
                    )
            else:
                _cp_async_cg_16_l2(
                    stage_sW + tid * Int32(16), w_nt_tid_base + Int64(kb0) * Int64(2048)
                )
        _cp_async_commit_group()

    @cute.jit
    def _epilogue_half(
        self,
        acc,
        buf_base: Int32,
        a2: Float32,
        rows: Int32,
        half_r0: Int32,
        n_base: int,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        row0: Int32,
        m_base: Int64,
        meta: cute.Tensor,
        topk_weights: cute.Tensor,
        out_base: Int64,
    ) -> None:
        # 1. Each warp writes its [32, 16] FP32 tile into sOut[32, 132] (0 bank conflicts).
        col_w0 = warp * Int32(16) + g
        for n_loc in cutlass.range_constexpr(4):
            n_idx = n_base + n_loc
            if Int32(8 * n_idx) < rows:
                for i in cutlass.range_constexpr(2):
                    r_loc = Int32(8 * n_loc) + Int32(2) * c + Int32(i)
                    if half_r0 + r_loc < rows:
                        row_off = r_loc * Int32(132)
                        v0 = _fmul_rn(acc[n_idx, i], a2)
                        v1 = _fmul_rn(acc[n_idx, 2 + i], a2)
                        _st_shared_f32(
                            buf_base + (row_off + col_w0) * Int32(4), v0
                        )
                        _st_shared_f32(
                            buf_base + (row_off + col_w0 + Int32(8)) * Int32(4), v1
                        )
        cute.arch.sync_threads()

        # 2. Each of the 8 warps drains 4 rows with 100% coalesced 128B warp bursts.
        if cutlass.const_expr(self.w12c):
            orig_routes = cute.make_rmem_tensor((4,), Int32)
            rws = cute.make_rmem_tensor((4,), Float32)
            for p in cutlass.range_constexpr(4):
                r_abs = half_r0 + Int32(p * 8) + warp
                orig_r = Int32(0)
                rw_v = Float32(0.0)
                if r_abs < rows:
                    orig_r = Int32(meta[m_base + Int64(3) + Int64(r_abs)])
                    if cutlass.const_expr(self.scatter_mode == "atomic_f32"):
                        rw_v = topk_weights[Int64(orig_r)]
                orig_routes[p] = orig_r
                rws[p] = rw_v
            for p in cutlass.range_constexpr(4):
                r_loc = Int32(p * 8) + warp
                r_abs = half_r0 + r_loc
                if r_abs < rows:
                    orig_route_i32 = orig_routes[p]
                    orig_route = Int64(orig_route_i32)
                    s_row = buf_base + r_loc * Int32(132 * 4)
                    if cutlass.const_expr(self.scatter_mode == "atomic_f32"):
                        rw = rws[p]
                        tok = Int64(_div_topk(orig_route_i32, self.topk))
                        tok_base = (
                            out_base
                            + tok * Int64(self.hidden * 4)
                            + Int64(row0) * Int64(4)
                        )
                        for k4 in cutlass.range_constexpr(4):
                            col_in = Int32(k4 * 32) + lane
                            val = _ld_shared_f32(s_row + col_in * Int32(4))
                            _atomic_add_f32_global(
                                tok_base + Int64(col_in) * Int64(4),
                                _fmul_rn(val, rw),
                            )
                    else:
                        route_addr = (
                            out_base
                            + orig_route * Int64(self.hidden * 2)
                            + Int64(row0) * Int64(2)
                        )
                        for k2 in cutlass.range_constexpr(2):
                            col_pair = Int32(k2 * 64) + lane * Int32(2)
                            v0 = _ld_shared_f32(s_row + col_pair * Int32(4))
                            v1 = _ld_shared_f32(s_row + (col_pair + Int32(1)) * Int32(4))
                            if cutlass.const_expr(self.scatter_mode == "route_bf16"):
                                pk = _pack_bf16x2(v0, v1)
                            else:
                                pk = _pack_f16x2(v0, v1)
                            _st_global_u32(route_addr + Int64(col_pair) * Int64(2), pk)
        else:
            topk_i = Int32(self.topk)
            for p in cutlass.range_constexpr(4):
                r_loc = Int32(p * 8) + warp
                r_abs = half_r0 + r_loc
                if r_abs < rows:
                    orig_route_i32 = Int32(meta[m_base + Int64(3) + Int64(r_abs)])
                    orig_route = Int64(orig_route_i32)
                    s_row = buf_base + r_loc * Int32(132 * 4)
                    if cutlass.const_expr(self.scatter_mode == "atomic_f32"):
                        rw = topk_weights[orig_route]
                        tok = Int64(orig_route_i32 // topk_i)
                        tok_base = (
                            out_base
                            + tok * Int64(self.hidden * 4)
                            + Int64(row0) * Int64(4)
                        )
                        for k4 in cutlass.range_constexpr(4):
                            col_in = Int32(k4 * 32) + lane
                            val = _ld_shared_f32(s_row + col_in * Int32(4))
                            _atomic_add_f32_global(
                                tok_base + Int64(col_in) * Int64(4),
                                _fmul_rn(val, rw),
                            )
                    else:
                        route_addr = (
                            out_base
                            + orig_route * Int64(self.hidden * 2)
                            + Int64(row0) * Int64(2)
                        )
                        for k2 in cutlass.range_constexpr(2):
                            col_pair = Int32(k2 * 64) + lane * Int32(2)
                            v0 = _ld_shared_f32(s_row + col_pair * Int32(4))
                            v1 = _ld_shared_f32(s_row + (col_pair + Int32(1)) * Int32(4))
                            if cutlass.const_expr(self.scatter_mode == "route_bf16"):
                                pk = _pack_bf16x2(v0, v1)
                            else:
                                pk = _pack_f16x2(v0, v1)
                            _st_global_u32(route_addr + Int64(col_pair) * Int64(2), pk)

    def _prep_k32_scales_fc2(self, a, sw0_cur, sw1_cur, k_sub: int):
        if cutlass.const_expr(self.nvfp4_k16):
            s_lo0, s_lo1 = _e4m3_pair_to_f32(sw0_cur, k_sub)
            s_hi0, s_hi1 = _e4m3_pair_to_f32(sw1_cur, k_sub)
            if cutlass.const_expr(self.mma == "f16"):
                return a, Float32(0.0), Float32(0.0), s_lo0, s_lo1, s_hi0, s_hi1
            a_f, s_lo, s_hi = _fold_nvfp4_k16_to_e4m3(a, s_lo0, s_lo1, s_hi0, s_hi1)
            return a_f, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1
        s_lo = _ue8m0_byte_value(sw0_cur, k_sub)
        s_hi = _ue8m0_byte_value(sw1_cur, k_sub)
        z = Float32(0.0)
        return a, s_lo, s_hi, z, z, z, z

    def _mma_f16_1m(
        self, acc, n: int, a_f16, b_f16, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
    ):
        if cutlass.const_expr(self.nvfp4_k16):
            _promoted_mma_f16_preconv_k16_1m(
                acc, n, a_f16, b_f16, s_lo0, s_lo1, s_hi0, s_hi1, sa0, sa1
            )
        else:
            _promoted_mma_f16_preconv_1m(acc, n, a_f16, b_f16, s_lo, s_hi, sa0, sa1)

    @cute.jit
    def _run_tile(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out_base: Int64,
        meta: cute.Tensor,
        buf_base: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
        active_g: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            use_evict = cutlass.Boolean(self.weight_evict_first)
            if cutlass.const_expr(self.w12c and self.weight_evict_first):
                if (group + Int32(1)) < active_g:
                    next_e = Int64(
                        meta[Int64(group + Int32(1)) * Int64(self.meta_cols)]
                    )
                    if next_e == expert:
                        use_evict = cutlass.Boolean(False)
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            plane = self.plane
            row0 = block * Int32(128)
            load_r = tid >> Int32(2)
            load_ch = tid & Int32(3)
            sa_off = load_r * Int32(64) + (
                (load_ch ^ (load_r & Int32(3))) << Int32(4)
            )
            a_src_row = (
                int_fp8_base
                + (route_base + Int64(load_r)) * Int64(self.intermediate)
                + Int64(load_ch * Int32(16))
            )
            a_sc_row = (
                int_scale_base
                + (route_base + Int64(tid)) * Int64(self.int_scale_stride)
            )
            w_nt_tid_base = (
                w_base
                + expert * Int64(plane.payload_bytes)
                + Int64(block) * Int64(128 * (self.intermediate // 2))
                + Int64(tid) * Int64(16)
            )

            k_blocks = plane.k_blocks
            k_stages = (k_blocks + 1) // 2
            prefetch_init = min(self.stages - 1, k_stages)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base,
                    tid, load_r, load_ch, sa_off, rows, padded_rows,
                    a_src_row, a_sc_row, w_nt_tid_base,
                    w_l2_policy, use_evict,
                )

            acc = cute.make_rmem_tensor((8, 4), Float32)
            acc.fill(0)
            sa_w = cute.make_rmem_tensor((8, 2), Uint32)
            sa_w.fill(0)
            sw_words = cute.make_rmem_tensor((2,), Uint32)
            sw_words.fill(0)

            w_ch_w = warp >> Int32(1)
            w_half_w = warp & Int32(1)
            w_lane_off = (
                w_ch_w * Int32(512) + lane * Int32(16) + w_half_w * Int32(8)
            )
            r_warp0 = warp * Int32(16)
            if cutlass.const_expr(self.csf_inline):
                s_lo_addr, s_lo_stride, s_lo_tail = Int64(0), Int64(0), Int64(0)
                s_hi_addr, s_hi_stride, s_hi_tail = Int64(0), Int64(0), Int64(0)
            elif cutlass.const_expr(self.nvfp4_k16):
                row_lo = row0 + r_warp0 + g
                s_lo_addr = self.nvfp4_scale.k64_addr(s_base, expert, row_lo)
                s_hi_addr = self.nvfp4_scale.k64_addr(
                    s_base, expert, row_lo + Int32(8)
                )
                s_lo_stride, s_lo_tail = Int64(512), Int64(0)
                s_hi_stride, s_hi_tail = Int64(512), Int64(0)
            else:
                row_lo = row0 + r_warp0 + g
                s_lo_addr, s_lo_stride, s_lo_tail = plane.scale_tile_addrs(
                    s_base, expert, 0, row_lo
                )
                s_hi_addr, s_hi_stride, s_hi_tail = plane.scale_tile_addrs(
                    s_base, expert, 0, row_lo + Int32(8)
                )
            base_u8_csf = Uint32(0)
            csf_f0 = Uint32(0)
            csf_e0 = Uint32(0)
            if cutlass.const_expr(self.csf_inline):
                if lane < Int32(16):
                    base_u8_csf = self.csf.load_base_u8(
                        s_base, expert, row0 + r_warp0 + lane
                    )
                if cutlass.const_expr(self.csf_prefetch_bounds):
                    csf_f0, csf_e0 = self.csf.prefetch_bounds_lane(
                        s_base, expert, block, lane, lane < Int32(plane.total_k_tiles)
                    )

            # Overlap kt=0 CSF/scale decode behind prologue cp.async wait.
            if cutlass.const_expr(self.nvfp4_k16):
                sw_words[0] = _ld_nc_u32(s_lo_addr)
                sw_words[1] = _ld_nc_u32(s_hi_addr)
            elif cutlass.const_expr(plane.full_k_tiles > 0):
                if cutlass.const_expr(self.csf_inline):
                    if cutlass.const_expr(self.csf_prefetch_bounds):
                        f_init = _shfl_idx(csf_f0, Int32(0))
                        e_init = _shfl_idx(csf_e0, Int32(0))
                        sw_words[0], sw_words[1] = self.csf.decode_warp_rows16_prefetched(
                            s_base, csf_vo, expert, block, r_warp0, Int32(128),
                            Int32(0), 4, base_u8_csf, g, lane, warp_csf_smem,
                            f_init, e_init,
                        )
                    else:
                        sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                            s_base, csf_vo, expert, block, r_warp0, Int32(128),
                            Int32(0), 4, base_u8_csf, g, lane, warp_csf_smem,
                        )
                else:
                    sw_words[0] = _ld_nc_u32(s_lo_addr)
                    sw_words[1] = _ld_nc_u32(s_hi_addr)
            elif cutlass.const_expr(plane.tail_k_blocks > 0):
                if cutlass.const_expr(self.csf_inline):
                    if cutlass.const_expr(self.csf_prefetch_bounds):
                        f_init = _shfl_idx(csf_f0, Int32(0))
                        e_init = _shfl_idx(csf_e0, Int32(0))
                        sw_words[0], sw_words[1] = self.csf.decode_warp_rows16_prefetched(
                            s_base, csf_vo, expert, block, r_warp0, Int32(128),
                            Int32(0), plane.tail_k_blocks, base_u8_csf, g, lane,
                            warp_csf_smem, f_init, e_init,
                        )
                    else:
                        sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                            s_base, csf_vo, expert, block, r_warp0, Int32(128),
                            Int32(0), plane.tail_k_blocks, base_u8_csf, g, lane,
                            warp_csf_smem,
                        )
                else:
                    sw_words[0] = _load_tail_scale_word(s_lo_tail, plane.tail_k_blocks)
                    sw_words[1] = _load_tail_scale_word(s_hi_tail, plane.tail_k_blocks)

            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            g_swz = g & Int32(3)
            c_hi = c >> Int32(1)
            sub8 = (c & Int32(1)) << Int32(3)
            g_row_off = g * Int32(64)
            full_rows = rows > Int32(56)

            for ks_idx in range(k_stages):
                cur = ks_idx % Int32(self.stages)
                nxt_ks = ks_idx + Int32(self.stages - 1)
                if nxt_ks < Int32(k_stages):
                    self._issue_stage(
                        nxt_ks, nxt_ks % Int32(self.stages),
                        sA_base, sW_base, sA_sc_base,
                        tid, load_r, load_ch, sa_off, rows, padded_rows,
                        a_src_row, a_sc_row, w_nt_tid_base,
                        w_l2_policy, use_evict,
                    )

                kb0 = ks_idx * Int32(2)
                # Shift once per stage (0 or 16) so inner k_sub loop uses static 2-op shifts.
                shift16 = (ks_idx & Int32(1)).to(Uint32) << Uint32(4)
                if cutlass.const_expr(self.nvfp4_k16):
                    sw0_cur = sw_words[0]
                    sw1_cur = sw_words[1]
                else:
                    sw0_cur = sw_words[0] >> shift16
                    sw1_cur = sw_words[1] >> shift16

                sa_sc_stage = sA_sc_base + cur * Int32(256)
                if cutlass.const_expr(self.w12c):
                    # Wave 12C: load 4-byte a_sc word ONCE on even ks_idx; shift >> 16 on odd.
                    if (ks_idx & Int32(1)) == Int32(0):
                        if full_rows:
                            for n in cutlass.range_constexpr(8):
                                r_sc = Int32(8 * n) + Int32(2) * c
                                sa_w[n, 0] = _ld_shared_u32(
                                    sa_sc_stage + r_sc * Int32(4)
                                )
                                sa_w[n, 1] = _ld_shared_u32(
                                    sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                )
                        else:
                            for n in cutlass.range_constexpr(8):
                                if Int32(8 * n) < rows:
                                    r_sc = Int32(8 * n) + Int32(2) * c
                                    sa_w[n, 0] = _ld_shared_u32(
                                        sa_sc_stage + r_sc * Int32(4)
                                    )
                                    sa_w[n, 1] = _ld_shared_u32(
                                        sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                    )
                    else:
                        for n in cutlass.range_constexpr(8):
                            sa_w[n, 0] = sa_w[n, 0] >> Uint32(16)
                            sa_w[n, 1] = sa_w[n, 1] >> Uint32(16)
                else:
                    for n in cutlass.range_constexpr(8):
                        if Int32(8 * n) < rows:
                            r_sc = Int32(8 * n) + Int32(2) * c
                            sa_w[n, 0] = (
                                _ld_shared_u32(sa_sc_stage + r_sc * Int32(4)) >> shift16
                            )
                            sa_w[n, 1] = (
                                _ld_shared_u32(
                                    sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                )
                                >> shift16
                            )

                sa_stage = sA_base + cur * Int32(4096) + g_row_off
                sw_stage = sW_base + cur * Int32(4096) + w_lane_off

                if cutlass.const_expr(self.w13c_pipe):
                    # Wave 13C: double-buffer sW across k_sub=0,1 + continuous 1-ahead
                    # sA ld.shared/MMA pipelining for BOTH full_rows and partial rows.
                    w_c0, w_c1 = _ld_shared_v2_u32(sw_stage)
                    w_n0 = Uint32(0)
                    w_n1 = Uint32(0)
                    if (kb0 + Int32(1)) < Int32(k_blocks):
                        w_n0, w_n1 = _ld_shared_v2_u32(sw_stage + Int32(2048))
                    for k_sub in cutlass.range_constexpr(2):
                        kb_cur = kb0 + Int32(k_sub)
                        if kb_cur < Int32(k_blocks):
                            a = (
                                _relabel_a_fast(w_c0, w_c1)
                                if cutlass.const_expr(k_sub == 0)
                                else _relabel_a_fast(w_n0, w_n1)
                            )
                            a, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1 = (
                                self._prep_k32_scales_fc2(a, sw0_cur, sw1_cur, k_sub)
                            )
                            swz_col = (
                                ((Int32(k_sub * 2) + c_hi) ^ g_swz) << Int32(4)
                            ) + sub8
                            sa_u_base = sa_stage + swz_col
                            if cutlass.const_expr(self.mma == "f16"):
                                a_f16 = _cvt_a_f16(a)
                                if full_rows:
                                    bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                    for n in cutlass.range_constexpr(8):
                                        bv_n0 = Uint32(0)
                                        bv_n1 = Uint32(0)
                                        if cutlass.const_expr(n < 7):
                                            bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                sa_u_base + Int32((n + 1) * 512)
                                            )
                                        self._mma_f16_1m(
                                            acc, n, a_f16, _cvt_b_f16(bv_c0, bv_c1),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n, 0], k_sub),
                                            _ue8m0_byte_value(sa_w[n, 1], k_sub),
                                        )
                                        if cutlass.const_expr(n < 7):
                                            bv_c0 = bv_n0
                                            bv_c1 = bv_n1
                                else:
                                    bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                    for n in cutlass.range_constexpr(8):
                                        if Int32(8 * n) < rows:
                                            bv_n0 = Uint32(0)
                                            bv_n1 = Uint32(0)
                                            if cutlass.const_expr(n < 7):
                                                if Int32(8 * (n + 1)) < rows:
                                                    bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                        sa_u_base + Int32((n + 1) * 512)
                                                    )
                                            self._mma_f16_1m(
                                                acc, n, a_f16, _cvt_b_f16(bv_c0, bv_c1),
                                                s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                                _ue8m0_byte_value(sa_w[n, 0], k_sub),
                                                _ue8m0_byte_value(sa_w[n, 1], k_sub),
                                            )
                                            if cutlass.const_expr(n < 7):
                                                bv_c0 = bv_n0
                                                bv_c1 = bv_n1
                            else:
                                if full_rows:
                                    bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                    for n in cutlass.range_constexpr(8):
                                        bv_n0 = Uint32(0)
                                        bv_n1 = Uint32(0)
                                        if cutlass.const_expr(n < 7):
                                            bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                sa_u_base + Int32((n + 1) * 512)
                                            )
                                        _promoted_mma_fp8_1m(
                                            acc, n, a, bv_c0, bv_c1, s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n, 0], k_sub),
                                            _ue8m0_byte_value(sa_w[n, 1], k_sub),
                                        )
                                        if cutlass.const_expr(n < 7):
                                            bv_c0 = bv_n0
                                            bv_c1 = bv_n1
                                else:
                                    bv_c0, bv_c1 = _ld_shared_v2_u32(sa_u_base)
                                    for n in cutlass.range_constexpr(8):
                                        if Int32(8 * n) < rows:
                                            bv_n0 = Uint32(0)
                                            bv_n1 = Uint32(0)
                                            if cutlass.const_expr(n < 7):
                                                if Int32(8 * (n + 1)) < rows:
                                                    bv_n0, bv_n1 = _ld_shared_v2_u32(
                                                        sa_u_base + Int32((n + 1) * 512)
                                                    )
                                            _promoted_mma_fp8_1m(
                                                acc, n, a, bv_c0, bv_c1, s_lo, s_hi,
                                                _ue8m0_byte_value(sa_w[n, 0], k_sub),
                                                _ue8m0_byte_value(sa_w[n, 1], k_sub),
                                            )
                                            if cutlass.const_expr(n < 7):
                                                bv_c0 = bv_n0
                                                bv_c1 = bv_n1
                else:
                    for k_sub in cutlass.range_constexpr(2):
                        kb_cur = kb0 + Int32(k_sub)
                        if kb_cur < Int32(k_blocks):
                            w_pair = _ld_shared_v2_u32(sw_stage + Int32(k_sub * 2048))
                            a = (
                                _relabel_a_fast(w_pair[0], w_pair[1])
                                if cutlass.const_expr(self.w12c)
                                else _relabel_a(w_pair[0], w_pair[1])
                            )
                            a, s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1 = (
                                self._prep_k32_scales_fc2(a, sw0_cur, sw1_cur, k_sub)
                            )
                            swz_col = (
                                ((Int32(k_sub * 2) + c_hi) ^ g_swz) << Int32(4)
                            ) + sub8
                            sa_u_base = sa_stage + swz_col
                            if cutlass.const_expr(self.mma == "f16"):
                                a_f16 = _cvt_a_f16(a)
                                if cutlass.const_expr(self.w12c) and full_rows:
                                    for p in cutlass.range_constexpr(4):
                                        n0 = 2 * p
                                        n1 = n0 + 1
                                        bv0 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n0 * 512)
                                        )
                                        bv1 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n1 * 512)
                                        )
                                        self._mma_f16_1m(
                                            acc, n0, a_f16, _cvt_b_f16(bv0[0], bv0[1]),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n0, 0], k_sub),
                                            _ue8m0_byte_value(sa_w[n0, 1], k_sub),
                                        )
                                        self._mma_f16_1m(
                                            acc, n1, a_f16, _cvt_b_f16(bv1[0], bv1[1]),
                                            s_lo, s_hi, s_lo0, s_lo1, s_hi0, s_hi1,
                                            _ue8m0_byte_value(sa_w[n1, 0], k_sub),
                                            _ue8m0_byte_value(sa_w[n1, 1], k_sub),
                                        )
                                else:
                                    for n in cutlass.range_constexpr(8):
                                        if Int32(8 * n) < rows:
                                            b_v = _ld_shared_v2_u32(
                                                sa_u_base + Int32(n * 512)
                                            )
                                            sa0 = _ue8m0_byte_value(sa_w[n, 0], k_sub)
                                            sa1 = _ue8m0_byte_value(sa_w[n, 1], k_sub)
                                            self._mma_f16_1m(
                                                acc,
                                                n,
                                                a_f16,
                                                _cvt_b_f16(b_v[0], b_v[1]),
                                                s_lo,
                                                s_hi,
                                                s_lo0,
                                                s_lo1,
                                                s_hi0,
                                                s_hi1,
                                                sa0,
                                                sa1,
                                            )
                            else:
                                if cutlass.const_expr(self.w12c) and full_rows:
                                    for p in cutlass.range_constexpr(4):
                                        n0 = 2 * p
                                        n1 = n0 + 1
                                        bv0 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n0 * 512)
                                        )
                                        bv1 = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n1 * 512)
                                        )
                                        _promoted_mma_fp8_1m(
                                            acc, n0, a, bv0[0], bv0[1], s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n0, 0], k_sub),
                                            _ue8m0_byte_value(sa_w[n0, 1], k_sub),
                                        )
                                        _promoted_mma_fp8_1m(
                                            acc, n1, a, bv1[0], bv1[1], s_lo, s_hi,
                                            _ue8m0_byte_value(sa_w[n1, 0], k_sub),
                                            _ue8m0_byte_value(sa_w[n1, 1], k_sub),
                                        )
                                else:
                                    for n in cutlass.range_constexpr(8):
                                        if Int32(8 * n) < rows:
                                            b_v = _ld_shared_v2_u32(
                                                sa_u_base + Int32(n * 512)
                                            )
                                            sa0 = _ue8m0_byte_value(sa_w[n, 0], k_sub)
                                            sa1 = _ue8m0_byte_value(sa_w[n, 1], k_sub)
                                            _promoted_mma_fp8_1m(
                                                acc,
                                                n,
                                                a,
                                                b_v[0],
                                                b_v[1],
                                                s_lo,
                                                s_hi,
                                                sa0,
                                                sa1,
                                            )

                # Prefetch next scale word before cp.async wait.
                if cutlass.const_expr(self.nvfp4_k16):
                    if (ks_idx + Int32(1)) < Int32(k_stages):
                        nxt_ks_s = ks_idx + Int32(1)
                        sw_words[0] = _ld_nc_u32(
                            s_lo_addr + Int64(nxt_ks_s) * s_lo_stride
                        )
                        sw_words[1] = _ld_nc_u32(
                            s_hi_addr + Int64(nxt_ks_s) * s_hi_stride
                        )
                elif ((ks_idx & Int32(1)) == Int32(1)) and (
                    (ks_idx + Int32(1)) < Int32(k_stages)
                ):
                    nxt_kt = (ks_idx + Int32(1)) >> Int32(1)
                    if nxt_kt < Int32(plane.full_k_tiles):
                        if cutlass.const_expr(self.csf_inline):
                            if cutlass.const_expr(self.csf_prefetch_bounds):
                                f_n = _shfl_idx(csf_f0, nxt_kt)
                                e_n = _shfl_idx(csf_e0, nxt_kt)
                                sw_words[0], sw_words[1] = (
                                    self.csf.decode_warp_rows16_prefetched(
                                        s_base, csf_vo, expert, block, r_warp0, Int32(128),
                                        nxt_kt, 4, base_u8_csf, g, lane, warp_csf_smem,
                                        f_n, e_n,
                                    )
                                )
                            else:
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, expert, block, r_warp0, Int32(128),
                                    nxt_kt, 4, base_u8_csf, g, lane, warp_csf_smem,
                                )
                        else:
                            sw_words[0] = _ld_nc_u32(
                                s_lo_addr + Int64(nxt_kt) * s_lo_stride
                            )
                            sw_words[1] = _ld_nc_u32(
                                s_hi_addr + Int64(nxt_kt) * s_hi_stride
                            )
                    elif cutlass.const_expr(plane.tail_k_blocks > 0):
                        if cutlass.const_expr(self.csf_inline):
                            if cutlass.const_expr(self.csf_prefetch_bounds):
                                f_n = _shfl_idx(csf_f0, nxt_kt)
                                e_n = _shfl_idx(csf_e0, nxt_kt)
                                sw_words[0], sw_words[1] = (
                                    self.csf.decode_warp_rows16_prefetched(
                                        s_base, csf_vo, expert, block, r_warp0, Int32(128),
                                        nxt_kt, plane.tail_k_blocks, base_u8_csf, g, lane,
                                        warp_csf_smem, f_n, e_n,
                                    )
                                )
                            else:
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, expert, block, r_warp0, Int32(128),
                                    nxt_kt, plane.tail_k_blocks, base_u8_csf, g, lane,
                                    warp_csf_smem,
                                )
                        else:
                            sw_words[0] = _load_tail_scale_word(
                                s_lo_tail, plane.tail_k_blocks
                            )
                            sw_words[1] = _load_tail_scale_word(
                                s_hi_tail, plane.tail_k_blocks
                            )

                if nxt_ks < Int32(k_stages):
                    _cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                elif ks_idx + Int32(1) < Int32(k_stages):
                    _cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # Coalesced SMEM epilogue reusing dead sA + sW SMEM (0 extra SMEM).
            cute.arch.sync_threads()
            a2 = alpha2[expert.to(Int32)]
            self._epilogue_half(
                acc, buf_base, a2, rows, Int32(0), 0,
                warp, lane, g, c, row0, m_base, meta, topk_weights, out_base,
            )
            if rows > Int32(32):
                cute.arch.sync_threads()
                self._epilogue_half(
                    acc, buf_base, a2, rows, Int32(32), 4,
                    warp, lane, g, c, row0, m_base, meta, topk_weights, out_base,
                )

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out_base: Int64,
        final_out_base: Int64,
        cast_flags_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
        num_tokens: Int32,
        grid_x: Int32,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.total_smem_bytes,)), byte_alignment=16
        )
        buf_base = smem_buf.iterator.toint().to(Int32)
        sA_base = buf_base
        sW_base = buf_base + Int32(self.sA_bytes)
        sA_sc_base = sW_base + Int32(self.sW_bytes)
        warp_csf_smem = (
            buf_base + Int32(self.main_smem_bytes) + warp * Int32(64)
            if cutlass.const_expr(self.csf_inline)
            else Int32(0)
        )
        s_tile_base = (
            buf_base + Int32(self.main_smem_bytes + self.csf_smem_bytes)
            if cutlass.const_expr(self.persistent_max_ctas > 0 or self.fused_cast)
            else Int32(0)
        )
        s_arr_base = s_tile_base + Int32(4)
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.persistent_max_ctas > 0):
            if cutlass.const_expr(self.fused_cast):
                if active_g == Int32(0):
                    b_zero = Int32(cute.arch.block_idx()[0])
                    while b_zero < Int32(self.blocks_h):
                        self._zero_out_block(final_out_base, b_zero, num_tokens, tid)
                        b_zero += grid_x
            total_tiles = active_g * Int32(self.blocks_h)
            if tid == Int32(0):
                _st_shared_u32(
                    s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
            while tile_idx < total_tiles:
                block = tile_idx // active_g
                group = tile_idx % active_g
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group, active_g,
                )
                cute.arch.sync_threads()
                if cutlass.const_expr(self.fused_cast):
                    _fence_acq_rel_gpu()
                    if tid == Int32(0):
                        _st_shared_u32(
                            s_arr_base,
                            _atomic_add_gpu_u32(
                                cast_flags_base + Int64(block) * Int64(4), Uint32(1)
                            ),
                        )
                    cute.arch.sync_threads()
                    if _ld_shared_u32(s_arr_base) == (active_g - Int32(1)).to(Uint32):
                        _fence_acq_rel_gpu()
                        self._fused_cast_block(
                            out_base, final_out_base, block, num_tokens, tid
                        )
                        cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
        else:
            group = Int32(cute.arch.block_idx()[0])
            block = Int32(cute.arch.block_idx()[1])
            if cutlass.const_expr(self.fused_cast):
                if active_g == Int32(0):
                    if group == Int32(0):
                        self._zero_out_block(final_out_base, block, num_tokens, tid)
            if group < active_g:
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group, active_g,
                )
                if cutlass.const_expr(self.fused_cast):
                    cute.arch.sync_threads()
                    _fence_acq_rel_gpu()
                    if tid == Int32(0):
                        _st_shared_u32(
                            s_arr_base,
                            _atomic_add_gpu_u32(
                                cast_flags_base + Int64(block) * Int64(4), Uint32(1)
                            ),
                        )
                    cute.arch.sync_threads()
                    if _ld_shared_u32(s_arr_base) == (active_g - Int32(1)).to(Uint32):
                        _fence_acq_rel_gpu()
                        self._fused_cast_block(
                            out_base, final_out_base, block, num_tokens, tid
                        )


class _Sm89PrefillFc1V3Kernel:
    """Wave 8B Prefill FC1: BM=128, exact BN=64 (32 up + 32 gate), BK=128, 4 warps.

    Eliminates both bottlenecks measured in Wave 7 ``nsys`` on 8K prefill:
    - Exact ``BN_inter=32`` (``9`` tiles for ``I=288``): **0% N-padding** (eliminates
      V2's ``+11.1%`` wasted Block 4 with 4/8 dead warps).
    - ``BM=128`` cuts active expert groups by ~32% (``575 -> ~390`` at M=4096, E=384,
      top_k=6), cutting global ``w13`` weight reads by ~32% while staying at **41.8 KiB
      SMEM** (2 CTAs/SM on AD102 100 KiB) and **<= 128 regs/thread** via direct
      ``ld.shared.v2.u32`` activation-scale reads and SMEM-backed token lookup.
    - Lock-free inline destination-3 CSF scale decoding (``csf_inline=True``),
      ``L2::evict_first`` weight loads, and persistent dynamic tile queue capped at
      ``(sm_count - reserve_sms) * 2`` to keep SMs free for high-prio aux DMA streams.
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
        stages: int = 2,
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        if not self.is_gated or self.hidden % 128 != 0:
            raise ValueError(
                "_Sm89PrefillFc1V3Kernel requires gated activation and hidden % 128 == 0"
            )
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.mma = mma
        self.stages = 3 if int(stages) == 3 else 2
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.csf_inline = bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.blocks_i = self.intermediate // 32
        self.int_scale_stride = _align_up(self.blocks_i, 4)
        self.plane = _UnpaddedPlane(2 * self.intermediate, self.hidden, self.intermediate)
        self.csf = (
            _Sm89CsfPlane(
                self.num_experts, 2 * self.intermediate, self.hidden, self.intermediate
            )
            if self.csf_inline
            else None
        )
        self.meta_cols = 3 + _PREFILL_V3_GROUP_M
        self.sA_bytes = self.stages * 16384
        self.sW_bytes = self.stages * 4096
        self.sA_sc_bytes = self.stages * 512
        self.s_tok_bytes = 512
        self.csf_smem_bytes = 256 if self.csf_inline else 0
        self.tile_smem_bytes = 16 if self.persistent_max_ctas > 0 else 0
        self.total_smem_bytes = (
            self.sA_bytes
            + self.sW_bytes
            + self.sA_sc_bytes
            + self.s_tok_bytes
            + self.csf_smem_bytes
            + self.tile_smem_bytes
        )

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_i)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid = (Int32(self.blocks_i), max_groups, Int32(1))
        self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_ptr.toint()),
            alpha1,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
        ).launch(
            grid=grid,
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_stage(
        self,
        kt: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        s_tok_base: Int32,
        x_base: Int64,
        tid: Int32,
        r_base: Int32,
        ch: Int32,
        sa_off0: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_sc_row: Int64,
        w_ksub: Int32,
        sw_up_off: Int32,
        up_chunk: Int64,
        up_kstride: Int64,
        gt_chunk: Int64,
        gt_kstride: Int64,
        w_l2_policy: Uint64,
    ) -> None:
        stage_sA = sA_base + st_idx * Int32(16384)
        stage_sW = sW_base + st_idx * Int32(4096)
        stage_sA_sc = sA_sc_base + st_idx * Int32(512)
        k_byte_ch = Int64(kt) * Int64(128) + Int64(ch * Int32(16))
        h64 = Int64(self.hidden)
        for k_row in cutlass.range_constexpr(8):
            r_k = r_base + Int32(k_row * 16)
            dst_a = stage_sA + sa_off0 + Int32(k_row * 2048)
            if r_k < rows:
                tok_k = _ld_shared_u32(s_tok_base + r_k * Int32(4)).to(Int32)
                _cp_async_cg_16(dst_a, x_base + Int64(tok_k) * h64 + k_byte_ch)
            elif r_k < padded_rows:
                _st_shared_v4_u32(
                    dst_a, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
        dst_sc = stage_sA_sc + tid * Int32(4)
        if tid < rows:
            _cp_async_ca_4(dst_sc, a_sc_row + Int64(kt) * Int64(4))
        elif tid < padded_rows:
            _st_shared_u32(dst_sc, Uint32(0))
        kb = kt * Int32(4) + w_ksub
        if cutlass.const_expr(self.weight_evict_first):
            cp_async4_shared_global_l2hint(
                stage_sW + sw_up_off, up_chunk + Int64(kb) * up_kstride, w_l2_policy
            )
            cp_async4_shared_global_l2hint(
                stage_sW + sw_up_off + Int32(2048),
                gt_chunk + Int64(kb) * gt_kstride,
                w_l2_policy,
            )
        else:
            _cp_async_cg_16_l2(
                stage_sW + sw_up_off, up_chunk + Int64(kb) * up_kstride
            )
            _cp_async_cg_16_l2(
                stage_sW + sw_up_off + Int32(2048), gt_chunk + Int64(kb) * gt_kstride
            )
        _cp_async_commit_group()

    @cute.jit
    def _run_tile(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        buf_base: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        s_tok_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            topk = Int32(self.topk)
            safe = tid if tid < rows else Int32(0)
            tok_tid = Int32(meta[m_base + Int64(3) + Int64(safe)]) // topk
            _st_shared_u32(s_tok_base + tid * Int32(4), tok_tid.to(Uint32))
            cute.arch.sync_threads()

            plane = self.plane
            row0 = block * Int32(32)
            r_base = tid >> Int32(3)
            ch = tid & Int32(7)
            sa_off0 = r_base * Int32(128) + (
                (ch ^ ((r_base & Int32(3)) << Int32(1))) << Int32(4)
            )
            a_sc_row = xs_base + Int64(tok_tid) * Int64(plane.k_blocks)

            w_ksub = tid >> Int32(5)
            w_lane = tid & Int32(31)
            sw_up_off = w_ksub * Int32(512) + w_lane * Int32(16)
            up_chunk, up_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row0, w_lane
            )
            gt_chunk, gt_kstride = plane.chunk_base_and_stride(
                w_base, expert, 1, row0, w_lane
            )

            k_tiles = plane.full_k_tiles
            prefetch_init = min(self.stages - 1, k_tiles)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base, s_tok_base, x_base,
                    tid, r_base, ch, sa_off0, rows, padded_rows,
                    a_sc_row, w_ksub, sw_up_off,
                    up_chunk, up_kstride, gt_chunk, gt_kstride, w_l2_policy,
                )
            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            acc = cute.make_rmem_tensor((16, 4), Float32)
            acc.fill(0)

            w_sec_w = warp >> Int32(1)
            w_half_w = warp & Int32(1)
            w_smem_warp_off = (
                w_sec_w * Int32(2048) + lane * Int32(16) + w_half_w * Int32(8)
            )
            row0_warp = row0 + w_half_w * Int32(16)
            own_row_lo = row0_warp + g
            sw_lo_0, sw_lo_stride, _ = plane.scale_tile_addrs(
                s_base, expert, 0, own_row_lo
            )
            sw_hi_0, sw_hi_stride, _ = plane.scale_tile_addrs(
                s_base, expert, 0, own_row_lo + Int32(8)
            )
            sec_scale_off = Int64(w_sec_w) * Int64(plane.group_scale_bytes)
            sw_lo_addr = sw_lo_0 + sec_scale_off
            sw_hi_addr = sw_hi_0 + sec_scale_off

            rg_csf = row0 // Int32(128)
            r_warp0_csf = (row0 % Int32(128)) + w_half_w * Int32(16)
            nr_csf = cutlass.min(
                Int32(128), Int32(self.intermediate) - rg_csf * Int32(128)
            )
            src_e_csf = expert * Int64(2) + Int64(w_sec_w)
            base_u8_csf = Uint32(0)
            if cutlass.const_expr(self.csf_inline):
                if lane < Int32(16):
                    base_u8_csf = self.csf.load_base_u8(
                        s_base, src_e_csf, row0_warp + lane
                    )

            g_swz = (g & Int32(3)) << Int32(1)
            c_hi = c >> Int32(1)
            sub8 = (c & Int32(1)) << Int32(3)
            g_row_off = g * Int32(128)
            c2_bytes = (Int32(2) * c) * Int32(4)

            for kt in range(k_tiles):
                cur = kt % Int32(self.stages)
                nxt_kt = kt + Int32(self.stages - 1)
                if nxt_kt < Int32(k_tiles):
                    self._issue_stage(
                        nxt_kt, nxt_kt % Int32(self.stages),
                        sA_base, sW_base, sA_sc_base, s_tok_base, x_base,
                        tid, r_base, ch, sa_off0, rows, padded_rows,
                        a_sc_row, w_ksub, sw_up_off,
                        up_chunk, up_kstride, gt_chunk, gt_kstride, w_l2_policy,
                    )
                if cutlass.const_expr(self.csf_inline):
                    sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16(
                        s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                        nr_csf, kt, 4, base_u8_csf, g, lane, warp_csf_smem,
                    )
                else:
                    sw_lo_w = _ld_nc_u32(sw_lo_addr + Int64(kt) * sw_lo_stride)
                    sw_hi_w = _ld_nc_u32(sw_hi_addr + Int64(kt) * sw_hi_stride)
                sa_sc_stage = sA_sc_base + cur * Int32(512) + c2_bytes
                sa_stage = sA_base + cur * Int32(16384) + g_row_off
                sw_stage = sW_base + cur * Int32(4096) + w_smem_warp_off

                for u in cutlass.range_constexpr(4):
                    w_pair = _ld_shared_v2_u32(sw_stage + Int32(u * 512))
                    a = _relabel_a(w_pair[0], w_pair[1])
                    s_lo = _ue8m0_byte_value(sw_lo_w, u)
                    s_hi = _ue8m0_byte_value(sw_hi_w, u)
                    swz_col = (
                        ((Int32(2 * u) + c_hi) ^ g_swz) << Int32(4)
                    ) + sub8
                    sa_u_base = sa_stage + swz_col
                    if cutlass.const_expr(self.mma == "f16"):
                        a_f16 = _cvt_a_f16(a)
                        for n in cutlass.range_constexpr(16):
                            if Int32(8 * n) < rows:
                                b_v = _ld_shared_v2_u32(
                                    sa_u_base + Int32(n * 1024)
                                )
                                sa_p = _ld_shared_v2_u32(
                                    sa_sc_stage + Int32(n * 32)
                                )
                                sa0 = _ue8m0_byte_value(sa_p[0], u)
                                sa1 = _ue8m0_byte_value(sa_p[1], u)
                                _promoted_mma_f16_preconv_1m(
                                    acc,
                                    n,
                                    a_f16,
                                    _cvt_b_f16(b_v[0], b_v[1]),
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )
                    else:
                        for n in cutlass.range_constexpr(16):
                            if Int32(8 * n) < rows:
                                b_v = _ld_shared_v2_u32(
                                    sa_u_base + Int32(n * 1024)
                                )
                                sa_p = _ld_shared_v2_u32(
                                    sa_sc_stage + Int32(n * 32)
                                )
                                sa0 = _ue8m0_byte_value(sa_p[0], u)
                                sa1 = _ue8m0_byte_value(sa_p[1], u)
                                _promoted_mma_fp8_1m(
                                    acc,
                                    n,
                                    a,
                                    b_v[0],
                                    b_v[1],
                                    s_lo,
                                    s_hi,
                                    sa0,
                                    sa1,
                                )

                if nxt_kt < Int32(k_tiles):
                    _cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                elif kt + Int32(1) < Int32(k_tiles):
                    _cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # Epilogue: reuse dead sA SMEM [0 .. 21504) (<= 32,768 B sA):
            #   [0 .. 16384): gate FP32 (2 warps x 16 n x 4 e x 32 lanes)
            #   [16384 .. 17408): per-warp amax FP32 (128 rows x 2 warps)
            #   [17408 .. 21504): quantized E4M3 sQ[128, 32] uint8
            cute.arch.sync_threads()
            a1 = alpha1[expert.to(Int32)]
            if warp >= Int32(2):
                hw = warp - Int32(2)
                for n in cutlass.range_constexpr(16):
                    if Int32(8 * n) < rows:
                        for e in cutlass.range_constexpr(4):
                            g_off = (
                                (hw * Int32(16) + Int32(n)) * Int32(4) + Int32(e)
                            ) * Int32(32) + lane
                            _st_shared_f32(
                                buf_base + g_off * Int32(4),
                                _fmul_rn(acc[n, e], a1),
                            )
            cute.arch.sync_threads()
            s_amax_base = buf_base + Int32(16384)
            if warp < Int32(2):
                for n in cutlass.range_constexpr(16):
                    if Int32(8 * n) < rows:
                        for e in cutlass.range_constexpr(4):
                            row = Int32(8 * n) + Int32(2) * c + Int32(e % 2)
                            val = Float32(0.0)
                            if row < rows:
                                g_off = (
                                    (warp * Int32(16) + Int32(n)) * Int32(4)
                                    + Int32(e)
                                ) * Int32(32) + lane
                                gv = _ld_shared_f32(buf_base + g_off * Int32(4))
                                uv = _fmul_rn(acc[n, e], a1)
                                act_f32 = _apply_activation_scalar(
                                    gv,
                                    uv,
                                    activation=self.activation,
                                    swiglu_limit=self.swiglu_limit,
                                    swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                    fast_math=self.fast_math,
                                )
                                val = act_f32.to(BFloat16).to(Float32)
                            acc[n, e] = val
                        for i in cutlass.range_constexpr(2):
                            amax = fmax_f32(
                                fabs_f32(acc[n, i]), fabs_f32(acc[n, 2 + i])
                            )
                            for mask in (4, 8, 16):
                                amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
                            row = Int32(8 * n) + Int32(2) * c + Int32(i)
                            if g == Int32(0) and row < rows:
                                _st_shared_f32(
                                    s_amax_base
                                    + (row * Int32(2) + warp) * Int32(4),
                                    amax,
                                )
            cute.arch.sync_threads()
            sQ_base = buf_base + Int32(17408)
            if warp < Int32(2):
                for n in cutlass.range_constexpr(16):
                    if Int32(8 * n) < rows:
                        for i in cutlass.range_constexpr(2):
                            row = Int32(8 * n) + Int32(2) * c + Int32(i)
                            if row < rows:
                                a0_m = _ld_shared_f32(
                                    s_amax_base + (row * Int32(2)) * Int32(4)
                                )
                                a1_m = _ld_shared_f32(
                                    s_amax_base
                                    + (row * Int32(2) + Int32(1)) * Int32(4)
                                )
                                amax = fmax_f32(a0_m, a1_m)
                                byte = Uint32(0)
                                inverse = Float32(0.0)
                                if amax > Float32(0.0):
                                    _, byte = pow2_ceil_ue8m0(
                                        amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                    )
                                    inverse = ue8m0_to_output_scale(byte)
                                q_row_base = (
                                    sQ_base
                                    + row * Int32(32)
                                    + warp * Int32(16)
                                    + g
                                )
                                for half in cutlass.range_constexpr(2):
                                    _st_shared_u8(
                                        q_row_base + Int32(8 * half),
                                        cvt_f32_to_e4m3(
                                            acc[n, 2 * half + i] * inverse
                                        ),
                                    )
                                if warp == Int32(0) and g == Int32(0):
                                    route = route_base + Int64(row)
                                    _st_u8(
                                        int_scale_base
                                        + route * Int64(self.int_scale_stride)
                                        + Int64(block),
                                        byte,
                                    )
            cute.arch.sync_threads()
            # All 128 threads stream coalesced uint32 stores (32 B / row = 8 u32 / row).
            q_r_in = tid >> Int32(3)
            q_u = tid & Int32(7)
            for p in cutlass.range_constexpr(8):
                r_out = Int32(p * 16) + q_r_in
                if r_out < rows:
                    word = _ld_shared_u32(
                        sQ_base + r_out * Int32(32) + q_u * Int32(4)
                    )
                    route = route_base + Int64(r_out)
                    _st_global_u32(
                        int_fp8_base
                        + route * Int64(self.intermediate)
                        + Int64(row0 + q_u * Int32(4)),
                        word,
                    )

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.total_smem_bytes,)), byte_alignment=16
        )
        buf_base = smem_buf.iterator.toint().to(Int32)
        sA_base = buf_base
        sW_base = buf_base + Int32(self.sA_bytes)
        sA_sc_base = sW_base + Int32(self.sW_bytes)
        s_tok_base = sA_sc_base + Int32(self.sA_sc_bytes)
        s_csf_base = s_tok_base + Int32(self.s_tok_bytes)
        warp_csf_smem = (
            s_csf_base + warp * Int32(64)
            if cutlass.const_expr(self.csf_inline)
            else Int32(0)
        )
        s_tile_base = (
            s_csf_base + Int32(self.csf_smem_bytes)
            if cutlass.const_expr(self.persistent_max_ctas > 0)
            else Int32(0)
        )
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.persistent_max_ctas > 0):
            total_tiles = active_g * Int32(self.blocks_i)
            if tid == Int32(0):
                _st_shared_u32(
                    s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
            while tile_idx < total_tiles:
                group = tile_idx // Int32(self.blocks_i)
                block = tile_idx % Int32(self.blocks_i)
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base, s_tok_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base, s_tok_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )


class _Sm89PrefillFc2V3Kernel:
    """Wave 8B Prefill FC2: BM=128, BN=128, BK=64, 8 warps (1M x 8N), stages=3.

    Pairs with ``_Sm89PrefillFc1V3Kernel`` (``BM=128``):
    - Cuts active expert groups by ~32% (``575 -> ~390`` at M=4096, E=384, top_k=6),
      cutting global ``w2`` reads by ~32% (424 -> 288 MB) on DRAM-bound FC2!
    - 38.0 KiB SMEM (2 CTAs/SM on AD102 100 KiB), <= 128 regs/thread via direct
      ``ld.shared.v2.u32`` activation-scale loads, 4-quarter dead-SMEM coalesced
      epilogue ``sOut[32, 132]``, inline CSF decoding, ``L2::evict_first`` weights,
      and persistent ``block``-outer / ``group``-inner dynamic tile queue capped at
      ``(sm_count - reserve_sms) * 2`` to preserve L2 pinning of atomic outputs and
      keep 8 SMs free for high-priority auxiliary DMA streams.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        mma: str,
        scatter_mode: str,
        stages: int = 3,
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.mma = mma
        self.scatter_mode = str(scatter_mode)
        if self.hidden % 128 != 0:
            raise ValueError("_Sm89PrefillFc2V3Kernel requires hidden % 128 == 0")
        self.stages = 2 if int(stages) == 2 else 3
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.csf_inline = bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.plane = _UnpaddedPlane(self.hidden, self.intermediate, self.hidden)
        self.csf = (
            _Sm89CsfPlane(self.num_experts, self.hidden, self.intermediate, self.hidden)
            if self.csf_inline
            else None
        )
        self.int_scale_stride = _align_up(self.plane.k_blocks, 4)
        self.rows_per_cta = 128
        self.blocks_h = self.hidden // 128
        self.meta_cols = 3 + _PREFILL_V3_GROUP_M
        self.sA_bytes = self.stages * 8192
        self.sW_bytes = self.stages * 4096
        self.sA_sc_bytes = self.stages * 512
        self.main_smem_bytes = max(
            16896, self.sA_bytes + self.sW_bytes + self.sA_sc_bytes
        )
        self.csf_smem_bytes = 512 if self.csf_inline else 0
        self.tile_smem_bytes = 16 if self.persistent_max_ctas > 0 else 0
        self.total_smem_bytes = (
            self.main_smem_bytes + self.csf_smem_bytes + self.tile_smem_bytes
        )

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        weights = cute.make_tensor(
            weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_h)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid = (max_groups, Int32(self.blocks_h), Int32(1))
        self.kernel(
            Int64(w2_ptr.toint()),
            Int64(s2_ptr.toint()),
            alpha2,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            weights,
            Int64(out_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
        ).launch(
            grid=grid,
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_stage(
        self,
        ks_idx: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        tid: Int32,
        load_r0: Int32,
        load_r1: Int32,
        load_ch: Int32,
        sa_off0: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src_row0: Int64,
        a_src_row1: Int64,
        a_sc_row: Int64,
        w_nt_tid_base: Int64,
        w_l2_policy: Uint64,
    ) -> None:
        kb0 = ks_idx * Int32(2)
        has_second_k = (kb0 + Int32(1)) < Int32(self.plane.k_blocks)
        stage_sA = sA_base + st_idx * Int32(8192)
        stage_sW = sW_base + st_idx * Int32(4096)
        stage_sA_sc = sA_sc_base + st_idx * Int32(512)

        in_k = (load_ch < Int32(2)) or has_second_k
        if in_k:
            kb_bytes = Int64(kb0) * Int64(32)
            if load_r0 < rows:
                _cp_async_cg_16(stage_sA + sa_off0, a_src_row0 + kb_bytes)
            elif load_r0 < padded_rows:
                _st_shared_v4_u32(
                    stage_sA + sa_off0, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
            if load_r1 < rows:
                _cp_async_cg_16(
                    stage_sA + sa_off0 + Int32(4096), a_src_row1 + kb_bytes
                )
            elif load_r1 < padded_rows:
                _st_shared_v4_u32(
                    stage_sA + sa_off0 + Int32(4096),
                    Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                )
        if tid < Int32(_PREFILL_V3_GROUP_M):
            kt = kb0 >> Int32(2)
            dst_sc = stage_sA_sc + tid * Int32(4)
            if tid < rows:
                _cp_async_ca_4(dst_sc, a_sc_row + Int64(kt) * Int64(4))
            elif tid < padded_rows:
                _st_shared_u32(dst_sc, Uint32(0))
        if (tid < Int32(128)) or has_second_k:
            if cutlass.const_expr(self.weight_evict_first):
                cp_async4_shared_global_l2hint(
                    stage_sW + tid * Int32(16),
                    w_nt_tid_base + Int64(kb0) * Int64(2048),
                    w_l2_policy,
                )
            else:
                _cp_async_cg_16_l2(
                    stage_sW + tid * Int32(16), w_nt_tid_base + Int64(kb0) * Int64(2048)
                )
        _cp_async_commit_group()

    @cute.jit
    def _epilogue_quarter(
        self,
        acc,
        buf_base: Int32,
        a2: Float32,
        rows: Int32,
        q_r0: Int32,
        n_base: int,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        row0: Int32,
        m_base: Int64,
        meta: cute.Tensor,
        topk_weights: cute.Tensor,
        out_base: Int64,
    ) -> None:
        col_w0 = warp * Int32(16) + g
        for n_loc in cutlass.range_constexpr(4):
            n_idx = n_base + n_loc
            if Int32(8 * n_idx) < rows:
                for i in cutlass.range_constexpr(2):
                    r_loc = Int32(8 * n_loc) + Int32(2) * c + Int32(i)
                    if q_r0 + r_loc < rows:
                        row_off = r_loc * Int32(132)
                        v0 = _fmul_rn(acc[n_idx, i], a2)
                        v1 = _fmul_rn(acc[n_idx, 2 + i], a2)
                        _st_shared_f32(
                            buf_base + (row_off + col_w0) * Int32(4), v0
                        )
                        _st_shared_f32(
                            buf_base + (row_off + col_w0 + Int32(8)) * Int32(4), v1
                        )
        cute.arch.sync_threads()

        topk_i = Int32(self.topk)
        for p in cutlass.range_constexpr(4):
            r_loc = Int32(p * 8) + warp
            r_abs = q_r0 + r_loc
            if r_abs < rows:
                orig_route_i32 = Int32(meta[m_base + Int64(3) + Int64(r_abs)])
                orig_route = Int64(orig_route_i32)
                s_row = buf_base + r_loc * Int32(132 * 4)
                if cutlass.const_expr(self.scatter_mode == "atomic_f32"):
                    rw = topk_weights[orig_route]
                    tok = Int64(orig_route_i32 // topk_i)
                    tok_base = (
                        out_base
                        + tok * Int64(self.hidden * 4)
                        + Int64(row0) * Int64(4)
                    )
                    for k4 in cutlass.range_constexpr(4):
                        col_in = Int32(k4 * 32) + lane
                        val = _ld_shared_f32(s_row + col_in * Int32(4))
                        _atomic_add_f32_global(
                            tok_base + Int64(col_in) * Int64(4),
                            _fmul_rn(val, rw),
                        )
                else:
                    route_addr = (
                        out_base
                        + orig_route * Int64(self.hidden * 2)
                        + Int64(row0) * Int64(2)
                    )
                    for k2 in cutlass.range_constexpr(2):
                        col_pair = Int32(k2 * 64) + lane * Int32(2)
                        v0 = _ld_shared_f32(s_row + col_pair * Int32(4))
                        v1 = _ld_shared_f32(s_row + (col_pair + Int32(1)) * Int32(4))
                        if cutlass.const_expr(self.scatter_mode == "route_bf16"):
                            pk = _pack_bf16x2(v0, v1)
                        else:
                            pk = _pack_f16x2(v0, v1)
                        _st_global_u32(route_addr + Int64(col_pair) * Int64(2), pk)

    @cute.jit
    def _run_tile(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out_base: Int64,
        meta: cute.Tensor,
        buf_base: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            plane = self.plane
            row0 = block * Int32(128)
            load_r0 = tid >> Int32(2)
            load_r1 = load_r0 + Int32(64)
            load_ch = tid & Int32(3)
            sa_off0 = load_r0 * Int32(64) + (
                (load_ch ^ (load_r0 & Int32(3))) << Int32(4)
            )
            a_src_row0 = (
                int_fp8_base
                + (route_base + Int64(load_r0)) * Int64(self.intermediate)
                + Int64(load_ch * Int32(16))
            )
            a_src_row1 = a_src_row0 + Int64(64 * self.intermediate)
            a_sc_row = (
                int_scale_base
                + (route_base + Int64(tid)) * Int64(self.int_scale_stride)
            )
            w_nt_tid_base = (
                w_base
                + expert * Int64(plane.payload_bytes)
                + Int64(block) * Int64(128 * (self.intermediate // 2))
                + Int64(tid) * Int64(16)
            )

            k_blocks = plane.k_blocks
            k_stages = (k_blocks + 1) // 2
            prefetch_init = min(self.stages - 1, k_stages)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base,
                    tid, load_r0, load_r1, load_ch, sa_off0, rows, padded_rows,
                    a_src_row0, a_src_row1, a_sc_row, w_nt_tid_base,
                    w_l2_policy,
                )
            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            acc = cute.make_rmem_tensor((16, 4), Float32)
            acc.fill(0)
            sw_words = cute.make_rmem_tensor((2,), Uint32)
            sw_words.fill(0)

            w_ch_w = warp >> Int32(1)
            w_half_w = warp & Int32(1)
            w_lane_off = (
                w_ch_w * Int32(512) + lane * Int32(16) + w_half_w * Int32(8)
            )
            r_warp0 = warp * Int32(16)
            row_lo = row0 + r_warp0 + g
            s_lo_addr, s_lo_stride, s_lo_tail = plane.scale_tile_addrs(
                s_base, expert, 0, row_lo
            )
            s_hi_addr, s_hi_stride, s_hi_tail = plane.scale_tile_addrs(
                s_base, expert, 0, row_lo + Int32(8)
            )
            base_u8_csf = Uint32(0)
            if cutlass.const_expr(self.csf_inline):
                if lane < Int32(16):
                    base_u8_csf = self.csf.load_base_u8(
                        s_base, expert, row0 + r_warp0 + lane
                    )

            g_swz = g & Int32(3)
            c_hi = c >> Int32(1)
            sub8 = (c & Int32(1)) << Int32(3)
            g_row_off = g * Int32(64)
            c2_bytes = (Int32(2) * c) * Int32(4)

            for ks_idx in range(k_stages):
                cur = ks_idx % Int32(self.stages)
                nxt_ks = ks_idx + Int32(self.stages - 1)
                if nxt_ks < Int32(k_stages):
                    self._issue_stage(
                        nxt_ks, nxt_ks % Int32(self.stages),
                        sA_base, sW_base, sA_sc_base,
                        tid, load_r0, load_r1, load_ch, sa_off0, rows, padded_rows,
                        a_src_row0, a_src_row1, a_sc_row, w_nt_tid_base,
                        w_l2_policy,
                    )

                kb0 = ks_idx * Int32(2)
                if (ks_idx & Int32(1)) == Int32(0):
                    kt = kb0 >> Int32(2)
                    if kt < Int32(plane.full_k_tiles):
                        if cutlass.const_expr(self.csf_inline):
                            sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                s_base, csf_vo, expert, block, r_warp0, Int32(128),
                                kt, 4, base_u8_csf, g, lane, warp_csf_smem,
                            )
                        else:
                            sw_words[0] = _ld_nc_u32(
                                s_lo_addr + Int64(kt) * s_lo_stride
                            )
                            sw_words[1] = _ld_nc_u32(
                                s_hi_addr + Int64(kt) * s_hi_stride
                            )
                    elif cutlass.const_expr(plane.tail_k_blocks > 0):
                        if cutlass.const_expr(self.csf_inline):
                            sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                s_base, csf_vo, expert, block, r_warp0, Int32(128),
                                kt, plane.tail_k_blocks, base_u8_csf, g, lane,
                                warp_csf_smem,
                            )
                        else:
                            sw_words[0] = _load_tail_scale_word(
                                s_lo_tail, plane.tail_k_blocks
                            )
                            sw_words[1] = _load_tail_scale_word(
                                s_hi_tail, plane.tail_k_blocks
                            )

                sa_sc_stage = sA_sc_base + cur * Int32(512) + c2_bytes
                sa_stage = sA_base + cur * Int32(8192) + g_row_off
                sw_stage = sW_base + cur * Int32(4096) + w_lane_off

                for k_sub in cutlass.range_constexpr(2):
                    kb_cur = kb0 + Int32(k_sub)
                    if kb_cur < Int32(k_blocks):
                        u_byte = (kb0 & Int32(3)) + Int32(k_sub)
                        w_pair = _ld_shared_v2_u32(sw_stage + Int32(k_sub * 2048))
                        a = _relabel_a(w_pair[0], w_pair[1])
                        s_lo = _ue8m0_dyn_byte_value(sw_words[0], u_byte)
                        s_hi = _ue8m0_dyn_byte_value(sw_words[1], u_byte)
                        swz_col = (
                            ((Int32(k_sub * 2) + c_hi) ^ g_swz) << Int32(4)
                        ) + sub8
                        sa_u_base = sa_stage + swz_col
                        if cutlass.const_expr(self.mma == "f16"):
                            a_f16 = _cvt_a_f16(a)
                            for n in cutlass.range_constexpr(16):
                                if Int32(8 * n) < rows:
                                    b_v = _ld_shared_v2_u32(
                                        sa_u_base + Int32(n * 512)
                                    )
                                    sa_p = _ld_shared_v2_u32(
                                        sa_sc_stage + Int32(n * 32)
                                    )
                                    sa0 = _ue8m0_dyn_byte_value(sa_p[0], u_byte)
                                    sa1 = _ue8m0_dyn_byte_value(sa_p[1], u_byte)
                                    _promoted_mma_f16_preconv_1m(
                                        acc,
                                        n,
                                        a_f16,
                                        _cvt_b_f16(b_v[0], b_v[1]),
                                        s_lo,
                                        s_hi,
                                        sa0,
                                        sa1,
                                    )
                        else:
                            for n in cutlass.range_constexpr(16):
                                if Int32(8 * n) < rows:
                                    b_v = _ld_shared_v2_u32(
                                        sa_u_base + Int32(n * 512)
                                    )
                                    sa_p = _ld_shared_v2_u32(
                                        sa_sc_stage + Int32(n * 32)
                                    )
                                    sa0 = _ue8m0_dyn_byte_value(sa_p[0], u_byte)
                                    sa1 = _ue8m0_dyn_byte_value(sa_p[1], u_byte)
                                    _promoted_mma_fp8_1m(
                                        acc,
                                        n,
                                        a,
                                        b_v[0],
                                        b_v[1],
                                        s_lo,
                                        s_hi,
                                        sa0,
                                        sa1,
                                    )

                if nxt_ks < Int32(k_stages):
                    _cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                elif ks_idx + Int32(1) < Int32(k_stages):
                    _cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # 4-quarter coalesced SMEM epilogue reusing dead sA + sW SMEM.
            cute.arch.sync_threads()
            a2 = alpha2[expert.to(Int32)]
            self._epilogue_quarter(
                acc, buf_base, a2, rows, Int32(0), 0,
                warp, lane, g, c, row0, m_base, meta, topk_weights, out_base,
            )
            if rows > Int32(32):
                cute.arch.sync_threads()
                self._epilogue_quarter(
                    acc, buf_base, a2, rows, Int32(32), 4,
                    warp, lane, g, c, row0, m_base, meta, topk_weights, out_base,
                )
            if rows > Int32(64):
                cute.arch.sync_threads()
                self._epilogue_quarter(
                    acc, buf_base, a2, rows, Int32(64), 8,
                    warp, lane, g, c, row0, m_base, meta, topk_weights, out_base,
                )
            if rows > Int32(96):
                cute.arch.sync_threads()
                self._epilogue_quarter(
                    acc, buf_base, a2, rows, Int32(96), 12,
                    warp, lane, g, c, row0, m_base, meta, topk_weights, out_base,
                )

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.total_smem_bytes,)), byte_alignment=16
        )
        buf_base = smem_buf.iterator.toint().to(Int32)
        sA_base = buf_base
        sW_base = buf_base + Int32(self.sA_bytes)
        sA_sc_base = sW_base + Int32(self.sW_bytes)
        warp_csf_smem = (
            buf_base + Int32(self.main_smem_bytes) + warp * Int32(64)
            if cutlass.const_expr(self.csf_inline)
            else Int32(0)
        )
        s_tile_base = (
            buf_base + Int32(self.main_smem_bytes + self.csf_smem_bytes)
            if cutlass.const_expr(self.persistent_max_ctas > 0)
            else Int32(0)
        )
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.persistent_max_ctas > 0):
            total_tiles = active_g * Int32(self.blocks_h)
            if tid == Int32(0):
                _st_shared_u32(
                    s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
            while tile_idx < total_tiles:
                block = tile_idx // active_g
                group = tile_idx % active_g
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
        else:
            group = Int32(cute.arch.block_idx()[0])
            block = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )


# ---------------------------------------------------------------------------
# 4. Reduction / Cast / Route-Finalize Kernels
# ---------------------------------------------------------------------------


class _Sm89PrefillFc1V4Kernel:
    """Wave 10C Prefill FC1: BM=128, exact BN=64 (32 up + 32 gate), BK=128, 8 warps (2M x 4N).

    Combines V3's BM=128 group reduction (-35..45% fewer expert groups & w13 DRAM reads)
    and 0% N-padding (exact BN_inter=32 -> 6 tiles for I=192, 9 tiles for I=288) with
    V2's 32-reg accumulator footprint (acc=(8,4), 0 local spills) and 256-thread
    register-cached cooperative cp.async (41.5 KiB SMEM -> 2 CTAs/SM = 16 warps/SM).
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
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.activation = normalize_moe_activation(activation)
        self.is_gated = is_gated_moe_activation(self.activation)
        if not self.is_gated or self.hidden % 128 != 0 or self.intermediate % 32 != 0:
            raise ValueError(
                "_Sm89PrefillFc1V4Kernel requires gated activation, hidden % 128 == 0, "
                "and intermediate % 32 == 0"
            )
        self.swiglu_limit = swiglu_limit
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.fast_math = bool(fast_math)
        self.mma = mma
        self.stages = 2
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.csf_inline = bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.blocks_i = self.intermediate // 32
        self.int_scale_stride = _align_up(self.blocks_i, 4)
        self.plane = _UnpaddedPlane(2 * self.intermediate, self.hidden, self.intermediate)
        self.csf = (
            _Sm89CsfPlane(
                self.num_experts, 2 * self.intermediate, self.hidden, self.intermediate
            )
            if self.csf_inline
            else None
        )
        self.meta_cols = 3 + _PREFILL_V4_GROUP_M
        self.sA_bytes = self.stages * 16384  # 2 * (128 * 128) = 32,768 B
        self.sW_bytes = self.stages * 4096   # 2 * (2 * 32 * 64) = 8,192 B
        self.sA_sc_bytes = self.stages * 512  # 2 * (128 * 4) = 1,024 B
        # s_tok (512 B) is read into registers before prologue; s_csf (8 * 64 = 512 B)
        # reuses the same tail region (total 42,496 B = 41.5 KiB -> 2 CTAs/SM on AD102).
        self.tail_smem_bytes = 512
        self.total_smem_bytes = (
            self.sA_bytes + self.sW_bytes + self.sA_sc_bytes + self.tail_smem_bytes
        )

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        s13_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_i)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid = (Int32(self.blocks_i), max_groups, Int32(1))
        self.kernel(
            Int64(x_ptr.toint()),
            Int64(xs_ptr.toint()),
            Int64(w13_ptr.toint()),
            Int64(s13_ptr.toint()),
            alpha1,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
        ).launch(
            grid=grid,
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _issue_stage(
        self,
        kt: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        tid: Int32,
        r0: Int32,
        sa_off0: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src0: Int64,
        a_src1: Int64,
        a_src2: Int64,
        a_src3: Int64,
        a_sc_row: Int64,
        w_ksub: Int32,
        sw_off: Int32,
        w_chunk: Int64,
        w_kstride: Int64,
        w_l2_policy: Uint64,
    ) -> None:
        stage_sA = sA_base + st_idx * Int32(16384)
        stage_sW = sW_base + st_idx * Int32(4096)
        stage_sA_sc = sA_sc_base + st_idx * Int32(512)
        k_byte = Int64(kt) * Int64(128)
        if r0 < rows:
            _cp_async_cg_16(stage_sA + sa_off0, a_src0 + k_byte)
        elif r0 < padded_rows:
            _st_shared_v4_u32(
                stage_sA + sa_off0, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )
        r1 = r0 + Int32(32)
        if r1 < rows:
            _cp_async_cg_16(stage_sA + sa_off0 + Int32(4096), a_src1 + k_byte)
        elif r1 < padded_rows:
            _st_shared_v4_u32(
                stage_sA + sa_off0 + Int32(4096),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
        r2 = r0 + Int32(64)
        if r2 < rows:
            _cp_async_cg_16(stage_sA + sa_off0 + Int32(8192), a_src2 + k_byte)
        elif r2 < padded_rows:
            _st_shared_v4_u32(
                stage_sA + sa_off0 + Int32(8192),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
        r3 = r0 + Int32(96)
        if r3 < rows:
            _cp_async_cg_16(stage_sA + sa_off0 + Int32(12288), a_src3 + k_byte)
        elif r3 < padded_rows:
            _st_shared_v4_u32(
                stage_sA + sa_off0 + Int32(12288),
                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
            )
        if tid < Int32(_PREFILL_V4_GROUP_M):
            dst_sc = stage_sA_sc + tid * Int32(4)
            if tid < rows:
                _cp_async_ca_4(dst_sc, a_sc_row + Int64(kt) * Int64(4))
            elif tid < padded_rows:
                _st_shared_u32(dst_sc, Uint32(0))
        kb = kt * Int32(4) + w_ksub
        if cutlass.const_expr(self.weight_evict_first):
            cp_async4_shared_global_l2hint(
                stage_sW + sw_off, w_chunk + Int64(kb) * w_kstride, w_l2_policy
            )
        else:
            _cp_async_cg_16_l2(stage_sW + sw_off, w_chunk + Int64(kb) * w_kstride)
        _cp_async_commit_group()

    @cute.jit
    def _run_tile(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        buf_base: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        s_tok_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            topk = Int32(self.topk)
            if tid < Int32(_PREFILL_V4_GROUP_M):
                safe = tid if tid < rows else Int32(0)
                tok_v = Int32(meta[m_base + Int64(3) + Int64(safe)]) // topk
                _st_shared_u32(s_tok_base + tid * Int32(4), tok_v.to(Uint32))
            cute.arch.sync_threads()

            plane = self.plane
            row0 = block * Int32(32)
            r0 = tid >> Int32(3)
            ch = tid & Int32(7)
            sa_off0 = r0 * Int32(128) + (
                (ch ^ ((r0 & Int32(3)) << Int32(1))) << Int32(4)
            )
            tok0 = _ld_shared_u32(s_tok_base + r0 * Int32(4)).to(Int32)
            tok1 = _ld_shared_u32(s_tok_base + (r0 + Int32(32)) * Int32(4)).to(Int32)
            tok2 = _ld_shared_u32(s_tok_base + (r0 + Int32(64)) * Int32(4)).to(Int32)
            tok3 = _ld_shared_u32(s_tok_base + (r0 + Int32(96)) * Int32(4)).to(Int32)
            ch_off = Int64(ch * Int32(16))
            h_i64 = Int64(self.hidden)
            a_src0 = x_base + Int64(tok0) * h_i64 + ch_off
            a_src1 = x_base + Int64(tok1) * h_i64 + ch_off
            a_src2 = x_base + Int64(tok2) * h_i64 + ch_off
            a_src3 = x_base + Int64(tok3) * h_i64 + ch_off
            sc_tok = _ld_shared_u32(
                s_tok_base + (tid & Int32(_PREFILL_V4_GROUP_M - 1)) * Int32(4)
            ).to(Int32)
            a_sc_row = xs_base + Int64(sc_tok) * Int64(plane.k_blocks)

            w_sec = tid >> Int32(7)
            w_ksub = (tid >> Int32(5)) & Int32(3)
            w_lane = tid & Int32(31)
            sw_off = (
                w_sec * Int32(2048) + w_ksub * Int32(512) + w_lane * Int32(16)
            )
            w0_base, w_kstride = plane.chunk_base_and_stride(
                w_base, expert, 0, row0, w_lane
            )
            w_chunk = w0_base + Int64(w_sec) * Int64(plane.group_payload_bytes)

            k_tiles = plane.full_k_tiles
            if k_tiles > 0:
                self._issue_stage(
                    Int32(0), Int32(0),
                    sA_base, sW_base, sA_sc_base,
                    tid, r0, sa_off0, rows, padded_rows,
                    a_src0, a_src1, a_src2, a_src3, a_sc_row,
                    w_ksub, sw_off, w_chunk, w_kstride, w_l2_policy,
                )

            acc = cute.make_rmem_tensor((8, 4), Float32)
            acc.fill(0)
            sa_w = cute.make_rmem_tensor((8, 2), Uint32)
            sa_w.fill(0)

            warp_m = warp >> Int32(2)
            m_row0 = warp_m * Int32(64)
            w_sec_w = (warp >> Int32(1)) & Int32(1)
            w_half_w = warp & Int32(1)
            w_smem_warp_off = (
                w_sec_w * Int32(2048) + lane * Int32(16) + w_half_w * Int32(8)
            )
            row0_warp = row0 + w_half_w * Int32(16)
            own_row_lo = row0_warp + g
            sw_lo_0, sw_lo_stride, _ = plane.scale_tile_addrs(
                s_base, expert, 0, own_row_lo
            )
            sw_hi_0, sw_hi_stride, _ = plane.scale_tile_addrs(
                s_base, expert, 0, own_row_lo + Int32(8)
            )
            sec_scale_off = Int64(w_sec_w) * Int64(plane.group_scale_bytes)
            sw_lo_addr = sw_lo_0 + sec_scale_off
            sw_hi_addr = sw_hi_0 + sec_scale_off

            rg_csf = row0_warp // Int32(128)
            r_warp0_csf = row0_warp % Int32(128)
            nr_csf = cutlass.min(
                Int32(128), Int32(self.intermediate) - rg_csf * Int32(128)
            )
            src_e_csf = expert * Int64(2) + Int64(w_sec_w)
            base_u8_csf = Uint32(0)
            if cutlass.const_expr(self.csf_inline):
                if lane < Int32(16):
                    base_u8_csf = self.csf.load_base_u8(
                        s_base, src_e_csf, row0_warp + lane
                    )
                cute.arch.sync_threads()

            sw_lo_w = Uint32(0)
            sw_hi_w = Uint32(0)
            if k_tiles > 0:
                if cutlass.const_expr(self.csf_inline):
                    sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16(
                        s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                        nr_csf, Int32(0), 4, base_u8_csf, g, lane, warp_csf_smem,
                    )
                else:
                    sw_lo_w = _ld_nc_u32(sw_lo_addr)
                    sw_hi_w = _ld_nc_u32(sw_hi_addr)

            _cp_async_wait_group(0)
            cute.arch.sync_threads()

            g_swz = (g & Int32(3)) << Int32(1)
            c_hi = c >> Int32(1)
            sub8 = (c & Int32(1)) << Int32(3)
            g_row_off = (m_row0 + g) * Int32(128)

            for kt in range(k_tiles):
                cur = kt & Int32(1)
                nxt_kt = kt + Int32(1)
                if nxt_kt < Int32(k_tiles):
                    self._issue_stage(
                        nxt_kt, nxt_kt & Int32(1),
                        sA_base, sW_base, sA_sc_base,
                        tid, r0, sa_off0, rows, padded_rows,
                        a_src0, a_src1, a_src2, a_src3, a_sc_row,
                        w_ksub, sw_off, w_chunk, w_kstride, w_l2_policy,
                    )

                if m_row0 < rows:
                    sa_sc_stage = sA_sc_base + cur * Int32(512)
                    for n in cutlass.range_constexpr(8):
                        r_n = m_row0 + Int32(8 * n)
                        if r_n < rows:
                            r_sc = r_n + Int32(2) * c
                            sa_w[n, 0] = _ld_shared_u32(
                                sa_sc_stage + r_sc * Int32(4)
                            )
                            sa_w[n, 1] = _ld_shared_u32(
                                sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                            )
                    sa_stage = sA_base + cur * Int32(16384) + g_row_off
                    sw_stage = sW_base + cur * Int32(4096) + w_smem_warp_off

                    for u in cutlass.range_constexpr(4):
                        w_pair = _ld_shared_v2_u32(sw_stage + Int32(u * 512))
                        a = _relabel_a(w_pair[0], w_pair[1])
                        s_lo = _ue8m0_byte_value(sw_lo_w, u)
                        s_hi = _ue8m0_byte_value(sw_hi_w, u)
                        swz_col = (
                            ((Int32(2 * u) + c_hi) ^ g_swz) << Int32(4)
                        ) + sub8
                        sa_u_base = sa_stage + swz_col
                        if cutlass.const_expr(self.mma == "f16"):
                            a_f16 = _cvt_a_f16(a)
                            for n in cutlass.range_constexpr(8):
                                if (m_row0 + Int32(8 * n)) < rows:
                                    b_v = _ld_shared_v2_u32(
                                        sa_u_base + Int32(n * 1024)
                                    )
                                    sa0 = _ue8m0_byte_value(sa_w[n, 0], u)
                                    sa1 = _ue8m0_byte_value(sa_w[n, 1], u)
                                    _promoted_mma_f16_preconv_1m(
                                        acc, n, a_f16, _cvt_b_f16(b_v[0], b_v[1]),
                                        s_lo, s_hi, sa0, sa1,
                                    )
                        else:
                            for n in cutlass.range_constexpr(8):
                                if (m_row0 + Int32(8 * n)) < rows:
                                    b_v = _ld_shared_v2_u32(
                                        sa_u_base + Int32(n * 1024)
                                    )
                                    sa0 = _ue8m0_byte_value(sa_w[n, 0], u)
                                    sa1 = _ue8m0_byte_value(sa_w[n, 1], u)
                                    _promoted_mma_fp8_1m(
                                        acc, n, a, b_v[0], b_v[1],
                                        s_lo, s_hi, sa0, sa1,
                                    )

                if nxt_kt < Int32(k_tiles):
                    if m_row0 < rows:
                        if cutlass.const_expr(self.csf_inline):
                            sw_lo_w, sw_hi_w = self.csf.decode_warp_rows16(
                                s_base, csf_vo, src_e_csf, rg_csf, r_warp0_csf,
                                nr_csf, nxt_kt, 4, base_u8_csf, g, lane, warp_csf_smem,
                            )
                        else:
                            sw_lo_w = _ld_nc_u32(
                                sw_lo_addr + Int64(nxt_kt) * sw_lo_stride
                            )
                            sw_hi_w = _ld_nc_u32(
                                sw_hi_addr + Int64(nxt_kt) * sw_hi_stride
                            )
                    _cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # Epilogue reusing dead 42 KiB SMEM:
            #   [0 .. 16384): gate FP32 (4 warps x 8 n x 4 e x 32 lanes)
            #   [16384 .. 17408): per-half amax FP32 (128 rows x 2 halves)
            #   [17408 .. 21504): quantized E4M3 sQ[128, 32] uint8
            cute.arch.sync_threads()
            a1 = alpha1[expert.to(Int32)]
            hw = warp_m * Int32(2) + w_half_w
            if w_sec_w == Int32(1) and m_row0 < rows:
                for n in cutlass.range_constexpr(8):
                    if (m_row0 + Int32(8 * n)) < rows:
                        for e in cutlass.range_constexpr(4):
                            g_off = (
                                (hw * Int32(8) + Int32(n)) * Int32(4) + Int32(e)
                            ) * Int32(32) + lane
                            _st_shared_f32(
                                buf_base + g_off * Int32(4),
                                _fmul_rn(acc[n, e], a1),
                            )
            cute.arch.sync_threads()
            s_amax_base = buf_base + Int32(16384)
            if w_sec_w == Int32(0) and m_row0 < rows:
                for n in cutlass.range_constexpr(8):
                    if (m_row0 + Int32(8 * n)) < rows:
                        for e in cutlass.range_constexpr(4):
                            row = m_row0 + Int32(8 * n) + Int32(2) * c + Int32(e % 2)
                            val = Float32(0.0)
                            if row < rows:
                                g_off = (
                                    (hw * Int32(8) + Int32(n)) * Int32(4) + Int32(e)
                                ) * Int32(32) + lane
                                gv = _ld_shared_f32(buf_base + g_off * Int32(4))
                                uv = _fmul_rn(acc[n, e], a1)
                                act_f32 = _apply_activation_scalar(
                                    gv,
                                    uv,
                                    activation=self.activation,
                                    swiglu_limit=self.swiglu_limit,
                                    swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                                    fast_math=self.fast_math,
                                )
                                val = act_f32.to(BFloat16).to(Float32)
                            acc[n, e] = val
                        for i in cutlass.range_constexpr(2):
                            amax = fmax_f32(
                                fabs_f32(acc[n, i]), fabs_f32(acc[n, 2 + i])
                            )
                            for mask in (4, 8, 16):
                                amax = fmax_f32(amax, _shfl_xor_f32(amax, mask))
                            row = m_row0 + Int32(8 * n) + Int32(2) * c + Int32(i)
                            if g == Int32(0) and row < rows:
                                _st_shared_f32(
                                    s_amax_base
                                    + (row * Int32(2) + w_half_w) * Int32(4),
                                    amax,
                                )
            cute.arch.sync_threads()
            sQ_base = buf_base + Int32(17408)
            if w_sec_w == Int32(0) and m_row0 < rows:
                for n in cutlass.range_constexpr(8):
                    if (m_row0 + Int32(8 * n)) < rows:
                        for i in cutlass.range_constexpr(2):
                            row = m_row0 + Int32(8 * n) + Int32(2) * c + Int32(i)
                            if row < rows:
                                a0_m = _ld_shared_f32(
                                    s_amax_base + (row * Int32(2)) * Int32(4)
                                )
                                a1_m = _ld_shared_f32(
                                    s_amax_base
                                    + (row * Int32(2) + Int32(1)) * Int32(4)
                                )
                                amax = fmax_f32(a0_m, a1_m)
                                byte = Uint32(0)
                                inverse = Float32(0.0)
                                if amax > Float32(0.0):
                                    _, byte = pow2_ceil_ue8m0(
                                        amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                    )
                                    inverse = ue8m0_to_output_scale(byte)
                                q_row_base = (
                                    sQ_base
                                    + row * Int32(32)
                                    + w_half_w * Int32(16)
                                    + g
                                )
                                for half in cutlass.range_constexpr(2):
                                    _st_shared_u8(
                                        q_row_base + Int32(8 * half),
                                        cvt_f32_to_e4m3(
                                            acc[n, 2 * half + i] * inverse
                                        ),
                                    )
                                if w_half_w == Int32(0) and g == Int32(0):
                                    route = route_base + Int64(row)
                                    _st_u8(
                                        int_scale_base
                                        + route * Int64(self.int_scale_stride)
                                        + Int64(block),
                                        byte,
                                    )
            cute.arch.sync_threads()
            # 100% active 256-thread coalesced 16B v4 writeout (128 rows x 2 chunks).
            q_r_out = tid >> Int32(1)
            q_v4 = tid & Int32(1)
            if q_r_out < rows:
                v0, v1, v2, v3 = _ld_shared_v4_u32(
                    sQ_base + q_r_out * Int32(32) + q_v4 * Int32(16)
                )
                route = route_base + Int64(q_r_out)
                st_global_v4_u32(
                    int_fp8_base
                    + route * Int64(self.intermediate)
                    + Int64(row0 + q_v4 * Int32(16)),
                    v0,
                    v1,
                    v2,
                    v3,
                )

    @cute.kernel
    def kernel(
        self,
        x_base: Int64,
        xs_base: Int64,
        w_base: Int64,
        s_base: Int64,
        alpha1: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.total_smem_bytes,)), byte_alignment=16
        )
        buf_base = smem_buf.iterator.toint().to(Int32)
        sA_base = buf_base
        sW_base = buf_base + Int32(self.sA_bytes)
        sA_sc_base = sW_base + Int32(self.sW_bytes)
        s_tok_base = sA_sc_base + Int32(self.sA_sc_bytes)
        warp_csf_smem = (
            s_tok_base + warp * Int32(64)
            if cutlass.const_expr(self.csf_inline)
            else Int32(0)
        )
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.persistent_max_ctas > 0):
            total_tiles = active_g * Int32(self.blocks_i)
            if tid == Int32(0):
                _st_shared_u32(
                    buf_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(buf_base).to(Int32)
            while tile_idx < total_tiles:
                group = tile_idx // Int32(self.blocks_i)
                block = tile_idx % Int32(self.blocks_i)
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base, s_tok_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        buf_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(buf_base).to(Int32)
        else:
            block = Int32(cute.arch.block_idx()[0])
            group = Int32(cute.arch.block_idx()[1])
            if group < active_g:
                self._run_tile(
                    x_base, xs_base, w_base, s_base, alpha1,
                    int_fp8_base, int_scale_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base, s_tok_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )


class _Sm89PrefillFc2V4Kernel:
    """Wave 10C Prefill FC2: BM=128, BN=64, BK=64, 8 warps (2M x 4N), 32 KiB SMEM (3 CTAs/SM).

    Eliminates V3 FC2's 64-reg accumulator spill (uses acc=(8,4)=32 regs/thread) while
    preserving BM=128 (-35..45% fewer expert groups & w2 DRAM reads), 3-stage cp.async
    pipelining at 3 CTAs/SM, hidden inline CSF, static UE8M0 shifts, and fused L2-hot
    arrival-counted FP32->BF16/FP16 cast.
    """

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        topk: int,
        mma: str,
        scatter_mode: str,
        stages: int = 3,
        weight_evict_first: bool = True,
        num_experts: int = 1,
        csf_inline: bool = False,
        persistent_max_ctas: int = 0,
        fused_cast: bool = False,
        output_dtype: str = "bfloat16",
    ) -> None:
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.topk = int(topk)
        self.mma = mma
        self.scatter_mode = str(scatter_mode)
        if self.hidden % 128 != 0:
            raise ValueError("_Sm89PrefillFc2V4Kernel requires hidden % 128 == 0")
        self.stages = 2 if int(stages) == 2 else 3
        self.weight_evict_first = bool(weight_evict_first)
        self.num_experts = int(num_experts)
        self.csf_inline = bool(csf_inline)
        self.persistent_max_ctas = int(persistent_max_ctas)
        self.fused_cast = bool(fused_cast) and (self.scatter_mode == "atomic_f32")
        self.output_dtype = str(output_dtype)
        self.plane = _UnpaddedPlane(self.hidden, self.intermediate, self.hidden)
        self.csf = (
            _Sm89CsfPlane(self.num_experts, self.hidden, self.intermediate, self.hidden)
            if self.csf_inline
            else None
        )
        self.int_scale_stride = _align_up(self.plane.k_blocks, 4)
        self.rows_per_cta = 64
        self.blocks_h = self.hidden // 64
        self.meta_cols = 3 + _PREFILL_V4_GROUP_M
        self.sA_bytes = self.stages * 8192
        self.sW_bytes = self.stages * 2048
        self.sA_sc_bytes = self.stages * 512
        # Guarantee >= 17,408 B for dead-SMEM epilogue sOut[64, 68] float32.
        self.main_smem_bytes = max(
            17408, self.sA_bytes + self.sW_bytes + self.sA_sc_bytes
        )
        self.csf_smem_bytes = 512 if self.csf_inline else 0
        self.tile_smem_bytes = (
            16 if (self.persistent_max_ctas > 0 or self.fused_cast) else 0
        )
        self.total_smem_bytes = (
            self.main_smem_bytes + self.csf_smem_bytes + self.tile_smem_bytes
        )

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        int_fp8_ptr: cute.Pointer,
        int_scale_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        final_out_ptr: cute.Pointer,
        cast_flags_ptr: cute.Pointer,
        metadata_ptr: cute.Pointer,
        active_groups_ptr: cute.Pointer,
        tile_ctr_ptr: cute.Pointer,
        max_groups: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        meta = cute.make_tensor(
            metadata_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        active = cute.make_tensor(active_groups_ptr, cute.make_layout((1,)))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((Int64(1) << Int64(20),)))
        weights = cute.make_tensor(
            weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        grid_x = Int32(0)
        if cutlass.const_expr(self.persistent_max_ctas > 0):
            grid_x = cutlass.min(
                Int32(self.persistent_max_ctas), max_groups * Int32(self.blocks_h)
            )
            grid = (grid_x, Int32(1), Int32(1))
        else:
            grid_x = max_groups
            grid = (max_groups, Int32(self.blocks_h), Int32(1))
        self.kernel(
            Int64(w2_ptr.toint()),
            Int64(s2_ptr.toint()),
            alpha2,
            Int64(int_fp8_ptr.toint()),
            Int64(int_scale_ptr.toint()),
            weights,
            Int64(out_ptr.toint()),
            Int64(final_out_ptr.toint()),
            Int64(cast_flags_ptr.toint()),
            meta,
            active,
            Int64(tile_ctr_ptr.toint()),
            num_tokens,
            grid_x,
        ).launch(
            grid=grid,
            block=(256, 1, 1),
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
        # Each block owns 64 hidden cols = 8 packs of 8 floats (32B read -> 16B write).
        total_v8 = Int64(num_tokens) * Int64(8)
        acc_col_off = Int64(block * Int32(64)) * Int64(4)
        out_col_off = Int64(block * Int32(64)) * Int64(2)
        h_acc_bytes = Int64(self.hidden * 4)
        h_out_bytes = Int64(self.hidden * 2)
        idx = Int64(tid)
        while idx < total_v8:
            tok = idx >> Int64(3)
            vcol = idx & Int64(7)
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
        total_v8 = Int64(num_tokens) * Int64(8)
        out_col_off = Int64(block * Int32(64)) * Int64(2)
        h_out_bytes = Int64(self.hidden * 2)
        idx = Int64(tid)
        while idx < total_v8:
            tok = idx >> Int64(3)
            vcol = idx & Int64(7)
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
        ks_idx: Int32,
        st_idx: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        tid: Int32,
        r0: Int32,
        load_ch: Int32,
        sa_off0: Int32,
        rows: Int32,
        padded_rows: Int32,
        a_src0: Int64,
        a_src1: Int64,
        a_sc_row: Int64,
        w_ksub: Int32,
        w_src_base: Int64,
        w_l2_policy: Uint64,
    ) -> None:
        kb0 = ks_idx * Int32(2)
        has_second_k = (kb0 + Int32(1)) < Int32(self.plane.k_blocks)
        stage_sA = sA_base + st_idx * Int32(8192)
        stage_sW = sW_base + st_idx * Int32(2048)
        stage_sA_sc = sA_sc_base + st_idx * Int32(512)

        in_k = (load_ch < Int32(2)) or has_second_k
        if in_k:
            k_off = Int64(kb0) * Int64(32)
            if r0 < rows:
                _cp_async_cg_16(stage_sA + sa_off0, a_src0 + k_off)
            elif r0 < padded_rows:
                _st_shared_v4_u32(
                    stage_sA + sa_off0, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
            r1 = r0 + Int32(64)
            if r1 < rows:
                _cp_async_cg_16(stage_sA + sa_off0 + Int32(4096), a_src1 + k_off)
            elif r1 < padded_rows:
                _st_shared_v4_u32(
                    stage_sA + sa_off0 + Int32(4096),
                    Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                )
        if tid < Int32(_PREFILL_V4_GROUP_M):
            kt = kb0 >> Int32(2)
            dst_sc = stage_sA_sc + tid * Int32(4)
            if tid < rows:
                _cp_async_ca_4(dst_sc, a_sc_row + Int64(kt) * Int64(4))
            elif tid < padded_rows:
                _st_shared_u32(dst_sc, Uint32(0))
        if tid < Int32(128):
            if (w_ksub == Int32(0)) or has_second_k:
                w_addr = w_src_base + Int64(kb0 + w_ksub) * Int64(2048)
                if cutlass.const_expr(self.weight_evict_first):
                    cp_async4_shared_global_l2hint(
                        stage_sW + tid * Int32(16), w_addr, w_l2_policy
                    )
                else:
                    _cp_async_cg_16_l2(stage_sW + tid * Int32(16), w_addr)
        _cp_async_commit_group()

    @cute.jit
    def _epilogue_half_v4(
        self,
        acc,
        buf_base: Int32,
        a2: Float32,
        rows: Int32,
        half_m: int,
        warp: Int32,
        warp_m: Int32,
        warp_n: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        row0: Int32,
        m_base: Int64,
        meta: cute.Tensor,
        topk_weights: cute.Tensor,
        out_base: Int64,
    ) -> None:
        half_r0 = Int32(half_m * 64)
        # 1. Selected 4 warps (warp_m == half_m) write [64, 64] FP32 into sOut[64, 68].
        if warp_m == Int32(half_m):
            col_w0 = warp_n * Int32(16) + g
            for n_idx in cutlass.range_constexpr(8):
                if (half_r0 + Int32(8 * n_idx)) < rows:
                    for i in cutlass.range_constexpr(2):
                        r_loc = Int32(8 * n_idx) + Int32(2) * c + Int32(i)
                        if (half_r0 + r_loc) < rows:
                            row_off = r_loc * Int32(68)
                            v0 = _fmul_rn(acc[n_idx, i], a2)
                            v1 = _fmul_rn(acc[n_idx, 2 + i], a2)
                            _st_shared_f32(
                                buf_base + (row_off + col_w0) * Int32(4), v0
                            )
                            _st_shared_f32(
                                buf_base + (row_off + col_w0 + Int32(8)) * Int32(4), v1
                            )
        cute.arch.sync_threads()

        # 2. All 8 warps drain 8 rows each (64 rows total) in coalesced 128B warp bursts.
        topk_i = Int32(self.topk)
        for p in cutlass.range_constexpr(8):
            r_loc = Int32(p * 8) + warp
            r_abs = half_r0 + r_loc
            if r_abs < rows:
                orig_route_i32 = Int32(meta[m_base + Int64(3) + Int64(r_abs)])
                orig_route = Int64(orig_route_i32)
                s_row = buf_base + r_loc * Int32(68 * 4)
                if cutlass.const_expr(self.scatter_mode == "atomic_f32"):
                    rw = topk_weights[orig_route]
                    tok = Int64(orig_route_i32 // topk_i)
                    tok_base = (
                        out_base
                        + tok * Int64(self.hidden * 4)
                        + Int64(row0) * Int64(4)
                    )
                    for k2 in cutlass.range_constexpr(2):
                        col_in = Int32(k2 * 32) + lane
                        val = _ld_shared_f32(s_row + col_in * Int32(4))
                        _atomic_add_f32_global(
                            tok_base + Int64(col_in) * Int64(4),
                            _fmul_rn(val, rw),
                        )
                else:
                    route_addr = (
                        out_base
                        + orig_route * Int64(self.hidden * 2)
                        + Int64(row0) * Int64(2)
                    )
                    col_pair = lane * Int32(2)
                    v0 = _ld_shared_f32(s_row + col_pair * Int32(4))
                    v1 = _ld_shared_f32(s_row + (col_pair + Int32(1)) * Int32(4))
                    if cutlass.const_expr(self.scatter_mode == "route_bf16"):
                        pk = _pack_bf16x2(v0, v1)
                    else:
                        pk = _pack_f16x2(v0, v1)
                    _st_global_u32(route_addr + Int64(col_pair) * Int64(2), pk)

    @cute.jit
    def _run_tile(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out_base: Int64,
        meta: cute.Tensor,
        buf_base: Int32,
        sA_base: Int32,
        sW_base: Int32,
        sA_sc_base: Int32,
        warp_csf_smem: Int32,
        csf_vo: Int64,
        w_l2_policy: Uint64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        c: Int32,
        block: Int32,
        group: Int32,
    ) -> None:
        m_base = Int64(group) * Int64(self.meta_cols)
        expert = Int64(meta[m_base])
        rows = Int32(meta[m_base + Int64(1)])
        route_base = Int64(meta[m_base + Int64(2)])
        if rows > Int32(0):
            padded_rows = ((rows + Int32(7)) >> Int32(3)) << Int32(3)
            plane = self.plane
            row0 = block * Int32(64)
            nt = block >> Int32(1)
            sub_half = block & Int32(1)

            r0 = tid >> Int32(2)
            load_ch = tid & Int32(3)
            sa_off0 = r0 * Int32(64) + ((load_ch ^ (r0 & Int32(3))) << Int32(4))
            i_i64 = Int64(self.intermediate)
            a_src0 = (
                int_fp8_base
                + (route_base + Int64(r0)) * i_i64
                + Int64(load_ch * Int32(16))
            )
            a_src1 = a_src0 + Int64(64) * i_i64
            a_sc_row = (
                int_scale_base
                + (route_base + Int64(tid)) * Int64(self.int_scale_stride)
            )
            w_ksub = tid >> Int32(6)
            w_in_k = tid & Int32(63)
            w_src_base = (
                w_base
                + expert * Int64(plane.payload_bytes)
                + Int64(nt) * Int64(128 * (self.intermediate // 2))
                + Int64(sub_half * Int32(1024))
                + Int64(w_in_k * Int32(16))
            )

            k_blocks = plane.k_blocks
            k_stages = (k_blocks + 1) // 2
            prefetch_init = min(self.stages - 1, k_stages)
            for p_i in cutlass.range_constexpr(prefetch_init):
                self._issue_stage(
                    Int32(p_i), Int32(p_i),
                    sA_base, sW_base, sA_sc_base,
                    tid, r0, load_ch, sa_off0, rows, padded_rows,
                    a_src0, a_src1, a_sc_row, w_ksub, w_src_base,
                    w_l2_policy,
                )

            acc = cute.make_rmem_tensor((8, 4), Float32)
            acc.fill(0)
            sa_w = cute.make_rmem_tensor((8, 2), Uint32)
            sa_w.fill(0)
            sw_words = cute.make_rmem_tensor((2,), Uint32)
            sw_words.fill(0)

            warp_m = warp >> Int32(2)
            m_row0 = warp_m * Int32(64)
            warp_n = warp & Int32(3)
            w_ch_w = warp_n >> Int32(1)
            w_half_w = warp_n & Int32(1)
            w_lane_off = (
                w_ch_w * Int32(512) + lane * Int32(16) + w_half_w * Int32(8)
            )
            r_warp0_nt = sub_half * Int32(64) + warp_n * Int32(16)
            row_lo = row0 + warp_n * Int32(16) + g
            s_lo_addr, s_lo_stride, s_lo_tail = plane.scale_tile_addrs(
                s_base, expert, 0, row_lo
            )
            s_hi_addr, s_hi_stride, s_hi_tail = plane.scale_tile_addrs(
                s_base, expert, 0, row_lo + Int32(8)
            )
            base_u8_csf = Uint32(0)
            if cutlass.const_expr(self.csf_inline):
                if lane < Int32(16):
                    base_u8_csf = self.csf.load_base_u8(
                        s_base, expert, row0 + warp_n * Int32(16) + lane
                    )

            if cutlass.const_expr(plane.full_k_tiles > 0):
                if cutlass.const_expr(self.csf_inline):
                    sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                        s_base, csf_vo, expert, nt, r_warp0_nt, Int32(128),
                        Int32(0), 4, base_u8_csf, g, lane, warp_csf_smem,
                    )
                else:
                    sw_words[0] = _ld_nc_u32(s_lo_addr)
                    sw_words[1] = _ld_nc_u32(s_hi_addr)
            elif cutlass.const_expr(plane.tail_k_blocks > 0):
                if cutlass.const_expr(self.csf_inline):
                    sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                        s_base, csf_vo, expert, nt, r_warp0_nt, Int32(128),
                        Int32(0), plane.tail_k_blocks, base_u8_csf, g, lane,
                        warp_csf_smem,
                    )
                else:
                    sw_words[0] = _load_tail_scale_word(s_lo_tail, plane.tail_k_blocks)
                    sw_words[1] = _load_tail_scale_word(s_hi_tail, plane.tail_k_blocks)

            if cutlass.const_expr(prefetch_init > 1):
                _cp_async_wait_group(prefetch_init - 1)
            else:
                _cp_async_wait_group(0)
            cute.arch.sync_threads()

            g_swz = g & Int32(3)
            c_hi = c >> Int32(1)
            sub8 = (c & Int32(1)) << Int32(3)
            g_row_off = (m_row0 + g) * Int32(64)

            for ks_idx in range(k_stages):
                cur = ks_idx % Int32(self.stages)
                nxt_ks = ks_idx + Int32(self.stages - 1)
                if nxt_ks < Int32(k_stages):
                    self._issue_stage(
                        nxt_ks, nxt_ks % Int32(self.stages),
                        sA_base, sW_base, sA_sc_base,
                        tid, r0, load_ch, sa_off0, rows, padded_rows,
                        a_src0, a_src1, a_sc_row, w_ksub, w_src_base,
                        w_l2_policy,
                    )

                kb0 = ks_idx * Int32(2)
                if m_row0 < rows:
                    shift16 = (ks_idx & Int32(1)).to(Uint32) << Uint32(4)
                    sw0_cur = sw_words[0] >> shift16
                    sw1_cur = sw_words[1] >> shift16

                    sa_sc_stage = sA_sc_base + cur * Int32(512)
                    for n in cutlass.range_constexpr(8):
                        r_n = m_row0 + Int32(8 * n)
                        if r_n < rows:
                            r_sc = r_n + Int32(2) * c
                            sa_w[n, 0] = (
                                _ld_shared_u32(sa_sc_stage + r_sc * Int32(4)) >> shift16
                            )
                            sa_w[n, 1] = (
                                _ld_shared_u32(
                                    sa_sc_stage + (r_sc + Int32(1)) * Int32(4)
                                )
                                >> shift16
                            )

                    sa_stage = sA_base + cur * Int32(8192) + g_row_off
                    sw_stage = sW_base + cur * Int32(2048) + w_lane_off

                    for k_sub in cutlass.range_constexpr(2):
                        kb_cur = kb0 + Int32(k_sub)
                        if kb_cur < Int32(k_blocks):
                            w_pair = _ld_shared_v2_u32(sw_stage + Int32(k_sub * 1024))
                            a = _relabel_a(w_pair[0], w_pair[1])
                            s_lo = _ue8m0_byte_value(sw0_cur, k_sub)
                            s_hi = _ue8m0_byte_value(sw1_cur, k_sub)
                            swz_col = (
                                ((Int32(k_sub * 2) + c_hi) ^ g_swz) << Int32(4)
                            ) + sub8
                            sa_u_base = sa_stage + swz_col
                            if cutlass.const_expr(self.mma == "f16"):
                                a_f16 = _cvt_a_f16(a)
                                for n in cutlass.range_constexpr(8):
                                    if (m_row0 + Int32(8 * n)) < rows:
                                        b_v = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n * 512)
                                        )
                                        sa0 = _ue8m0_byte_value(sa_w[n, 0], k_sub)
                                        sa1 = _ue8m0_byte_value(sa_w[n, 1], k_sub)
                                        _promoted_mma_f16_preconv_1m(
                                            acc, n, a_f16, _cvt_b_f16(b_v[0], b_v[1]),
                                            s_lo, s_hi, sa0, sa1,
                                        )
                            else:
                                for n in cutlass.range_constexpr(8):
                                    if (m_row0 + Int32(8 * n)) < rows:
                                        b_v = _ld_shared_v2_u32(
                                            sa_u_base + Int32(n * 512)
                                        )
                                        sa0 = _ue8m0_byte_value(sa_w[n, 0], k_sub)
                                        sa1 = _ue8m0_byte_value(sa_w[n, 1], k_sub)
                                        _promoted_mma_fp8_1m(
                                            acc, n, a, b_v[0], b_v[1],
                                            s_lo, s_hi, sa0, sa1,
                                        )

                    if ((ks_idx & Int32(1)) == Int32(1)) and (
                        (ks_idx + Int32(1)) < Int32(k_stages)
                    ):
                        nxt_kt = (ks_idx + Int32(1)) >> Int32(1)
                        if nxt_kt < Int32(plane.full_k_tiles):
                            if cutlass.const_expr(self.csf_inline):
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, expert, nt, r_warp0_nt, Int32(128),
                                    nxt_kt, 4, base_u8_csf, g, lane, warp_csf_smem,
                                )
                            else:
                                sw_words[0] = _ld_nc_u32(
                                    s_lo_addr + Int64(nxt_kt) * s_lo_stride
                                )
                                sw_words[1] = _ld_nc_u32(
                                    s_hi_addr + Int64(nxt_kt) * s_hi_stride
                                )
                        elif cutlass.const_expr(plane.tail_k_blocks > 0):
                            if cutlass.const_expr(self.csf_inline):
                                sw_words[0], sw_words[1] = self.csf.decode_warp_rows16(
                                    s_base, csf_vo, expert, nt, r_warp0_nt, Int32(128),
                                    nxt_kt, plane.tail_k_blocks, base_u8_csf, g, lane,
                                    warp_csf_smem,
                                )
                            else:
                                sw_words[0] = _load_tail_scale_word(
                                    s_lo_tail, plane.tail_k_blocks
                                )
                                sw_words[1] = _load_tail_scale_word(
                                    s_hi_tail, plane.tail_k_blocks
                                )

                if nxt_ks < Int32(k_stages):
                    _cp_async_wait_group(self.stages - 2)
                    cute.arch.sync_threads()
                elif ks_idx + Int32(1) < Int32(k_stages):
                    _cp_async_wait_group(0)
                    cute.arch.sync_threads()

            cute.arch.sync_threads()
            a2 = alpha2[expert.to(Int32)]
            self._epilogue_half_v4(
                acc, buf_base, a2, rows, 0,
                warp, warp_m, warp_n, lane, g, c, row0, m_base, meta,
                topk_weights, out_base,
            )
            if rows > Int32(64):
                cute.arch.sync_threads()
                self._epilogue_half_v4(
                    acc, buf_base, a2, rows, 1,
                    warp, warp_m, warp_n, lane, g, c, row0, m_base, meta,
                    topk_weights, out_base,
                )

    @cute.kernel
    def kernel(
        self,
        w_base: Int64,
        s_base: Int64,
        alpha2: cute.Tensor,
        int_fp8_base: Int64,
        int_scale_base: Int64,
        topk_weights: cute.Tensor,
        out_base: Int64,
        final_out_base: Int64,
        cast_flags_base: Int64,
        meta: cute.Tensor,
        active: cute.Tensor,
        tile_ctr_base: Int64,
        num_tokens: Int32,
        grid_x: Int32,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        c = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        smem_buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.total_smem_bytes,)), byte_alignment=16
        )
        buf_base = smem_buf.iterator.toint().to(Int32)
        sA_base = buf_base
        sW_base = buf_base + Int32(self.sA_bytes)
        sA_sc_base = sW_base + Int32(self.sW_bytes)
        warp_csf_smem = (
            buf_base + Int32(self.main_smem_bytes) + warp * Int32(64)
            if cutlass.const_expr(self.csf_inline)
            else Int32(0)
        )
        s_tile_base = (
            buf_base + Int32(self.main_smem_bytes + self.csf_smem_bytes)
            if cutlass.const_expr(self.persistent_max_ctas > 0 or self.fused_cast)
            else Int32(0)
        )
        s_arr_base = s_tile_base + Int32(4)
        w_l2_policy = (
            create_l2_evict_first_policy()
            if cutlass.const_expr(self.weight_evict_first)
            else Uint64(0)
        )
        csf_vo = (
            self.csf.load_value_offset(s_base)
            if cutlass.const_expr(self.csf_inline)
            else Int64(0)
        )
        active_g = active[0]

        if cutlass.const_expr(self.persistent_max_ctas > 0):
            if cutlass.const_expr(self.fused_cast):
                if active_g == Int32(0):
                    b_zero = Int32(cute.arch.block_idx()[0])
                    while b_zero < Int32(self.blocks_h):
                        self._zero_out_block(final_out_base, b_zero, num_tokens, tid)
                        b_zero += grid_x
            total_tiles = active_g * Int32(self.blocks_h)
            if tid == Int32(0):
                _st_shared_u32(
                    s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                )
            cute.arch.sync_threads()
            tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
            while tile_idx < total_tiles:
                block = tile_idx // active_g
                group = tile_idx % active_g
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                cute.arch.sync_threads()
                if cutlass.const_expr(self.fused_cast):
                    _fence_acq_rel_gpu()
                    if tid == Int32(0):
                        _st_shared_u32(
                            s_arr_base,
                            _atomic_add_gpu_u32(
                                cast_flags_base + Int64(block) * Int64(4), Uint32(1)
                            ),
                        )
                    cute.arch.sync_threads()
                    if _ld_shared_u32(s_arr_base) == (active_g - Int32(1)).to(Uint32):
                        _fence_acq_rel_gpu()
                        self._fused_cast_block(
                            out_base, final_out_base, block, num_tokens, tid
                        )
                        cute.arch.sync_threads()
                if tid == Int32(0):
                    _st_shared_u32(
                        s_tile_base, _atomic_add_gpu_u32(tile_ctr_base, Uint32(1))
                    )
                cute.arch.sync_threads()
                tile_idx = _ld_shared_u32(s_tile_base).to(Int32)
        else:
            group = Int32(cute.arch.block_idx()[0])
            block = Int32(cute.arch.block_idx()[1])
            if cutlass.const_expr(self.fused_cast):
                if active_g == Int32(0):
                    if group == Int32(0):
                        self._zero_out_block(final_out_base, block, num_tokens, tid)
            if group < active_g:
                self._run_tile(
                    w_base, s_base, alpha2, int_fp8_base, int_scale_base,
                    topk_weights, out_base, meta,
                    buf_base, sA_base, sW_base, sA_sc_base,
                    warp_csf_smem, csf_vo, w_l2_policy,
                    tid, warp, lane, g, c, block, group,
                )
                if cutlass.const_expr(self.fused_cast):
                    cute.arch.sync_threads()
                    _fence_acq_rel_gpu()
                    if tid == Int32(0):
                        _st_shared_u32(
                            s_arr_base,
                            _atomic_add_gpu_u32(
                                cast_flags_base + Int64(block) * Int64(4), Uint32(1)
                            ),
                        )
                    cute.arch.sync_threads()
                    if _ld_shared_u32(s_arr_base) == (active_g - Int32(1)).to(Uint32):
                        _fence_acq_rel_gpu()
                        self._fused_cast_block(
                            out_base, final_out_base, block, num_tokens, tid
                        )


class _Sm89TopKReduceKernel:
    """Deterministic ascending-slot FP32 weighted top-k reduction (or raw routes).

    Vectorizes 4 contiguous hidden columns per thread (``ld.global.nc.v4.f32``
    + ``2x bf16x2/f16x2`` + ``st.global.v2.u32``) on the float32 partial path,
    preserving bit-exact ascending-slot accumulation while cutting CTAs 4x.
    """

    def __init__(
        self,
        *,
        hidden: int,
        topk: int,
        partial_dtype: str,
        output_dtype: str,
        raw_routes: bool,
    ) -> None:
        self.hidden = int(hidden)
        self.topk = int(topk)
        self.partial_dtype = partial_dtype
        self.output_dtype = output_dtype
        self.raw_routes = bool(raw_routes)
        self.vec4 = (
            self.partial_dtype == "float32"
            and not self.raw_routes
            and self.hidden % 4 == 0
        )

    @cute.jit
    def __call__(
        self,
        partial_ptr: cute.Pointer,
        weights_ptr: cute.Pointer,
        valid_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        part = cute.make_tensor(
            partial_ptr, cute.make_layout((Int64(1) << Int64(34),))
        )
        w = cute.make_tensor(weights_ptr, cute.make_layout((Int64(1) << Int64(30),)))
        v = cute.make_tensor(valid_ptr, cute.make_layout((Int64(1) << Int64(30),)))
        out = cute.make_tensor(out_ptr, cute.make_layout((Int64(1) << Int64(34),)))
        if cutlass.const_expr(self.vec4):
            total = Int64(num_tokens) * Int64(self.hidden // 4)
        else:
            total = (
                Int64(num_tokens) * Int64(self.topk) * Int64(self.hidden)
                if self.raw_routes
                else Int64(num_tokens) * Int64(self.hidden)
            )
        grid_x = Int32((total + Int64(255)) // Int64(256))
        self.kernel(
            part,
            Int64(partial_ptr.toint()),
            w,
            v,
            out,
            Int64(out_ptr.toint()),
            num_tokens,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        part: cute.Tensor,
        part_base: Int64,
        w: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        out_base: Int64,
        num_tokens: Int32,
    ) -> None:
        idx = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(
            cute.arch.thread_idx()[0]
        )
        h64 = Int64(self.hidden)
        if cutlass.const_expr(self.vec4):
            vh64 = Int64(self.hidden // 4)
            total = Int64(num_tokens) * vh64
            if idx < total:
                tok = idx // vh64
                vcol = idx % vh64
                col_bytes = vcol * Int64(16)
                row_bytes = h64 * Int64(4)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                base_route = tok * Int64(self.topk)
                for s in cutlass.range_constexpr(self.topk):
                    r = base_route + Int64(s)
                    if v[r] != Int32(0):
                        wr = w[r]
                        p0, p1, p2, p3 = _ld_nc_v4_f32(
                            part_base + r * row_bytes + col_bytes
                        )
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
                _st_global_v2_u32(out_base + idx * Int64(8), pk0, pk1)
        elif cutlass.const_expr(self.raw_routes):
            total = Int64(num_tokens) * Int64(self.topk) * h64
            if idx < total:
                route = idx // h64
                val = Float32(0.0)
                if v[route] != Int32(0):
                    val = part[idx].to(Float32)
                if cutlass.const_expr(self.output_dtype == "bfloat16"):
                    out[idx] = val.to(BFloat16)
                else:
                    out[idx] = val.to(Float16)
        else:
            total = Int64(num_tokens) * h64
            if idx < total:
                tok = idx // h64
                col = idx % h64
                acc = Float32(0.0)
                base_route = tok * Int64(self.topk)
                for s in cutlass.range_constexpr(self.topk):
                    r = base_route + Int64(s)
                    if v[r] != Int32(0):
                        p = part[r * h64 + col].to(Float32)
                        acc = _ffma(p, w[r], acc)
                if cutlass.const_expr(self.output_dtype == "bfloat16"):
                    out[idx] = acc.to(BFloat16)
                else:
                    out[idx] = acc.to(Float16)


class _Sm89CastF32OutKernel:
    """Cast FP32 atomic-accumulated [M, H] prefill buffer to BF16/FP16.

    Vectorizes 8 floats/thread (``2x ld.global.nc.v4.f32`` -> ``4x bf16x2/f16x2``
    -> ``st.global.v4.u32``) when ``hidden % 8 == 0``, else 4 floats/thread when
    ``hidden % 4 == 0``.
    """

    def __init__(self, *, hidden: int, output_dtype: str) -> None:
        self.hidden = int(hidden)
        self.output_dtype = output_dtype
        self.vec8 = self.hidden % 8 == 0
        self.vec4 = (not self.vec8) and (self.hidden % 4 == 0)

    @cute.jit
    def __call__(
        self,
        accum_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        src = cute.make_tensor(accum_ptr, cute.make_layout((Int64(1) << Int64(34),)))
        dst = cute.make_tensor(out_ptr, cute.make_layout((Int64(1) << Int64(34),)))
        total = (
            Int64(num_tokens) * Int64(self.hidden // 8)
            if self.vec8
            else Int64(num_tokens) * Int64(self.hidden // 4)
            if self.vec4
            else Int64(num_tokens) * Int64(self.hidden)
        )
        grid_x = Int32((total + Int64(255)) // Int64(256))
        self.kernel(
            src, Int64(accum_ptr.toint()), dst, Int64(out_ptr.toint()), total
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        src: cute.Tensor,
        src_base: Int64,
        dst: cute.Tensor,
        dst_base: Int64,
        total: Int64,
    ) -> None:
        idx = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(
            cute.arch.thread_idx()[0]
        )
        if idx < total:
            if cutlass.const_expr(self.vec8):
                a_addr = src_base + idx * Int64(32)
                v0, v1, v2, v3 = _ld_nc_v4_f32(a_addr)
                v4, v5, v6, v7 = _ld_nc_v4_f32(a_addr + Int64(16))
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
                st_global_v4_u32(dst_base + idx * Int64(16), pk0, pk1, pk2, pk3)
            elif cutlass.const_expr(self.vec4):
                v0, v1, v2, v3 = _ld_nc_v4_f32(src_base + idx * Int64(16))
                if cutlass.const_expr(self.output_dtype == "bfloat16"):
                    pk0 = _pack_bf16x2(v0, v1)
                    pk1 = _pack_bf16x2(v2, v3)
                else:
                    pk0 = _pack_f16x2(v0, v1)
                    pk1 = _pack_f16x2(v2, v3)
                _st_global_v2_u32(dst_base + idx * Int64(8), pk0, pk1)
            else:
                val = src[idx]
                if cutlass.const_expr(self.output_dtype == "bfloat16"):
                    dst[idx] = val.to(BFloat16)
                else:
                    dst[idx] = val.to(Float16)


# ---------------------------------------------------------------------------
# Scratch Sizing, Compilation, and Host Dispatch
# ---------------------------------------------------------------------------


def sm89_max_groups(num_tokens: int, topk: int, num_experts: int, group_m: int) -> int:
    routes = max(1, int(num_tokens) * int(topk))
    e = max(1, int(num_experts))
    gm = int(group_m)
    return min(routes, (routes + gm - 1) // gm + min(e, routes) - 1)


def sm89_use_prefill(num_tokens: int) -> bool:
    return int(num_tokens) > sm89_prefill_threshold()


def _sm89_decode_fc1_split_scratch_bytes(
    max_g: int,
    intermediate_size: int,
    fc1_k_split: int,
    one_tile: bool = False,
    *,
    stream_k: bool = False,
    stream_k_max_ctas: int = 0,
) -> int:
    num_pairs = int(max_g) * (int(intermediate_size) // 32)
    # Per split: (1 if one_tile else 2) n-tiles * 4 m-tiles * 4 elems * 32 lanes * 4B
    # = 2048 B (one_tile) or 4096 B (two-tile), plus 4B uint32 arrival flag per pair.
    per_split_bytes = 2048 if one_tile else 4096
    if stream_k:
        if stream_k_max_ctas <= 0:
            return 0
        return _align_up(2 * int(stream_k_max_ctas) * per_split_bytes) + _align_up(
            num_pairs * 4
        )
    if fc1_k_split <= 1:
        return 0
    return _align_up(num_pairs * int(fc1_k_split) * per_split_bytes) + _align_up(
        num_pairs * 4
    )


def sm89_w4a8_scratch_nbytes(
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
    """Return total byte capacity required in the MoE scratch arena on SM89."""
    m = max(1, int(max_tokens))
    topk = max(1, int(num_topk))
    r = m * topk
    h = int(hidden_size)
    i = int(intermediate_size)
    prefill = sm89_use_prefill(m)
    one_tile_max_m = sm89_w13c_one_tile_max_m()
    one_tile = (
        not prefill
        and sm89_decode_one_tile_enabled()
        and m <= one_tile_max_m
    )
    eff_sms = (
        max(1, int(sm_count)) if sm_count is not None else _SM89_SCRATCH_SM_FLOOR
    )

    total = 0
    if not prequantized_input:
        total = _align_up(total) + m * h  # a_fp8
        total = _align_up(total) + m * (h // 32)  # a_scales
        total = _align_up(total) + max(512, ((h // 32 + 3) // 4) * 512)  # dummy mma
    total = _align_up(total) + r * i  # int_fp8
    total = _align_up(total) + r * _align_up(i // 32, 4)  # int_scales (4B-aligned rows)
    if prefill:
        # Accommodate both group_m=64 (V1/V2) and group_m=128 (V3) metadata.
        meta_64 = sm89_max_groups(m, topk, num_experts, _PREFILL_GROUP_M) * (
            3 + _PREFILL_GROUP_M
        )
        meta_128 = sm89_max_groups(m, topk, num_experts, _PREFILL_V3_GROUP_M) * (
            3 + _PREFILL_V3_GROUP_M
        )
        total = _align_up(total) + max(meta_64, meta_128) * 4  # metadata int32
    else:
        group_m = _DECODE_GROUP_M_ONE_TILE if one_tile else _DECODE_GROUP_M
        max_g = sm89_max_groups(m, topk, num_experts, group_m)
        meta_cols = _sm89_meta_cols(group_m, sm89_moe_w12c_enabled())
        total = _align_up(total) + max_g * meta_cols * 4  # metadata int32
    total = _align_up(total) + 16  # active_groups int32[1]
    total = _align_up(total) + r * 4  # route_valid int32[R]
    if not prefill:
        total = _align_up(total) + r * h * 4  # fc2_partial float32[R, H]
        total_k_tiles = ((h // 32) + 3) // 4
        stream_k = sm89_decode_streamk_enabled() and total_k_tiles >= 2
        if stream_k:
            sk_ctas = eff_sms * sm89_decode_streamk_ctas_per_sm()
            total = _align_up(total) + _sm89_decode_fc1_split_scratch_bytes(
                max_g,
                i,
                1,
                one_tile=one_tile,
                stream_k=True,
                stream_k_max_ctas=sk_ctas,
            )
        else:
            fc1_ks = sm89_fc1_k_split(
                m, h, intermediate_size=i, num_topk=topk, sm_count=eff_sms
            )
            if fc1_ks > 1:
                total = _align_up(total) + _sm89_decode_fc1_split_scratch_bytes(
                    max_g, i, fc1_ks, one_tile=one_tile
                )
        if not raw_routes and sm89_decode_fused_reduce_enabled():
            # Worst-case FC2 fused-reduce arrival counters (h // 32 >= blocks_h).
            total = _align_up(total) + (h // 32) * 4
        # Keep scratch sizing monotonically non-decreasing in max_tokens across
        # shared-capacity decode plans calling M==1 / M==2 / M==3 / M<=one_tile_max_m fast paths.
        if m > one_tile_max_m:
            floor_ot = sm89_w4a8_scratch_nbytes(
                max_tokens=one_tile_max_m,
                num_topk=topk,
                num_experts=num_experts,
                hidden_size=h,
                intermediate_size=i,
                deterministic_output=deterministic_output,
                raw_routes=raw_routes,
                prequantized_input=prequantized_input,
                sm_count=sm_count,
            )
            total = max(total, floor_ot)
        elif not stream_k:
            for cap_m in (1, 2, 3):
                if m > cap_m:
                    ks_cap = sm89_fc1_k_split(
                        cap_m, h, intermediate_size=i, num_topk=topk, sm_count=eff_sms
                    )
                    if ks_cap > fc1_ks:
                        floor_ks = sm89_w4a8_scratch_nbytes(
                            max_tokens=cap_m,
                            num_topk=topk,
                            num_experts=num_experts,
                            hidden_size=h,
                            intermediate_size=i,
                            deterministic_output=deterministic_output,
                            raw_routes=raw_routes,
                            prequantized_input=prequantized_input,
                            sm_count=sm_count,
                        )
                        total = max(total, floor_ks)
    else:
        # Persistent prefill tile_counters uint32[2] + fused-cast arrival counters uint32[blocks_h].
        total = _align_up(total) + max(16, (2 + (h // 64)) * 4)
        if raw_routes:
            # Prefill FC2 writes directly into caller output [M, topk, H].
            pass
        elif deterministic_output:
            total = _align_up(total) + r * h * 2  # route_partial bf16/fp16 [R, H]
        else:
            total = _align_up(total) + m * h * 4  # atomic accum float32[M, H]
    return _align_up(total, 256)


@dataclass(frozen=True)
class Sm89W4A8Launches:
    """Prepared CuTe launch bundle for SM89 W4A8 MXFP4 MoE."""

    prefill: bool
    group_m: int
    mma: str
    scatter_mode: str
    output_dtype: str
    raw_routes: bool
    fc1_k_split: int
    one_tile: bool
    route_group: MappingProxyType  # (ids_dtype, has_expert_map) -> compiled
    route_group_m8: MappingProxyType | None
    quantize: object | None
    fc1: object
    fc1_split: object | None
    fc1_split_k: int
    fc1_split_one_tile: bool
    fc2: object
    fc2_m8: object | None
    reduce_or_cast: object | None
    csf_inline: bool = False
    stream_k: bool = False
    streamk_max_ctas: int = 0
    fused_reduce: bool = False
    fc2_blocks_h: int = 0
    prefill_v3: bool = False
    prefill_v4: bool = False
    prefill_fused_cast: bool = False
    prefill_fc2_has_cast_args: bool = False
    fc1_m1: object | None = None
    fc1_m1_k: int = 1
    fc1_m1_one_tile: bool = False
    fc1_m2: object | None = None
    fc1_m2_k: int = 1
    fc1_m2_one_tile: bool = False
    fc1_m2_max_m: int = 2
    w12c: bool = False
    w13c: bool = False
    one_tile_max_m: int = _DECODE_ONE_TILE_MAX_TOKENS
    fc1_split_max_m: int = _DECODE_ONE_TILE_MAX_TOKENS
    rg_m8_max_m: int = _DECODE_ONE_TILE_MAX_TOKENS
    fc2_m8_max_m: int = _DECODE_ONE_TILE_MAX_TOKENS
    fc2_m8_fused_reduce: bool = False
    fc2_m8_blocks_h: int = 0
    fc2_mid: object | None = None
    fc2_mid_max_m: int = 0
    fc2_mid_one_tile: bool = False
    fc2_mid_fused_reduce: bool = False
    fc2_mid_blocks_h: int = 0


def _cute_out_type(dtype_name: str):
    return BFloat16 if dtype_name == "bfloat16" else Float16


def _resolve_decode_fc2_policy(
    m: int,
    *,
    one_tile: bool,
    raw_routes: bool,
    hidden_size: int,
    intermediate_size: int,
) -> tuple[int | None, bool]:
    """Resolve Wave 13C decode FC2 (bn_override, fused_reduce) for batch size `m`."""
    explicit_bn = sm89_decode_fc2_bn_override()
    if explicit_bn is not None:
        fc2_bn: int | None = explicit_bn
    else:
        bn256_min_m = sm89_w13c_fc2_bn256_min_m()
        total_fc2_k_tiles = ((int(intermediate_size) // 32) + 3) // 4
        if (
            one_tile
            and bn256_min_m > 0
            and int(m) >= bn256_min_m
            and int(hidden_size) % 256 == 0
            and total_fc2_k_tiles < 4
        ):
            fc2_bn = 256
        else:
            fc2_bn = None
    fused_reduce = (
        (not raw_routes)
        and sm89_decode_fused_reduce_enabled()
        and (int(m) <= sm89_w13c_fused_reduce_max_m())
    )
    return fc2_bn, fused_reduce


@program_cache
def _compile_route_group(
    ordinal: int,
    num_experts: int,
    group_m: int,
    ids64: bool,
    has_expert_map: bool,
    wide: bool = False,
    w12c: bool = False,
    warp_only: bool = False,
    w13c: bool = False,
):
    eff_wide = bool(wide) and int(group_m) >= 64
    eff_w12c = bool(w12c)
    eff_w13c = bool(w13c) and eff_w12c and (not eff_wide)
    eff_warp_only = (
        eff_w12c
        and bool(warp_only)
        and int(group_m) <= 8
        and int(num_experts) <= 512
        and not eff_wide
    )
    kernel = _Sm89RouteGroupKernel(
        num_experts,
        group_m,
        ids64,
        has_expert_map,
        wide=eff_wide,
        w12c=eff_w12c,
        warp_only=eff_warp_only,
        w13c=eff_w13c,
    )
    key = (
        int(num_experts),
        int(group_m),
        bool(ids64),
        bool(has_expert_map),
        eff_wide,
        eff_w12c,
        eff_warp_only,
        eff_w13c,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    id_type = Int64 if ids64 else Int32
    id_align = 8 if ids64 else 4
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(id_type, 16, cute.AddressSpace.gmem, assumed_align=id_align),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(num_experts),
            Int32(0),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_route_group", 6, key),
        )


@program_cache
def _compile_fc1(
    ordinal: int,
    prefill: bool,
    hidden: int,
    intermediate: int,
    topk: int,
    activation: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    fast_math: bool,
    mma: str,
    k_split: int = 1,
    one_tile: bool = False,
    warps_override: int | None = None,
    prefill_v2: bool = True,
    prefill_v3: bool = False,
    prefill_v4: bool = False,
    prefill_stages: int = 2,
    weight_evict_first: bool = True,
    num_experts: int = 1,
    csf_inline: bool = False,
    stream_k: bool = False,
    stream_k_max_ctas: int = 0,
    persistent_max_ctas: int = 0,
    prefetch2: bool = False,
    w12c: bool = False,
    w13c_coalesced_epilogue: bool = False,
    w13c_pipe: bool = False,
    nvfp4_k16: bool = False,
):
    eff_nvfp4_k16 = bool(nvfp4_k16)
    eff_stream_k = (not prefill) and (not eff_nvfp4_k16) and bool(stream_k)
    eff_stream_k_ctas = int(stream_k_max_ctas) if eff_stream_k else 0
    eff_k_split = 1 if (prefill or eff_stream_k) else int(k_split)
    eff_one_tile = False if prefill else bool(one_tile)
    eff_prefetch2 = (not prefill) and (not eff_nvfp4_k16) and eff_one_tile and bool(prefetch2)
    eff_warps = None if prefill else warps_override
    act_norm = normalize_moe_activation(activation)
    use_v3 = (
        bool(prefill)
        and (not eff_nvfp4_k16)
        and bool(prefill_v3)
        and is_gated_moe_activation(act_norm)
        and int(hidden) % 128 == 0
    )
    use_v4 = (
        bool(prefill)
        and (not eff_nvfp4_k16)
        and (not use_v3)
        and bool(prefill_v4)
        and is_gated_moe_activation(act_norm)
        and int(hidden) % 128 == 0
        and int(intermediate) % 32 == 0
    )
    use_v2 = (
        bool(prefill)
        and (not use_v3)
        and (not use_v4)
        and (bool(prefill_v2) or eff_nvfp4_k16)
        and is_gated_moe_activation(act_norm)
        and int(hidden) % 128 == 0
    )
    eff_stages = 2 if use_v4 else (int(prefill_stages) if (use_v3 or use_v2) else _PREFILL_STAGES)
    eff_weight_evict_first = bool(weight_evict_first)
    eff_csf_inline = False if eff_nvfp4_k16 else bool(csf_inline)
    eff_experts = int(num_experts) if eff_csf_inline else 1
    eff_persist = int(persistent_max_ctas) if prefill else 0
    eff_w12c = bool(w12c) and ((not prefill) or use_v2)
    eff_w13c_coal = (not prefill) and eff_w12c and bool(w13c_coalesced_epilogue)
    eff_w13c_pipe = use_v2 and eff_w12c and bool(w13c_pipe)
    if use_v3:
        kernel = _Sm89PrefillFc1V3Kernel(
            hidden=hidden,
            intermediate=intermediate,
            topk=topk,
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            mma=mma,
            stages=eff_stages,
            weight_evict_first=eff_weight_evict_first,
            num_experts=eff_experts,
            csf_inline=eff_csf_inline,
            persistent_max_ctas=eff_persist,
        )
    elif use_v4:
        kernel = _Sm89PrefillFc1V4Kernel(
            hidden=hidden,
            intermediate=intermediate,
            topk=topk,
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            mma=mma,
            weight_evict_first=eff_weight_evict_first,
            num_experts=eff_experts,
            csf_inline=eff_csf_inline,
            persistent_max_ctas=eff_persist,
        )
    elif use_v2:
        kernel = _Sm89PrefillFc1V2Kernel(
            hidden=hidden,
            intermediate=intermediate,
            topk=topk,
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            mma=mma,
            stages=eff_stages,
            weight_evict_first=eff_weight_evict_first,
            num_experts=eff_experts,
            csf_inline=eff_csf_inline,
            persistent_max_ctas=eff_persist,
            w12c=eff_w12c,
            w13c_pipe=eff_w13c_pipe,
            nvfp4_k16=eff_nvfp4_k16,
        )
    elif prefill:
        kernel = _Sm89PrefillFc1Kernel(
            hidden=hidden,
            intermediate=intermediate,
            topk=topk,
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            mma=mma,
            weight_evict_first=eff_weight_evict_first,
            num_experts=eff_experts,
            csf_inline=eff_csf_inline,
            persistent_max_ctas=eff_persist,
        )
    else:
        kernel = _Sm89DecodeFc1Kernel(
            hidden=hidden,
            intermediate=intermediate,
            topk=topk,
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            fast_math=fast_math,
            mma=mma,
            k_split=eff_k_split,
            one_tile=eff_one_tile,
            warps_override=eff_warps,
            num_experts=eff_experts,
            csf_inline=eff_csf_inline,
            weight_evict_first=eff_weight_evict_first,
            stream_k=eff_stream_k,
            stream_k_max_ctas=eff_stream_k_ctas,
            prefetch2=eff_prefetch2,
            w12c=eff_w12c,
            w13c_coalesced_epilogue=eff_w13c_coal,
            nvfp4_k16=eff_nvfp4_k16,
        )
    key = (
        bool(prefill),
        int(hidden),
        int(intermediate),
        int(topk),
        str(activation),
        None if swiglu_limit is None else float(swiglu_limit),
        bool(swiglu_clamp_after_silu),
        bool(fast_math),
        str(mma),
        int(eff_k_split),
        bool(eff_one_tile),
        eff_warps,
        bool(use_v2),
        bool(use_v3),
        bool(use_v4),
        int(eff_stages),
        bool(eff_weight_evict_first),
        int(eff_experts) if eff_csf_inline else 0,
        bool(eff_csf_inline),
        bool(eff_stream_k),
        int(eff_stream_k_ctas),
        int(eff_persist),
        bool(eff_prefetch2),
        bool(eff_w12c),
        bool(eff_w13c_coal),
        bool(eff_w13c_pipe),
    ) + (("nvfp4_k16",) if eff_nvfp4_k16 else ())
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    with torch.cuda.device(ordinal):
        if prefill:
            return b12x_compile(
                kernel,
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_fc1", 9, key),
            )
        return b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_fc1", 9, key),
        )


@program_cache
def _compile_fc2(
    ordinal: int,
    prefill: bool,
    hidden: int,
    intermediate: int,
    topk: int,
    mma: str,
    scatter_mode: str,
    one_tile: bool = False,
    bn_override: int | None = None,
    prefill_v2: bool = True,
    prefill_v3: bool = False,
    prefill_v4: bool = False,
    prefill_stages: int = 3,
    weight_evict_first: bool = True,
    num_experts: int = 1,
    csf_inline: bool = False,
    fused_reduce: bool = False,
    fused_cast: bool = False,
    output_dtype: str = "bfloat16",
    persistent_max_ctas: int = 0,
    prefetch2: bool = False,
    w12c: bool = False,
    w13c_coalesced_store: bool = False,
    w13c_pipe: bool = False,
    nvfp4_k16: bool = False,
):
    eff_nvfp4_k16 = bool(nvfp4_k16)
    eff_one_tile = False if prefill else bool(one_tile)
    eff_prefetch2 = (not prefill) and (not eff_nvfp4_k16) and eff_one_tile and bool(prefetch2)
    eff_bn = None if prefill else bn_override
    use_v3 = bool(prefill) and (not eff_nvfp4_k16) and bool(prefill_v3) and int(hidden) % 128 == 0
    use_v4 = (
        bool(prefill)
        and (not eff_nvfp4_k16)
        and (not use_v3)
        and bool(prefill_v4)
        and int(hidden) % 128 == 0
    )
    use_v2 = (
        bool(prefill)
        and (not use_v3)
        and (not use_v4)
        and (bool(prefill_v2) or eff_nvfp4_k16)
        and int(hidden) % 128 == 0
    )
    eff_stages = int(prefill_stages) if (use_v4 or use_v3 or use_v2) else _PREFILL_STAGES
    eff_weight_evict_first = bool(weight_evict_first)
    eff_csf_inline = False if eff_nvfp4_k16 else bool(csf_inline)
    eff_experts = int(num_experts) if eff_csf_inline else 1
    eff_fused_reduce = (not prefill) and bool(fused_reduce)
    eff_fused_cast = (
        bool(prefill)
        and (use_v4 or use_v2)
        and (str(scatter_mode) == "atomic_f32")
        and bool(fused_cast)
    )
    eff_out_dtype = str(output_dtype) if (eff_fused_reduce or eff_fused_cast) else ""
    eff_persist = int(persistent_max_ctas) if prefill else 0
    eff_w12c = bool(w12c) and ((not prefill) or use_v2)
    eff_w13c_store = (not prefill) and eff_w12c and bool(w13c_coalesced_store)
    eff_w13c_pipe = use_v2 and eff_w12c and bool(w13c_pipe)
    key = (
        bool(prefill),
        int(hidden),
        int(intermediate),
        int(topk),
        str(mma),
        str(scatter_mode),
        bool(eff_one_tile),
        eff_bn,
        bool(use_v2),
        bool(use_v3),
        bool(use_v4),
        int(eff_stages),
        bool(eff_weight_evict_first),
        int(eff_experts) if eff_csf_inline else 0,
        bool(eff_csf_inline),
        bool(eff_fused_reduce),
        bool(eff_fused_cast),
        eff_out_dtype,
        int(eff_persist),
        bool(eff_prefetch2),
        bool(eff_w12c),
        bool(eff_w13c_store),
        bool(eff_w13c_pipe),
    ) + (("nvfp4_k16",) if eff_nvfp4_k16 else ())
    with torch.cuda.device(ordinal):
        if prefill:
            if use_v3:
                kernel = _Sm89PrefillFc2V3Kernel(
                    hidden=hidden,
                    intermediate=intermediate,
                    topk=topk,
                    mma=mma,
                    scatter_mode=scatter_mode,
                    stages=eff_stages,
                    weight_evict_first=eff_weight_evict_first,
                    num_experts=eff_experts,
                    csf_inline=eff_csf_inline,
                    persistent_max_ctas=eff_persist,
                )
            elif use_v4:
                kernel = _Sm89PrefillFc2V4Kernel(
                    hidden=hidden,
                    intermediate=intermediate,
                    topk=topk,
                    mma=mma,
                    scatter_mode=scatter_mode,
                    stages=eff_stages,
                    weight_evict_first=eff_weight_evict_first,
                    num_experts=eff_experts,
                    csf_inline=eff_csf_inline,
                    persistent_max_ctas=eff_persist,
                    fused_cast=eff_fused_cast,
                    output_dtype=output_dtype,
                )
            elif use_v2:
                kernel = _Sm89PrefillFc2V2Kernel(
                    hidden=hidden,
                    intermediate=intermediate,
                    topk=topk,
                    mma=mma,
                    scatter_mode=scatter_mode,
                    stages=eff_stages,
                    weight_evict_first=eff_weight_evict_first,
                    num_experts=eff_experts,
                    csf_inline=eff_csf_inline,
                    persistent_max_ctas=eff_persist,
                    fused_cast=eff_fused_cast,
                    output_dtype=output_dtype,
                    w12c=eff_w12c,
                    w13c_pipe=eff_w13c_pipe,
                    nvfp4_k16=eff_nvfp4_k16,
                )
            else:
                kernel = _Sm89PrefillFc2Kernel(
                    hidden=hidden,
                    intermediate=intermediate,
                    topk=topk,
                    mma=mma,
                    scatter_mode=scatter_mode,
                    weight_evict_first=eff_weight_evict_first,
                    num_experts=eff_experts,
                    csf_inline=eff_csf_inline,
                    persistent_max_ctas=eff_persist,
                )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=key
            )
            out_type = (
                Float32
                if scatter_mode == "atomic_f32"
                else BFloat16
                if scatter_mode == "route_bf16"
                else Float16
            )
            if use_v4 or use_v2:
                final_out_type = _cute_out_type(output_dtype)
                return b12x_compile(
                    kernel,
                    make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(out_type, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(final_out_type, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
                    Int32(1),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_fc2", 9, key),
                )
            return b12x_compile(
                kernel,
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(out_type, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_fc2", 9, key),
            )
        kernel = _Sm89DecodeFc2Kernel(
            hidden=hidden,
            intermediate=intermediate,
            mma=mma,
            one_tile=eff_one_tile,
            bn_override=eff_bn,
            num_experts=eff_experts,
            topk=topk,
            csf_inline=eff_csf_inline,
            weight_evict_first=eff_weight_evict_first,
            fused_reduce=eff_fused_reduce,
            output_dtype=output_dtype,
            prefetch2=eff_prefetch2,
            w12c=eff_w12c,
            w13c_coalesced_store=eff_w13c_store,
            nvfp4_k16=eff_nvfp4_k16,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        final_out_type = _cute_out_type(output_dtype)
        return b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(final_out_type, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_fc2", 9, key),
        )


@program_cache
def _compile_topk_reduce(
    ordinal: int,
    hidden: int,
    topk: int,
    partial_dtype: str,
    output_dtype: str,
    raw_routes: bool,
):
    kernel = _Sm89TopKReduceKernel(
        hidden=hidden,
        topk=topk,
        partial_dtype=partial_dtype,
        output_dtype=output_dtype,
        raw_routes=raw_routes,
    )
    key = (int(hidden), int(topk), str(partial_dtype), str(output_dtype), bool(raw_routes))
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    p_type = Float32 if partial_dtype == "float32" else _cute_out_type(partial_dtype)
    o_type = _cute_out_type(output_dtype)
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(p_type, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(o_type, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_reduce", 2, key),
        )


@program_cache
def _compile_cast_f32_out(ordinal: int, hidden: int, output_dtype: str):
    kernel = _Sm89CastF32OutKernel(hidden=hidden, output_dtype=output_dtype)
    key = (int(hidden), str(output_dtype), bool(kernel.vec8))
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    o_type = _cute_out_type(output_dtype)
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(o_type, 16, cute.AddressSpace.gmem, assumed_align=16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_w4a8_cast", 3, key),
        )


def compile_sm89_w4a8_moe(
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
    csf_inline_scales: bool = False,
    nvfp4_k16: bool = False,
) -> Sm89W4A8Launches:
    """Compile and attach all native programs for one SM89 W4A8 MoE capacity."""
    eff_nvfp4_k16 = bool(nvfp4_k16)
    prefill = sm89_use_prefill(max_tokens)
    act_norm = normalize_moe_activation(activation)
    use_v3 = (
        prefill
        and (not eff_nvfp4_k16)
        and sm89_prefill_v3_enabled(max_tokens)
        and is_gated_moe_activation(act_norm)
        and int(hidden_size) % 128 == 0
    )
    use_v4 = (
        prefill
        and (not eff_nvfp4_k16)
        and (not use_v3)
        and sm89_prefill_v4_enabled(
            max_tokens, num_topk=num_topk, num_experts=num_experts
        )
        and is_gated_moe_activation(act_norm)
        and int(hidden_size) % 128 == 0
        and int(intermediate_size) % 32 == 0
    )
    prefill_v2 = True if eff_nvfp4_k16 else sm89_prefill_v2_enabled(max_tokens)
    use_v2 = (
        prefill
        and (not use_v3)
        and (not use_v4)
        and prefill_v2
        and is_gated_moe_activation(act_norm)
        and int(hidden_size) % 128 == 0
    )
    one_tile_allowed = True if eff_nvfp4_k16 else sm89_decode_one_tile_enabled()
    one_tile_max_m = (
        max(128, int(max_tokens)) if eff_nvfp4_k16 else sm89_w13c_one_tile_max_m()
    )
    one_tile = (
        not prefill
        and one_tile_allowed
        and int(max_tokens) <= one_tile_max_m
    )
    group_m = (
        (_PREFILL_V4_GROUP_M if (use_v4 or use_v3) else _PREFILL_GROUP_M)
        if prefill
        else (_DECODE_GROUP_M_ONE_TILE if one_tile else _DECODE_GROUP_M)
    )
    mma = (
        (
            sm89_nvfp4_prefill_mma_mode()
            if eff_nvfp4_k16
            else sm89_prefill_mma_mode()
        )
        if prefill
        else (
            sm89_nvfp4_decode_mma_mode()
            if eff_nvfp4_k16
            else sm89_decode_mma_mode()
        )
    )
    device = torch.device("cuda", ordinal)
    sm_count = get_num_sm(device)
    total_k_tiles = ((int(hidden_size) // 32) + 3) // 4
    stream_k = (
        (not prefill)
        and (not eff_nvfp4_k16)
        and sm89_decode_streamk_enabled()
        and total_k_tiles >= 2
    )
    streamk_max_ctas = (
        sm_count * sm89_decode_streamk_ctas_per_sm() if stream_k else 0
    )
    fc1_k_split = (
        1
        if (prefill or stream_k)
        else sm89_fc1_k_split(
            max_tokens,
            hidden_size,
            intermediate_size=intermediate_size,
            num_topk=num_topk,
            sm_count=sm_count,
        )
    )
    fc1_warps_base = sm89_fc1_warps_override()
    fc1_warps_large = sm89_w13c_fc1_warps_large_m()
    fc1_warps = (
        fc1_warps_base
        if fc1_warps_base is not None
        else (
            fc1_warps_large
            if (not prefill and int(max_tokens) >= 16)
            else None
        )
    )
    stages_ov = sm89_prefill_stages_override()
    fc1_stages = stages_ov if stages_ov is not None else 2
    fc2_stages = stages_ov if stages_ov is not None else 3
    weight_evict_first = sm89_weight_evict_first_enabled()
    use_csf_inline = False if eff_nvfp4_k16 else bool(csf_inline_scales)
    decode_prefetch2 = (
        (not prefill) and (not eff_nvfp4_k16) and sm89_decode_prefetch2_enabled()
    )
    rg_wide = prefill and sm89_route_group_wide_enabled()
    w12c = sm89_moe_w12c_enabled()
    w13c = sm89_w13c_moe_enabled()
    w13c_fc1_coal = sm89_w13c_fc1_coalesced_epilogue_enabled()
    w13c_fc2_coal = sm89_w13c_fc2_coalesced_store_enabled()
    w13c_pipe = sm89_w13c_prefill_pipe_enabled()
    rg_warp_only = (
        (not prefill)
        and w12c
        and (int(max_tokens) * int(num_topk) <= 64)
        and (int(num_experts) <= 512)
        and (group_m <= 8)
    )
    if not prefill:
        fc2_bn, fused_reduce = _resolve_decode_fc2_policy(
            max_tokens,
            one_tile=one_tile,
            raw_routes=raw_routes,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
    else:
        fc2_bn = None
        fused_reduce = False
    reserve_sms = sm89_prefill_reserve_sms() if prefill else 0
    ctas_per_sm_prefill = 2 if (use_v3 or use_v4) else 3
    prefill_persist = (
        sm89_prefill_persistent_ctas(sm_count, ctas_per_sm_prefill, reserve_sms)
        if prefill
        else 0
    )

    dtype_name = "bfloat16" if io_dtype == torch.bfloat16 else "float16"
    if not prefill:
        scatter_mode = "route_f32"
    elif raw_routes or deterministic_output:
        scatter_mode = "route_bf16" if dtype_name == "bfloat16" else "route_fp16"
    else:
        scatter_mode = "atomic_f32"

    prefill_fc2_has_cast_args = prefill and (use_v4 or use_v2)
    prefill_fused_cast = (
        prefill_fc2_has_cast_args
        and (scatter_mode == "atomic_f32")
        and sm89_prefill_fused_cast_enabled()
    )

    route_group = {
        (ids_dtype, mapped): _compile_route_group(
            ordinal,
            num_experts,
            group_m,
            ids_dtype == torch.int64,
            mapped,
            wide=rg_wide,
            w12c=w12c,
            warp_only=rg_warp_only,
            w13c=w13c,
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

    fc1 = _compile_fc1(
        ordinal,
        prefill,
        hidden_size,
        intermediate_size,
        num_topk,
        activation,
        swiglu_limit,
        swiglu_clamp_after_silu,
        fast_math,
        mma,
        fc1_k_split,
        one_tile=one_tile,
        warps_override=fc1_warps,
        prefill_v2=prefill_v2,
        prefill_v3=use_v3,
        prefill_v4=use_v4,
        prefill_stages=fc1_stages,
        weight_evict_first=weight_evict_first,
        num_experts=num_experts,
        csf_inline=use_csf_inline,
        stream_k=stream_k,
        stream_k_max_ctas=streamk_max_ctas,
        persistent_max_ctas=prefill_persist,
        prefetch2=decode_prefetch2,
        w12c=w12c,
        w13c_coalesced_epilogue=w13c_fc1_coal,
        w13c_pipe=w13c_pipe,
        nvfp4_k16=eff_nvfp4_k16,
    )
    fc2 = _compile_fc2(
        ordinal,
        prefill,
        hidden_size,
        intermediate_size,
        num_topk,
        mma,
        scatter_mode,
        one_tile=one_tile,
        bn_override=fc2_bn,
        prefill_v2=prefill_v2,
        prefill_v3=use_v3,
        prefill_v4=use_v4,
        prefill_stages=fc2_stages,
        weight_evict_first=weight_evict_first,
        num_experts=num_experts,
        csf_inline=use_csf_inline,
        fused_reduce=fused_reduce,
        fused_cast=prefill_fused_cast,
        output_dtype=dtype_name,
        persistent_max_ctas=prefill_persist,
        prefetch2=decode_prefetch2,
        w12c=w12c,
        w13c_coalesced_store=w13c_fc2_coal,
        w13c_pipe=w13c_pipe,
        nvfp4_k16=eff_nvfp4_k16,
    )
    if not prefill:
        fc2_blocks_h = _Sm89DecodeFc2Kernel(
            hidden=hidden_size,
            intermediate=intermediate_size,
            mma=mma,
            one_tile=one_tile,
            bn_override=fc2_bn,
        ).blocks_h
    elif use_v4:
        fc2_blocks_h = int(hidden_size) // 64
    elif use_v2:
        fc2_blocks_h = int(hidden_size) // 128
    else:
        fc2_blocks_h = 0

    # For shared-capacity decode plans (e.g. max_tokens=128) called dynamically at
    # M=1, M=2, M<=8, M<=16, M<=one_tile_max_m, pre-compile lean multi-bucket fast paths.
    route_group_m8 = None
    rg_m8_max_m = _DECODE_ONE_TILE_MAX_TOKENS
    fc1_split = None
    fc1_split_k = fc1_k_split
    fc1_split_one_tile = one_tile
    fc1_split_max_m = one_tile_max_m
    fc2_m8 = None
    fc2_m8_max_m = _DECODE_ONE_TILE_MAX_TOKENS
    fc2_m8_fused_reduce = fused_reduce
    fc2_m8_blocks_h = fc2_blocks_h
    fc2_mid = None
    fc2_mid_max_m = 0
    fc2_mid_one_tile = one_tile
    fc2_mid_fused_reduce = fused_reduce
    fc2_mid_blocks_h = fc2_blocks_h

    if not prefill and int(max_tokens) > one_tile_max_m:
        small_ks = (
            1
            if stream_k
            else sm89_fc1_k_split(
                one_tile_max_m,
                hidden_size,
                intermediate_size=intermediate_size,
                num_topk=num_topk,
                sm_count=sm_count,
            )
        )
        if one_tile_allowed or small_ks > fc1_k_split or (fc1_warps != fc1_warps_base):
            fc1_split_k = small_ks
            fc1_split_one_tile = one_tile_allowed
            fc1_split_max_m = one_tile_max_m
            fc1_split = _compile_fc1(
                ordinal,
                False,
                hidden_size,
                intermediate_size,
                num_topk,
                activation,
                swiglu_limit,
                swiglu_clamp_after_silu,
                fast_math,
                mma,
                fc1_split_k,
                one_tile=fc1_split_one_tile,
                warps_override=fc1_warps_base,
                weight_evict_first=weight_evict_first,
                num_experts=num_experts,
                csf_inline=use_csf_inline,
                stream_k=stream_k,
                stream_k_max_ctas=streamk_max_ctas,
                prefetch2=decode_prefetch2,
                w12c=w12c,
                w13c_coalesced_epilogue=w13c_fc1_coal,
                nvfp4_k16=eff_nvfp4_k16,
            )
            if fc1_split_one_tile:
                rg_m8_max_m = one_tile_max_m
                rg_m8_warp_only = (
                    w12c
                    and (one_tile_max_m * int(num_topk) <= 64)
                    and (int(num_experts) <= 512)
                )
                route_group_m8 = {
                    (ids_dtype, mapped): _compile_route_group(
                        ordinal,
                        num_experts,
                        _DECODE_GROUP_M_ONE_TILE,
                        ids_dtype == torch.int64,
                        mapped,
                        wide=False,
                        w12c=w12c,
                        warp_only=rg_m8_warp_only,
                        w13c=w13c,
                    )
                    for ids_dtype in (torch.int32, torch.int64)
                    for mapped in (False, True)
                }
                bn_m8, fr_m8 = _resolve_decode_fc2_policy(
                    one_tile_max_m,
                    one_tile=True,
                    raw_routes=raw_routes,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                )
                fc2_m8_max_m = one_tile_max_m
                fc2_m8_fused_reduce = fr_m8
                fc2_m8_blocks_h = _Sm89DecodeFc2Kernel(
                    hidden=hidden_size,
                    intermediate=intermediate_size,
                    mma=mma,
                    one_tile=True,
                    bn_override=bn_m8,
                ).blocks_h
                fc2_m8 = _compile_fc2(
                    ordinal,
                    False,
                    hidden_size,
                    intermediate_size,
                    num_topk,
                    mma,
                    scatter_mode,
                    one_tile=True,
                    bn_override=bn_m8,
                    weight_evict_first=weight_evict_first,
                    num_experts=num_experts,
                    csf_inline=use_csf_inline,
                    fused_reduce=fr_m8,
                    output_dtype=dtype_name,
                    prefetch2=decode_prefetch2,
                    w12c=w12c,
                    w13c_coalesced_store=w13c_fc2_coal,
                    nvfp4_k16=eff_nvfp4_k16,
                )
    elif not prefill and int(max_tokens) > _DECODE_ONE_TILE_MAX_TOKENS:
        # Shared-capacity plan already in one_tile (e.g. max_tokens=128, one_tile_max_m=128):
        # pre-compile 32-thread warp-only RouteGroup + BN=128/fused_reduce FC2 for M<=8,
        # and optional default-warp FC1 for M<16 if B12X_SM89_W13C_FC1_WARPS_LARGE_M is set.
        if (
            w12c
            and (not rg_warp_only)
            and (_DECODE_ONE_TILE_MAX_TOKENS * int(num_topk) <= 64)
            and (int(num_experts) <= 512)
        ):
            rg_m8_max_m = _DECODE_ONE_TILE_MAX_TOKENS
            route_group_m8 = {
                (ids_dtype, mapped): _compile_route_group(
                    ordinal,
                    num_experts,
                    _DECODE_GROUP_M_ONE_TILE,
                    ids_dtype == torch.int64,
                    mapped,
                    wide=False,
                    w12c=w12c,
                    warp_only=True,
                    w13c=w13c,
                )
                for ids_dtype in (torch.int32, torch.int64)
                for mapped in (False, True)
            }
        if fc1_warps != fc1_warps_base:
            fc1_split_k = fc1_k_split
            fc1_split_one_tile = one_tile
            fc1_split_max_m = 15
            fc1_split = _compile_fc1(
                ordinal,
                False,
                hidden_size,
                intermediate_size,
                num_topk,
                activation,
                swiglu_limit,
                swiglu_clamp_after_silu,
                fast_math,
                mma,
                fc1_split_k,
                one_tile=fc1_split_one_tile,
                warps_override=fc1_warps_base,
                weight_evict_first=weight_evict_first,
                num_experts=num_experts,
                csf_inline=use_csf_inline,
                stream_k=stream_k,
                stream_k_max_ctas=streamk_max_ctas,
                prefetch2=decode_prefetch2,
                w12c=w12c,
                w13c_coalesced_epilogue=w13c_fc1_coal,
                nvfp4_k16=eff_nvfp4_k16,
            )
        bn_m8, fr_m8 = _resolve_decode_fc2_policy(
            _DECODE_ONE_TILE_MAX_TOKENS,
            one_tile=one_tile,
            raw_routes=raw_routes,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
        if (bn_m8 != fc2_bn) or (fr_m8 != fused_reduce):
            fc2_m8_max_m = _DECODE_ONE_TILE_MAX_TOKENS
            fc2_m8_fused_reduce = fr_m8
            fc2_m8_blocks_h = _Sm89DecodeFc2Kernel(
                hidden=hidden_size,
                intermediate=intermediate_size,
                mma=mma,
                one_tile=one_tile,
                bn_override=bn_m8,
            ).blocks_h
            fc2_m8 = _compile_fc2(
                ordinal,
                False,
                hidden_size,
                intermediate_size,
                num_topk,
                mma,
                scatter_mode,
                one_tile=one_tile,
                bn_override=bn_m8,
                weight_evict_first=weight_evict_first,
                num_experts=num_experts,
                csf_inline=use_csf_inline,
                fused_reduce=fr_m8,
                output_dtype=dtype_name,
                prefetch2=decode_prefetch2,
                w12c=w12c,
                w13c_coalesced_store=w13c_fc2_coal,
                nvfp4_k16=eff_nvfp4_k16,
            )

    # Optional mid-M FC2 bucket for shared-capacity decode plans where M<=fused_reduce_max_m
    # (e.g. M=16 on a max_tokens=128 plan) uses fused_reduce=True while M=32..128 uses False.
    if not prefill and int(max_tokens) > _DECODE_ONE_TILE_MAX_TOKENS:
        fr_cap = sm89_w13c_fused_reduce_max_m()
        mid_m = min(
            int(max_tokens) - 1,
            fr_cap if (fr_cap > fc2_m8_max_m and fr_cap < int(max_tokens)) else 16,
        )
        if mid_m > fc2_m8_max_m and mid_m < int(max_tokens):
            mid_ot = one_tile_allowed and (mid_m <= one_tile_max_m)
            if mid_ot == one_tile:
                bn_mid, fr_mid = _resolve_decode_fc2_policy(
                    mid_m,
                    one_tile=mid_ot,
                    raw_routes=raw_routes,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                )
                if (bn_mid != fc2_bn) or (fr_mid != fused_reduce):
                    fc2_mid_max_m = mid_m
                    fc2_mid_one_tile = mid_ot
                    fc2_mid_fused_reduce = fr_mid
                    fc2_mid_blocks_h = _Sm89DecodeFc2Kernel(
                        hidden=hidden_size,
                        intermediate=intermediate_size,
                        mma=mma,
                        one_tile=mid_ot,
                        bn_override=bn_mid,
                    ).blocks_h
                    fc2_mid = _compile_fc2(
                        ordinal,
                        False,
                        hidden_size,
                        intermediate_size,
                        num_topk,
                        mma,
                        scatter_mode,
                        one_tile=mid_ot,
                        bn_override=bn_mid,
                        weight_evict_first=weight_evict_first,
                        num_experts=num_experts,
                        csf_inline=use_csf_inline,
                        fused_reduce=fr_mid,
                        output_dtype=dtype_name,
                        prefetch2=decode_prefetch2,
                        w12c=w12c,
                        w13c_coalesced_store=w13c_fc2_coal,
                        nvfp4_k16=eff_nvfp4_k16,
                    )

    fc1_m1 = None
    fc1_m1_k = fc1_split_k
    fc1_m1_one_tile = fc1_split_one_tile
    fc1_m2 = None
    fc1_m2_k = fc1_split_k
    fc1_m2_one_tile = fc1_split_one_tile
    fc1_m2_max_m = 2
    if not prefill and not stream_k and int(max_tokens) > 1:
        base_m8_ks = fc1_split_k if fc1_split is not None else fc1_k_split
        base_m8_ot = fc1_split_one_tile if fc1_split is not None else one_tile
        ks_m1 = sm89_fc1_k_split(
            1,
            hidden_size,
            intermediate_size=intermediate_size,
            num_topk=num_topk,
            sm_count=sm_count,
        )
        if ks_m1 != base_m8_ks:
            fc1_m1_k = ks_m1
            fc1_m1_one_tile = base_m8_ot
            fc1_m1 = _compile_fc1(
                ordinal,
                False,
                hidden_size,
                intermediate_size,
                num_topk,
                activation,
                swiglu_limit,
                swiglu_clamp_after_silu,
                fast_math,
                mma,
                fc1_m1_k,
                one_tile=fc1_m1_one_tile,
                warps_override=fc1_warps_base,
                weight_evict_first=weight_evict_first,
                num_experts=num_experts,
                csf_inline=use_csf_inline,
                stream_k=False,
                stream_k_max_ctas=0,
                prefetch2=decode_prefetch2,
                w12c=w12c,
                w13c_coalesced_epilogue=w13c_fc1_coal,
                nvfp4_k16=eff_nvfp4_k16,
            )
        if int(max_tokens) > 2:
            ks_m2 = sm89_fc1_k_split(
                2,
                hidden_size,
                intermediate_size=intermediate_size,
                num_topk=num_topk,
                sm_count=sm_count,
            )
            ks_m3 = (
                sm89_fc1_k_split(
                    3,
                    hidden_size,
                    intermediate_size=intermediate_size,
                    num_topk=num_topk,
                    sm_count=sm_count,
                )
                if int(max_tokens) > 3
                else ks_m2
            )
            if ks_m2 != base_m8_ks:
                fc1_m2_k = ks_m2
                fc1_m2_one_tile = base_m8_ot
                fc1_m2_max_m = 3 if (int(max_tokens) > 3 and ks_m3 == ks_m2) else 2
                fc1_m2 = (
                    fc1_m1
                    if (fc1_m1 is not None and ks_m2 == fc1_m1_k)
                    else _compile_fc1(
                        ordinal,
                        False,
                        hidden_size,
                        intermediate_size,
                        num_topk,
                        activation,
                        swiglu_limit,
                        swiglu_clamp_after_silu,
                        fast_math,
                        mma,
                        fc1_m2_k,
                        one_tile=fc1_m2_one_tile,
                        warps_override=fc1_warps_base,
                        weight_evict_first=weight_evict_first,
                        num_experts=num_experts,
                        csf_inline=use_csf_inline,
                        stream_k=False,
                        stream_k_max_ctas=0,
                        prefetch2=decode_prefetch2,
                        w12c=w12c,
                        w13c_coalesced_epilogue=w13c_fc1_coal,
                        nvfp4_k16=eff_nvfp4_k16,
                    )
                )

    reduce_or_cast = None
    if not prefill:
        needs_standalone_reduce = (
            (not fused_reduce)
            or (fc2_m8 is not None and not fc2_m8_fused_reduce)
            or (fc2_mid is not None and not fc2_mid_fused_reduce)
        )
        if needs_standalone_reduce:
            reduce_or_cast = _compile_topk_reduce(
                ordinal, hidden_size, num_topk, "float32", dtype_name, raw_routes
            )
    elif raw_routes:
        reduce_or_cast = None
    elif deterministic_output:
        reduce_or_cast = _compile_topk_reduce(
            ordinal, hidden_size, num_topk, dtype_name, dtype_name, False
        )
    elif not prefill_fused_cast:
        reduce_or_cast = _compile_cast_f32_out(ordinal, hidden_size, dtype_name)

    bundle = Sm89W4A8Launches(
        prefill=prefill,
        group_m=group_m,
        mma=mma,
        scatter_mode=scatter_mode,
        output_dtype=dtype_name,
        raw_routes=raw_routes,
        fc1_k_split=fc1_k_split,
        one_tile=one_tile,
        route_group=MappingProxyType(route_group),
        route_group_m8=(
            MappingProxyType(route_group_m8) if route_group_m8 is not None else None
        ),
        quantize=quantize,
        fc1=fc1,
        fc1_split=fc1_split,
        fc1_split_k=fc1_split_k,
        fc1_split_one_tile=fc1_split_one_tile,
        fc2=fc2,
        fc2_m8=fc2_m8,
        reduce_or_cast=reduce_or_cast,
        csf_inline=use_csf_inline,
        stream_k=stream_k,
        streamk_max_ctas=streamk_max_ctas,
        fused_reduce=fused_reduce,
        fc2_blocks_h=fc2_blocks_h,
        prefill_v3=use_v3,
        prefill_v4=use_v4,
        prefill_fused_cast=prefill_fused_cast,
        prefill_fc2_has_cast_args=prefill_fc2_has_cast_args,
        fc1_m1=fc1_m1,
        fc1_m1_k=fc1_m1_k,
        fc1_m1_one_tile=fc1_m1_one_tile,
        fc1_m2=fc1_m2,
        fc1_m2_k=fc1_m2_k,
        fc1_m2_one_tile=fc1_m2_one_tile,
        fc1_m2_max_m=fc1_m2_max_m,
        w12c=w12c,
        w13c=w13c,
        one_tile_max_m=one_tile_max_m,
        fc1_split_max_m=fc1_split_max_m,
        rg_m8_max_m=rg_m8_max_m,
        fc2_m8_max_m=fc2_m8_max_m,
        fc2_m8_fused_reduce=fc2_m8_fused_reduce,
        fc2_m8_blocks_h=fc2_m8_blocks_h,
        fc2_mid=fc2_mid,
        fc2_mid_max_m=fc2_mid_max_m,
        fc2_mid_one_tile=fc2_mid_one_tile,
        fc2_mid_fused_reduce=fc2_mid_fused_reduce,
        fc2_mid_blocks_h=fc2_mid_blocks_h,
    )
    programs = [*route_group.values(), fc1, fc2]
    if route_group_m8 is not None:
        programs.extend(route_group_m8.values())
    if fc1_split is not None:
        programs.append(fc1_split)
    if fc1_m1 is not None:
        programs.append(fc1_m1)
    if fc1_m2 is not None and fc1_m2 is not fc1_m1:
        programs.append(fc1_m2)
    if fc2_m8 is not None:
        programs.append(fc2_m8)
    if fc2_mid is not None:
        programs.append(fc2_mid)
    if quantize is not None:
        programs.append(quantize)
    if reduce_or_cast is not None:
        programs.append(reduce_or_cast)
    return attach_programs(bundle, *programs)


def launch_sm89_w4a8_moe(
    *,
    launches: Sm89W4A8Launches,
    scratch: torch.Tensor,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    route_expert_map: torch.Tensor | None = None,
    prequant_a_values: torch.Tensor | None = None,
    prequant_a_scales: torch.Tensor | None = None,
    a_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute prepared SM89 W4A8 MXFP4 MoE over caller-owned scratch."""
    m = int(a.shape[0])
    num_topk = int(topk_ids.shape[1])
    routes = m * num_topk
    h = int(hidden_size)
    i = int(intermediate_size)
    if m == 0:
        return output

    stream = current_cuda_stream()
    arena = scratch.view(torch.uint8).reshape(-1)
    off = 0

    def take_slice(nbytes: int, align: int = _ALIGN) -> torch.Tensor:
        nonlocal off
        off = _align_up(off, align)
        sl = arena[off : off + nbytes]
        off += nbytes
        return sl

    def take(nbytes: int, align: int = _ALIGN) -> int:
        return take_slice(nbytes, align).data_ptr()

    # 1. Input MXFP8 activation (prequantized or on-the-fly linear row quant).
    if prequant_a_values is not None and prequant_a_scales is not None:
        x_ptr = prequant_a_values.data_ptr()
        xs_ptr = prequant_a_scales.data_ptr()
    elif a_scales is not None:
        x_ptr = a.data_ptr()
        xs_ptr = a_scales.data_ptr()
    else:
        x_buf = take_slice(m * h)
        xs_buf = take_slice(m * (h // 32))
        dummy_mma_buf = take_slice(max(512, ((h // 32 + 3) // 4) * 512))
        if launches.quantize is None:
            raise RuntimeError("SM89 W4A8 MoE requires a prepared MXFP8 input quantizer")
        launches.quantize(a, x_buf, xs_buf, dummy_mma_buf)
        x_ptr = x_buf.data_ptr()
        xs_ptr = xs_buf.data_ptr()

    # 2. Select decode small-M multi-bucket fast path (M==1, M<=fc1_m2_max_m, M<=fc1_split_max_m).
    use_m1_fast = (
        not launches.prefill and launches.fc1_m1 is not None and m <= 1
    )
    use_m2_fast = (
        not launches.prefill
        and (not use_m1_fast)
        and launches.fc1_m2 is not None
        and m <= launches.fc1_m2_max_m
    )
    use_small_m_fast = (
        not launches.prefill
        and (not use_m1_fast)
        and (not use_m2_fast)
        and launches.fc1_split is not None
        and m <= launches.fc1_split_max_m
    )
    if use_m1_fast:
        fc1_decode_prog = launches.fc1_m1
        eff_one_tile = launches.fc1_m1_one_tile
        eff_fc1_ks = launches.fc1_m1_k
    elif use_m2_fast:
        fc1_decode_prog = launches.fc1_m2
        eff_one_tile = launches.fc1_m2_one_tile
        eff_fc1_ks = launches.fc1_m2_k
    elif use_small_m_fast:
        fc1_decode_prog = launches.fc1_split
        eff_one_tile = launches.fc1_split_one_tile
        eff_fc1_ks = launches.fc1_split_k
    else:
        fc1_decode_prog = launches.fc1
        eff_one_tile = launches.one_tile
        eff_fc1_ks = launches.fc1_k_split
    eff_group_m = (
        _DECODE_GROUP_M_ONE_TILE
        if (not launches.prefill and eff_one_tile)
        else launches.group_m
    )
    use_m8_rg = (
        not launches.prefill
        and eff_one_tile
        and launches.route_group_m8 is not None
        and ((not launches.one_tile) or (m <= launches.rg_m8_max_m))
    )
    if not launches.prefill:
        if (
            launches.fc2_m8 is not None
            and eff_one_tile
            and ((not launches.one_tile) or (m <= launches.fc2_m8_max_m))
        ):
            fc2_decode_prog = launches.fc2_m8
            eff_fused_reduce = launches.fc2_m8_fused_reduce
            eff_fc2_blocks_h = launches.fc2_m8_blocks_h
        elif (
            launches.fc2_mid is not None
            and m <= launches.fc2_mid_max_m
            and eff_one_tile == launches.fc2_mid_one_tile
        ):
            fc2_decode_prog = launches.fc2_mid
            eff_fused_reduce = launches.fc2_mid_fused_reduce
            eff_fc2_blocks_h = launches.fc2_mid_blocks_h
        else:
            fc2_decode_prog = launches.fc2
            eff_fused_reduce = launches.fused_reduce
            eff_fc2_blocks_h = launches.fc2_blocks_h
    else:
        fc2_decode_prog = launches.fc2
        eff_fused_reduce = False
        eff_fc2_blocks_h = launches.fc2_blocks_h

    # 3. Scratch layout for intermediate, route grouping, FC1 split/Stream-K,
    #    aux flags (FC2 fused-reduce/cast counters or persistent prefill tile counters),
    #    and FC2 partials.
    int_fp8_ptr = take(routes * i)
    int_scale_ptr = take(routes * _align_up(i // 32, 4))
    max_g = sm89_max_groups(m, num_topk, num_experts, eff_group_m)
    aligned_meta = (not launches.prefill) and launches.w12c and eff_group_m <= 16
    meta_cols = _sm89_meta_cols(eff_group_m, aligned_meta)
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
        if launches.stream_k:
            num_fc1_pairs = max_g * (i // 32)
            per_split_bytes = 2048 if eff_one_tile else 4096
            fc1_split_scratch_ptr = take(
                2 * launches.streamk_max_ctas * per_split_bytes
            )
            fc1_split_flags_ptr = take(num_fc1_pairs * 4)
            num_fc1_flags = num_fc1_pairs
        elif eff_fc1_ks > 1:
            num_fc1_pairs = max_g * (i // 32)
            per_split_bytes = 2048 if eff_one_tile else 4096
            fc1_split_scratch_ptr = take(
                num_fc1_pairs * eff_fc1_ks * per_split_bytes
            )
            fc1_split_flags_ptr = take(num_fc1_pairs * 4)
            num_fc1_flags = num_fc1_pairs
        if eff_fused_reduce:
            num_aux_flags = max(1, int(eff_fc2_blocks_h))
            aux_flags_ptr = take(num_aux_flags * 4)
    else:
        num_aux_flags = 2 + (
            int(launches.fc2_blocks_h) if launches.prefill_fused_cast else 0
        )
        aux_flags_ptr = take(max(16, num_aux_flags * 4))
        if launches.raw_routes:
            output.zero_()
            fc2_out_ptr = output.data_ptr()
            fc2_out_type = _cute_out_type(launches.output_dtype)
        elif launches.scatter_mode in ("route_bf16", "route_fp16"):
            fc2_out_ptr = take(routes * h * 2)
            fc2_out_type = _cute_out_type(launches.output_dtype)
        else:
            # Prefill atomic FP32 accumulation into compact [M, H] scratch buffer.
            accum_off = _align_up(off, _ALIGN)
            accum_bytes = m * h * 4
            arena.narrow(0, accum_off, accum_bytes).zero_()
            fc2_out_ptr = take(accum_bytes)
            fc2_out_type = Float32

    if off > arena.numel():
        raise RuntimeError(
            f"SM89 W4A8 scratch overflow: needed {off} bytes, got {arena.numel()}"
        )

    # 4. Route grouping (clears FC1 split/Stream-K flags + aux flags in-band).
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
    rg_table = launches.route_group_m8 if use_m8_rg else launches.route_group
    rg_table[(flat_ids.dtype, has_map)](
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

    # 5. FC1 + activation + MXFP8 intermediate requant.
    if launches.prefill:
        launches.fc1(
            make_ptr(Uint8, x_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, xs_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w13_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint32, aux_flags_ptr, cute.AddressSpace.gmem, assumed_align=4),
            Int32(max_g),
            stream,
        )
    else:
        fc1_decode_prog(
            make_ptr(Uint8, x_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, xs_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w13_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                Float32,
                fc1_split_scratch_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Uint32, fc1_split_flags_ptr, cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(max_g),
            stream,
        )

    # 6. FC2 (with fused deterministic TopKReduce on decode or fused cast on prefill).
    if launches.prefill:
        if launches.prefill_fc2_has_cast_args:
            final_out_type = _cute_out_type(launches.output_dtype)
            launches.fc2(
                make_ptr(Uint8, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, w2_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, alpha2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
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
                make_ptr(Uint32, aux_flags_ptr + 4, cute.AddressSpace.gmem, assumed_align=4),
                Int32(max_g),
                Int32(m),
                stream,
            )
        else:
            launches.fc2(
                make_ptr(Uint8, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, w2_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Float32, alpha2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(
                    Float32, flat_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(fc2_out_type, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
                make_ptr(Uint32, aux_flags_ptr + 4, cute.AddressSpace.gmem, assumed_align=4),
                Int32(max_g),
                stream,
            )
    else:
        final_out_type = _cute_out_type(launches.output_dtype)
        fc2_decode_prog(
            make_ptr(Uint8, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, w2_scales.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, alpha2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, int_fp8_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int_scale_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Float32, flat_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Int32, valid_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                final_out_type,
                output.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(Uint32, aux_flags_ptr, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, meta_ptr, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, active_ptr, cute.AddressSpace.gmem, assumed_align=4),
            Int32(max_g),
            Int32(m),
            stream,
        )

    # 7. Top-k reduction / FP32->BF16 cast (skipped on decode when eff_fused_reduce=True).
    if launches.reduce_or_cast is not None and (
        launches.prefill or (not eff_fused_reduce)
    ):
        out_type = _cute_out_type(launches.output_dtype)
        if launches.prefill and launches.scatter_mode == "atomic_f32":
            launches.reduce_or_cast(
                make_ptr(Float32, fc2_out_ptr, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    out_type, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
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
                    out_type, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int32(m),
                stream,
            )
    return output


__all__ = [
    "SM89_DECODE_FC2_BN_ENV",
    "SM89_DECODE_FUSED_REDUCE_ENV",
    "SM89_DECODE_MMA_ENV",
    "SM89_NVFP4_DECODE_MMA_ENV",
    "SM89_NVFP4_PREFILL_MMA_ENV",
    "SM89_DECODE_ONE_TILE_ENV",
    "SM89_DECODE_PREFETCH2_ENV",
    "SM89_DECODE_STREAMK_CTAS_PER_SM_ENV",
    "SM89_DECODE_STREAMK_ENV",
    "SM89_FC1_KSPLIT_ENV",
    "SM89_FC1_WARPS_ENV",
    "SM89_MOE_CSF_INLINE_ENV",
    "SM89_MOE_W12C_ENV",
    "SM89_MOE_WEIGHT_EVICT_FIRST_ENV",
    "SM89_PREFILL_FUSED_CAST_ENV",
    "SM89_PREFILL_MMA_ENV",
    "SM89_PREFILL_RESERVE_SMS_ENV",
    "SM89_PREFILL_STAGES_ENV",
    "SM89_PREFILL_THRESHOLD_ENV",
    "SM89_PREFILL_V2_ENV",
    "SM89_PREFILL_V3_ENV",
    "SM89_PREFILL_V4_ENV",
    "SM89_ROUTE_GROUP_WIDE_ENV",
    "SM89_W13C_FC1_COALESCED_EPILOGUE_ENV",
    "SM89_W13C_FC1_WARPS_LARGE_M_ENV",
    "SM89_W13C_FC2_BN256_MIN_M_ENV",
    "SM89_W13C_FC2_COALESCED_STORE_ENV",
    "SM89_W13C_FUSED_REDUCE_MAX_M_ENV",
    "SM89_W13C_MOE_ENV",
    "SM89_W13C_ONE_TILE_MAX_M_ENV",
    "SM89_W13C_PREFILL_PIPE_ENV",
    "Sm89W4A8Launches",
    "compile_sm89_w4a8_moe",
    "launch_sm89_w4a8_moe",
    "sm89_csf_inline_enabled",
    "sm89_decode_fc2_bn_override",
    "sm89_decode_fused_reduce_enabled",
    "sm89_decode_mma_mode",
    "sm89_nvfp4_decode_mma_mode",
    "sm89_decode_one_tile_enabled",
    "sm89_decode_prefetch2_enabled",
    "sm89_decode_streamk_ctas_per_sm",
    "sm89_decode_streamk_enabled",
    "sm89_fc1_k_split",
    "sm89_fc1_warps_override",
    "sm89_max_groups",
    "sm89_moe_w12c_enabled",
    "sm89_prefill_fused_cast_enabled",
    "sm89_prefill_mma_mode",
    "sm89_prefill_persistent_ctas",
    "sm89_prefill_reserve_sms",
    "sm89_prefill_stages_override",
    "sm89_prefill_threshold",
    "sm89_prefill_v2_enabled",
    "sm89_prefill_v3_enabled",
    "sm89_prefill_v4_enabled",
    "sm89_route_group_wide_enabled",
    "sm89_use_prefill",
    "sm89_w13c_fc1_coalesced_epilogue_enabled",
    "sm89_w13c_fc1_warps_large_m",
    "sm89_w13c_fc2_bn256_min_m",
    "sm89_w13c_fc2_coalesced_store_enabled",
    "sm89_w13c_fused_reduce_max_m",
    "sm89_w13c_moe_enabled",
    "sm89_w13c_one_tile_max_m",
    "sm89_w13c_prefill_pipe_enabled",
    "sm89_w4a8_scratch_nbytes",
    "sm89_weight_evict_first_enabled",
]
