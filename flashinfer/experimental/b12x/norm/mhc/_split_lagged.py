"""SM120 cluster-parallel split-lagged mHC kernels for decode, verify, draft, and prefill (M <= 4096).

In lagged hyperconnections, the branch input ``y = RMSNorm(contract(pre_mix, residual_out))``
depends only on ``residual_out`` and ``pre_mix`` — not on ``fn @ residual_out`` or the
Sinkhorn projection (``pre_out, post_out, comb_out``), which are not consumed until after
the sublayer's tensor-parallel AllReduce.

Splitting mHC into two stages separates the critical path from the coefficient projection:
1. ``ClusterMhcPostYNorm`` (main stream): SM120 cluster-parallel (or single-CTA for wide
   batches) post-update, lagged contraction, and RMSNorm, with optional bit-exact MXFP8
   quantization matching ``quantize_mxfp8_rows_cute``.
2. ``ReadOnlyFnPartialM8`` (M <= 8) or ``ReadOnlyFnPartial`` (9 <= M <= 4096) followed by
   ``_SplitFinalize`` (auxiliary stream): reads the finalized residual stream and computes
   ``fn @ residual_out`` plus Sinkhorn normalization concurrently with the sublayer's
   tensor-parallel AllReduce.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    attach_programs,
    compile_only_launches_enabled,
    planning,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.mxfp8_scale import fill_scale_mma_mtail_127
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits
from b12x._lib.intrinsics.sync import st_release_gpu_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    _active_green_ctx_sm_count,
    _default_cuda_ordinal,
    active_sm_count_limit,
    clamp_sm_count,
    _offline_compile_active,
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    get_active_sm_count,
    record_min_compute_sms,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    add_bf16x2,
    canonical_bf16x2,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    plain_graph_epoch_arrive,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)
from b12x.comm.pcie._oneshot_cute import (
    _LAMPORT_GRAPH_ARRIVED_OFFSET,
    _LAMPORT_GRAPH_EPOCH_OFFSET,
    _MAX_RANKS,
)

from ._alias import overlaps
from ._fused_tf32 import _pack_bf16_pair
from ._kernels import (
    _contract_four,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_column4_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
)

from b12x._lib.intrinsics.atomics import atomic_add_global_i32
from b12x._lib.intrinsics.math import div_rn_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    ld_global_nc_f32,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.sync import (
    spin_wait_global_ge_i32,
    st_global_release_i32,
    threadfence,
)
from b12x._lib.sm80_pipeline import target_arch_major_minor
from b12x.comm.pcie._cute_intrinsics import (
    spin_until_changed_acquire_gpu,
    st_global_f32,
)
from b12x.comm.pcie._oneshot_cute import (
    _HIER4X2_LANE,
    _HIER4X2_PARTNER,
    _HIER4X2_SOCKET_RANKS,
    _i7_encode_scale_u32,
    _pack_i7x4_with_sc3,
    _unpack_i7x4,
)
from ._kernels import _bf16x2_to_f32x2, _ld_global_evict_first_v4_u32

HIER4X2_AR_MHC_MAX_TOKENS = 64
_HIER4X2_FUSED_REGCACHE_MAX_ITERS = 5

SPLIT_LAGGED_MAX_TOKENS = 4096
SPLIT_LAGGED_FUSED_MAX_TOKENS = 8
MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18 = True
MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE = True
SPLIT_LAGGED_HIDDEN_SIZES = (4096, 5120, 7168)
CLUSTER_AR_MHC_MAX_TOKENS = 4096
_CLUSTER_AR_MHC_MAX_ROW_BLOCKS = 128
CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS = 1
_CLUSTER_AR_MHC_CLUSTER4_MAX_TOKENS = 4
_MAX_CLUSTER_ALLREDUCE_SIZE = 4
CLUSTER_AR_MHC_WORLD_SIZES = (2, 3, 4, 6, 8)
CLUSTER_AR_MHC_CLUSTER_SIZES = (1, 2, 4, 8)
_CLUSTER_AR_MHC_TRANSPORTS = ("oneshot", "rsag")
_CLUSTER_AR_POST_Y_NORM_SPEC_VERSION = 10
_PARTIAL_STRIDE = 32


def _cluster_ar_context_key(ordinal, hidden, *_args, **kwargs):
    # Discovery closures and worker objects cannot be admitted on a live device.
    # Re-enter the factory on the launch device even without planning eviction.
    offline = _offline_compile_active()
    return (
        _is_sm89_device(int(ordinal)),
        planning(),
        offline,
        target_arch_major_minor() if offline else None,
    )


def _is_sm89_device(ordinal: int) -> bool:
    if _offline_compile_active() or not torch.cuda.is_available():
        # Offline lowering chooses a target, not a physical launch device.
        capability = target_arch_major_minor()
        if _offline_compile_active() or os.environ.get("CUTE_DSL_ARCH"):
            if capability not in ((8, 9), (12, 0), (12, 1)):
                raise ValueError("split-lagged mHC requires SM89, SM120 or SM121")
        return capability == (8, 9)
    capability = torch.cuda.get_device_capability(ordinal)
    if capability not in ((8, 9), (12, 0), (12, 1)):
        raise ValueError("split-lagged mHC requires SM89, SM120 or SM121")
    return capability == (8, 9)


def _cluster_ar_row_blocks(tokens: int) -> int:
    return min(int(tokens), _CLUSTER_AR_MHC_MAX_ROW_BLOCKS)


def cluster_allreduce_cluster_size(tokens: int) -> int:
    """Return the SM120 CTA-per-row cluster size for ``ClusterMhcAllReducePostYNorm``.

    On SM120 PCIe links, a 4-CTA cluster minimizes tiny-batch latency (``M <= 4``),
    while single-CTA-per-row (``cluster_size=1``) eliminates hardware DSM cluster
    barriers and keeps every warp full-width (32 lanes = 512B coalesced PCIe TLP
    bursts) for ``M >= 5``.
    """
    return (
        _MAX_CLUSTER_ALLREDUCE_SIZE
        if int(tokens) <= _CLUSTER_AR_MHC_CLUSTER4_MAX_TOKENS
        else 1
    )


def _is_legal_cluster_allreduce_size(packs: int, cluster_size: int) -> bool:
    cs = int(cluster_size)
    if cs not in CLUSTER_AR_MHC_CLUSTER_SIZES or packs % cs != 0:
        return False
    packs_per_cta = packs // cs
    if packs_per_cta % 4 != 0:
        return False
    threads = ((packs_per_cta + 31) // 32) * 32
    return threads <= 1024


def _device_sm_count(device_or_ordinal: torch.device | int | None) -> int | None:
    if device_or_ordinal is None:
        return None
    if isinstance(device_or_ordinal, torch.device) and device_or_ordinal.type != "cuda":
        return None
    try:
        sm_count = int(
            torch.cuda.get_device_properties(device_or_ordinal).multi_processor_count
        )
    except Exception:
        return None
    return sm_count if sm_count > 0 else None


def _stream_green_ctx_sm_count(
    device_or_ordinal: torch.device | int | None,
    stream: object | None = None,
) -> int | None:
    """Return the SM count of the active CUDA Green Context for ``stream`` or context, if any."""
    if device_or_ordinal is None:
        return None
    if isinstance(device_or_ordinal, torch.device):
        if device_or_ordinal.type != "cuda":
            return None
        ordinal = (
            int(device_or_ordinal.index)
            if device_or_ordinal.index is not None
            else (
                int(torch.cuda.current_device()) if torch.cuda.is_available() else None
            )
        )
    elif isinstance(device_or_ordinal, int) and not isinstance(device_or_ordinal, bool):
        ordinal = int(device_or_ordinal) if device_or_ordinal >= 0 else None
    else:
        return None
    if ordinal is None:
        return None
    return _active_green_ctx_sm_count(ordinal, stream=stream)


def _available_sm_count(
    device_or_ordinal: torch.device | int | None,
    *,
    stream: object | None = None,
    available_sms: int | None = None,
) -> int | None:
    """Return the runtime SM count available to launches on ``device_or_ordinal``.

    Prefers an explicit ``available_sms`` bound, then the CUDA Green Context SM
    resource attached to ``stream`` (or the active context on ``device_or_ordinal``),
    falling back to the physical device SM count.
    """
    if available_sms is not None:
        return int(available_sms)
    if device_or_ordinal is None or (
        isinstance(device_or_ordinal, torch.device) and device_or_ordinal.type != "cuda"
    ):
        return None
    green_sms = _stream_green_ctx_sm_count(device_or_ordinal, stream=stream)
    resolved = (
        green_sms if green_sms is not None else _device_sm_count(device_or_ordinal)
    )
    if resolved is None:
        return None
    return clamp_sm_count(device_or_ordinal, resolved, query_green_ctx=False)


def _safe_cluster_allreduce_size(
    tokens: int,
    requested_cs: int,
    sm_count: int | None,
    *,
    hidden: int = 5120,
) -> int:
    """Resolve a rank-uniform cluster size capped by ``cluster_allreduce_cluster_size`` and validate SM co-residency.

    Clamping depends solely on ``tokens`` and ``hidden`` (never on local ``sm_count``),
    so every rank in a collective group selects the identical ``cluster_size`` and
    RSAG pack ownership even on heterogeneous SM counts, then fails closed if the
    agreed grid exceeds local SM capacity.
    """
    tokens_i = int(tokens)
    cs = int(requested_cs)
    if cs < 1:
        raise ValueError(f"cluster_size must be >= 1, got {cs}")
    packs = int(hidden) // 8
    if not _is_legal_cluster_allreduce_size(packs, cs):
        raise ValueError(
            f"cluster_size={cs} is not legal for hidden={hidden} (packs={packs}); "
            f"expected one of {CLUSTER_AR_MHC_CLUSTER_SIZES}"
        )
    if tokens_i <= 0:
        return cs
    cap = cluster_allreduce_cluster_size(tokens_i)
    if cs > cap:
        if _is_legal_cluster_allreduce_size(packs, cap):
            cs = cap
        elif _is_legal_cluster_allreduce_size(packs, 1):
            cs = 1
        else:
            raise ValueError(
                f"no legal cluster_size <= {cap} fits hidden={hidden} at tokens={tokens_i}"
            )
    if sm_count is not None:
        sm_count_i = int(sm_count)
        row_blocks = _cluster_ar_row_blocks(tokens_i)
        if row_blocks * cs > sm_count_i:
            raise ValueError(
                f"ClusterMhcAllReducePostYNorm requires row_blocks * cluster_size "
                f"({row_blocks} * {cs} = {row_blocks * cs}) <= available SM count "
                f"({sm_count_i}) for full-grid Lamport co-residency"
            )
    return cs


def cluster_allreduce_transport(tokens: int, world_size: int) -> str:
    """Return the Lamport PCIe transport for ``ClusterMhcAllReducePostYNorm``.

    For TP2 (where 1-hop and 2-hop move identical byte volume) or single-token
    batches (``tokens <= 1``), 1-hop ``"oneshot"`` minimizes round-trip latency.
    For multi-token batches (``2 <= tokens <= 4096``) with ``world_size >= 3``,
    2-hop Lamport reduce-scatter + all-gather (``"rsag"``) halves per-rank PCIe
    TX traffic on TP4 (1.5x vs 3.0x payload) while keeping the entire AllReduce +
    mHC + RMSNorm + MXFP8 sequence fused in a single kernel launch.
    """
    if int(world_size) <= 2 or int(tokens) <= CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS:
        return "oneshot"
    return "rsag"


_DEFAULT_MHC_POST_YNORM_CLUSTER8_MAX_M = 16
_DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M = 41
_DEFAULT_MHC_POST_YNORM_CLUSTER2_MAX_M = 64
_SPLIT_LAGGED_CLUSTER_REF_SMS = 188
_SPLIT_LAGGED_CLUSTER_MAX_HEADROOM = 24
_DEFAULT_MHC_RO_M8_K_STEPS = 2
_DEFAULT_MHC_RO_K_STEPS = 2


def mhc_posty_early_pdl_enabled() -> bool:
    """Return True when ``ClusterMhcPostYNorm`` hoists dependent release and overlaps tail cluster arrive."""
    return True


def _parse_optional_nonneg_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"invalid {name} integer value: {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{name} must be non-negative, got {val}")
    return val


def _post_ynorm_cluster_env_overrides() -> tuple[int | None, int | None]:
    """Parse optional ``B12X_MHC_POST_YNORM_CLUSTER{4,2}_MAX_M`` environment overrides."""
    return (
        _parse_optional_nonneg_int_env("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M"),
        _parse_optional_nonneg_int_env("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M"),
    )


def _resolve_active_sm_count(
    sm_count: int | None = None,
    *,
    device: torch.device | int | str | None = None,
) -> int | None:
    """Resolve active SM count from explicit ``sm_count``, ``device``, initialized/offline CUDA ordinal, or process cap."""
    if sm_count is not None:
        if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
            raise ValueError(f"sm_count must be a positive integer, got {sm_count!r}")
        return int(sm_count)
    if device is not None:
        normalized = torch.device(device) if isinstance(device, str) else device
        resolved = _available_sm_count(normalized)
        return resolved if resolved is not None else active_sm_count_limit(normalized)
    ordinal = _default_cuda_ordinal()
    if ordinal is not None:
        resolved = _available_sm_count(ordinal)
        if resolved is not None:
            return resolved
    return active_sm_count_limit(None)


def _split_lagged_cluster_sm_budget(sm_count: int) -> int:
    """Return CTA budget for ``ClusterMhcPostYNorm`` reserving proportional headroom up to 24 SMs."""
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        raise ValueError(f"sm_count must be a positive integer, got {sm_count!r}")
    sm_i = int(sm_count)
    headroom = min(
        _SPLIT_LAGGED_CLUSTER_MAX_HEADROOM,
        (sm_i * _SPLIT_LAGGED_CLUSTER_MAX_HEADROOM) // _SPLIT_LAGGED_CLUSTER_REF_SMS,
    )
    return max(0, sm_i - headroom)


def _split_lagged_cluster_thresholds(
    sm_count: int | None = None,
    *,
    cluster4_max_m_override: int | None = None,
    cluster2_max_m_override: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(cluster8_max_m, cluster4_max_m, cluster2_max_m)`` scaled to ``sm_count``."""
    if sm_count is None:
        c8 = _DEFAULT_MHC_POST_YNORM_CLUSTER8_MAX_M
        c4 = _DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M
        c2 = _DEFAULT_MHC_POST_YNORM_CLUSTER2_MAX_M
    else:
        budget = _split_lagged_cluster_sm_budget(sm_count)
        c8 = min(_DEFAULT_MHC_POST_YNORM_CLUSTER8_MAX_M, budget // 8)
        c4 = min(_DEFAULT_MHC_POST_YNORM_CLUSTER4_MAX_M, budget // 4)
        c2 = min(_DEFAULT_MHC_POST_YNORM_CLUSTER2_MAX_M, budget // 2)
    if cluster4_max_m_override is not None:
        c4 = int(cluster4_max_m_override)
    if cluster2_max_m_override is not None:
        c2 = int(cluster2_max_m_override)
    return (c8, c4, c2)


def mhc_post_ynorm_cluster4_max_m(sm_count: int | None = None) -> int:
    """Return max tokens using 4-CTA DSM cluster for ``ClusterMhcPostYNorm``.

    Explicit ``B12X_MHC_POST_YNORM_CLUSTER4_MAX_M`` overrides the SM-derived
    default. Without an override, resolves ``sm_count`` (or the active SM count
    / process cap when omitted), returning ``41`` when ``>= 188`` or when no
    CUDA device or SM cap is active and scaling as ``(sm_count - headroom) // 4``
    on smaller GPUs and Green Context partitions.
    """
    override = _parse_optional_nonneg_int_env("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M")
    if override is not None:
        return override
    return _split_lagged_cluster_thresholds(_resolve_active_sm_count(sm_count))[1]


def mhc_post_ynorm_cluster2_max_m(sm_count: int | None = None) -> int:
    """Return max tokens using 2-CTA DSM cluster for ``ClusterMhcPostYNorm``.

    Explicit ``B12X_MHC_POST_YNORM_CLUSTER2_MAX_M`` overrides the SM-derived
    default. Without an override, resolves ``sm_count`` (or the active SM count
    / process cap when omitted), returning ``64`` when ``>= 188`` or when no
    CUDA device or SM cap is active and scaling as ``(sm_count - headroom) // 2``
    on smaller GPUs and Green Context partitions.
    """
    override = _parse_optional_nonneg_int_env("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M")
    if override is not None:
        return override
    return _split_lagged_cluster_thresholds(_resolve_active_sm_count(sm_count))[2]


def mhc_ro_m8_k_steps(hidden: int, *, k_steps: int | None = None) -> int:
    """Return K-slices per CTA for ``ReadOnlyFnPartialM8`` on >=128-SM GPUs.

    Defaults to ``2`` (``80`` CTAs at ``hidden=5120`` vs ``160`` at ``k_steps=1``).
    Explicitly configured values must be positive integers that evenly divide
    ``hidden // 32`` with a multiple-of-8 partial count for ``_SplitFinalize``.
    """
    base_splits = int(hidden) // 32
    if k_steps is not None:
        req = int(k_steps)
        if req < 1 or base_splits % req != 0 or (base_splits // req) % 8 != 0:
            raise ValueError(
                f"m8_k_steps={req} is invalid for hidden={hidden} "
                f"(must divide {base_splits} with multiple-of-8 partial count)"
            )
        return req
    raw = os.environ.get("B12X_MHC_RO_M8_K_STEPS")
    if raw is None or not raw.strip():
        req = _DEFAULT_MHC_RO_M8_K_STEPS
        if base_splits % req == 0 and (base_splits // req) % 8 == 0:
            return req
        return 1
    try:
        req = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"invalid B12X_MHC_RO_M8_K_STEPS integer value: {raw!r}"
        ) from exc
    if req < 1 or base_splits % req != 0 or (base_splits // req) % 8 != 0:
        raise ValueError(
            f"B12X_MHC_RO_M8_K_STEPS={req} is invalid for hidden={hidden} "
            f"(must divide {base_splits} with multiple-of-8 partial count)"
        )
    return req


def mhc_ro_k_steps(hidden: int, *, k_steps: int | None = None) -> int:
    """Return K-slices per CTA for ``ReadOnlyFnPartial`` (M > 8) on >=128-SM GPUs.

    Defaults to ``2`` (halving grid ``320 -> 160`` CTAs at ``M=47, hidden=5120``
    into 1 wave, halving partials scratch, and halving ``_SplitFinalize`` splits
    ``160 -> 80``). Falls back to ``1`` if the default does not evenly divide
    ``hidden // 32``.
    """
    base_splits = int(hidden) // 32
    req = _DEFAULT_MHC_RO_K_STEPS if k_steps is None else int(k_steps)
    if req >= 1 and base_splits % req == 0:
        return req
    if k_steps is not None:
        raise ValueError(f"ro_k_steps={req} must be a positive divisor of {base_splits}")
    return 1


def _select_split_lagged_cluster_size(
    tokens: int,
    *,
    cluster8_max_m: int = _DEFAULT_MHC_POST_YNORM_CLUSTER8_MAX_M,
    cluster4_max_m: int,
    cluster2_max_m: int,
) -> int:
    tokens = int(tokens)
    if tokens <= cluster8_max_m:
        return 8
    if tokens <= cluster4_max_m:
        return 4
    if tokens <= cluster2_max_m:
        return 2
    return 1


def split_lagged_cluster_size(
    tokens: int,
    sm_count: int | None = None,
    *,
    device: torch.device | int | str | None = None,
) -> int:
    """Return the CTA-per-row cluster size for ``ClusterMhcPostYNorm``.

    Derives the 8/4/2-CTA DSM cluster thresholds from the active SM count (or
    explicit ``sm_count`` / ``device``) with proportional headroom capped at 24
    SMs, avoiding multi-wave DSM cluster oversubscription on smaller GPUs and
    Green Context partitions while preserving the 188-SM thresholds
    (``<=16 -> 8``, ``17..41 -> 4``, ``42..64 -> 2``, ``>64 -> 1``) when
    ``sm_count >= 188`` or when no CUDA device or SM cap is active. Explicit
    ``B12X_MHC_POST_YNORM_CLUSTER4_MAX_M`` and
    ``B12X_MHC_POST_YNORM_CLUSTER2_MAX_M`` overrides take precedence when set.
    """
    resolved_sms = _resolve_active_sm_count(sm_count, device=device)
    c4_override, c2_override = _post_ynorm_cluster_env_overrides()
    c8_max, c4_max, c2_max = _split_lagged_cluster_thresholds(
        resolved_sms,
        cluster4_max_m_override=c4_override,
        cluster2_max_m_override=c2_override,
    )
    return _select_split_lagged_cluster_size(
        tokens,
        cluster8_max_m=c8_max,
        cluster4_max_m=c4_max,
        cluster2_max_m=c2_max,
    )


def supports_split_lagged(
    device: torch.device,
    max_tokens: int,
    hidden_size: int,
    norm_dtype: torch.dtype,
) -> bool:
    """Return True when split-lagged mHC is supported for this geometry."""
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) not in ((8, 9), (12, 0), (12, 1)):
        return False
    return (
        1 <= int(max_tokens) <= SPLIT_LAGGED_MAX_TOKENS
        and int(hidden_size) in SPLIT_LAGGED_HIDDEN_SIZES
        and norm_dtype in (torch.bfloat16, torch.float32)
    )


def _sm89_adaptive_projection() -> bool:
    if os.environ.get("B12X_MHC_FN_W11B_SPLIT", "").strip():
        raise ValueError("B12X_MHC_FN_W11B_SPLIT requires a spinning SM89 projection")
    if os.environ.get("B12X_MHC_RO_M8_K_STEPS", "").strip():
        raise ValueError("SM89 does not support B12X_MHC_RO_M8_K_STEPS")
    return sm89_mhc_split_w11b_enabled()


def _sm89_partial_count(tokens: int, hidden: int, *, adaptive: bool) -> int:
    # Non-adaptive (B12X_MHC_SPLIT_W11B=0) keeps the legacy hidden // 32 layout.
    # Adaptive SM89 M-looping Sm89ReadOnlyFnPartial runs a single wave of
    # hidden // 64 CTAs (64/80/112 <= 114 SMs on AD102) across all 1 <= M <= 256,
    # reading each 24 x 256 FP32 fn tile from GDDR6X once per CTA with zero cross-CTA spin.
    del tokens
    if not adaptive:
        return hidden // 32
    return hidden // 64


def split_lagged_partials_shape(
    tokens: int,
    hidden_size: int,
    *,
    k_steps: int | None = None,
    device: torch.device | None = None,
) -> tuple[int, int, int]:
    """Return the FP32 scratch extent for one physical token count.

    Without a device, reserve enough space for either architecture's default
    projection. Explicit K-step overrides describe Blackwell plans only.
    """
    tokens_i = int(tokens)
    hidden_i = int(hidden_size)
    if device is not None:
        capability = torch.cuda.get_device_capability(device)
        if capability == (8, 9):
            if k_steps is not None:
                raise ValueError("SM89 split mHC does not support K-step overrides")
            count = _sm89_partial_count(
                tokens_i, hidden_i, adaptive=_sm89_adaptive_projection()
            )
            return (tokens_i, count, _PARTIAL_STRIDE)
        if capability not in ((12, 0), (12, 1)):
            raise ValueError("split-lagged mHC requires SM89, SM120 or SM121")
    sm_count = _available_sm_count(device) if device is not None else None
    if sm_count is None and k_steps is None and tokens_i <= 8:
        # Small-SM partitions choose a budget rather than a K-step divisor.
        count = hidden_i // 32
    elif tokens_i <= 8:
        count = readonly_fn_m8_grid_ctas(hidden_i, sm_count or 128, k_steps=k_steps)
        count = max(count, readonly_fn_fused_m18_grid_ctas(hidden_i, sm_count or 128))
    else:
        count = readonly_fn_wide_grid_ctas(hidden_i, sm_count or 128, k_steps=k_steps)
    if device is None and k_steps is None:
        count = max(
            count,
            _sm89_partial_count(tokens_i, hidden_i, adaptive=sm89_mhc_split_w11b_enabled()),
        )
    return (tokens_i, count, _PARTIAL_STRIDE)


def _check_partials(partials, tokens, required, residual, *other_operands):
    if (
        partials is None
        or partials.ndim != 3
        or partials.shape[0] < tokens
        or partials.shape[1] < required
        or partials.shape[2] != _PARTIAL_STRIDE
        or partials.dtype != torch.float32
        or partials.device != residual.device
        or not partials.is_contiguous()
        or partials.data_ptr() % 16
    ):
        raise ValueError(
            "split-lagged mHC partials buffer too small or invalid: require contiguous "
            f"16-byte aligned FP32 (>= {tokens}, >= {required}, {_PARTIAL_STRIDE}) "
            f"on {residual.device}, got {getattr(partials, 'shape', None)}"
        )
    if any(overlaps(partials, t) for t in (residual, *other_operands) if t is not None):
        raise ValueError("split-lagged mHC partials must not overlap other operands")


def _check_split_mxfp8(
    a_values, a_scales, tokens, hidden, residual, *other_operands,
    emit_scale_rows=True, emit_dense=False, a_scales_mma=None,
):
    outputs = [("a_values", a_values, hidden, (torch.uint8, torch.float8_e4m3fn), 16, True)]
    if emit_scale_rows:
        outputs.append(
            ("a_scales", a_scales, hidden // 32, (torch.uint8, torch.float8_e8m0fnu), 4, True)
        )
    if emit_dense:
        outputs.append(
            ("a_scales_mma", a_scales_mma, None, (torch.uint8, torch.float8_e8m0fnu), 4, False)
        )
    operands = [t for t in (residual, *other_operands) if t is not None]
    for name, tensor, cols, dtypes, align_bytes, require_contiguous in outputs:
        if (
            tensor is None
            or tensor.dtype not in dtypes
            or tensor.device != residual.device
            or (require_contiguous and not tensor.is_contiguous())
            or (tensor.numel() > 0 and tensor.data_ptr() % align_bytes)
        ):
            raise ValueError(
                f"emit_mxfp8 requires {align_bytes}-byte aligned {name} "
                f"of dtype {dtypes} on {residual.device}"
            )
        if cols is None:
            required = ((tokens + 127) // 128) * (((hidden // 32) + 3) // 4) * 512
            if tensor.numel() * tensor.element_size() < required:
                raise ValueError(f"a_scales_mma requires at least {required} bytes")
        elif tensor.ndim != 2 or tensor.shape[0] < tokens or tensor.shape[1] != cols:
            raise ValueError(f"{name} requires shape [>= {tokens}, {cols}]")
        if any(overlaps(tensor, t) for t in operands):
            raise ValueError(f"{name} must not overlap other mHC operands")
        operands.append(tensor)


def readonly_fn_m8_grid_ctas(
    hidden: int, sm_count: int, *, k_steps: int | None = None
) -> int:
    """Return ``ReadOnlyFnPartialM8`` grid CTAs for ``hidden`` on ``sm_count`` SMs.

    On GPUs with ``sm_count < 128`` (such as 48-SM SM121, 70/84-SM desktop
    Blackwell, or Green Context partitions), cap the auxiliary partial grid to
    leave at least 8 SMs free while staying within ``k_tiles // mhc_ro_m8_k_steps``
    so partials never exceed ``split_lagged_partials_shape``.
    On high-SM GPUs (``sm_count >= 128``), fold ``mhc_ro_m8_k_steps(hidden)``
    K-tiles per CTA (default 2 -> 80 CTAs at ``hidden=5120``) so the auxiliary
    stream halves launch/reduction overhead while leaving ample SM headroom.
    """
    k_tiles = int(hidden) // 32
    default_ctas = k_tiles // mhc_ro_m8_k_steps(hidden, k_steps=k_steps)
    if int(sm_count) < 128 and k_steps is None:
        budget = max(8, ((int(sm_count) - 8) // 8) * 8)
        return min(default_ctas, budget)
    return default_ctas


def readonly_fn_wide_grid_ctas(
    hidden: int, sm_count: int, *, k_steps: int | None = None
) -> int:
    """Return ``ReadOnlyFnPartial`` split-K CTAs per M-tile for ``hidden`` on ``sm_count`` SMs.

    On GPUs with ``sm_count < 128`` (such as 48-SM SM121, 70-SM RTX 5070 Ti,
    84-SM RTX 5080, or Green Context partitions), cap split-K CTAs per 32-token
    M-tile while reserving at least 4 SMs, keeping ``num_partials`` divisible
    by 8 for ``_SplitFinalize`` warp reduction, and staying within
    ``k_tiles // mhc_ro_k_steps`` so partials never exceed
    ``split_lagged_partials_shape``.
    On high-SM GPUs (``sm_count >= 128``), fold ``mhc_ro_k_steps(hidden)``
    K-tiles per CTA (default 2 -> 80 CTAs at ``hidden=5120``).
    """
    k_tiles = int(hidden) // 32
    default_ctas = k_tiles // mhc_ro_k_steps(hidden, k_steps=k_steps)
    if int(sm_count) < 128 and k_steps is None:
        budget = max(8, ((int(sm_count) - 4) // 8) * 8)
        return min(default_ctas, budget)
    return default_ctas


def readonly_fn_fused_m18_grid_ctas(
    hidden: int,
    sm_count: int,
    *,
    concurrent_consumer: bool = False,
) -> int:
    """Return exact-divisor grid CTA count for ``ReadOnlyFnFusedM18``.

    Selects a divisor of ``total_splits = hidden // 32`` that fits within the
    auxiliary SM budget (e.g. 64 CTAs for H=4096, 80 for H=5120, 56 for H=7168
    on >=128-SM GPUs; <= sm_count - 8 on <128-SM GPUs by default, or
    <= sm_count - 16 on 40..127-SM GPUs when ``concurrent_consumer=True`` so an
    8-CTA concurrent consumer kernel co-resides without wave contention).
    """
    total_splits = int(hidden) // 32
    if int(sm_count) >= 128:
        if total_splits % 4 == 0 and total_splits // 4 >= 48:
            return total_splits // 4
        if total_splits % 2 == 0:
            return total_splits // 2
        return total_splits
    reserve = 16 if (concurrent_consumer and int(sm_count) >= 40) else 8
    budget = max(8, int(sm_count) - reserve)
    for ctas in range(min(total_splits, budget), 0, -1):
        if total_splits % ctas == 0:
            return ctas
    return 1


@dsl_user_op
def _atomic_add_acq_rel_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """GPU-scope release-acquire int32 atomic add; returns the previous value."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    """GPU-scope relaxed int32 store (used by last CTA to reset arrival counter)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_dsm_f32(smem_u32: Uint32, cta_rank: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(smem_u32).ir_value(loc=loc, ip=ip),
                Int32(cta_rank).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .u32 remote_addr;
                mapa.shared::cluster.u32 remote_addr, $1, $2;
                ld.shared::cluster.f32 $0, [remote_addr];
            }""",
            "=f,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class ClusterMhcPostYNorm:
    """SM120 cluster-parallel post-update + lagged contraction + RMSNorm [+ bit-exact MXFP8].

    Grid is ``(cluster_size, tokens, 1)`` with hardware cluster ``(cluster_size, 1, 1)``.
    For hidden sizes in (4096, 5120, 7168) with ``cluster_size = 8``, every CTA owns
    ``(hidden // 8) // 8`` 128-bit packs (64, 80, or 112 — always a multiple of 4 so
    every 4 consecutive threads hold 32 consecutive BF16 values = 1 exact MXFP8 block).
    All warp-level shuffles execute uniformly across all 32 lanes (outside ``if active``).
    """

    def __init__(
        self,
        hidden: int,
        pre_only: bool,
        norm_eps: float,
        norm_is_bf16: bool,
        cluster_size: int = 8,
        emit_mxfp8: bool = False,
        emit_mxfp8_dense: bool = False,
        min_amax: float = 0.0,
        emit_scale_rows: bool | None = None,
        use_pdl: bool = True,
        early_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        self.cluster_size = int(cluster_size)
        if self.cluster_size not in CLUSTER_AR_MHC_CLUSTER_SIZES:
            raise ValueError(
                f"cluster_size must be in {CLUSTER_AR_MHC_CLUSTER_SIZES}, got {self.cluster_size}"
            )
        if self.packs % self.cluster_size != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by cluster_size ({self.cluster_size})"
            )
        self.packs_per_cta = self.packs // self.cluster_size
        if self.packs_per_cta % 4 != 0:
            raise ValueError(
                f"packs_per_cta ({self.packs_per_cta}) must be a multiple of 4 for MXFP8 block alignment"
            )
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        if self.threads > 1024 or self.num_warps > 32:
            raise ValueError(
                f"ClusterMhcPostYNorm requires threads <= 1024, got {self.threads}"
            )
        self.emit_mxfp8_dense = bool(emit_mxfp8_dense)
        self.emit_mxfp8 = bool(emit_mxfp8) or self.emit_mxfp8_dense
        self.emit_scale_rows = (
            (not self.emit_mxfp8_dense)
            if emit_scale_rows is None
            else bool(emit_scale_rows)
        )
        self.min_amax = float(min_amax)
        self.use_pdl = bool(use_pdl)
        self.early_pdl = bool(early_pdl)
        self.groups_k = self.hidden // 32
        self.k_tiles = (self.groups_k + 3) // 4
        self.mma_tile_m_stride = self.k_tiles * 512

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        a_scales_mma_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            x_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(
                a_scales_mma_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
        )
        if const_expr(self.cluster_size > 1):
            launch_call.launch(
                grid=(self.cluster_size, tokens, 1),
                block=(self.threads, 1, 1),
                cluster=(self.cluster_size, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=(1, tokens, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        a_scales_mma: cute.Tensor,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.use_pdl and (self.emit_mxfp8_dense or self.early_pdl)):
            # Arm downstream PDL consumers right after waiting on the preceding
            # producer so they can prefetch weights while still synchronizing at
            # their own griddepcontrol_wait() before reading y / a_values / a_scales_mma.
            cute.arch.griddepcontrol_launch_dependents()
        c_rank, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        cta_sq = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)
        cta_sq_u32 = shared_ptr_to_u32(cta_sq.iterator)

        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        c00 = Float32(0)
        c01 = Float32(0)
        c02 = Float32(0)
        c03 = Float32(0)
        c10 = Float32(0)
        c11 = Float32(0)
        c12 = Float32(0)
        c13 = Float32(0)
        c20 = Float32(0)
        c21 = Float32(0)
        c22 = Float32(0)
        c23 = Float32(0)
        c30 = Float32(0)
        c31 = Float32(0)
        c32 = Float32(0)
        c33 = Float32(0)
        p0 = Float32(0)
        p1 = Float32(0)
        p2 = Float32(0)
        p3 = Float32(0)
        if const_expr(not self.pre_only):
            cv = (
                Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
                if lane < 16
                else Float32(0)
            )
            pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
            c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
            c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
            c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
            c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
            c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
            c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
            c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
            c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
            c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
            c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
            c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
            c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
            c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
            c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
            c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
            c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
            p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
            p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes
        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())

        y_reg = cute.make_rmem_tensor((4,), Uint32)
        sq_y = Float32(0.0)
        pack = c_rank * self.packs_per_cta + tid
        active = tid < self.packs_per_cta
        if active:
            boff = Int64(pack) * Int64(16)
            rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
            rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
            rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
            rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
            xw = (
                ld_global_v4_u32(x_base + boff)
                if const_expr(not self.pre_only)
                else rw0
            )
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo = u32_as_f32(rw0[wd] << Uint32(16))
                r0_hi = u32_as_f32(rw0[wd] & Uint32(0xFFFF0000))
                r1_lo = u32_as_f32(rw1[wd] << Uint32(16))
                r1_hi = u32_as_f32(rw1[wd] & Uint32(0xFFFF0000))
                r2_lo = u32_as_f32(rw2[wd] << Uint32(16))
                r2_hi = u32_as_f32(rw2[wd] & Uint32(0xFFFF0000))
                r3_lo = u32_as_f32(rw3[wd] << Uint32(16))
                r3_hi = u32_as_f32(rw3[wd] & Uint32(0xFFFF0000))
                if const_expr(not self.pre_only):
                    xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                    xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                    b0_lo = (
                        p0 * xv_lo
                        + c00 * r0_lo
                        + c01 * r1_lo
                        + c02 * r2_lo
                        + c03 * r3_lo
                    ).to(BFloat16)
                    b0_hi = (
                        p0 * xv_hi
                        + c00 * r0_hi
                        + c01 * r1_hi
                        + c02 * r2_hi
                        + c03 * r3_hi
                    ).to(BFloat16)
                    b1_lo = (
                        p1 * xv_lo
                        + c10 * r0_lo
                        + c11 * r1_lo
                        + c12 * r2_lo
                        + c13 * r3_lo
                    ).to(BFloat16)
                    b1_hi = (
                        p1 * xv_hi
                        + c10 * r0_hi
                        + c11 * r1_hi
                        + c12 * r2_hi
                        + c13 * r3_hi
                    ).to(BFloat16)
                    b2_lo = (
                        p2 * xv_lo
                        + c20 * r0_lo
                        + c21 * r1_lo
                        + c22 * r2_lo
                        + c23 * r3_lo
                    ).to(BFloat16)
                    b2_hi = (
                        p2 * xv_hi
                        + c20 * r0_hi
                        + c21 * r1_hi
                        + c22 * r2_hi
                        + c23 * r3_hi
                    ).to(BFloat16)
                    b3_lo = (
                        p3 * xv_lo
                        + c30 * r0_lo
                        + c31 * r1_lo
                        + c32 * r2_lo
                        + c33 * r3_lo
                    ).to(BFloat16)
                    b3_hi = (
                        p3 * xv_hi
                        + c30 * r0_hi
                        + c31 * r1_hi
                        + c32 * r2_hi
                        + c33 * r3_hi
                    ).to(BFloat16)
                    r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
                    r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
                    r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
                    r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
                o0[wd] = _pack_bf16_pair(r0_lo, r0_hi)
                o1[wd] = _pack_bf16_pair(r1_lo, r1_hi)
                o2[wd] = _pack_bf16_pair(r2_lo, r2_hi)
                o3[wd] = _pack_bf16_pair(r3_lo, r3_hi)
                yb_lo = _contract_four(
                    in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                ).to(BFloat16)
                yb_hi = _contract_four(
                    in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                ).to(BFloat16)
                yl, yh = Float32(yb_lo), Float32(yb_hi)
                sq_y += yl * yl + yh * yh
                y_reg[wd] = _pack_bf16_pair(yl, yh)
            st_global_v4_u32(
                out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
            )
            st_global_v4_u32(
                out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
            )
            st_global_v4_u32(
                out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
            )
            st_global_v4_u32(
                out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
            )

        # CTA-local reduction (all 32 lanes participate) -> cta_sq[0]
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == 0:
            ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            if lane == 0:
                cta_sq[0] = ct
        if const_expr(self.cluster_size > 1):
            # Cluster-wide DSM reduction (~25ns)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            tot = Float32(0.0)
            for cr in cutlass.range_constexpr(self.cluster_size):
                tot += _ld_dsm_f32(cta_sq_u32, Int32(cr))
            if const_expr(self.early_pdl):
                # Signal completion of remote cta_sq reads before norm epilogue so
                # the exit cluster_wait overlaps with RMSNorm and global stores.
                cute.arch.cluster_arrive()
        else:
            cute.arch.sync_threads()
            tot = cta_sq[0]
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        vals_f = cute.make_rmem_tensor((8,), Float32)
        max_abs = Float32(0.0)
        if active:
            boff = Int64(pack) * Int64(16)
            outw = cute.make_rmem_tensor((4,), Uint32)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = u32_as_f32(ww[wd] << Uint32(16))
                        w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
                else:
                    wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    yw = y_reg[wd]
                    v0 = u32_as_f32(yw << Uint32(16))
                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                        vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

        if const_expr(self.emit_mxfp8):
            # Uniform across all 32 lanes in every warp (zero warp divergence!)
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            if const_expr(self.min_amax > 0.0):
                max_abs = fmax_f32(max_abs, Float32(self.min_amax))
            _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
            if max_abs == Float32(0.0):
                scale_byte = Uint32(127)
            if active:
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                w_lo = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                w_hi = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                st_global_v2_u32(get_ptr_as_int64(a_values_u32, word_base), w_lo, w_hi)
            if const_expr(self.emit_scale_rows or self.emit_mxfp8_dense):
                if const_expr(self.packs_per_cta % 16 == 0 and self.groups_k % 4 == 0):
                    half_lane0 = (Int32(lane) >> Int32(4)) << Int32(4)
                    sb0 = scale_byte & Uint32(0xFF)
                    sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
                    sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
                    sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
                    if active and (Int32(lane) & Int32(15)) == Int32(0):
                        packed_sf = (
                            sb0
                            | (sb1 << Uint32(8))
                            | (sb2 << Uint32(16))
                            | (sb3 << Uint32(24))
                        )
                        group0 = Int32(pack) >> Int32(2)
                        if const_expr(self.emit_scale_rows):
                            st_global_u32(
                                get_ptr_as_int64(
                                    a_scales,
                                    Int64(row) * Int64(self.groups_k) + Int64(group0),
                                ),
                                packed_sf,
                            )
                        if const_expr(self.emit_mxfp8_dense):
                            mma_r32 = Int32(row) % Int32(32)
                            mma_r4 = (Int32(row) // Int32(32)) % Int32(4)
                            mma_tm = Int32(row) // Int32(128)
                            mma_tk = group0 >> Int32(2)
                            scale_mma_offset = (
                                mma_r32 * Int32(16)
                                + mma_r4 * Int32(4)
                                + mma_tm * Int32(self.mma_tile_m_stride)
                                + mma_tk * Int32(512)
                            )
                            st_global_u32(
                                get_ptr_as_int64(a_scales_mma, Int64(scale_mma_offset)),
                                packed_sf,
                            )
                else:
                    if active and (Int32(lane) & Int32(3)) == Int32(0):
                        group = Int32(pack) >> Int32(2)
                        scale_u8 = scale_byte.to(Uint8)
                        if const_expr(self.emit_scale_rows):
                            a_scales[
                                Int64(row) * Int64(self.groups_k) + Int64(group)
                            ] = scale_u8
                        if const_expr(self.emit_mxfp8_dense):
                            mma_r32 = Int32(row) % Int32(32)
                            mma_r4 = (Int32(row) // Int32(32)) % Int32(4)
                            mma_tm = Int32(row) // Int32(128)
                            mma_k4 = group % Int32(4)
                            mma_tk = group // Int32(4)
                            scale_mma_offset = (
                                mma_r32 * Int32(16)
                                + mma_r4 * Int32(4)
                                + mma_tm * Int32(self.mma_tile_m_stride)
                                + mma_k4
                                + mma_tk * Int32(512)
                            )
                            a_scales_mma[Int64(scale_mma_offset)] = scale_u8
                            if const_expr(self.groups_k % 4 != 0):
                                if group == Int32(self.groups_k - 1):
                                    for pad_k4 in cutlass.range_constexpr(
                                        self.groups_k % 4, 4
                                    ):
                                        pad_offset = (
                                            mma_r32 * Int32(16)
                                            + mma_r4 * Int32(4)
                                            + mma_tm * Int32(self.mma_tile_m_stride)
                                            + Int32(pad_k4)
                                            + mma_tk * Int32(512)
                                        )
                                        a_scales_mma[Int64(pad_offset)] = Uint8(127)

        if const_expr(self.emit_mxfp8_dense):
            gdim_x, gdim_y, _ = cute.arch.grid_dim()
            fill_scale_mma_mtail_127(
                get_ptr_as_int64(a_scales_mma, Int64(0)),
                Int32(gdim_y),
                Int32(self.k_tiles),
                Int32(row) * Int32(gdim_x) + Int32(c_rank),
                Int32(gdim_x) * Int32(gdim_y),
                Int32(tid),
                Int32(self.threads),
            )

        if const_expr(self.cluster_size > 1):
            # Hold shared memory until every CTA in the cluster has read cta_sq
            if const_expr(not self.early_pdl):
                cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        if const_expr(
            self.use_pdl and not self.early_pdl and not self.emit_mxfp8_dense
        ):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class ReadOnlyFnPartialM8:
    """Read-only ``residual_out @ fn.T`` partial projection for M <= 8 (6 compensated TF32 warps).

    Partitions the flattened ``4 * hidden`` K dimension into contiguous 128-element
    slices so ``fn`` streams in 24 contiguous 512-byte bursts via double-buffered
    ``cp.async`` staging (overlapped with SM120 PDL wait, coalesced 128-bit
    ``residual_out`` loads, and compensated TF32 ``m16n8k8`` MMAs). When
    ``num_partials < hidden // 32``, each CTA strides over multiple K-tiles and
    accumulates into a single partial slot so low-SM GPUs retain free SMs for
    concurrent communication kernels. Signals dependent ``_SplitFinalize`` launch
    through SM120 PDL.

    PDL precondition for ``use_pdl=True, wait_pdl=False``:
    ``wait_pdl=False`` keeps ``use_pdl=True`` on launch while omitting
    ``griddepcontrol_wait()`` and ``griddepcontrol_launch_dependents()``, switching
    ``residual_out`` loads to L1-bypassing ``ld_global_cg_v4_u32``. Callers MUST
    ensure ``residual_out`` is already L2-visible before the immediately preceding
    PDL kernel on the same stream fires ``launch_dependents()`` (never immediately
    after a same-stream ``residual_out`` producer such as
    ``ClusterMhcPostYNorm(early_pdl=True)``) and that all output/scratch buffers
    (``partials``, ``pre_out``, ``post_out``, ``comb_out``) are physically disjoint
    from that predecessor (liveness-reusing scratch/workspace allocators during
    graph capture can legally alias a PDL predecessor's dead input or output slots
    onto these buffers, creating a WAR hazard unless ``wait_pdl=True``).
    """

    def __init__(
        self,
        hidden: int,
        num_partials: int | None = None,
        *,
        use_pdl: bool = True,
        wait_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.k_total = 4 * self.hidden
        self.k_tiles = self.hidden // 32
        self.num_partials = self.k_tiles if num_partials is None else int(num_partials)
        if not 1 <= self.num_partials <= self.k_tiles:
            raise ValueError(
                f"ReadOnlyFnPartialM8 num_partials must be in [1, {self.k_tiles}], got {self.num_partials}"
            )
        self.max_iters = (self.k_tiles + self.num_partials - 1) // self.num_partials
        self.use_pdl = bool(use_pdl)
        self.wait_pdl = bool(wait_pdl)

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            res_ptr,
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
        ).launch(
            grid=(self.num_partials, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_b_stage(
        self,
        fn_base: Int64,
        bbase: Uint32,
        k_base: Int32,
        stage: Int32,
        tid: Int32,
    ):
        stage_off = Uint32(stage) * Uint32(24 * 132 * 4)
        k_total_i64 = Int64(self.k_total)
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        for i in cutlass.range_constexpr(3):
            linear = i * 1024 + tid * 4
            n, k = linear // 128, linear % 128
            dst = bbase + stage_off + Uint32((n * 132 + k) * 4)
            address = fn_base + (Int64(n) * k_total_i64 + Int64(k_base + k)) * Int64(4)
            if fn_aligned:
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16, cute.make_layout((8, 128), stride=(132, 1)), 16
        )
        b_stages = 2 if cutlass.const_expr(self.max_iters > 1) else 1
        b = smem.allocate_tensor(
            Float32,
            cute.make_layout((b_stages, 24, 128), stride=(24 * 132, 132, 1)),
            16,
        )
        half_sum = smem.allocate_tensor(
            Float32, cute.make_layout((8, 24), stride=(24, 1)), 16
        )
        a_u32 = cute.make_tensor(
            cute.recast_ptr(a.iterator, dtype=Uint32),
            cute.make_layout((8, 66), stride=(66, 1)),
        )
        bbase = shared_ptr_to_u32(b.iterator)
        fn_base = Int64(fn_ptr.toint())
        res_base = Int64(res_ptr.toint())
        res_row_bytes = Int64(self.k_total * 2)

        # Prefetch immutable fn slice 0 asynchronously before waiting on PDL producer.
        self._load_b_stage(fn_base, bbase, bid * Int32(128), Int32(0), tid)
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            cute.arch.griddepcontrol_wait()

        tok_load = tid // 16
        tok_lane = tid % 16
        group, sub = lane // 4, lane % 4
        k_half = warp // 3
        n_grp = warp % 3
        mix = n_grp * 8 + group

        total0, total1 = Float32(0.0), Float32(0.0)
        sq_r_acc = Float32(0.0)

        for step in cutlass.range_constexpr(self.max_iters):
            cur_b = (
                Int32(step & 1) if cutlass.const_expr(self.max_iters > 1) else Int32(0)
            )
            nxt_b = Int32((step + 1) & 1)
            k_tile = bid + Int32(step * self.num_partials)
            if k_tile < Int32(self.k_tiles):
                k_base = k_tile * Int32(128)

                # 16 threads per token load 128 contiguous BF16 values (256B = 16 x 16B) into SMEM
                # in parallel with cp.async prefetch of fn.
                if tok_load < 8:
                    if tok_load < tokens:
                        res_addr = (
                            res_base
                            + Int64(tok_load) * res_row_bytes
                            + Int64(k_base + tok_lane * 8) * Int64(2)
                        )
                        if cutlass.const_expr(self.wait_pdl):
                            rw0, rw1, rw2, rw3 = ld_global_v4_u32(res_addr)
                        else:
                            rw0, rw1, rw2, rw3 = ld_global_cg_v4_u32(res_addr)
                        a_u32[tok_load, tok_lane * 4 + 0] = rw0
                        a_u32[tok_load, tok_lane * 4 + 1] = rw1
                        a_u32[tok_load, tok_lane * 4 + 2] = rw2
                        a_u32[tok_load, tok_lane * 4 + 3] = rw3
                        x0 = u32_as_f32(rw0 << Uint32(16))
                        x1 = u32_as_f32(rw0 & Uint32(0xFFFF0000))
                        x2 = u32_as_f32(rw1 << Uint32(16))
                        x3 = u32_as_f32(rw1 & Uint32(0xFFFF0000))
                        x4 = u32_as_f32(rw2 << Uint32(16))
                        x5 = u32_as_f32(rw2 & Uint32(0xFFFF0000))
                        x6 = u32_as_f32(rw3 << Uint32(16))
                        x7 = u32_as_f32(rw3 & Uint32(0xFFFF0000))
                        sq_r_acc = sq_r_acc + (
                            x0 * x0
                            + x1 * x1
                            + x2 * x2
                            + x3 * x3
                            + x4 * x4
                            + x5 * x5
                            + x6 * x6
                            + x7 * x7
                        )
                    else:
                        a_u32[tok_load, tok_lane * 4 + 0] = Uint32(0)
                        a_u32[tok_load, tok_lane * 4 + 1] = Uint32(0)
                        a_u32[tok_load, tok_lane * 4 + 2] = Uint32(0)
                        a_u32[tok_load, tok_lane * 4 + 3] = Uint32(0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if cutlass.const_expr(step + 1 < self.max_iters):
                    next_k_tile = bid + Int32((step + 1) * self.num_partials)
                    if next_k_tile < Int32(self.k_tiles):
                        self._load_b_stage(
                            fn_base, bbase, next_k_tile * Int32(128), nxt_b, tid
                        )

                if warp < 6:
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(8):
                        k0 = (k_half * 8 + kk) * 8 + sub
                        k1 = k0 + 4
                        a0 = f32_to_raw_bits(Float32(a[group, k0]))
                        a2 = f32_to_raw_bits(Float32(a[group, k1]))
                        b0 = Float32(b[cur_b, mix, k0])
                        b1 = Float32(b[cur_b, mix, k1])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, Uint32(0), a2, Uint32(0), h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            Uint32(0),
                            a2,
                            Uint32(0),
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                        if const_expr(kk % 4 == 3):
                            total0 += hi0 + lo0
                            total1 += hi1 + lo1
                            hi0, hi1, hi2, hi3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
                            lo0, lo1, lo2, lo3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
                if const_expr(self.max_iters > 1 and step + 1 < self.max_iters):
                    cute.arch.sync_threads()

        if warp >= 3 and warp < 6:
            n0 = n_grp * 8 + sub * 2
            half_sum[group, n0] = total0
            half_sum[group, n0 + 1] = total1
        sq_r = sq_r_acc
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=8)
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=4)
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=2)
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=1)
        cute.arch.sync_threads()
        if warp < 3 and group < tokens:
            n0 = n_grp * 8 + sub * 2
            pbase = (Int64(group) * Int64(self.num_partials) + Int64(bid)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase + Int64(n0 + 1)] = total0 + half_sum[group, n0]
            partials[pbase + Int64(n0 + 2)] = total1 + half_sum[group, n0 + 1]
        if tok_load < tokens and tok_lane == 0:
            pbase = (Int64(tok_load) * Int64(self.num_partials) + Int64(bid)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase] = sq_r
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class ReadOnlyFnPartial:
    """Read-only ``residual_out @ fn.T`` partial projection for M <= 4096 (tile_m=32, 6 TF32 warps).

    Uses a 2D ``(ceil(tokens / 32), num_partials, 1)`` grid with ~33.8 KiB SMEM per CTA
    (``a[32, 128]`` BF16 + double-buffered ``b[2, 24, 128]`` FP32, stride 132) and
    compensated TF32 ``m16n8k8`` MMAs matching ``_FusedPartial`` bit-for-bit. When
    ``num_partials < hidden // 32``, each CTA strides over multiple K-tiles and
    accumulates into a single partial slot so low-SM GPUs retain free SMs for
    concurrent communication kernels.

    PDL precondition for ``use_pdl=True, wait_pdl=False``:
    ``wait_pdl=False`` keeps ``use_pdl=True`` on launch while omitting
    ``griddepcontrol_wait()`` and ``griddepcontrol_launch_dependents()``, switching
    ``residual_out`` loads to L1-bypassing ``ld_global_cg_v4_u32``. Callers MUST
    ensure ``residual_out`` is already L2-visible before the immediately preceding
    PDL kernel on the same stream fires ``launch_dependents()`` (never immediately
    after a same-stream ``residual_out`` producer such as
    ``ClusterMhcPostYNorm(early_pdl=True)``) and that all output/scratch buffers
    (``partials``, ``pre_out``, ``post_out``, ``comb_out``) are physically disjoint
    from that predecessor (liveness-reusing scratch/workspace allocators during
    graph capture can legally alias a PDL predecessor's dead input or output slots
    onto these buffers, creating a WAR hazard unless ``wait_pdl=True``).
    """

    def __init__(
        self,
        hidden: int,
        num_partials: int | None = None,
        *,
        k_steps: int | None = None,
        use_pdl: bool = True,
        wait_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.k_tiles = self.hidden // 32
        if k_steps is not None:
            if num_partials is not None:
                raise ValueError(
                    "ReadOnlyFnPartial accepts either num_partials or k_steps, not both"
                )
            k_steps_i = int(k_steps)
            if k_steps_i < 1 or self.k_tiles % k_steps_i != 0:
                raise ValueError(
                    f"k_steps ({k_steps_i}) must evenly divide hidden // 32 ({self.k_tiles})"
                )
            self.num_partials = self.k_tiles // k_steps_i
        else:
            self.num_partials = (
                self.k_tiles if num_partials is None else int(num_partials)
            )
        if not 1 <= self.num_partials <= self.k_tiles:
            raise ValueError(
                f"ReadOnlyFnPartial num_partials must be in [1, {self.k_tiles}], got {self.num_partials}"
            )
        self.splits = self.num_partials
        self.max_iters = (self.k_tiles + self.num_partials - 1) // self.num_partials
        self.even_partition = (self.k_tiles % self.num_partials) == 0
        self.use_pdl = bool(use_pdl)
        self.wait_pdl = bool(wait_pdl)

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(res_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
        ).launch(
            grid=((tokens + Int32(31)) // Int32(32), self.num_partials, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_b_stage(
        self,
        fn_base: Int64,
        bbase: Uint32,
        hbase: Int32,
        stage: Int32,
        tid: Int32,
    ):
        stage_off = Uint32(stage) * Uint32(24 * 132 * 4)
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        for i in cutlass.range_constexpr(3):
            linear = i * 1024 + tid * 4
            n, k = linear // 128, linear % 128
            src = (
                Int64(n) * Int64(4 * self.hidden)
                + Int64(k // 32) * Int64(self.hidden)
                + Int64(hbase + k % 32)
            )
            dst = bbase + stage_off + Uint32((n * 132 + k) * 4)
            address = fn_base + src * Int64(4)
            if fn_aligned:
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        residual_out: cute.Tensor,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        tile, bid, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16, cute.make_layout((32, 128), stride=(132, 1)), 16
        )
        b_stages = 2 if cutlass.const_expr(self.max_iters > 1) else 1
        b = smem.allocate_tensor(
            Float32,
            cute.make_layout((b_stages, 24, 128), stride=(24 * 132, 132, 1)),
            16,
        )
        a_u32 = cute.make_tensor(
            cute.recast_ptr(a.iterator, dtype=Uint32),
            cute.make_layout((32, 66), stride=(66, 1)),
        )
        bbase = shared_ptr_to_u32(b.iterator)
        fn_base = Int64(fn_ptr.toint())
        res_base = get_ptr_as_int64(residual_out, Int64(0))
        k_tile0 = (
            bid * Int32(self.max_iters)
            if cutlass.const_expr(self.even_partition)
            else bid
        )
        # Prefetch immutable fn slice 0 before waiting on preceding PDL producer.
        self._load_b_stage(fn_base, bbase, k_tile0 * Int32(32), Int32(0), tid)
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            cute.arch.griddepcontrol_wait()

        m_base = tile * Int32(32)
        sq_r0 = Float32(0.0)
        sq_r1 = Float32(0.0)
        sq_r2 = Float32(0.0)
        sq_r3 = Float32(0.0)
        group, sub = lane // 4, lane % 4
        row0 = (warp // 3) * 16 + group
        row1 = row0 + 8
        mix = (warp % 3) * 8 + group
        n0 = (warp % 3) * 8 + sub * 2
        total0, total1, total2, total3 = (
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
        )

        for step in cutlass.range_constexpr(self.max_iters):
            cur_b = (
                Int32(step & 1) if cutlass.const_expr(self.max_iters > 1) else Int32(0)
            )
            nxt_b = Int32((step + 1) & 1)
            k_tile = (
                bid * Int32(self.max_iters) + Int32(step)
                if cutlass.const_expr(self.even_partition)
                else bid + Int32(step * self.num_partials)
            )
            if k_tile < Int32(self.k_tiles):
                hbase = k_tile * Int32(32)
                h = hbase + lane
                for mi in cutlass.range_constexpr(4):
                    localrow = warp + mi * 8
                    row = m_base + localrow
                    if cutlass.const_expr(self.wait_pdl):
                        r0, r1, r2, r3 = Float32(0), Float32(0), Float32(0), Float32(0)
                        if row < tokens:
                            rbase = Int64(row) * Int64(4 * self.hidden) + Int64(h)
                            r0 = Float32(residual_out[rbase + Int64(0 * self.hidden)])
                            r1 = Float32(residual_out[rbase + Int64(1 * self.hidden)])
                            r2 = Float32(residual_out[rbase + Int64(2 * self.hidden)])
                            r3 = Float32(residual_out[rbase + Int64(3 * self.hidden)])
                            sq_inc = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
                            if cutlass.const_expr(mi == 0):
                                sq_r0 += sq_inc
                            elif cutlass.const_expr(mi == 1):
                                sq_r1 += sq_inc
                            elif cutlass.const_expr(mi == 2):
                                sq_r2 += sq_inc
                            else:
                                sq_r3 += sq_inc
                        a[localrow, Int32(0) + lane] = r0.to(BFloat16)
                        a[localrow, Int32(32) + lane] = r1.to(BFloat16)
                        a[localrow, Int32(64) + lane] = r2.to(BFloat16)
                        a[localrow, Int32(96) + lane] = r3.to(BFloat16)
                    else:
                        if lane < Int32(16):
                            seg = lane >> Int32(2)
                            sub8 = lane & Int32(3)
                            u32_col = seg * Int32(16) + sub8 * Int32(4)
                            if row < tokens:
                                res_addr = res_base + (
                                    Int64(row) * Int64(4 * self.hidden)
                                    + Int64(seg) * Int64(self.hidden)
                                    + Int64(hbase + sub8 * Int32(8))
                                ) * Int64(2)
                                rw0, rw1, rw2, rw3 = ld_global_cg_v4_u32(res_addr)
                                a_u32[localrow, u32_col + Int32(0)] = rw0
                                a_u32[localrow, u32_col + Int32(1)] = rw1
                                a_u32[localrow, u32_col + Int32(2)] = rw2
                                a_u32[localrow, u32_col + Int32(3)] = rw3
                                x0 = u32_as_f32(rw0 << Uint32(16))
                                x1 = u32_as_f32(rw0 & Uint32(0xFFFF0000))
                                x2 = u32_as_f32(rw1 << Uint32(16))
                                x3 = u32_as_f32(rw1 & Uint32(0xFFFF0000))
                                x4 = u32_as_f32(rw2 << Uint32(16))
                                x5 = u32_as_f32(rw2 & Uint32(0xFFFF0000))
                                x6 = u32_as_f32(rw3 << Uint32(16))
                                x7 = u32_as_f32(rw3 & Uint32(0xFFFF0000))
                                sq_inc = (
                                    x0 * x0
                                    + x1 * x1
                                    + x2 * x2
                                    + x3 * x3
                                    + x4 * x4
                                    + x5 * x5
                                    + x6 * x6
                                    + x7 * x7
                                )
                                if cutlass.const_expr(mi == 0):
                                    sq_r0 += sq_inc
                                elif cutlass.const_expr(mi == 1):
                                    sq_r1 += sq_inc
                                elif cutlass.const_expr(mi == 2):
                                    sq_r2 += sq_inc
                                else:
                                    sq_r3 += sq_inc
                            else:
                                a_u32[localrow, u32_col + Int32(0)] = Uint32(0)
                                a_u32[localrow, u32_col + Int32(1)] = Uint32(0)
                                a_u32[localrow, u32_col + Int32(2)] = Uint32(0)
                                a_u32[localrow, u32_col + Int32(3)] = Uint32(0)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if cutlass.const_expr(step + 1 < self.max_iters):
                    next_k_tile = (
                        bid * Int32(self.max_iters) + Int32(step + 1)
                        if cutlass.const_expr(self.even_partition)
                        else bid + Int32((step + 1) * self.num_partials)
                    )
                    if next_k_tile < Int32(self.k_tiles):
                        self._load_b_stage(
                            fn_base, bbase, next_k_tile * Int32(32), nxt_b, tid
                        )

                if warp < 6 and m_base + (warp // 3) * 16 < tokens:
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    for kk in cutlass.range_constexpr(16):
                        k0 = kk * 8 + sub
                        k1 = k0 + 4
                        a0 = f32_to_raw_bits(Float32(a[row0, k0]))
                        a1 = f32_to_raw_bits(Float32(a[row1, k0]))
                        a2 = f32_to_raw_bits(Float32(a[row0, k1]))
                        a3 = f32_to_raw_bits(Float32(a[row1, k1]))
                        b0 = Float32(b[cur_b, mix, k0])
                        b1 = Float32(b[cur_b, mix, k1])
                        h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                        hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                            hi0, hi1, hi2, hi3, a0, a1, a2, a3, h0, h1
                        )
                        lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                            lo0,
                            lo1,
                            lo2,
                            lo3,
                            a0,
                            a1,
                            a2,
                            a3,
                            _tf32_residual_bits(b0, h0),
                            _tf32_residual_bits(b1, h1),
                        )
                        if const_expr(kk % 4 == 3):
                            total0 += hi0 + lo0
                            total1 += hi1 + lo1
                            total2 += hi2 + lo2
                            total3 += hi3 + lo3
                            hi0, hi1, hi2, hi3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
                            lo0, lo1, lo2, lo3 = (
                                Float32(0),
                                Float32(0),
                                Float32(0),
                                Float32(0),
                            )
            if const_expr(self.max_iters > 1 and step + 1 < self.max_iters):
                cute.arch.sync_threads()

        for mi in cutlass.range_constexpr(4):
            localrow = warp + mi * 8
            row = m_base + localrow
            sq_val = (
                sq_r0
                if cutlass.const_expr(mi == 0)
                else sq_r1
                if cutlass.const_expr(mi == 1)
                else sq_r2
                if cutlass.const_expr(mi == 2)
                else sq_r3
            )
            sq_r = _warp_allreduce_sum(sq_val)
            if lane == 0 and row < tokens:
                pbase = (Int64(row) * Int64(self.num_partials) + Int64(bid)) * Int64(
                    _PARTIAL_STRIDE
                )
                partials[pbase] = sq_r
        if warp < 6 and m_base + (warp // 3) * 16 < tokens:
            if m_base + row0 < tokens:
                p0 = (
                    Int64(m_base + row0) * Int64(self.num_partials) + Int64(bid)
                ) * Int64(_PARTIAL_STRIDE)
                partials[p0 + Int64(n0 + 1)] = total0
                partials[p0 + Int64(n0 + 2)] = total1
            if m_base + row1 < tokens:
                p1 = (
                    Int64(m_base + row1) * Int64(self.num_partials) + Int64(bid)
                ) * Int64(_PARTIAL_STRIDE)
                partials[p1 + Int64(n0 + 1)] = total2
                partials[p1 + Int64(n0 + 2)] = total3
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _sinkhorn_4x4_lane0(
    row_idx: Int32,
    lane: Int32,
    value: Float32,
    inv: Float32,
    scale: cute.Tensor,
    bias: cute.Tensor,
    comb: cute.Tensor,
    hc_eps: Float32,
    sinkhorn_iters: cutlass.Constexpr,
) -> None:
    """Gather the 4x4 matrix into lane 0 registers via uniform warp shuffles
    and run Sinkhorn without warp-shuffle dependencies across iterations.
    Pairwise tree sums match warp butterfly reduction bit-for-bit.
    """
    m00 = Float32(cute.arch.shuffle_sync(value, Int32(9)))
    m01 = Float32(cute.arch.shuffle_sync(value, Int32(10)))
    m02 = Float32(cute.arch.shuffle_sync(value, Int32(11)))
    m03 = Float32(cute.arch.shuffle_sync(value, Int32(12)))
    m10 = Float32(cute.arch.shuffle_sync(value, Int32(13)))
    m11 = Float32(cute.arch.shuffle_sync(value, Int32(14)))
    m12 = Float32(cute.arch.shuffle_sync(value, Int32(15)))
    m13 = Float32(cute.arch.shuffle_sync(value, Int32(16)))
    m20 = Float32(cute.arch.shuffle_sync(value, Int32(17)))
    m21 = Float32(cute.arch.shuffle_sync(value, Int32(18)))
    m22 = Float32(cute.arch.shuffle_sync(value, Int32(19)))
    m23 = Float32(cute.arch.shuffle_sync(value, Int32(20)))
    m30 = Float32(cute.arch.shuffle_sync(value, Int32(21)))
    m31 = Float32(cute.arch.shuffle_sync(value, Int32(22)))
    m32 = Float32(cute.arch.shuffle_sync(value, Int32(23)))
    m33 = Float32(cute.arch.shuffle_sync(value, Int32(24)))
    if lane == Int32(0):
        sc2 = Float32(scale[2])
        eps = hc_eps
        m00 = m00 * inv * sc2 + Float32(bias[8])
        m01 = m01 * inv * sc2 + Float32(bias[9])
        m02 = m02 * inv * sc2 + Float32(bias[10])
        m03 = m03 * inv * sc2 + Float32(bias[11])
        m10 = m10 * inv * sc2 + Float32(bias[12])
        m11 = m11 * inv * sc2 + Float32(bias[13])
        m12 = m12 * inv * sc2 + Float32(bias[14])
        m13 = m13 * inv * sc2 + Float32(bias[15])
        m20 = m20 * inv * sc2 + Float32(bias[16])
        m21 = m21 * inv * sc2 + Float32(bias[17])
        m22 = m22 * inv * sc2 + Float32(bias[18])
        m23 = m23 * inv * sc2 + Float32(bias[19])
        m30 = m30 * inv * sc2 + Float32(bias[20])
        m31 = m31 * inv * sc2 + Float32(bias[21])
        m32 = m32 * inv * sc2 + Float32(bias[22])
        m33 = m33 * inv * sc2 + Float32(bias[23])

        rm0 = fmax_f32(fmax_f32(m00, m01), fmax_f32(m02, m03))
        rm1 = fmax_f32(fmax_f32(m10, m11), fmax_f32(m12, m13))
        rm2 = fmax_f32(fmax_f32(m20, m21), fmax_f32(m22, m23))
        rm3 = fmax_f32(fmax_f32(m30, m31), fmax_f32(m32, m33))

        m00 = cute.math.exp(m00 - rm0, fastmath=True)
        m01 = cute.math.exp(m01 - rm0, fastmath=True)
        m02 = cute.math.exp(m02 - rm0, fastmath=True)
        m03 = cute.math.exp(m03 - rm0, fastmath=True)
        m10 = cute.math.exp(m10 - rm1, fastmath=True)
        m11 = cute.math.exp(m11 - rm1, fastmath=True)
        m12 = cute.math.exp(m12 - rm1, fastmath=True)
        m13 = cute.math.exp(m13 - rm1, fastmath=True)
        m20 = cute.math.exp(m20 - rm2, fastmath=True)
        m21 = cute.math.exp(m21 - rm2, fastmath=True)
        m22 = cute.math.exp(m22 - rm2, fastmath=True)
        m23 = cute.math.exp(m23 - rm2, fastmath=True)
        m30 = cute.math.exp(m30 - rm3, fastmath=True)
        m31 = cute.math.exp(m31 - rm3, fastmath=True)
        m32 = cute.math.exp(m32 - rm3, fastmath=True)
        m33 = cute.math.exp(m33 - rm3, fastmath=True)

        r0 = cute.arch.rcp_approx((m00 + m01) + (m02 + m03))
        r1 = cute.arch.rcp_approx((m10 + m11) + (m12 + m13))
        r2 = cute.arch.rcp_approx((m20 + m21) + (m22 + m23))
        r3 = cute.arch.rcp_approx((m30 + m31) + (m32 + m33))
        m00 = m00 * r0 + eps
        m01 = m01 * r0 + eps
        m02 = m02 * r0 + eps
        m03 = m03 * r0 + eps
        m10 = m10 * r1 + eps
        m11 = m11 * r1 + eps
        m12 = m12 * r1 + eps
        m13 = m13 * r1 + eps
        m20 = m20 * r2 + eps
        m21 = m21 * r2 + eps
        m22 = m22 * r2 + eps
        m23 = m23 * r2 + eps
        m30 = m30 * r3 + eps
        m31 = m31 * r3 + eps
        m32 = m32 * r3 + eps
        m33 = m33 * r3 + eps

        c0 = cute.arch.rcp_approx(((m00 + m10) + (m20 + m30)) + eps)
        c1 = cute.arch.rcp_approx(((m01 + m11) + (m21 + m31)) + eps)
        c2 = cute.arch.rcp_approx(((m02 + m12) + (m22 + m32)) + eps)
        c3 = cute.arch.rcp_approx(((m03 + m13) + (m23 + m33)) + eps)
        m00 *= c0
        m10 *= c0
        m20 *= c0
        m30 *= c0
        m01 *= c1
        m11 *= c1
        m21 *= c1
        m31 *= c1
        m02 *= c2
        m12 *= c2
        m22 *= c2
        m32 *= c2
        m03 *= c3
        m13 *= c3
        m23 *= c3
        m33 *= c3

        for _ in cutlass.range_constexpr(sinkhorn_iters - 1):
            r0 = cute.arch.rcp_approx(((m00 + m01) + (m02 + m03)) + eps)
            r1 = cute.arch.rcp_approx(((m10 + m11) + (m12 + m13)) + eps)
            r2 = cute.arch.rcp_approx(((m20 + m21) + (m22 + m23)) + eps)
            r3 = cute.arch.rcp_approx(((m30 + m31) + (m32 + m33)) + eps)
            m00 *= r0
            m01 *= r0
            m02 *= r0
            m03 *= r0
            m10 *= r1
            m11 *= r1
            m12 *= r1
            m13 *= r1
            m20 *= r2
            m21 *= r2
            m22 *= r2
            m23 *= r2
            m30 *= r3
            m31 *= r3
            m32 *= r3
            m33 *= r3

            c0 = cute.arch.rcp_approx(((m00 + m10) + (m20 + m30)) + eps)
            c1 = cute.arch.rcp_approx(((m01 + m11) + (m21 + m31)) + eps)
            c2 = cute.arch.rcp_approx(((m02 + m12) + (m22 + m32)) + eps)
            c3 = cute.arch.rcp_approx(((m03 + m13) + (m23 + m33)) + eps)
            m00 *= c0
            m10 *= c0
            m20 *= c0
            m30 *= c0
            m01 *= c1
            m11 *= c1
            m21 *= c1
            m31 *= c1
            m02 *= c2
            m12 *= c2
            m22 *= c2
            m32 *= c2
            m03 *= c3
            m13 *= c3
            m23 *= c3
            m33 *= c3

        cbase = Int64(row_idx) * Int64(16)
        comb[cbase + Int64(0)] = m00
        comb[cbase + Int64(1)] = m01
        comb[cbase + Int64(2)] = m02
        comb[cbase + Int64(3)] = m03
        comb[cbase + Int64(4)] = m10
        comb[cbase + Int64(5)] = m11
        comb[cbase + Int64(6)] = m12
        comb[cbase + Int64(7)] = m13
        comb[cbase + Int64(8)] = m20
        comb[cbase + Int64(9)] = m21
        comb[cbase + Int64(10)] = m22
        comb[cbase + Int64(11)] = m23
        comb[cbase + Int64(12)] = m30
        comb[cbase + Int64(13)] = m31
        comb[cbase + Int64(14)] = m32
        comb[cbase + Int64(15)] = m33


@cute.jit
def _sinkhorn_4x4_warp_parallel(
    row_idx: Int32,
    lane: Int32,
    value: Float32,
    inv: Float32,
    scale: cute.Tensor,
    bias: cute.Tensor,
    comb: cute.Tensor,
    hc_eps: Float32,
    sinkhorn_iters: cutlass.Constexpr,
) -> None:
    """16-lane warp-parallel 4x4 Sinkhorn.

    Avoids scalar SFU contention whenever more than 4 Sinkhorn warps execute
    concurrently per SM (ReadOnlyFnFusedM18 at M=5..8 and wide-M _SplitFinalize
    with num_warps < 16).
    """
    cvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(9)))
    if lane < Int32(16):
        cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + Int32(8)])
    rowmax = _warp_quad_allreduce_max(cvalue)
    cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
    rowsum = _warp_quad_allreduce_sum(cvalue)
    cvalue = cvalue * cute.arch.rcp_approx(rowsum) + hc_eps
    colsum = _warp_column4_allreduce_sum(cvalue) + hc_eps
    cvalue = cvalue * cute.arch.rcp_approx(colsum)
    for _ in cutlass.range_constexpr(sinkhorn_iters - 1):
        rowsum = _warp_quad_allreduce_sum(cvalue) + hc_eps
        cvalue = cvalue * cute.arch.rcp_approx(rowsum)
        colsum = _warp_column4_allreduce_sum(cvalue) + hc_eps
        cvalue = cvalue * cute.arch.rcp_approx(colsum)
    if lane < Int32(16):
        comb[Int64(row_idx) * Int64(16) + Int64(lane)] = cvalue


class _SplitFinalize:
    """Reduce split-K partials and run 4x4 Sinkhorn to produce (pre_out, post_out, comb_out)."""

    def __init__(
        self,
        hidden: int,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        num_partials: int | None = None,
        *,
        use_pdl: bool = True,
        num_splits: int | None = None,
        has_done_flag: bool = False,
        use_lane0_sinkhorn: bool | None = None,
    ):
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.use_pdl = bool(use_pdl)
        self.has_done_flag = bool(has_done_flag)
        resolved = num_partials if num_partials is not None else num_splits
        self.splits = self.hidden // 32 if resolved is None else int(resolved)
        if self.splits <= 0:
            raise ValueError(
                f"_SplitFinalize requires positive num_partials, got {self.splits}"
            )
        self.num_warps = 1
        for candidate_warps in (16, 8, 4, 2, 1):
            if self.splits % candidate_warps == 0:
                self.num_warps = candidate_warps
                break
        self.splits_per_warp = self.splits // self.num_warps
        # Lane-0 register Sinkhorn avoids warp-shuffle stalls when at most 4
        # Sinkhorn warps can co-reside per SM (num_warps >= 16 caps residency
        # at 1536 // 512 = 3 CTAs/SM). Smaller CTA blocks (e.g. num_warps == 8
        # on 48-SM GPUs) can co-reside up to 6 CTAs/SM and become SFU-bound at
        # large M, so they default to 16-lane warp-parallel Sinkhorn unless the
        # caller bounds M (such as raw_finalize_m8 for M <= 8).
        self.use_lane0_sinkhorn = (
            self.num_warps >= 16
            if use_lane0_sinkhorn is None
            else bool(use_lane0_sinkhorn)
        )

    @cute.jit
    def __call__(
        self,
        partials_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        done_flag_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(pre_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            counter_ptr,
            done_flag_ptr,
            tokens,
        ).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        counter_ptr: cute.Pointer,
        done_flag_ptr: cute.Pointer,
        tokens: Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if lane < 25:
            acc = Float32(0)
            row_base = Int64(row) * Int64(self.splits)
            split_base = warp * self.splits_per_warp
            for s in cutlass.range_constexpr(self.splits_per_warp):
                idx = (row_base + Int64(split_base + s)) * Int64(
                    _PARTIAL_STRIDE
                ) + Int64(lane)
                acc += Float32(partials[idx])
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + 1))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + 5))
            if lane < 4:
                pre[Int64(row) * Int64(4) + Int64(lane)] = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[Int64(row) * Int64(4) + Int64(lane)] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            if cutlass.const_expr(self.use_lane0_sinkhorn):
                _sinkhorn_4x4_lane0(
                    row,
                    lane,
                    value,
                    inv,
                    scale,
                    bias,
                    comb,
                    Float32(self.hc_eps),
                    self.sinkhorn_iters,
                )
            else:
                _sinkhorn_4x4_warp_parallel(
                    row,
                    lane,
                    value,
                    inv,
                    scale,
                    bias,
                    comb,
                    Float32(self.hc_eps),
                    self.sinkhorn_iters,
                )
        if cutlass.const_expr(self.has_done_flag):
            cute.arch.sync_threads()
            if tid == Int32(0):
                if tokens == Int32(1):
                    st_release_gpu_u32(Int64(done_flag_ptr.toint()), Uint32(1))
                else:
                    counter_addr = Int64(counter_ptr.toint())
                    prev = _atomic_add_acq_rel_gpu_i32(counter_addr, Int32(1))
                    if prev == tokens - Int32(1):
                        _st_relaxed_gpu_i32(counter_addr, Int32(0))
                        st_release_gpu_u32(Int64(done_flag_ptr.toint()), Uint32(1))


class ReadOnlyFnFusedM18:
    """Single-launch fused ``residual_out @ fn.T`` + Sinkhorn finalize for ``M <= 8``.

    Eliminates the second kernel launch (``_SplitFinalize``) and inter-kernel gap
    for decode/draft batches up to 8 tokens:
    1. Prefetches immutable ``fn`` slice 0 asynchronously via double-buffered ``cp.async``
       before waiting on SM120 PDL ``griddepcontrol_wait()``.
    2. Streams contiguous 128-element slices of ``residual_out`` via coalesced
       128-bit ``ld_global_v4_u32`` reads (16 threads per token) overlapped with
       ``fn`` DMA, and runs 6-warp K-half-split compensated TF32 ``m16n8k8`` MMA
       (8 K-iters per warp) into ``partials[row, cta, 0..24]`` while prefetching
       the next K-slice.
    3. Elects the last-arriving CTA via a deadlock-free GPU-scope release-acquire
       atomic on caller-owned ``arrive_counter`` (reset to 0 by the last CTA for
       CUDA-graph replay safety), reduces partials via 4-way unrolled L2-coherent
       ``ld.global.cg.f32`` (cooperatively across 8 warps when ``tokens == 1``,
       or 1 warp per token in parallel for ``2 <= tokens <= 8``), runs 4x4 Sinkhorn
       (lane-0 register for ``M <= 4``, 16-lane warp-parallel for ``5 <= M <= 8``)
       matching ``_SplitFinalize``, and releases SM120 PDL dependents.

    PDL precondition for ``use_pdl=True, wait_pdl=False``:
    ``wait_pdl=False`` keeps ``use_pdl=True`` on launch while omitting
    ``griddepcontrol_wait()`` and ``griddepcontrol_launch_dependents()``, switching
    ``residual_out`` loads to L1-bypassing ``ld_global_cg_v4_u32``. Callers MUST
    ensure ``residual_out`` is already L2-visible before the immediately preceding
    PDL kernel on the same stream fires ``launch_dependents()`` (never immediately
    after a same-stream ``residual_out`` producer such as
    ``ClusterMhcPostYNorm(early_pdl=True)``) and that all output/scratch buffers
    (``partials``, ``arrive_counter``, ``done_flag``, ``pre_out``, ``post_out``,
    ``comb_out``) are physically disjoint from that predecessor (liveness-reusing
    scratch/workspace allocators during graph capture can legally alias a PDL
    predecessor's dead input or output slots onto these buffers, creating a WAR
    hazard unless ``wait_pdl=True``).
    """

    max_tokens = SPLIT_LAGGED_FUSED_MAX_TOKENS
    num_threads = 256

    def __init__(
        self,
        hidden: int,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        *,
        num_ctas: int | None = None,
        use_pdl: bool = True,
        wait_pdl: bool = True,
        has_done_flag: bool = False,
    ):
        self.hidden = int(hidden)
        self.k_total = 4 * self.hidden
        self.total_splits = self.hidden // 32
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.use_pdl = bool(use_pdl)
        self.wait_pdl = bool(wait_pdl)
        self.has_done_flag = bool(has_done_flag)
        if num_ctas is None:
            resolved_sms = _resolve_active_sm_count()
            self.num_ctas = readonly_fn_fused_m18_grid_ctas(
                self.hidden,
                _SPLIT_LAGGED_CLUSTER_REF_SMS if resolved_sms is None else resolved_sms,
                concurrent_consumer=self.has_done_flag,
            )
        else:
            self.num_ctas = int(num_ctas)
        if (
            self.num_ctas < 1
            or self.num_ctas > self.total_splits
            or (self.total_splits % self.num_ctas) != 0
        ):
            raise ValueError(
                f"ReadOnlyFnFusedM18 num_ctas must evenly divide {self.total_splits}, got {self.num_ctas}"
            )
        self.k_steps = self.total_splits // self.num_ctas

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        done_flag_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            res_ptr,
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            partials_ptr,
            counter_ptr,
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(pre_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            done_flag_ptr,
            tokens,
        ).launch(
            grid=(self.num_ctas, 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_b_stage(
        self,
        fn_base: Int64,
        bbase: Uint32,
        k_base: Int32,
        stage: Int32,
        tid: Int32,
    ):
        stage_off = Uint32(stage) * Uint32(24 * 132 * 4)
        k_total_i64 = Int64(self.k_total)
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        for i in cutlass.range_constexpr(3):
            linear = i * 1024 + tid * 4
            n, k = linear // 128, linear % 128
            dst = bbase + stage_off + Uint32((n * 132 + k) * 4)
            address = fn_base + (Int64(n) * k_total_i64 + Int64(k_base + k)) * Int64(4)
            if fn_aligned:
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        partials_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        done_flag_ptr: cute.Pointer,
        tokens: Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16, cute.make_layout((8, 128), stride=(132, 1)), 16
        )
        b_stages = 2 if cutlass.const_expr(self.k_steps > 1) else 1
        b = smem.allocate_tensor(
            Float32,
            cute.make_layout((b_stages, 24, 128), stride=(24 * 132, 132, 1)),
            16,
        )
        half_sum = smem.allocate_tensor(
            Float32, cute.make_layout((8, 32), stride=(32, 1)), 16
        )
        is_last_smem = smem.allocate_tensor(
            Int32, cute.make_layout((1,), stride=(1,)), 16
        )
        a_u32 = cute.make_tensor(
            cute.recast_ptr(a.iterator, dtype=Uint32),
            cute.make_layout((8, 66), stride=(66, 1)),
        )
        bbase = shared_ptr_to_u32(b.iterator)
        fn_base = Int64(fn_ptr.toint())
        res_base = Int64(res_ptr.toint())
        res_row_bytes = Int64(self.k_total * 2)

        # Prefetch immutable fn slice 0 asynchronously before waiting on PDL producer.
        self._load_b_stage(fn_base, bbase, cta * Int32(128), Int32(0), tid)
        if cutlass.const_expr(self.use_pdl and self.wait_pdl):
            cute.arch.griddepcontrol_wait()

        tok_load = tid // 16
        tok_lane = tid % 16
        group, sub = lane // 4, lane % 4
        k_half = warp // 3
        n_grp = warp % 3
        mix = n_grp * 8 + group

        total0, total1 = Float32(0.0), Float32(0.0)
        sq_r_acc = Float32(0.0)

        for step in cutlass.range_constexpr(self.k_steps):
            cur_b = (
                Int32(step & 1) if cutlass.const_expr(self.k_steps > 1) else Int32(0)
            )
            nxt_b = Int32((step + 1) & 1)
            k_tile = cta + Int32(step * self.num_ctas)
            k_base = k_tile * Int32(128)

            # 16 threads per token load 128 contiguous BF16 values (256B coalesced)
            # in parallel with cp.async prefetch of fn.
            if tok_load < Int32(8):
                if tok_load < tokens:
                    res_addr = (
                        res_base
                        + Int64(tok_load) * res_row_bytes
                        + Int64(k_base + tok_lane * 8) * Int64(2)
                    )
                    if cutlass.const_expr(self.wait_pdl):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(res_addr)
                    else:
                        rw0, rw1, rw2, rw3 = ld_global_cg_v4_u32(res_addr)
                    a_u32[tok_load, tok_lane * 4 + 0] = rw0
                    a_u32[tok_load, tok_lane * 4 + 1] = rw1
                    a_u32[tok_load, tok_lane * 4 + 2] = rw2
                    a_u32[tok_load, tok_lane * 4 + 3] = rw3
                    x0 = u32_as_f32(rw0 << Uint32(16))
                    x1 = u32_as_f32(rw0 & Uint32(0xFFFF0000))
                    x2 = u32_as_f32(rw1 << Uint32(16))
                    x3 = u32_as_f32(rw1 & Uint32(0xFFFF0000))
                    x4 = u32_as_f32(rw2 << Uint32(16))
                    x5 = u32_as_f32(rw2 & Uint32(0xFFFF0000))
                    x6 = u32_as_f32(rw3 << Uint32(16))
                    x7 = u32_as_f32(rw3 & Uint32(0xFFFF0000))
                    sq_r_acc = sq_r_acc + (
                        x0 * x0
                        + x1 * x1
                        + x2 * x2
                        + x3 * x3
                        + x4 * x4
                        + x5 * x5
                        + x6 * x6
                        + x7 * x7
                    )
                else:
                    a_u32[tok_load, tok_lane * 4 + 0] = Uint32(0)
                    a_u32[tok_load, tok_lane * 4 + 1] = Uint32(0)
                    a_u32[tok_load, tok_lane * 4 + 2] = Uint32(0)
                    a_u32[tok_load, tok_lane * 4 + 3] = Uint32(0)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if cutlass.const_expr(step + 1 < self.k_steps):
                next_k_tile = cta + Int32((step + 1) * self.num_ctas)
                self._load_b_stage(fn_base, bbase, next_k_tile * Int32(128), nxt_b, tid)

            if warp < Int32(6):
                hi0, hi1, hi2, hi3 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                lo0, lo1, lo2, lo3 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                for kk in cutlass.range_constexpr(8):
                    k0 = (k_half * 8 + kk) * 8 + sub
                    k1 = k0 + 4
                    a0 = f32_to_raw_bits(Float32(a[group, k0]))
                    a2 = f32_to_raw_bits(Float32(a[group, k1]))
                    b0 = Float32(b[cur_b, mix, k0])
                    b1 = Float32(b[cur_b, mix, k1])
                    h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                    hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                        hi0, hi1, hi2, hi3, a0, Uint32(0), a2, Uint32(0), h0, h1
                    )
                    lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                        lo0,
                        lo1,
                        lo2,
                        lo3,
                        a0,
                        Uint32(0),
                        a2,
                        Uint32(0),
                        _tf32_residual_bits(b0, h0),
                        _tf32_residual_bits(b1, h1),
                    )
                    if const_expr(kk % 4 == 3):
                        total0 += hi0 + lo0
                        total1 += hi1 + lo1
                        hi0, hi1, hi2, hi3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        lo0, lo1, lo2, lo3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
            if const_expr(self.k_steps > 1 and step + 1 < self.k_steps):
                cute.arch.sync_threads()

        # Combine K-half warps (warps 3..5 -> warps 0..2) and reduce sq_r across 16 threads/token.
        if warp >= Int32(3) and warp < Int32(6):
            n0 = n_grp * 8 + sub * 2
            half_sum[group, n0] = total0
            half_sum[group, n0 + 1] = total1
        sq_r = sq_r_acc
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=8)
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=4)
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=2)
        sq_r = sq_r + cute.arch.shuffle_sync_bfly(sq_r, offset=1)
        cute.arch.sync_threads()

        if warp < Int32(3) and group < tokens:
            n0 = n_grp * 8 + sub * 2
            pbase = (Int64(group) * Int64(self.num_ctas) + Int64(cta)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase + Int64(n0 + 1)] = total0 + half_sum[group, n0]
            partials[pbase + Int64(n0 + 2)] = total1 + half_sum[group, n0 + 1]
        if tok_load < tokens and tok_lane == Int32(0):
            pbase = (Int64(tok_load) * Int64(self.num_ctas) + Int64(cta)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase] = sq_r

        # Deadlock-free last-CTA election on caller-owned arrive_counter.
        cute.arch.sync_threads()
        if tid == Int32(0):
            counter_addr = Int64(counter_ptr.toint())
            prev = _atomic_add_acq_rel_gpu_i32(counter_addr, Int32(1))
            if prev == Int32(self.num_ctas - 1):
                _st_relaxed_gpu_i32(counter_addr, Int32(0))
                is_last_smem[0] = Int32(1)
            else:
                is_last_smem[0] = Int32(0)
        cute.arch.sync_threads()

        # Last CTA reduces all num_ctas partials and runs register-only 4x4 Sinkhorn.
        if is_last_smem[0] != Int32(0):
            partials_base = Int64(partials_ptr.toint())
            if tokens == Int32(1):
                # All 8 warps cooperatively reduce token 0's partials (unrolled).
                if lane < Int32(25):
                    w_acc = Float32(0.0)
                    if const_expr(self.num_ctas % 8 == 0):
                        for step_s in cutlass.range_constexpr(self.num_ctas // 8):
                            s_idx = Int32(step_s * 8) + warp
                            idx = Int64(s_idx) * Int64(_PARTIAL_STRIDE) + Int64(lane)
                            w_acc += ld_global_cg_f32(partials_base + idx * Int64(4))
                    else:
                        s_idx = warp
                        while s_idx < Int32(self.num_ctas):
                            idx = Int64(s_idx) * Int64(_PARTIAL_STRIDE) + Int64(lane)
                            w_acc += ld_global_cg_f32(partials_base + idx * Int64(4))
                            s_idx += Int32(8)
                    half_sum[warp, lane] = w_acc
                cute.arch.sync_threads()
                if warp == Int32(0):
                    value = Float32(0.0)
                    if lane < Int32(25):
                        for w in cutlass.range_constexpr(8):
                            value += half_sum[w, lane]
                    self._finalize_row_warp(
                        Int32(0),
                        lane,
                        value,
                        scale,
                        bias,
                        pre,
                        post,
                        comb,
                    )
            else:
                # 1 warp per token in parallel across all 8 warps (4-way pipelined L2 loads).
                if warp < tokens:
                    value = Float32(0.0)
                    if lane < Int32(25):
                        row_base = Int64(warp) * Int64(self.num_ctas)
                        if const_expr(self.num_ctas % 4 == 0):
                            for s4 in cutlass.range_constexpr(self.num_ctas // 4):
                                sb = row_base + Int64(s4 * 4)
                                v0 = ld_global_cg_f32(
                                    partials_base
                                    + (sb * Int64(_PARTIAL_STRIDE) + Int64(lane))
                                    * Int64(4)
                                )
                                v1 = ld_global_cg_f32(
                                    partials_base
                                    + (
                                        (sb + Int64(1)) * Int64(_PARTIAL_STRIDE)
                                        + Int64(lane)
                                    )
                                    * Int64(4)
                                )
                                v2 = ld_global_cg_f32(
                                    partials_base
                                    + (
                                        (sb + Int64(2)) * Int64(_PARTIAL_STRIDE)
                                        + Int64(lane)
                                    )
                                    * Int64(4)
                                )
                                v3 = ld_global_cg_f32(
                                    partials_base
                                    + (
                                        (sb + Int64(3)) * Int64(_PARTIAL_STRIDE)
                                        + Int64(lane)
                                    )
                                    * Int64(4)
                                )
                                value += (v0 + v1) + (v2 + v3)
                        else:
                            for s in cutlass.range(self.num_ctas):
                                idx = (row_base + Int64(s)) * Int64(
                                    _PARTIAL_STRIDE
                                ) + Int64(lane)
                                value += ld_global_cg_f32(
                                    partials_base + idx * Int64(4)
                                )
                    self._finalize_row_warp(
                        warp,
                        lane,
                        value,
                        scale,
                        bias,
                        pre,
                        post,
                        comb,
                        tokens=tokens,
                    )
            if cutlass.const_expr(self.has_done_flag):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    st_release_gpu_u32(Int64(done_flag_ptr.toint()), Uint32(1))
            if const_expr(self.use_pdl and self.wait_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _sinkhorn_lane0(
        self,
        row_fin: Int32,
        lane: Int32,
        value: Float32,
        inv: Float32,
        scale: cute.Tensor,
        bias: cute.Tensor,
        comb: cute.Tensor,
    ):
        _sinkhorn_4x4_lane0(
            row_fin,
            lane,
            value,
            inv,
            scale,
            bias,
            comb,
            Float32(self.hc_eps),
            self.sinkhorn_iters,
        )

    @cute.jit
    def _sinkhorn_warp_parallel(
        self,
        row_fin: Int32,
        lane: Int32,
        value: Float32,
        inv: Float32,
        scale: cute.Tensor,
        bias: cute.Tensor,
        comb: cute.Tensor,
    ):
        _sinkhorn_4x4_warp_parallel(
            row_fin,
            lane,
            value,
            inv,
            scale,
            bias,
            comb,
            Float32(self.hc_eps),
            self.sinkhorn_iters,
        )

    @cute.jit
    def _finalize_row_warp(
        self,
        row_fin: Int32,
        lane: Int32,
        value: Float32,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32 | None = None,
    ):
        square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
        inv = cute.math.rsqrt(
            square / Float32(self.k_total) + Float32(self.rms_eps),
            fastmath=True,
        )
        prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
        postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
        if lane < Int32(4):
            pre[Int64(row_fin) * Int64(4) + Int64(lane)] = Float32(1.0) / (
                Float32(1.0)
                + cute.math.exp(
                    -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                    fastmath=True,
                )
            ) + Float32(self.hc_eps)
            post[Int64(row_fin) * Int64(4) + Int64(lane)] = Float32(2.0) / (
                Float32(1.0)
                + cute.math.exp(
                    -(
                        postvalue * inv * Float32(scale[1])
                        + Float32(bias[lane + Int32(4)])
                    ),
                    fastmath=True,
                )
            )
        if const_expr(tokens is None):
            self._sinkhorn_lane0(row_fin, lane, value, inv, scale, bias, comb)
        else:
            if tokens <= Int32(4):
                self._sinkhorn_lane0(row_fin, lane, value, inv, scale, bias, comb)
            else:
                self._sinkhorn_warp_parallel(
                    row_fin, lane, value, inv, scale, bias, comb
                )


def _cluster_post_y_norm_context_key(
    ordinal: int,
    hidden: int,
    pre_only: bool,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    emit_mxfp8_dense: bool = False,
    min_amax: float = 0.0,
    emit_scale_rows: bool | None = None,
    use_pdl: bool = True,
    early_pdl: bool = True,
):
    if cluster_size is not None:
        return ()
    return _post_ynorm_cluster_env_overrides()


def _validate_mxfp8_scale_buffers(
    tokens: int,
    hidden: int,
    *,
    emit_mxfp8: bool,
    emit_mxfp8_dense: bool,
    emit_scale_rows: bool,
    a_values,
    a_scales,
    a_scales_mma,
) -> None:
    if emit_mxfp8:
        if a_values is None:
            raise ValueError("emit_mxfp8=True requires a_values to be allocated")
        required_val_bytes = tokens * hidden
        actual_val_bytes = int(a_values.numel()) * int(a_values.element_size())
        if actual_val_bytes < required_val_bytes:
            raise ValueError(
                f"a_values requires at least {required_val_bytes} bytes "
                f"for tokens={tokens}, hidden={hidden}, got {actual_val_bytes}"
            )
    if emit_mxfp8 and emit_scale_rows:
        if a_scales is None:
            raise ValueError("emit_scale_rows=True requires a_scales to be allocated")
        if not a_scales.is_contiguous():
            raise ValueError("a_scales must be contiguous")
        required_scale_bytes = tokens * (hidden // 32)
        actual_scale_bytes = int(a_scales.numel()) * int(a_scales.element_size())
        if actual_scale_bytes < required_scale_bytes:
            raise ValueError(
                f"a_scales requires at least {required_scale_bytes} bytes "
                f"for tokens={tokens}, hidden={hidden}, got {actual_scale_bytes}"
            )
        if a_scales.numel() > 0 and int(a_scales.data_ptr()) % 4 != 0:
            raise ValueError("a_scales must be 4-byte aligned")
    if emit_mxfp8_dense:
        if a_scales_mma is None:
            raise ValueError(
                "emit_mxfp8_dense=True requires a_scales_mma to be allocated"
            )
        required_mma_bytes = ((tokens + 127) // 128) * ((hidden // 32 + 3) // 4) * 512
        actual_mma_bytes = int(a_scales_mma.numel()) * int(a_scales_mma.element_size())
        if actual_mma_bytes < required_mma_bytes:
            raise ValueError(
                f"a_scales_mma requires at least {required_mma_bytes} bytes "
                f"for tokens={tokens}, hidden={hidden}, got {actual_mma_bytes}"
            )
        if a_scales_mma.numel() > 0 and int(a_scales_mma.data_ptr()) % 4 != 0:
            raise ValueError("a_scales_mma must be 4-byte aligned")


@program_cache(context_key=_cluster_post_y_norm_context_key)
def _compile_cluster_post_y_norm(
    ordinal: int,
    hidden: int,
    pre_only: bool,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    emit_mxfp8_dense: bool = False,
    min_amax: float = 0.0,
    emit_scale_rows: bool | None = None,
    use_pdl: bool = True,
    early_pdl: bool = True,
):
    hidden = int(hidden)
    pre_only = bool(pre_only)
    norm_eps = float(norm_eps)
    norm_is_bf16 = norm_dtype == torch.bfloat16
    emit_mxfp8_dense = bool(emit_mxfp8_dense)
    emit_mxfp8 = bool(emit_mxfp8) or emit_mxfp8_dense
    emit_scale_rows_resolved = (
        (not emit_mxfp8_dense) if emit_scale_rows is None else bool(emit_scale_rows)
    )
    min_amax = float(min_amax)
    use_pdl = bool(use_pdl)
    early_pdl = bool(early_pdl)
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    cluster_sizes = (8, 4, 2, 1) if cluster_size is None else (int(cluster_size),)
    cluster4_max_m_override, cluster2_max_m_override = (
        _post_ynorm_cluster_env_overrides() if cluster_size is None else (None, None)
    )

    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(norm_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    compiled_by_cluster: dict[int, object] = {}
    with torch.cuda.device(ordinal):
        for cs in cluster_sizes:
            kernel = ClusterMhcPostYNorm(
                hidden,
                pre_only,
                norm_eps,
                norm_is_bf16,
                cluster_size=cs,
                emit_mxfp8=emit_mxfp8,
                emit_mxfp8_dense=emit_mxfp8_dense,
                min_amax=min_amax,
                emit_scale_rows=emit_scale_rows_resolved,
                use_pdl=use_pdl,
                early_pdl=early_pdl,
            )
            key = (
                hidden,
                pre_only,
                norm_eps,
                "bf16" if norm_is_bf16 else "fp32",
                cs,
                emit_mxfp8,
                emit_mxfp8_dense,
                min_amax,
                emit_scale_rows_resolved,
                use_pdl,
                early_pdl,
            )
            compiled_by_cluster[cs] = b12x_compile(
                kernel,
                *fake,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.cluster_post_y_norm", 9, key
                ),
            )
    fixed_raw = (
        compiled_by_cluster[cluster_sizes[0]] if len(cluster_sizes) == 1 else None
    )

    def run(
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        a_values=None,
        a_scales=None,
        a_scales_mma=None,
        stream=None,
    ):
        tokens = int(residual.shape[0])
        if tokens == 0:
            return
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        if fixed_raw is not None:
            raw = fixed_raw
        else:
            residual_device = getattr(residual, "device", None)
            sm_device = (
                residual_device
                if isinstance(residual_device, torch.device)
                and residual_device.type == "cuda"
                else ordinal
            )
            eff_sm_count = _available_sm_count(sm_device, stream=stream_int)
            c8_max, c4_max, c2_max = _split_lagged_cluster_thresholds(
                eff_sm_count,
                cluster4_max_m_override=cluster4_max_m_override,
                cluster2_max_m_override=cluster2_max_m_override,
            )
            raw = compiled_by_cluster[
                _select_split_lagged_cluster_size(
                    tokens,
                    cluster8_max_m=c8_max,
                    cluster4_max_m=c4_max,
                    cluster2_max_m=c2_max,
                )
            ]
        x_t = residual if pre_only else x
        pp_t = incoming if pre_only else prev_post
        pc_t = incoming if pre_only else prev_comb
        _validate_mxfp8_scale_buffers(
            tokens,
            hidden,
            emit_mxfp8=emit_mxfp8,
            emit_mxfp8_dense=emit_mxfp8_dense,
            emit_scale_rows=emit_scale_rows_resolved,
            a_values=a_values,
            a_scales=a_scales,
            a_scales_mma=a_scales_mma,
        )
        if emit_mxfp8:
            _check_split_mxfp8(
                a_values,
                a_scales,
                tokens,
                hidden,
                residual,
                x_t,
                pp_t,
                pc_t,
                incoming,
                norm_weight,
                out,
                y,
                emit_scale_rows=emit_scale_rows_resolved,
                emit_dense=emit_mxfp8_dense,
                a_scales_mma=a_scales_mma,
            )
        av_t = a_values if (emit_mxfp8 and a_values is not None) else y
        as_t = (
            a_scales
            if (emit_mxfp8 and emit_scale_rows_resolved and a_scales is not None)
            else y
        )
        am_t = a_scales_mma if (emit_mxfp8_dense and a_scales_mma is not None) else as_t
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16, x_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16,
                    residual.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32, pp_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, pc_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    incoming.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    norm_cute_dt,
                    norm_weight.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, y.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint32, av_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8, as_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint8, am_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                Int32(tokens),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    return attach_programs(run, *compiled_by_cluster.values())


def compile_cluster_post_y_norm(
    ordinal: int,
    hidden: int,
    pre_only: bool,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    emit_mxfp8_dense: bool = False,
    min_amax: float = 0.0,
    emit_scale_rows: bool | None = None,
    use_pdl: bool | None = None,
    early_pdl: bool | None = None,
):
    if _is_sm89_device(int(ordinal)):
        if emit_mxfp8_dense or (
            emit_mxfp8 and (min_amax != 0.0 or emit_scale_rows is False)
        ):
            raise ValueError("SM89 split mHC emits compact MXFP8 scales only")
        if use_pdl or early_pdl:
            raise ValueError("SM89 split mHC does not support PDL")
        if os.environ.get("B12X_MHC_POSTY_NUM_CTAS", "").strip() not in ("", "1"):
            raise ValueError("SM89 requires B12X_MHC_POSTY_NUM_CTAS=1")
        if cluster_size is not None and int(cluster_size) not in (1, 2, 4, 8):
            raise ValueError("SM89 split mHC requires a cluster size cap of 1, 2, 4 or 8")
        return _build_sm89_post_y_norm(
            ordinal=int(ordinal),
            hidden=int(hidden),
            pre_only=bool(pre_only),
            norm_eps=float(norm_eps),
            norm_dtype=norm_dtype,
            emit_mxfp8=bool(emit_mxfp8),
            w11b=sm89_mhc_split_w11b_enabled(),
        )
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MHC_SPLIT_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    resolved_early_pdl = (
        mhc_posty_early_pdl_enabled() if early_pdl is None else bool(early_pdl)
    )
    return _compile_cluster_post_y_norm(
        ordinal,
        hidden,
        pre_only,
        norm_eps,
        norm_dtype,
        cluster_size=cluster_size,
        emit_mxfp8=emit_mxfp8,
        emit_mxfp8_dense=emit_mxfp8_dense,
        min_amax=min_amax,
        emit_scale_rows=emit_scale_rows,
        use_pdl=resolved_pdl,
        early_pdl=resolved_early_pdl,
    )


compile_cluster_post_y_norm.cache_clear = _compile_cluster_post_y_norm.cache_clear
compile_cluster_post_y_norm.cache_info = _compile_cluster_post_y_norm.cache_info


def _readonly_fn_cache_context_key(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    *,
    max_tokens: int | None = None,
    m8_grid_ctas: int | None = None,
    wide_grid_ctas: int | None = None,
    m8_k_steps: int | None = None,
    ro_k_steps: int | None = None,
    wait_pdl: bool = True,
    has_done_flag: bool = False,
):
    # Accepted to match compile_readonly_fn_sinkhorn's signature for program_cache;
    # wait_pdl and has_done_flag are hashed via kwargs in functools._make_key and KernelCompileSpec.
    del wait_pdl, has_done_flag
    offline = _offline_compile_active()
    if _is_sm89_device(int(ordinal)):
        return ("sm89", _sm89_adaptive_projection(), offline)
    for name, grid, steps in (
        ("m8_grid_ctas", m8_grid_ctas, m8_k_steps),
        ("wide_grid_ctas", wide_grid_ctas, ro_k_steps),
    ):
        if grid is not None and (
            not 1 <= int(grid) <= int(hidden) // 32 or steps is not None
        ):
            raise ValueError(
                f"{name} must be in [1, {int(hidden) // 32}] without a K-step override"
            )
    need_fused_m18 = (
        max_tokens is None or int(max_tokens) <= SPLIT_LAGGED_FUSED_MAX_TOKENS
    )
    auto_fused_m18 = need_fused_m18 and (
        m8_grid_ctas is None or (int(hidden) // 32) % int(m8_grid_ctas) != 0
    )
    sm_count = (
        _available_sm_count(ordinal)
        if (m8_grid_ctas is None or wide_grid_ctas is None or auto_fused_m18)
        else None
    )
    return (
        None
        if m8_grid_ctas is not None
        else mhc_ro_m8_k_steps(hidden, k_steps=m8_k_steps),
        None
        if wide_grid_ctas is not None
        else mhc_ro_k_steps(hidden, k_steps=ro_k_steps),
        sm_count,
        offline,
        target_arch_major_minor() if offline else None,
    )


def _validate_flag_word(name: str, tensor: torch.Tensor, device: torch.device) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (torch.int32, torch.uint32):
        raise ValueError(f"{name} requires dtype int32 or uint32, got {tensor.dtype}")
    if not tensor.is_contiguous() or tensor.numel() < 1:
        raise ValueError(f"{name} must be a non-empty contiguous tensor")
    if tensor.data_ptr() % 4 != 0:
        raise ValueError(f"{name} must be 4-byte aligned")


@program_cache(context_key=_readonly_fn_cache_context_key)
def compile_readonly_fn_sinkhorn(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    *,
    max_tokens: int | None = None,
    m8_grid_ctas: int | None = None,
    wide_grid_ctas: int | None = None,
    m8_k_steps: int | None = None,
    ro_k_steps: int | None = None,
    wait_pdl: bool = True,
    has_done_flag: bool = False,
):
    """Compile cached read-only ``residual_out @ fn.T`` + Sinkhorn runners.

    Synchronization preconditions for ``arrive_counter`` and ``has_done_flag=True``:
    - ``arrive_counter`` MUST be zero-initialized before first launch whenever
      supplied (both ``ReadOnlyFnFusedM18`` and multi-token ``_SplitFinalize``
      with ``has_done_flag=True``); the last arriving CTA resets it to ``0`` on
      completion so static CUDA-graph replays require no per-replay memset.
    - When ``has_done_flag=True``, the final finalizing CTA in ``ReadOnlyFnFusedM18``
      (``M <= 8``) or ``_SplitFinalize`` (``M > 8`` or split path) writes ``1`` to the
      caller-owned 32-bit GPU ``done_flag`` via ``st.release.gpu.global.u32`` after
      all ``pre_out``, ``post_out``, and ``comb_out`` stores complete. ``done_flag``
      is a level-set word that MUST be initialized to ``0`` before first launch;
      concurrent consumers on another stream MUST synchronize via GPU-scope acquire
      loads (``ld.acquire.gpu``) observing ``1`` and reset ``done_flag`` to ``0``
      before the next producer fork.
    - Calling the returned runner with ``tokens == 0`` returns early without
      launching kernels or signaling ``done_flag``.
    - At most one in-flight launch may share a given ``arrive_counter`` /
      ``done_flag`` pair across streams.

    PDL precondition when ``wait_pdl=False``:
    ``ReadOnlyFn{PartialM8,Partial,FusedM18}`` remain launched with ``use_pdl=True``
    so they can overlap with an *unrelated* preceding PDL kernel on the same stream,
    while omitting ``griddepcontrol_wait()`` and ``griddepcontrol_launch_dependents()``
    and reading ``residual_out`` via L1-bypassing ``ld_global_cg_v4_u32``.
    ``_SplitFinalize`` is compiled with ``use_pdl=wait_pdl`` to match. Callers MUST
    guarantee that ``residual_out`` is already L2-visible before the immediately
    preceding PDL kernel on the same stream fires ``launch_dependents()`` (never
    immediately after a same-stream ``residual_out`` producer like
    ``ClusterMhcPostYNorm(early_pdl=True)``) and that all output/scratch buffers
    (``partials``, ``arrive_counter``, ``done_flag``, ``pre_out``, ``post_out``,
    ``comb_out``) are physically disjoint from that predecessor (liveness-reusing
    scratch/workspace allocators during graph capture can legally alias a PDL
    predecessor's dead input or output slots onto these buffers, creating a WAR
    hazard unless ``wait_pdl=True``).
    """
    if _is_sm89_device(int(ordinal)):
        if any(
            v is not None
            for v in (m8_grid_ctas, wide_grid_ctas, m8_k_steps, ro_k_steps)
        ):
            raise ValueError("SM89 split mHC does not support grid or K-step overrides")
        if has_done_flag:
            raise ValueError("SM89 split mHC does not support done_flag")
        return _build_sm89_readonly_fn_sinkhorn(
            int(ordinal),
            int(hidden),
            float(rms_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            max_tokens,
            _sm89_adaptive_projection(),
        )
    hidden = int(hidden)
    rms_eps = float(rms_eps)
    hc_eps = float(hc_eps)
    sinkhorn_iters = int(sinkhorn_iters)
    wait_pdl = bool(wait_pdl)
    has_done_flag = bool(has_done_flag)
    if max_tokens is not None:
        max_tokens = int(max_tokens)
        if not 1 <= max_tokens <= SPLIT_LAGGED_MAX_TOKENS:
            raise ValueError(
                f"max_tokens must be in [1, {SPLIT_LAGGED_MAX_TOKENS}], got {max_tokens}"
            )
        need_m8 = max_tokens <= 8
        need_wide = max_tokens > 8
        need_fused_m18 = max_tokens <= SPLIT_LAGGED_FUSED_MAX_TOKENS
    else:
        need_m8 = True
        need_wide = True
        need_fused_m18 = True

    sm_count = None
    if m8_grid_ctas is None or wide_grid_ctas is None or need_fused_m18:
        sm_count = _available_sm_count(ordinal)
        if sm_count is None:
            sm_count = int(get_active_sm_count(ordinal))
    m8_num_partials = (
        readonly_fn_m8_grid_ctas(hidden, sm_count, k_steps=m8_k_steps)
        if m8_grid_ctas is None
        else int(m8_grid_ctas)
    )
    wide_num_partials = (
        readonly_fn_wide_grid_ctas(hidden, sm_count, k_steps=ro_k_steps)
        if wide_grid_ctas is None
        else int(wide_grid_ctas)
    )
    total_splits = hidden // 32
    fused_m18_ctas = None
    if need_fused_m18:
        if m8_grid_ctas is not None and total_splits % int(m8_grid_ctas) == 0:
            fused_m18_ctas = int(m8_grid_ctas)
        else:
            fused_m18_ctas = readonly_fn_fused_m18_grid_ctas(
                hidden, sm_count, concurrent_consumer=has_done_flag
            )

    fake_p = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    fake_f = (
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    fake_fused = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    raw_partial_m8 = None
    raw_partial_wide = None
    raw_finalize_m8 = None
    raw_finalize_wide = None
    raw_fused_m18 = None
    m8_fin = None
    programs = []
    with torch.cuda.device(ordinal):
        if need_m8:
            raw_partial_m8 = b12x_compile(
                ReadOnlyFnPartialM8(
                    hidden, num_partials=m8_num_partials, wait_pdl=wait_pdl
                ),
                *fake_p,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.readonly_fn_partial_m8",
                    8,
                    (hidden, m8_num_partials, wait_pdl),
                ),
            )
            programs.append(raw_partial_m8)
            m8_fin = _SplitFinalize(
                hidden,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
                num_partials=m8_num_partials,
                use_pdl=wait_pdl,
                has_done_flag=has_done_flag,
                use_lane0_sinkhorn=True,
            )
            raw_finalize_m8 = b12x_compile(
                m8_fin,
                *fake_f,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.split_finalize",
                    7,
                    (
                        hidden,
                        m8_num_partials,
                        rms_eps,
                        hc_eps,
                        sinkhorn_iters,
                        wait_pdl,
                        has_done_flag,
                        m8_fin.use_lane0_sinkhorn,
                    ),
                ),
            )
            programs.append(raw_finalize_m8)
        if need_wide:
            raw_partial_wide = b12x_compile(
                ReadOnlyFnPartial(
                    hidden, num_partials=wide_num_partials, wait_pdl=wait_pdl
                ),
                *fake_p,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.readonly_fn_partial",
                    8,
                    (hidden, wide_num_partials, wait_pdl),
                ),
            )
            programs.append(raw_partial_wide)
            wide_fin = _SplitFinalize(
                hidden,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
                num_partials=wide_num_partials,
                use_pdl=wait_pdl,
                has_done_flag=has_done_flag,
            )
            if (
                raw_finalize_m8 is not None
                and m8_fin is not None
                and m8_num_partials == wide_num_partials
                and wide_fin.use_lane0_sinkhorn == m8_fin.use_lane0_sinkhorn
            ):
                raw_finalize_wide = raw_finalize_m8
            else:
                raw_finalize_wide = b12x_compile(
                    wide_fin,
                    *fake_f,
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "norm.mhc.split_finalize",
                        7,
                        (
                            hidden,
                            wide_num_partials,
                            rms_eps,
                            hc_eps,
                            sinkhorn_iters,
                            wait_pdl,
                            has_done_flag,
                            wide_fin.use_lane0_sinkhorn,
                        ),
                    ),
                )
                programs.append(raw_finalize_wide)
        if need_fused_m18:
            raw_fused_m18 = b12x_compile(
                ReadOnlyFnFusedM18(
                    hidden,
                    rms_eps,
                    hc_eps,
                    sinkhorn_iters,
                    num_ctas=fused_m18_ctas,
                    use_pdl=True,
                    wait_pdl=wait_pdl,
                    has_done_flag=has_done_flag,
                ),
                *fake_fused,
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.readonly_fn_fused_m18",
                    9,
                    (
                        hidden,
                        fused_m18_ctas,
                        rms_eps,
                        hc_eps,
                        sinkhorn_iters,
                        True,
                        wait_pdl,
                        has_done_flag,
                    ),
                ),
            )
            programs.append(raw_fused_m18)

    def run(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_out,
        post_out,
        comb_out,
        stream=None,
        *,
        arrive_counter=None,
        done_flag=None,
    ):
        tokens = int(residual_out.shape[0])
        if tokens == 0:
            return
        limit = max_tokens if max_tokens is not None else SPLIT_LAGGED_MAX_TOKENS
        if tokens > limit:
            raise ValueError(
                f"split-lagged mHC supports at most {limit} tokens, got {tokens}"
            )
        if has_done_flag:
            if done_flag is None:
                raise ValueError(
                    "split-lagged mHC runner compiled with has_done_flag=True requires done_flag"
                )
            _validate_flag_word("done_flag", done_flag, residual_out.device)
        elif done_flag is not None:
            raise ValueError(
                "split-lagged mHC runner compiled with has_done_flag=False does not accept done_flag"
            )
        if arrive_counter is not None:
            _validate_flag_word("arrive_counter", arrive_counter, residual_out.device)
        if (
            done_flag is not None
            and arrive_counter is not None
            and overlaps(done_flag, arrive_counter)
        ):
            raise ValueError(
                "split-lagged mHC done_flag and arrive_counter must not alias"
            )
        if done_flag is not None or arrive_counter is not None:
            other_operands = (
                ("partials", partials),
                ("pre_out", pre_out),
                ("post_out", post_out),
                ("comb_out", comb_out),
                ("residual_out", residual_out),
                ("fn", fn),
                ("scale", scale),
                ("bias", bias),
            )
            for flag_name, flag_tensor in (
                ("done_flag", done_flag),
                ("arrive_counter", arrive_counter),
            ):
                if flag_tensor is None:
                    continue
                for other_name, other_tensor in other_operands:
                    if overlaps(flag_tensor, other_tensor):
                        raise ValueError(
                            f"split-lagged mHC {flag_name} must not alias {other_name}"
                        )
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        cs = cuda_stream_from_int_or_current(stream_int)
        use_fused_m18 = (
            arrive_counter is not None
            and raw_fused_m18 is not None
            and tokens <= SPLIT_LAGGED_FUSED_MAX_TOKENS
        )
        if use_fused_m18:
            if (
                arrive_counter.dtype != torch.int32
                or arrive_counter.numel() < 1
                or arrive_counter.device != residual_out.device
                or not arrive_counter.is_contiguous()
                or arrive_counter.data_ptr() % 4
                or any(
                    overlaps(arrive_counter, t)
                    for t in (residual_out, fn, scale, bias, pre_out, post_out, comb_out)
                )
            ):
                raise ValueError("arrive_counter requires separate aligned int32 storage")
            required_partials = fused_m18_ctas
        elif tokens <= 8 and raw_partial_m8 is not None:
            raw_partial = raw_partial_m8
            raw_finalize = raw_finalize_m8
            required_partials = m8_num_partials
        elif raw_partial_wide is not None:
            raw_partial = raw_partial_wide
            raw_finalize = raw_finalize_wide
            required_partials = wide_num_partials
        else:
            raise ValueError(
                f"split-lagged mHC runner was compiled for tokens <= 8, got {tokens}"
            )
        if (
            has_done_flag
            and not use_fused_m18
            and tokens > 1
            and arrive_counter is None
        ):
            raise ValueError(
                "split-lagged mHC multi-token _SplitFinalize with has_done_flag=True requires arrive_counter"
            )
        _check_partials(
            partials,
            tokens,
            required_partials,
            residual_out,
            fn,
            scale,
            bias,
            pre_out,
            post_out,
            comb_out,
            arrive_counter,
        )
        p_ptr = make_ptr(
            Float32, partials.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        if use_fused_m18:
            done_addr = done_flag.data_ptr() if has_done_flag else 0
            run_compiled(
                raw_fused_m18,
                (
                    make_ptr(
                        BFloat16,
                        residual_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                    ),
                    p_ptr,
                    make_ptr(
                        Int32,
                        arrive_counter.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        scale.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        bias.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        pre_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        post_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        comb_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Uint32,
                        done_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    Int32(tokens),
                    cs,
                ),
            )
            return
        run_compiled(
            raw_partial,
            (
                make_ptr(
                    BFloat16,
                    residual_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                p_ptr,
                Int32(tokens),
                cs,
            ),
        )
        counter_addr = arrive_counter.data_ptr() if arrive_counter is not None else 0
        done_addr = done_flag.data_ptr() if has_done_flag else 0
        run_compiled(
            raw_finalize,
            (
                p_ptr,
                make_ptr(
                    Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, bias.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, pre_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    post_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    comb_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Int32,
                    counter_addr,
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    done_addr,
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int32(tokens),
                cs,
            ),
        )

    return attach_programs(run, *programs)


def _cluster_allreduce_threads(hidden_size: int, cluster_size: int) -> int | None:
    """Return CTA thread count for ``ClusterMhcAllReducePostYNorm``, or None if invalid."""
    cs = int(cluster_size)
    packs = int(hidden_size) // 8
    if not _is_legal_cluster_allreduce_size(packs, cs):
        return None
    packs_per_cta = packs // cs
    threads = ((packs_per_cta + 31) // 32) * 32
    if threads > 1024 or (threads // 32) > 32:
        return None
    return threads


def _cluster_allreduce_required_regimes(
    max_tokens: int,
    cluster_size: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return worst-case ``(cluster_size, row_blocks)`` grid regimes for ``1..max_tokens``."""
    max_tokens_i = int(max_tokens)
    row_blocks = _cluster_ar_row_blocks(max_tokens_i)
    if cluster_size is not None:
        return ((int(cluster_size), row_blocks),)
    regimes: list[tuple[int, int]] = [
        (
            _MAX_CLUSTER_ALLREDUCE_SIZE,
            min(max_tokens_i, _CLUSTER_AR_MHC_CLUSTER4_MAX_TOKENS),
        )
    ]
    if max_tokens_i > _CLUSTER_AR_MHC_CLUSTER4_MAX_TOKENS:
        regimes.append((1, row_blocks))
    return tuple(regimes)


def _query_cluster_allreduce_max_resident_rows(
    raw,
    *,
    threads: int,
    cluster_size: int,
    sm_count: int,
) -> int | None:
    """Query actual co-resident row capacity for one compiled ``ClusterMhcAllReducePostYNorm``.

    Returns ``None`` when ``raw`` is a compile-only deferred placeholder without a
    loaded CUDA executable, or ``0`` when the compiled kernel cannot satisfy the
    requested cluster/block geometry on the active GPU.
    """
    from b12x._lib.compile_plan import DeferredCuTeKernel

    if isinstance(raw, DeferredCuTeKernel):
        return None
    executable = getattr(raw, "_executable", None)
    if executable is None or not getattr(executable, "kernel_info", None):
        return None
    library = cuda.CUlibrary(int(executable.library))
    cs = int(cluster_size)
    threads_i = int(threads)
    capacity: int | None = None
    for name in executable.kernel_info:
        status, compiled_kernel = cuda.cuLibraryGetKernel(library, name.encode())
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError("cannot resolve ClusterMhcAllReducePostYNorm kernel")
        status, function = cuda.cuKernelGetFunction(compiled_kernel)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError("cannot query ClusterMhcAllReducePostYNorm kernel")
        if cs > 1:
            attribute = cuda.CUlaunchAttribute()
            attribute.id = (
                cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            )
            attribute.value.clusterDim.x = cs
            attribute.value.clusterDim.y = attribute.value.clusterDim.z = 1
            config = cuda.CUlaunchConfig()
            config.gridDimX, config.gridDimY, config.gridDimZ = cs, 1, 1
            config.blockDimX, config.blockDimY, config.blockDimZ = threads_i, 1, 1
            config.sharedMemBytes = 0
            config.attrs, config.numAttrs = [attribute], 1
            status, potential = cuda.cuOccupancyMaxPotentialClusterSize(
                function, config
            )
            if status != cuda.CUresult.CUDA_SUCCESS or int(potential) < cs:
                return 0
            status, active_clusters = cuda.cuOccupancyMaxActiveClusters(
                function, config
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                return 0
            resident_rows = int(active_clusters)
        else:
            status, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                function, threads_i, 0
            )
            if status != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) < 1:
                return 0
            resident_rows = int(blocks_per_sm) * int(sm_count)
        capacity = resident_rows if capacity is None else min(capacity, resident_rows)
    return 0 if capacity is None else capacity


def supports_cluster_allreduce_post_y_norm(
    device: torch.device,
    max_tokens: int,
    hidden_size: int,
    norm_dtype: torch.dtype,
    world_size: int,
    cluster_size: int | None = None,
    *,
    compiled_kernel=None,
    available_sms: int | None = None,
    stream=None,
    eager_buffer_bytes: int | None = None,
    shard_packs: int | None = None,
) -> bool:
    """Return True when fused Lamport-sentinel AllReduce + ClusterMhcPostYNorm is supported.

    Verifies SM120+ architecture, geometry, world size, and full-grid cooperative/cluster
    residency (respecting CUDA Green Context SM partitions on ``stream`` or the current
    stream, or an explicit ``available_sms`` bound) so peer-waiting Lamport CTAs can
    never deadlock from partial grid scheduling. When ``compiled_kernel`` is supplied
    (a runner returned by ``compile_cluster_allreduce_post_y_norm`` or a compiled
    program), actual CUDA cluster/block occupancy is queried via
    ``cuOccupancyMaxActiveClusters`` / ``cuOccupancyMaxActiveBlocksPerMultiprocessor``;
    without a compiled kernel, a conservative 1-CTA/SM static bound
    (``cs * rows <= sm_count``) is enforced.

    Callers using ``PCIeOneshotAllReduce``'s default 8 MiB eager buffer fail closed
    automatically when ``eager_buffer_bytes`` and ``shard_packs`` are omitted
    (admitting up to ``max_tokens <= 585`` at ``H=7168``, ``<= 819`` at ``H=5120``,
    ``<= 1024`` at ``H=4096``). Callers that explicitly size a larger channel pass
    ``eager_buffer_bytes`` or ``shard_packs`` to unlock up to ``4096`` tokens.
    """
    max_tokens_i = int(max_tokens)
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (8, 9):
        return False
    hidden_i = int(hidden_size)
    world_i = int(world_size)
    if not (
        supports_split_lagged(device, max_tokens_i, hidden_i, norm_dtype)
        and max_tokens_i <= CLUSTER_AR_MHC_MAX_TOKENS
        and world_i in CLUSTER_AR_MHC_WORLD_SIZES
    ):
        return False
    required_packs = max_tokens_i * (hidden_i // 8)
    if eager_buffer_bytes is None and shard_packs is None:
        from b12x.comm.pcie.pcie_oneshot import DEFAULT_MAX_SIZE

        eager_buffer_bytes = DEFAULT_MAX_SIZE
    if eager_buffer_bytes is not None and int(eager_buffer_bytes) < required_packs * 16:
        return False
    if shard_packs is not None and int(shard_packs) < required_packs:
        return False
    regimes = _cluster_allreduce_required_regimes(max_tokens_i, cluster_size)
    threads_by_cs: dict[int, int] = {}
    for cs, _ in regimes:
        threads = _cluster_allreduce_threads(hidden_i, cs)
        if threads is None:
            return False
        threads_by_cs[cs] = threads
    sm_count = _available_sm_count(device, stream=stream, available_sms=available_sms)
    if sm_count is None or sm_count < 36:
        return False
    phys_sm_count = _device_sm_count(device)
    use_cached_rows = available_sms is None and (
        phys_sm_count is None or sm_count == phys_sm_count
    )
    if compiled_kernel is not None:
        cached_rows = (
            getattr(compiled_kernel, "_b12x_max_resident_rows", None)
            if use_cached_rows
            else None
        )
        compiled_by_spec = getattr(compiled_kernel, "_b12x_compiled_by_spec", None)
        for cs, rows in regimes:
            resident_rows: int | None = None
            if cached_rows is not None or compiled_by_spec is not None:
                matching_specs = [
                    spec for spec in (compiled_by_spec or cached_rows) if spec[0] == cs
                ]
                if not matching_specs:
                    return False
                for spec in matching_specs:
                    cap = None if cached_rows is None else cached_rows.get(spec)
                    if cap is None and compiled_by_spec is not None:
                        cap = _query_cluster_allreduce_max_resident_rows(
                            compiled_by_spec[spec],
                            threads=threads_by_cs[cs],
                            cluster_size=cs,
                            sm_count=sm_count,
                        )
                    if cap is None:
                        if cs * rows > sm_count:
                            return False
                    else:
                        resident_rows = (
                            cap if resident_rows is None else min(resident_rows, cap)
                        )
            else:
                resident_rows = _query_cluster_allreduce_max_resident_rows(
                    compiled_kernel,
                    threads=threads_by_cs[cs],
                    cluster_size=cs,
                    sm_count=sm_count,
                )
                if resident_rows is None:
                    if cs * rows > sm_count:
                        return False
            if resident_rows is not None and resident_rows < rows:
                return False
        return True
    # Without a compiled kernel proving >1 CTA/SM occupancy, only 1 CTA/SM
    # (cs * rows <= sm_count) is conservatively guaranteed across all launch regimes.
    return all(cs * rows <= sm_count for cs, rows in regimes)


def oneshot_channel_sentinel_params(
    channel,
    *,
    capturing: bool | None = None,
) -> tuple[int, int, int, int, bool, int]:
    """Extract Lamport-sentinel launch parameters from a live ``PCIeOneshotAllReduce`` channel.

    Returns ``(peer_table_address, signal_table_address, shard_packs,
    payload_ready_region_packs, device_slot_selection, slot_bias)``.
    """
    from b12x.comm.pcie.pcie_oneshot import (
        _enable_device_slot_selection,
        _is_current_stream_capturing,
    )

    state = channel._ext._state(channel._ptr)
    if state.eager_tables is None or state.eager_buffer_bytes is None:
        raise ValueError(
            "fused sentinel ClusterMhcAllReducePostYNorm requires staged PCIe eager buffers"
        )
    if state.plain_payload_ready_region_packs <= 0:
        raise ValueError(
            "PCIe oneshot channel does not have payload-ready Lamport sentinel storage"
        )
    is_capturing = (
        _is_current_stream_capturing(channel.device)
        if capturing is None
        else bool(capturing)
    )
    _enable_device_slot_selection(state, capturing=is_capturing)
    if state.device_slot_selection:
        peer_table_address = int(state.eager_tables[0])
    else:
        slot = state.eager_slot % 2
        state.eager_slot += 1
        peer_table_address = int(state.eager_tables[slot])
    return (
        peer_table_address,
        int(state.signal_table_address),
        int(state.eager_buffer_bytes) // 16,
        int(state.plain_payload_ready_region_packs),
        bool(state.device_slot_selection),
        int(state.slot_bias) & 1 if state.device_slot_selection else 0,
    )


@cute.jit
def _encode_bf16_sentinel_word(value: Uint32) -> Uint32:
    """Encode +0.0 BF16 lanes (0x0000) as -0.0 (0x8000) so 0x0000 stays the empty sentinel."""
    return (
        value
        | (Uint32((value & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((value & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )


class ClusterMhcAllReducePostYNorm:
    """Fused 1-hop Lamport-sentinel PCIe AllReduce + ``ClusterMhcPostYNorm``.

    Eliminates the standalone AllReduce kernel launch and intermediate ``[M, H]`` BF16
    HBM write/read by fusing:
    1. Rotated 1-hop Lamport-sentinel peer push (``st.relaxed.sys.global.v4.u32``) of
       local ``branch_output`` (optionally ``+ input_addend`` rounded to BF16 via
       ``add.rn.bf16x2``, matching ``OneshotAllReduce``).
    2. Overlapped ``[M, 4, H]`` residual preload while peer TLPs are in flight.
    3. Lamport-sentinel poll (``ld.relaxed.sys.global.v4.u32``), immediate slot reset
       to zero, canonical rank-order (``0 -> 1 -> ... -> world_size - 1``) FP32 sum,
       and exact BF16 rounding seam (``pack_f32x2_to_bf16x2``).
    4. In-register ``ClusterMhcPostYNorm`` residual stream update, lagged contraction,
       DSMEM cluster RMSNorm, and optional bit-exact MXFP8 quantization + SM120 PDL
       ``griddepcontrol.launch_dependents``.
    """

    def __init__(
        self,
        hidden: int,
        world_size: int,
        rank: int,
        norm_eps: float,
        norm_is_bf16: bool,
        cluster_size: int = 8,
        emit_mxfp8: bool = False,
        emit_mxfp8_dense: bool = False,
        min_amax: float = 0.0,
        emit_scale_rows: bool | None = None,
        has_addend: bool = False,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        release_dependents: bool = False,
        early_release_dependents: bool = False,
        use_pdl: bool = True,
        transport: str = "oneshot",
    ):
        self.hidden = int(hidden)
        self.world_size = int(world_size)
        self.rank = int(rank)
        if self.world_size not in CLUSTER_AR_MHC_WORLD_SIZES:
            raise ValueError(
                f"world_size must be in {CLUSTER_AR_MHC_WORLD_SIZES}, got {self.world_size}"
            )
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank ({self.rank}) must be in [0, {self.world_size})")
        if transport not in _CLUSTER_AR_MHC_TRANSPORTS:
            raise ValueError(
                f"transport must be in {_CLUSTER_AR_MHC_TRANSPORTS}, got {transport!r}"
            )
        self.transport = str(transport)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        self.cluster_size = int(cluster_size)
        if self.cluster_size not in CLUSTER_AR_MHC_CLUSTER_SIZES:
            raise ValueError(
                f"cluster_size must be in {CLUSTER_AR_MHC_CLUSTER_SIZES}, got {self.cluster_size}"
            )
        if self.packs % self.cluster_size != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by cluster_size ({self.cluster_size})"
            )
        self.packs_per_cta = self.packs // self.cluster_size
        if self.packs_per_cta % 4 != 0:
            raise ValueError(
                f"packs_per_cta ({self.packs_per_cta}) must be a multiple of 4 for MXFP8 block alignment"
            )
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        if self.threads > 1024 or self.num_warps > 32:
            raise ValueError(
                f"ClusterMhcAllReducePostYNorm requires threads <= 1024, got {self.threads}"
            )
        self.emit_mxfp8_dense = bool(emit_mxfp8_dense)
        self.emit_mxfp8 = bool(emit_mxfp8) or self.emit_mxfp8_dense
        self.emit_scale_rows = (
            (not self.emit_mxfp8_dense)
            if emit_scale_rows is None
            else bool(emit_scale_rows)
        )
        self.min_amax = float(min_amax)
        self.groups_k = self.hidden // 32
        self.k_tiles = (self.groups_k + 3) // 4
        self.mma_tile_m_stride = self.k_tiles * 512
        self.has_addend = bool(has_addend)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        self.release_dependents = bool(release_dependents)
        self.early_release_dependents = bool(early_release_dependents)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        a_scales_mma_ptr: cute.Pointer,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            peer_ptrs,
            signal_ptrs,
            x_ptr,
            addend_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(
                a_scales_mma_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            shard_packs,
            payload_ready_region_packs,
            tokens,
        )
        if const_expr(self.cluster_size > 1):
            launch_call.launch(
                grid=(self.cluster_size, tokens, 1),
                block=(self.threads, 1, 1),
                cluster=(self.cluster_size, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            row_blocks = cutlass.min(tokens, Int32(_CLUSTER_AR_MHC_MAX_ROW_BLOCKS))
            launch_call.launch(
                grid=(1, row_blocks, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        a_scales_mma: cute.Tensor,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
    ):
        c_rank, by, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim_x, gdim_y, _ = cute.arch.grid_dim()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        cta_sq = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)
        cta_sq_u32 = shared_ptr_to_u32(cta_sq.iterator)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        slot_table = peer_ptrs
        if const_expr(self.device_slot_selection):
            self_signal = Int64(signal_ptrs[self.rank])
            generation = ld_relaxed_gpu_u32(
                self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET)
            )
            # Every thread's epoch load must complete before the CTA barrier so
            # the final CTA cannot advance the epoch ahead of a pending load.
            generation = sync_threads_after_u32(generation)
            slot = (generation + Uint32(self.slot_bias)) % Uint32(2)
            slot_table = peer_ptrs + Int64(slot) * Int64(_MAX_RANKS)
            if tid == Int32(0):
                plain_graph_epoch_arrive(
                    self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET),
                    self_signal + Int64(_LAMPORT_GRAPH_ARRIVED_OFFSET),
                    Uint32(gdim_x) * Uint32(gdim_y),
                )

        if const_expr(
            self.use_pdl and self.release_dependents and self.early_release_dependents
        ):
            # All Lamport CTAs are already resident before griddepcontrol_launch_dependents
            # triggers downstream launch, allowing PDL consumers (e.g. FusedRouterTopK or
            # wq_a) to prefetch immutable weights over idle GDDR7 during the PCIe spin-wait
            # while still blocking at griddepcontrol_wait() before reading y / out.
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

        if const_expr(self.cluster_size == 1):
            row = Int32(by)
            while row < tokens:
                self._run_row(
                    c_rank,
                    row,
                    tid,
                    lane,
                    warp,
                    slot_table,
                    warp_sq,
                    cta_sq,
                    cta_sq_u32,
                    x_ptr,
                    addend_ptr,
                    res_ptr,
                    prev_post,
                    prev_comb,
                    incoming,
                    norm_ptr,
                    norm_t,
                    out_ptr,
                    y_ptr,
                    a_values_u32,
                    a_scales,
                    a_scales_mma,
                    shard_packs,
                    payload_ready_region_packs,
                )
                cute.arch.sync_threads()
                row += Int32(gdim_y)
        else:
            self._run_row(
                c_rank,
                Int32(by),
                tid,
                lane,
                warp,
                slot_table,
                warp_sq,
                cta_sq,
                cta_sq_u32,
                x_ptr,
                addend_ptr,
                res_ptr,
                prev_post,
                prev_comb,
                incoming,
                norm_ptr,
                norm_t,
                out_ptr,
                y_ptr,
                a_values_u32,
                a_scales,
                a_scales_mma,
                shard_packs,
                payload_ready_region_packs,
            )

        if const_expr(self.emit_mxfp8_dense):
            fill_scale_mma_mtail_127(
                get_ptr_as_int64(a_scales_mma, Int64(0)),
                tokens,
                Int32(self.k_tiles),
                Int32(by) * Int32(gdim_x) + Int32(c_rank),
                Int32(gdim_x) * Int32(gdim_y),
                Int32(tid),
                Int32(self.threads),
            )

        if const_expr(self.cluster_size > 1):
            # Hold shared memory until every CTA in the cluster has read cta_sq
            # and completed its output writes before releasing dependents.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        if const_expr(
            self.use_pdl
            and self.release_dependents
            and not self.early_release_dependents
        ):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _run_row(
        self,
        c_rank,
        row: Int32,
        tid,
        lane,
        warp,
        slot_table: cute.Pointer,
        warp_sq: cute.Tensor,
        cta_sq: cute.Tensor,
        cta_sq_u32: Uint32,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        a_scales_mma: cute.Tensor,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
    ):
        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes
        addend_base = Int64(addend_ptr.toint()) + Int64(row) * row_bytes
        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        region_bytes = payload_ready_region_packs * Int64(16)

        pack = c_rank * self.packs_per_cta + tid
        active = tid < self.packs_per_cta
        pack_idx = Int64(row) * Int64(self.packs) + Int64(pack)
        boff = Int64(pack) * Int64(16)

        xw = cute.make_rmem_tensor((4,), Uint32)
        rw_buf = cute.make_rmem_tensor((4, 4), Uint32)

        if active:
            # Step A: load local branch output (+ optional addend), sentinel-encode, and
            # push to all remote peers in rotated order to avoid RX incast.
            local_words = ld_global_v4_u32(x_base + boff)
            if const_expr(self.has_addend):
                extra_words = ld_global_v4_u32(addend_base + boff)
                self_enc0 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[0], extra_words[0])
                )
                self_enc1 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[1], extra_words[1])
                )
                self_enc2 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[2], extra_words[2])
                )
                self_enc3 = _encode_bf16_sentinel_word(
                    add_bf16x2(local_words[3], extra_words[3])
                )
            else:
                self_enc0 = _encode_bf16_sentinel_word(local_words[0])
                self_enc1 = _encode_bf16_sentinel_word(local_words[1])
                self_enc2 = _encode_bf16_sentinel_word(local_words[2])
                self_enc3 = _encode_bf16_sentinel_word(local_words[3])

            self_shard_off = (Int64(self.rank) * shard_packs + pack_idx) * Int64(16)
            if const_expr(self.transport == "oneshot"):
                for peer_index in cutlass.range_constexpr(1, self.world_size):
                    target = (self.rank + peer_index) % self.world_size
                    dst_addr = Int64(slot_table[target]) + region_bytes + self_shard_off
                    st_relaxed_sys_global_v4_u32(
                        dst_addr, self_enc0, self_enc1, self_enc2, self_enc3
                    )

                # Overlap [M, 4, H] residual stream preload while peer PCIe TLPs are in flight.
                rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
                rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
                rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
                rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
                for wd in cutlass.range_constexpr(4):
                    rw_buf[0, wd] = rw0[wd]
                    rw_buf[1, wd] = rw1[wd]
                    rw_buf[2, wd] = rw2[wd]
                    rw_buf[3, wd] = rw3[wd]

                # Step B: spin on local Lamport slots until every remote peer arrives,
                # clear consumed slots to zero, and sum in canonical rank order 0..W-1.
                local_base = Int64(slot_table[self.rank]) + region_bytes
                incoming_words = cute.make_rmem_tensor((self.world_size, 4), Uint32)
                incoming_words[self.rank, 0] = self_enc0
                incoming_words[self.rank, 1] = self_enc1
                incoming_words[self.rank, 2] = self_enc2
                incoming_words[self.rank, 3] = self_enc3

                waiting = cutlass.Boolean(True)
                while waiting:
                    waiting = cutlass.Boolean(False)
                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        peer = (self.rank + peer_index) % self.world_size
                        addr = local_base + (
                            Int64(peer) * shard_packs + pack_idx
                        ) * Int64(16)
                        words = ld_relaxed_sys_global_v4_u32(addr)
                        for wd in cutlass.range_constexpr(4):
                            incoming_words[peer, wd] = words[wd]
                            waiting = (
                                waiting
                                | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                            )

                for peer_index in cutlass.range_constexpr(1, self.world_size):
                    peer = (self.rank + peer_index) % self.world_size
                    addr = local_base + (Int64(peer) * shard_packs + pack_idx) * Int64(
                        16
                    )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )

                for wd in cutlass.range_constexpr(4):
                    acc_lo = Float32(0.0)
                    acc_hi = Float32(0.0)
                    for peer in cutlass.range_constexpr(self.world_size):
                        lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                        if const_expr(peer == 0):
                            acc_lo = lo
                            acc_hi = hi
                        else:
                            acc_lo = acc_lo + lo
                            acc_hi = acc_hi + hi
                    xw[wd] = pack_f32x2_to_bf16x2(acc_lo, acc_hi)
            else:
                # 2-hop Lamport reduce-scatter + all-gather with warp-uniform rotated owners.
                # Every 32-thread warp owns one uniform peer rank, ensuring coalesced 512B
                # PCIe TLP bursts and zero warp divergence between owner and non-owner warps.
                owner = (
                    Int32(row) + Int32(c_rank) * Int32(self.num_warps) + Int32(warp)
                ) % Int32(self.world_size)
                local_base = Int64(slot_table[self.rank]) + region_bytes

                if owner != Int32(self.rank):
                    dst_addr = Int64(slot_table[owner]) + region_bytes + self_shard_off
                    st_relaxed_sys_global_v4_u32(
                        dst_addr, self_enc0, self_enc1, self_enc2, self_enc3
                    )

                # Overlap [M, 4, H] residual stream preload while Hop-1 PCIe TLPs are in flight.
                rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
                rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
                rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
                rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
                for wd in cutlass.range_constexpr(4):
                    rw_buf[0, wd] = rw0[wd]
                    rw_buf[1, wd] = rw1[wd]
                    rw_buf[2, wd] = rw2[wd]
                    rw_buf[3, wd] = rw3[wd]

                if owner == Int32(self.rank):
                    incoming_words = cute.make_rmem_tensor((self.world_size, 4), Uint32)
                    incoming_words[self.rank, 0] = self_enc0
                    incoming_words[self.rank, 1] = self_enc1
                    incoming_words[self.rank, 2] = self_enc2
                    incoming_words[self.rank, 3] = self_enc3

                    waiting = cutlass.Boolean(True)
                    while waiting:
                        waiting = cutlass.Boolean(False)
                        for peer_index in cutlass.range_constexpr(1, self.world_size):
                            peer = (self.rank + peer_index) % self.world_size
                            addr = local_base + (
                                Int64(peer) * shard_packs + pack_idx
                            ) * Int64(16)
                            words = ld_relaxed_sys_global_v4_u32(addr)
                            for wd in cutlass.range_constexpr(4):
                                incoming_words[peer, wd] = words[wd]
                                waiting = (
                                    waiting
                                    | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                    | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                                )

                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        peer = (self.rank + peer_index) % self.world_size
                        addr = local_base + (
                            Int64(peer) * shard_packs + pack_idx
                        ) * Int64(16)
                        st_relaxed_sys_global_v4_u32(
                            addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )

                    for wd in cutlass.range_constexpr(4):
                        acc_lo = Float32(0.0)
                        acc_hi = Float32(0.0)
                        for peer in cutlass.range_constexpr(self.world_size):
                            lo, hi = unpack_bf16x2(incoming_words[peer, wd])
                            if const_expr(peer == 0):
                                acc_lo = lo
                                acc_hi = hi
                            else:
                                acc_lo = acc_lo + lo
                                acc_hi = acc_hi + hi
                        xw[wd] = _encode_bf16_sentinel_word(
                            pack_f32x2_to_bf16x2(acc_lo, acc_hi)
                        )

                    # Hop 2 (All-Gather): broadcast reduced sentinel words to every peer.
                    for peer_index in cutlass.range_constexpr(1, self.world_size):
                        target = (self.rank + peer_index) % self.world_size
                        dst_addr = (
                            Int64(slot_table[target]) + region_bytes + self_shard_off
                        )
                        st_relaxed_sys_global_v4_u32(
                            dst_addr, xw[0], xw[1], xw[2], xw[3]
                        )
                else:
                    # Hop 2 (All-Gather): wait on owner's reduced pack and clear slot.
                    addr = local_base + (Int64(owner) * shard_packs + pack_idx) * Int64(
                        16
                    )
                    waiting = cutlass.Boolean(True)
                    while waiting:
                        words = ld_relaxed_sys_global_v4_u32(addr)
                        waiting = cutlass.Boolean(False)
                        for wd in cutlass.range_constexpr(4):
                            xw[wd] = words[wd]
                            waiting = (
                                waiting
                                | ((words[wd] & Uint32(0xFFFF)) == Uint32(0))
                                | ((words[wd] & Uint32(0xFFFF0000)) == Uint32(0))
                            )
                    st_relaxed_sys_global_v4_u32(
                        addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )

        # Step C: in-register ClusterMhcPostYNorm (load coefficients after PCIe spin to
        # keep register pressure low and preserve Sinkhorn overlap).
        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        cv = (
            Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
            if lane < 16
            else Float32(0)
        )
        pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
        c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
        c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
        c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
        c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
        c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
        c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
        c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
        c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
        c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
        c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
        c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
        c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
        c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
        c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
        c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
        c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
        p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
        p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
        p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
        p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        y_reg = cute.make_rmem_tensor((4,), Uint32)
        sq_y = Float32(0.0)
        if active:
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo = u32_as_f32(rw_buf[0, wd] << Uint32(16))
                r0_hi = u32_as_f32(rw_buf[0, wd] & Uint32(0xFFFF0000))
                r1_lo = u32_as_f32(rw_buf[1, wd] << Uint32(16))
                r1_hi = u32_as_f32(rw_buf[1, wd] & Uint32(0xFFFF0000))
                r2_lo = u32_as_f32(rw_buf[2, wd] << Uint32(16))
                r2_hi = u32_as_f32(rw_buf[2, wd] & Uint32(0xFFFF0000))
                r3_lo = u32_as_f32(rw_buf[3, wd] << Uint32(16))
                r3_hi = u32_as_f32(rw_buf[3, wd] & Uint32(0xFFFF0000))
                # Both hops are complete. Decode only the reduced input, never the wire.
                reduced = canonical_bf16x2(xw[wd])
                xv_lo = u32_as_f32(reduced << Uint32(16))
                xv_hi = u32_as_f32(reduced & Uint32(0xFFFF0000))
                b0_lo = (
                    p0 * xv_lo + c00 * r0_lo + c01 * r1_lo + c02 * r2_lo + c03 * r3_lo
                ).to(BFloat16)
                b0_hi = (
                    p0 * xv_hi + c00 * r0_hi + c01 * r1_hi + c02 * r2_hi + c03 * r3_hi
                ).to(BFloat16)
                b1_lo = (
                    p1 * xv_lo + c10 * r0_lo + c11 * r1_lo + c12 * r2_lo + c13 * r3_lo
                ).to(BFloat16)
                b1_hi = (
                    p1 * xv_hi + c10 * r0_hi + c11 * r1_hi + c12 * r2_hi + c13 * r3_hi
                ).to(BFloat16)
                b2_lo = (
                    p2 * xv_lo + c20 * r0_lo + c21 * r1_lo + c22 * r2_lo + c23 * r3_lo
                ).to(BFloat16)
                b2_hi = (
                    p2 * xv_hi + c20 * r0_hi + c21 * r1_hi + c22 * r2_hi + c23 * r3_hi
                ).to(BFloat16)
                b3_lo = (
                    p3 * xv_lo + c30 * r0_lo + c31 * r1_lo + c32 * r2_lo + c33 * r3_lo
                ).to(BFloat16)
                b3_hi = (
                    p3 * xv_hi + c30 * r0_hi + c31 * r1_hi + c32 * r2_hi + c33 * r3_hi
                ).to(BFloat16)
                r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
                r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
                r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
                r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
                o0[wd] = _pack_bf16_pair(r0_lo, r0_hi)
                o1[wd] = _pack_bf16_pair(r1_lo, r1_hi)
                o2[wd] = _pack_bf16_pair(r2_lo, r2_hi)
                o3[wd] = _pack_bf16_pair(r3_lo, r3_hi)
                yb_lo = _contract_four(
                    in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                ).to(BFloat16)
                yb_hi = _contract_four(
                    in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                ).to(BFloat16)
                yl, yh = Float32(yb_lo), Float32(yb_hi)
                sq_y += yl * yl + yh * yh
                y_reg[wd] = _pack_bf16_pair(yl, yh)
            st_global_v4_u32(
                out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
            )
            st_global_v4_u32(
                out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
            )
            st_global_v4_u32(
                out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
            )
            st_global_v4_u32(
                out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
            )

        # CTA-local reduction (all 32 lanes participate) -> cta_sq[0]
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == 0:
            ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            if lane == 0:
                cta_sq[0] = ct
        if const_expr(self.cluster_size > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            tot = Float32(0.0)
            for cr in cutlass.range_constexpr(self.cluster_size):
                tot += _ld_dsm_f32(cta_sq_u32, Int32(cr))
        else:
            cute.arch.sync_threads()
            tot = cta_sq[0]
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        vals_f = cute.make_rmem_tensor((8,), Float32)
        max_abs = Float32(0.0)
        if active:
            outw = cute.make_rmem_tensor((4,), Uint32)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = u32_as_f32(ww[wd] << Uint32(16))
                        w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
                else:
                    wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    yw = y_reg[wd]
                    v0 = u32_as_f32(yw << Uint32(16))
                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                        vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

        if const_expr(self.emit_mxfp8):
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            if const_expr(self.min_amax > 0.0):
                max_abs = fmax_f32(max_abs, Float32(self.min_amax))
            _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
            if max_abs == Float32(0.0):
                scale_byte = Uint32(127)
            if active:
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                w_lo = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                w_hi = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                st_global_v2_u32(get_ptr_as_int64(a_values_u32, word_base), w_lo, w_hi)
            if const_expr(self.emit_scale_rows or self.emit_mxfp8_dense):
                if const_expr(self.packs_per_cta % 16 == 0 and self.groups_k % 4 == 0):
                    half_lane0 = (Int32(lane) >> Int32(4)) << Int32(4)
                    sb0 = scale_byte & Uint32(0xFF)
                    sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
                    sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
                    sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
                    if active and (Int32(lane) & Int32(15)) == Int32(0):
                        packed_sf = (
                            sb0
                            | (sb1 << Uint32(8))
                            | (sb2 << Uint32(16))
                            | (sb3 << Uint32(24))
                        )
                        group0 = Int32(pack) >> Int32(2)
                        if const_expr(self.emit_scale_rows):
                            st_global_u32(
                                get_ptr_as_int64(
                                    a_scales,
                                    Int64(row) * Int64(self.groups_k) + Int64(group0),
                                ),
                                packed_sf,
                            )
                        if const_expr(self.emit_mxfp8_dense):
                            mma_r32 = row % Int32(32)
                            mma_r4 = (row // Int32(32)) % Int32(4)
                            mma_tm = row // Int32(128)
                            mma_tk = group0 >> Int32(2)
                            scale_mma_offset = (
                                mma_r32 * Int32(16)
                                + mma_r4 * Int32(4)
                                + mma_tm * Int32(self.mma_tile_m_stride)
                                + mma_tk * Int32(512)
                            )
                            st_global_u32(
                                get_ptr_as_int64(a_scales_mma, Int64(scale_mma_offset)),
                                packed_sf,
                            )
                else:
                    if active and (Int32(lane) & Int32(3)) == Int32(0):
                        group = Int32(pack) >> Int32(2)
                        scale_u8 = scale_byte.to(Uint8)
                        if const_expr(self.emit_scale_rows):
                            a_scales[
                                Int64(row) * Int64(self.groups_k) + Int64(group)
                            ] = scale_u8
                        if const_expr(self.emit_mxfp8_dense):
                            mma_r32 = row % Int32(32)
                            mma_r4 = (row // Int32(32)) % Int32(4)
                            mma_tm = row // Int32(128)
                            mma_k4 = group % Int32(4)
                            mma_tk = group // Int32(4)
                            scale_mma_offset = (
                                mma_r32 * Int32(16)
                                + mma_r4 * Int32(4)
                                + mma_tm * Int32(self.mma_tile_m_stride)
                                + mma_k4
                                + mma_tk * Int32(512)
                            )
                            a_scales_mma[Int64(scale_mma_offset)] = scale_u8
                            if const_expr(self.groups_k % 4 != 0):
                                if group == Int32(self.groups_k - 1):
                                    for pad_k4 in cutlass.range_constexpr(
                                        self.groups_k % 4, 4
                                    ):
                                        pad_offset = (
                                            mma_r32 * Int32(16)
                                            + mma_r4 * Int32(4)
                                            + mma_tm * Int32(self.mma_tile_m_stride)
                                            + Int32(pad_k4)
                                            + mma_tk * Int32(512)
                                        )
                                        a_scales_mma[Int64(pad_offset)] = Uint8(127)


def _cluster_allreduce_post_y_norm_ptr_args(
    peer_table_address: int,
    signal_table_address: int,
    x_ptr: int,
    add_ptr: int,
    residual_ptr: int,
    prev_post_ptr: int,
    prev_comb_ptr: int,
    incoming_ptr: int,
    norm_weight_ptr: int,
    norm_cute_dt,
    out_ptr: int,
    y_ptr: int,
    a_values_ptr: int,
    a_scales_ptr: int,
    a_scales_mma_ptr: int,
):
    return (
        make_ptr(
            cutlass.Uint64,
            int(peer_table_address),
            cute.AddressSpace.gmem,
            assumed_align=8,
        ),
        make_ptr(
            cutlass.Uint64,
            int(signal_table_address),
            cute.AddressSpace.gmem,
            assumed_align=8,
        ),
        make_ptr(BFloat16, x_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, add_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, residual_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, prev_post_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, prev_comb_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, incoming_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(
            norm_cute_dt, norm_weight_ptr, cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(BFloat16, out_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, y_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, a_values_ptr, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, a_scales_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, a_scales_mma_ptr, cute.AddressSpace.gmem, assumed_align=4),
    )


@program_cache(context_key=_cluster_ar_context_key)
def compile_cluster_allreduce_post_y_norm(
    ordinal: int,
    hidden: int,
    world_size: int,
    rank: int,
    norm_eps: float,
    norm_dtype: torch.dtype,
    *,
    cluster_size: int | None = None,
    emit_mxfp8: bool = False,
    emit_mxfp8_dense: bool = False,
    min_amax: float = 0.0,
    emit_scale_rows: bool | None = None,
    has_addend: bool = False,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    release_dependents: bool = False,
    early_release_dependents: bool = False,
    use_pdl: bool = True,
    transport: str = "auto",
):
    if _is_sm89_device(int(ordinal)):
        raise ValueError("SM89 fused mHC all-reduce requires unproved grid residency")
    hidden = int(hidden)
    world_size = int(world_size)
    rank = int(rank)
    norm_eps = float(norm_eps)
    norm_is_bf16 = norm_dtype == torch.bfloat16
    emit_mxfp8_dense = bool(emit_mxfp8_dense)
    emit_mxfp8 = bool(emit_mxfp8) or emit_mxfp8_dense
    emit_scale_rows_resolved = (
        (not emit_mxfp8_dense) if emit_scale_rows is None else bool(emit_scale_rows)
    )
    min_amax = float(min_amax)
    has_addend = bool(has_addend)
    device_slot_selection = bool(device_slot_selection)
    slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    release_dependents = bool(release_dependents)
    early_release_dependents = bool(early_release_dependents)
    use_pdl = bool(use_pdl)
    if transport not in ("auto", *_CLUSTER_AR_MHC_TRANSPORTS):
        raise ValueError(
            f"transport must be 'auto' or in {_CLUSTER_AR_MHC_TRANSPORTS}, got {transport!r}"
        )
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    packs = hidden // 8
    if cluster_size is not None:
        requested_cs_init = int(cluster_size)
        if requested_cs_init < 1:
            raise ValueError(f"cluster_size must be >= 1, got {requested_cs_init}")
        if not _is_legal_cluster_allreduce_size(packs, requested_cs_init):
            raise ValueError(
                f"cluster_size={requested_cs_init} is not legal for hidden={hidden} "
                f"(packs={packs}); expected one of {CLUSTER_AR_MHC_CLUSTER_SIZES}"
            )
    specs: list[tuple[int, str]] = []
    # Compile the reachable (cluster_size, transport) pairs across all token
    # regimes: M=1 (oneshot), M=2..4 (cs=4 rsag/oneshot), and M=5..4096 (cs=1,
    # looping up to 32 rows per CTA across 128 row blocks when M > 128).
    # Runtime dispatch clamps requested_cs <= cluster_allreduce_cluster_size(tokens) <= 4,
    # so any cluster_size > _MAX_CLUSTER_ALLREDUCE_SIZE never compiles unreachable cubins.
    for sample_tokens in (
        1,
        _CLUSTER_AR_MHC_CLUSTER4_MAX_TOKENS,
        _CLUSTER_AR_MHC_CLUSTER4_MAX_TOKENS + 1,
    ):
        req_cs = (
            int(cluster_size)
            if cluster_size is not None
            else cluster_allreduce_cluster_size(sample_tokens)
        )
        cs = _safe_cluster_allreduce_size(sample_tokens, req_cs, None, hidden=hidden)
        resolved_t = (
            cluster_allreduce_transport(sample_tokens, world_size)
            if transport == "auto"
            else transport
        )
        specs.append((cs, resolved_t))
    specs = list(dict.fromkeys(specs))

    fake = _cluster_allreduce_post_y_norm_ptr_args(
        16, 16, 16, 16, 16, 16, 16, 16, 16, norm_cute_dt, 16, 16, 16, 16, 16
    )
    compiled_by_spec: dict[tuple[int, str], object] = {}
    max_resident_rows_by_spec: dict[tuple[int, str], int | None] = {}
    with torch.cuda.device(ordinal):
        for cs, resolved_t in specs:
            kernel = ClusterMhcAllReducePostYNorm(
                hidden,
                world_size,
                rank,
                norm_eps,
                norm_is_bf16,
                cluster_size=cs,
                emit_mxfp8=emit_mxfp8,
                emit_mxfp8_dense=emit_mxfp8_dense,
                min_amax=min_amax,
                emit_scale_rows=emit_scale_rows_resolved,
                has_addend=has_addend,
                device_slot_selection=device_slot_selection,
                slot_bias=slot_bias,
                release_dependents=release_dependents,
                early_release_dependents=early_release_dependents,
                use_pdl=use_pdl,
                transport=resolved_t,
            )
            key = (
                hidden,
                world_size,
                rank,
                norm_eps,
                "bf16" if norm_is_bf16 else "fp32",
                cs,
                emit_mxfp8,
                emit_mxfp8_dense,
                min_amax,
                emit_scale_rows_resolved,
                has_addend,
                device_slot_selection,
                slot_bias,
                release_dependents,
                early_release_dependents,
                use_pdl,
                resolved_t,
            )
            compiled = b12x_compile(
                kernel,
                *fake,
                Int64(1),
                Int64(0),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.cluster_allreduce_post_y_norm",
                    _CLUSTER_AR_POST_Y_NORM_SPEC_VERSION,
                    key,
                ),
            )
            compiled_by_spec[(cs, resolved_t)] = compiled
            if getattr(compiled, "_executable", None) is not None:
                phys_sm_count = _device_sm_count(torch.device("cuda", ordinal))
                if phys_sm_count is not None:
                    max_resident_rows_by_spec[(cs, resolved_t)] = (
                        _query_cluster_allreduce_max_resident_rows(
                            compiled,
                            threads=kernel.threads,
                            cluster_size=cs,
                            sm_count=phys_sm_count,
                        )
                    )
                else:
                    max_resident_rows_by_spec[(cs, resolved_t)] = None
            else:
                max_resident_rows_by_spec[(cs, resolved_t)] = None

    def run(
        peer_table_address: int,
        signal_table_address: int,
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        *,
        shard_packs: int,
        payload_ready_region_packs: int = 0,
        input_addend=None,
        a_values=None,
        a_scales=None,
        a_scales_mma=None,
        stream=None,
        available_sms: int | None = None,
    ):
        tokens = int(residual.shape[0])
        if tokens == 0:
            return
        if tokens > CLUSTER_AR_MHC_MAX_TOKENS:
            raise ValueError(
                f"ClusterMhcAllReducePostYNorm supports at most {CLUSTER_AR_MHC_MAX_TOKENS} "
                f"tokens, got {tokens}"
            )
        if has_addend:
            if input_addend is None:
                raise ValueError(
                    "ClusterMhcAllReducePostYNorm compiled with has_addend=True requires input_addend"
                )
        elif input_addend is not None:
            raise ValueError(
                "ClusterMhcAllReducePostYNorm compiled with has_addend=False does not accept input_addend"
            )
        if int(shard_packs) < tokens * (hidden // 8):
            raise ValueError(
                f"shard_packs ({shard_packs}) must cover payload packs ({tokens * (hidden // 8)})"
            )
        stream_int = cuda_stream_to_int(stream)
        launch_stream = cuda_stream_from_int_or_current(stream_int)
        requested_cs = (
            int(cluster_size)
            if cluster_size is not None
            else cluster_allreduce_cluster_size(tokens)
        )
        residual_device = getattr(residual, "device", None)
        sm_device = (
            residual_device
            if isinstance(residual_device, torch.device)
            and residual_device.type == "cuda"
            else ordinal
        )
        eff_sm_count = _available_sm_count(
            sm_device,
            stream=launch_stream if launch_stream is not None else stream_int,
            available_sms=available_sms,
        )
        cs = _safe_cluster_allreduce_size(
            tokens, requested_cs, eff_sm_count, hidden=hidden
        )
        _validate_mxfp8_scale_buffers(
            tokens,
            hidden,
            emit_mxfp8=emit_mxfp8,
            emit_mxfp8_dense=emit_mxfp8_dense,
            emit_scale_rows=emit_scale_rows_resolved,
            a_values=a_values,
            a_scales=a_scales,
            a_scales_mma=a_scales_mma,
        )
        row_blocks = _cluster_ar_row_blocks(tokens)
        record_min_compute_sms(row_blocks * int(cs))
        resolved_t = (
            cluster_allreduce_transport(tokens, world_size)
            if transport == "auto"
            else transport
        )
        active_spec = (cs, resolved_t)
        raw = compiled_by_spec[active_spec]
        max_resident = max_resident_rows_by_spec[active_spec]
        if max_resident is not None and row_blocks > max_resident:
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"ClusterMhcAllReducePostYNorm grid ({active_spec[0]}x{row_blocks}) "
                f"exceeds resident cluster capacity ({max_resident} rows)"
            )
        add_t = input_addend if has_addend else x
        av_t = a_values if (emit_mxfp8 and a_values is not None) else y
        as_t = (
            a_scales
            if (emit_mxfp8 and emit_scale_rows_resolved and a_scales is not None)
            else y
        )
        am_t = a_scales_mma if (emit_mxfp8_dense and a_scales_mma is not None) else as_t
        sig_addr = (
            int(signal_table_address)
            if device_slot_selection
            else int(peer_table_address)
        )
        run_compiled(
            raw,
            (
                *_cluster_allreduce_post_y_norm_ptr_args(
                    peer_table_address,
                    sig_addr,
                    x.data_ptr(),
                    add_t.data_ptr(),
                    residual.data_ptr(),
                    prev_post.data_ptr(),
                    prev_comb.data_ptr(),
                    incoming.data_ptr(),
                    norm_weight.data_ptr(),
                    norm_cute_dt,
                    out.data_ptr(),
                    y.data_ptr(),
                    av_t.data_ptr(),
                    as_t.data_ptr(),
                    am_t.data_ptr(),
                ),
                Int64(int(shard_packs)),
                Int64(int(payload_ready_region_packs)),
                Int32(tokens),
                launch_stream,
            ),
        )

    run._b12x_compiled_by_spec = compiled_by_spec
    run._b12x_max_resident_rows = max_resident_rows_by_spec
    return attach_programs(run, *compiled_by_spec.values())


__all__ = [
    "CLUSTER_AR_MHC_MAX_TOKENS",
    "CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS",
    "CLUSTER_AR_MHC_WORLD_SIZES",
    "ClusterMhcAllReducePostYNorm",
    "MHC_CLUSTER_AR_SUPPORTS_MXFP8_DENSE",
    "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18",
    "ReadOnlyFnFusedM18",
    "ReadOnlyFnPartial",
    "ReadOnlyFnPartialM8",
    "SPLIT_LAGGED_FUSED_MAX_TOKENS",
    "SPLIT_LAGGED_HIDDEN_SIZES",
    "SPLIT_LAGGED_MAX_TOKENS",
    "cluster_allreduce_cluster_size",
    "cluster_allreduce_transport",
    "compile_cluster_allreduce_post_y_norm",
    "compile_cluster_post_y_norm",
    "compile_readonly_fn_sinkhorn",
    "mhc_post_ynorm_cluster2_max_m",
    "mhc_post_ynorm_cluster4_max_m",
    "mhc_posty_early_pdl_enabled",
    "mhc_ro_k_steps",
    "mhc_ro_m8_k_steps",
    "readonly_fn_fused_m18_grid_ctas",
    "readonly_fn_m8_grid_ctas",
    "readonly_fn_wide_grid_ctas",
    "oneshot_channel_sentinel_params",
    "split_lagged_cluster_size",
    "split_lagged_partials_shape",
    "supports_cluster_allreduce_post_y_norm",
    "supports_split_lagged",
]


def sm89_mhc_split_w11b_enabled() -> bool:
    """Return True when Wave 11B SM89 split-lagged mHC kernels are enabled (default 1).

    Set ``B12X_MHC_SPLIT_W11B=0`` to fall back to the Wave 10 SM89 kernels for A/B testing.
    """
    raw = os.environ.get("B12X_MHC_SPLIT_W11B", "").strip().lower()
    if raw in ("", "1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        "B12X_MHC_SPLIT_W11B must be one of 1/0/true/false/on/off/yes/no, "
        f"got {raw!r}"
    )


@dsl_user_op
def _atom_acq_rel_gpu_add_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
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
def _st_relaxed_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _w12d_atom_relaxed_gpu_add_u32(
    addr: Int64, val: Uint32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _w12d_ld_global_nc_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _w12d_encode_bf16_word_u32(word: Uint32, *, loc=None, ip=None) -> Uint32:
    """Branchless 2-op BF16 sentinel encode (+0.0 -> -0.0 = 0x8000) per lane."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 t, m;
                .reg .pred p0, p1;
                and.b32 t, $1, 0x0000ffff;
                setp.eq.u32 p0, t, 0;
                selp.b32 m, 0x00008000, 0, p0;
                and.b32 t, $1, 0xffff0000;
                setp.eq.u32 p1, t, 0;
                selp.b32 t, 0x80000000, 0, p1;
                or.b32 m, m, t;
                or.b32 $0, $1, m;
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
def _w12d_spin_recv_bf16_pack_swar(addr: Int64, *, loc=None, ip=None):
    """11-op SWAR Lamport-sentinel spin-wait for 8 BF16 lanes (zero 16-bit lane check)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 r0, r1, r2, r3, t0, t1, t2, t3, z;
            .reg .pred p;
            w12d_swar_mhc_spin:
            ld.relaxed.sys.global.v4.u32 {r0, r1, r2, r3}, [$4];
            sub.u32 t0, r0, 0x00010001;
            not.b32 z, r0;
            and.b32 t0, t0, z;
            sub.u32 t1, r1, 0x00010001;
            not.b32 z, r1;
            and.b32 t1, t1, z;
            or.b32 t0, t0, t1;
            sub.u32 t2, r2, 0x00010001;
            not.b32 z, r2;
            and.b32 t2, t2, z;
            or.b32 t0, t0, t2;
            sub.u32 t3, r3, 0x00010001;
            not.b32 z, r3;
            and.b32 t3, t3, z;
            or.b32 t0, t0, t3;
            and.b32 t0, t0, 0x80008000;
            setp.ne.u32 p, t0, 0;
            @p bra w12d_swar_mhc_spin;
            mov.b32 $0, r0;
            mov.b32 $1, r1;
            mov.b32 $2, r2;
            mov.b32 $3, r3;
        }""",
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


@dsl_user_op
def _w12d_spin_recv_i7_pack(addr: Int64, *, loc=None, ip=None):
    """4-op MSB sentinel spin-wait for 16-element INT7+FP12 packet."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 r0, r1, r2, r3, m;
            .reg .pred p;
            w12d_i7_mhc_spin:
            ld.relaxed.sys.global.v4.u32 {r0, r1, r2, r3}, [$4];
            and.b32 m, r0, r1;
            and.b32 m, m, r2;
            and.b32 m, m, r3;
            and.b32 m, m, 0x80000000;
            setp.eq.u32 p, m, 0;
            @p bra w12d_i7_mhc_spin;
            mov.b32 $0, r0;
            mov.b32 $1, r1;
            mov.b32 $2, r2;
            mov.b32 $3, r3;
        }""",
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


class SingleCtaMhcPostYNorm:
    """SM89 single-CTA post-update + lagged contraction + RMSNorm [+ bit-exact MXFP8].

    Grid is ``(1, tokens, 1)`` with no hardware CTA clusters or DSM reads.
    For hidden sizes in (4096, 5120, 7168), ``packs = hidden // 8`` is (512, 640, 896):
      - 4096 -> 512 threads (16 warps), 1 pack/thread
      - 5120 -> 640 threads (20 warps), 1 pack/thread
      - 7168 -> 448 threads (14 warps), 2 packs/thread (keeps register headroom
        comfortably under SM89's 65,536 registers/SM ceiling)
    In every case ``threads`` is an exact multiple of 32 and divides ``packs``, so all
    threads are active with zero divergence and every 4 consecutive threads hold 32
    consecutive BF16 values (1 exact MXFP8 scale block).
    """

    def __init__(
        self,
        hidden: int,
        pre_only: bool,
        norm_eps: float,
        norm_is_bf16: bool,
        emit_mxfp8: bool = False,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        self.packs_per_thread = 1 if self.packs <= 640 else 2
        if self.packs % self.packs_per_thread != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by packs_per_thread ({self.packs_per_thread})"
            )
        self.threads = self.packs // self.packs_per_thread
        if self.threads % 32 != 0 or self.threads > 1024:
            raise ValueError(
                f"single-CTA threads ({self.threads}) must be a multiple of 32 in [32, 1024]"
            )
        self.num_warps = self.threads // 32
        self.emit_mxfp8 = bool(emit_mxfp8)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
        ).launch(
            grid=(1, tokens, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
    ):
        _, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)

        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        c00 = Float32(0)
        c01 = Float32(0)
        c02 = Float32(0)
        c03 = Float32(0)
        c10 = Float32(0)
        c11 = Float32(0)
        c12 = Float32(0)
        c13 = Float32(0)
        c20 = Float32(0)
        c21 = Float32(0)
        c22 = Float32(0)
        c23 = Float32(0)
        c30 = Float32(0)
        c31 = Float32(0)
        c32 = Float32(0)
        c33 = Float32(0)
        p0 = Float32(0)
        p1 = Float32(0)
        p2 = Float32(0)
        p3 = Float32(0)
        if const_expr(not self.pre_only):
            cv = (
                Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
                if lane < 16
                else Float32(0)
            )
            pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
            c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
            c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
            c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
            c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
            c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
            c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
            c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
            c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
            c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
            c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
            c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
            c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
            c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
            c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
            c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
            c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
            p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
            p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes

        y_reg = cute.make_rmem_tensor((self.packs_per_thread * 4,), Uint32)
        sq_y = Float32(0.0)
        for p_idx in cutlass.range_constexpr(self.packs_per_thread):
            pack = Int32(p_idx * self.threads) + tid
            boff = Int64(pack) * Int64(16)
            rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
            rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
            rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
            rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
            xw = (
                ld_global_v4_u32(x_base + boff)
                if const_expr(not self.pre_only)
                else rw0
            )
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo = u32_as_f32(rw0[wd] << Uint32(16))
                r0_hi = u32_as_f32(rw0[wd] & Uint32(0xFFFF0000))
                r1_lo = u32_as_f32(rw1[wd] << Uint32(16))
                r1_hi = u32_as_f32(rw1[wd] & Uint32(0xFFFF0000))
                r2_lo = u32_as_f32(rw2[wd] << Uint32(16))
                r2_hi = u32_as_f32(rw2[wd] & Uint32(0xFFFF0000))
                r3_lo = u32_as_f32(rw3[wd] << Uint32(16))
                r3_hi = u32_as_f32(rw3[wd] & Uint32(0xFFFF0000))
                if const_expr(not self.pre_only):
                    xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                    xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                    b0_lo = (
                        p0 * xv_lo
                        + c00 * r0_lo
                        + c01 * r1_lo
                        + c02 * r2_lo
                        + c03 * r3_lo
                    ).to(BFloat16)
                    b0_hi = (
                        p0 * xv_hi
                        + c00 * r0_hi
                        + c01 * r1_hi
                        + c02 * r2_hi
                        + c03 * r3_hi
                    ).to(BFloat16)
                    b1_lo = (
                        p1 * xv_lo
                        + c10 * r0_lo
                        + c11 * r1_lo
                        + c12 * r2_lo
                        + c13 * r3_lo
                    ).to(BFloat16)
                    b1_hi = (
                        p1 * xv_hi
                        + c10 * r0_hi
                        + c11 * r1_hi
                        + c12 * r2_hi
                        + c13 * r3_hi
                    ).to(BFloat16)
                    b2_lo = (
                        p2 * xv_lo
                        + c20 * r0_lo
                        + c21 * r1_lo
                        + c22 * r2_lo
                        + c23 * r3_lo
                    ).to(BFloat16)
                    b2_hi = (
                        p2 * xv_hi
                        + c20 * r0_hi
                        + c21 * r1_hi
                        + c22 * r2_hi
                        + c23 * r3_hi
                    ).to(BFloat16)
                    b3_lo = (
                        p3 * xv_lo
                        + c30 * r0_lo
                        + c31 * r1_lo
                        + c32 * r2_lo
                        + c33 * r3_lo
                    ).to(BFloat16)
                    b3_hi = (
                        p3 * xv_hi
                        + c30 * r0_hi
                        + c31 * r1_hi
                        + c32 * r2_hi
                        + c33 * r3_hi
                    ).to(BFloat16)
                    r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
                    r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
                    r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
                    r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
                    o0[wd] = _pack_bf16_pair(r0_lo, r0_hi)
                    o1[wd] = _pack_bf16_pair(r1_lo, r1_hi)
                    o2[wd] = _pack_bf16_pair(r2_lo, r2_hi)
                    o3[wd] = _pack_bf16_pair(r3_lo, r3_hi)
                yb_lo = _contract_four(
                    in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                ).to(BFloat16)
                yb_hi = _contract_four(
                    in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                ).to(BFloat16)
                yl, yh = Float32(yb_lo), Float32(yb_hi)
                sq_y += yl * yl + yh * yh
                y_reg[p_idx * 4 + wd] = _pack_bf16_pair(yl, yh)
            if const_expr(not self.pre_only):
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff,
                    o0[0],
                    o0[1],
                    o0[2],
                    o0[3],
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff,
                    o1[0],
                    o1[1],
                    o1[2],
                    o1[3],
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff,
                    o2[0],
                    o2[1],
                    o2[2],
                    o2[3],
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff,
                    o3[0],
                    o3[1],
                    o3[2],
                    o3[3],
                )
            else:
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff,
                    rw0[0],
                    rw0[1],
                    rw0[2],
                    rw0[3],
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff,
                    rw1[0],
                    rw1[1],
                    rw1[2],
                    rw1[3],
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff,
                    rw2[0],
                    rw2[1],
                    rw2[2],
                    rw2[3],
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff,
                    rw3[0],
                    rw3[1],
                    rw3[2],
                    rw3[3],
                )

        # Single-CTA reduction across all warps (1 bar.sync; every warp gets exact tot)
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
        tot = _warp_allreduce_sum(ct)
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        norm_aligned = (norm_base & Int64(15)) == Int64(0)

        for p_idx in cutlass.range_constexpr(self.packs_per_thread):
            pack = Int32(p_idx * self.threads) + tid
            boff = Int64(pack) * Int64(16)
            outw = cute.make_rmem_tensor((4,), Uint32)
            vals_f = cute.make_rmem_tensor((8,), Float32)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[p_idx * 4 + wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = u32_as_f32(ww[wd] << Uint32(16))
                        w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
                else:
                    wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[p_idx * 4 + wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    yw = y_reg[p_idx * 4 + wd]
                    v0 = u32_as_f32(yw << Uint32(16))
                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                        vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                )
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                )
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                a_values_u32[word_base] = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                a_values_u32[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                if (lane & Int32(3)) == Int32(0):
                    a_scales[
                        Int64(row) * Int64(self.hidden // 32) + Int64(pack >> Int32(2))
                    ] = scale_byte.to(Uint8)


class MultiCtaMhcPostYNorm:
    """SM89 multi-CTA post-update + lagged contraction + RMSNorm [+ bit-exact MXFP8].

    Splits ``hidden`` across ``num_ctas`` CTAs per token row (default 8 on SM89
    GPUs with >= 64 SMs, e.g. RTX 4090 D's 114 SMs) so ``M <= 8`` decode steps
    launch ``8 * M`` CTAs (8..64 <= 114 SMs, guaranteed co-resident) instead of
    serializing 115 KiB of memory traffic through a single SM.

    Cross-CTA ``sq_y`` reduction uses one private L2 slot per CTA rank
    ``sync_sq[row, c_rank]`` plus a self-resetting arrive/done barrier in
    ``sync_ctrl[row, 0..1]``, summed in fixed ``0..num_ctas-1`` order via
    ``ld.global.cg`` for 100% bit-exact determinism across eager and CUDA Graph
    replays.
    """

    def __init__(
        self,
        hidden: int,
        pre_only: bool,
        norm_eps: float,
        norm_is_bf16: bool,
        num_ctas: int = 8,
        emit_mxfp8: bool = False,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.num_ctas = int(num_ctas)
        self.packs = self.hidden // 8
        if self.packs % self.num_ctas != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by num_ctas ({self.num_ctas})"
            )
        self.packs_per_cta = self.packs // self.num_ctas
        if self.packs_per_cta % 4 != 0:
            raise ValueError(
                f"packs_per_cta ({self.packs_per_cta}) must be a multiple of 4 for MXFP8 blocks"
            )
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        self.emit_mxfp8 = bool(emit_mxfp8)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        sync_sq_ptr: cute.Pointer,
        sync_ctrl_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            sync_sq_ptr,
            cute.make_tensor(sync_sq_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            sync_ctrl_ptr,
        ).launch(
            grid=(self.num_ctas, tokens, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        sync_sq_ptr: cute.Pointer,
        sync_sq: cute.Tensor,
        sync_ctrl_ptr: cute.Pointer,
    ):
        c_rank, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        active = tid < Int32(self.packs_per_cta)
        pack = c_rank * Int32(self.packs_per_cta) + tid

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        s_tot = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)

        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        c00 = Float32(0)
        c01 = Float32(0)
        c02 = Float32(0)
        c03 = Float32(0)
        c10 = Float32(0)
        c11 = Float32(0)
        c12 = Float32(0)
        c13 = Float32(0)
        c20 = Float32(0)
        c21 = Float32(0)
        c22 = Float32(0)
        c23 = Float32(0)
        c30 = Float32(0)
        c31 = Float32(0)
        c32 = Float32(0)
        c33 = Float32(0)
        p0 = Float32(0)
        p1 = Float32(0)
        p2 = Float32(0)
        p3 = Float32(0)
        if const_expr(not self.pre_only):
            cv = (
                Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
                if lane < 16
                else Float32(0)
            )
            pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
            c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
            c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
            c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
            c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
            c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
            c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
            c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
            c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
            c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
            c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
            c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
            c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
            c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
            c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
            c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
            c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
            p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
            p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes

        y_reg = cute.make_rmem_tensor((4,), Uint32)
        sq_y = Float32(0.0)
        if active:
            boff = Int64(pack) * Int64(16)
            rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
            rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
            rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
            rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
            xw = (
                ld_global_v4_u32(x_base + boff)
                if const_expr(not self.pre_only)
                else rw0
            )
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo = u32_as_f32(rw0[wd] << Uint32(16))
                r0_hi = u32_as_f32(rw0[wd] & Uint32(0xFFFF0000))
                r1_lo = u32_as_f32(rw1[wd] << Uint32(16))
                r1_hi = u32_as_f32(rw1[wd] & Uint32(0xFFFF0000))
                r2_lo = u32_as_f32(rw2[wd] << Uint32(16))
                r2_hi = u32_as_f32(rw2[wd] & Uint32(0xFFFF0000))
                r3_lo = u32_as_f32(rw3[wd] << Uint32(16))
                r3_hi = u32_as_f32(rw3[wd] & Uint32(0xFFFF0000))
                if const_expr(not self.pre_only):
                    xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                    xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                    b0_lo = (
                        p0 * xv_lo
                        + c00 * r0_lo
                        + c01 * r1_lo
                        + c02 * r2_lo
                        + c03 * r3_lo
                    ).to(BFloat16)
                    b0_hi = (
                        p0 * xv_hi
                        + c00 * r0_hi
                        + c01 * r1_hi
                        + c02 * r2_hi
                        + c03 * r3_hi
                    ).to(BFloat16)
                    b1_lo = (
                        p1 * xv_lo
                        + c10 * r0_lo
                        + c11 * r1_lo
                        + c12 * r2_lo
                        + c13 * r3_lo
                    ).to(BFloat16)
                    b1_hi = (
                        p1 * xv_hi
                        + c10 * r0_hi
                        + c11 * r1_hi
                        + c12 * r2_hi
                        + c13 * r3_hi
                    ).to(BFloat16)
                    b2_lo = (
                        p2 * xv_lo
                        + c20 * r0_lo
                        + c21 * r1_lo
                        + c22 * r2_lo
                        + c23 * r3_lo
                    ).to(BFloat16)
                    b2_hi = (
                        p2 * xv_hi
                        + c20 * r0_hi
                        + c21 * r1_hi
                        + c22 * r2_hi
                        + c23 * r3_hi
                    ).to(BFloat16)
                    b3_lo = (
                        p3 * xv_lo
                        + c30 * r0_lo
                        + c31 * r1_lo
                        + c32 * r2_lo
                        + c33 * r3_lo
                    ).to(BFloat16)
                    b3_hi = (
                        p3 * xv_hi
                        + c30 * r0_hi
                        + c31 * r1_hi
                        + c32 * r2_hi
                        + c33 * r3_hi
                    ).to(BFloat16)
                    r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
                    r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
                    r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
                    r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
                    o0[wd] = _pack_bf16_pair(r0_lo, r0_hi)
                    o1[wd] = _pack_bf16_pair(r1_lo, r1_hi)
                    o2[wd] = _pack_bf16_pair(r2_lo, r2_hi)
                    o3[wd] = _pack_bf16_pair(r3_lo, r3_hi)
                yb_lo = _contract_four(
                    in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                ).to(BFloat16)
                yb_hi = _contract_four(
                    in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                ).to(BFloat16)
                yl, yh = Float32(yb_lo), Float32(yb_hi)
                sq_y += yl * yl + yh * yh
                y_reg[wd] = _pack_bf16_pair(yl, yh)
            if const_expr(not self.pre_only):
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
                )
            else:
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff,
                    rw0[0],
                    rw0[1],
                    rw0[2],
                    rw0[3],
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff,
                    rw1[0],
                    rw1[1],
                    rw1[2],
                    rw1[3],
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff,
                    rw2[0],
                    rw2[1],
                    rw2[2],
                    rw2[3],
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff,
                    rw3[0],
                    rw3[1],
                    rw3[2],
                    rw3[3],
                )

        # CTA-local reduction (all 32 lanes participate) -> cta_sq
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == 0:
            ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            if lane == 0:
                sq_row_base = Int64(sync_sq_ptr.toint()) + Int64(row) * Int64(
                    self.num_ctas * 4
                )
                ctrl_row_base = Int64(sync_ctrl_ptr.toint()) + Int64(row) * Int64(8)
                arrive_addr = ctrl_row_base
                done_addr = ctrl_row_base + Int64(4)
                sync_sq[Int64(row) * Int64(self.num_ctas) + Int64(c_rank)] = ct
                threadfence()
                atomic_add_global_i32(arrive_addr, Int32(1))
                spin_wait_global_ge_i32(arrive_addr, Int32(self.num_ctas))
                tot_val = Float32(0.0)
                for cr in cutlass.range_constexpr(self.num_ctas):
                    tot_val += ld_global_cg_f32(sq_row_base + Int64(cr * 4))
                s_tot[0] = tot_val
                old_done = atomic_add_global_i32(done_addr, Int32(1))
                if old_done == Int32(self.num_ctas - 1):
                    st_global_release_i32(arrive_addr, Int32(0))
                    st_global_release_i32(done_addr, Int32(0))
        cute.arch.sync_threads()
        tot = s_tot[0]
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        vals_f = cute.make_rmem_tensor((8,), Float32)
        max_abs = Float32(0.0)
        if active:
            boff = Int64(pack) * Int64(16)
            outw = cute.make_rmem_tensor((4,), Uint32)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        w0 = u32_as_f32(ww[wd] << Uint32(16))
                        w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
                else:
                    wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        yw = y_reg[wd]
                        v0 = u32_as_f32(yw << Uint32(16))
                        v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                            vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    yw = y_reg[wd]
                    v0 = u32_as_f32(yw << Uint32(16))
                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                        vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

        if const_expr(self.emit_mxfp8):
            # Uniform across all 32 lanes in every warp (zero warp divergence!)
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            if active:
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                a_values_u32[word_base] = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                a_values_u32[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                if (lane & Int32(3)) == Int32(0):
                    a_scales[
                        Int64(row) * Int64(self.hidden // 32) + Int64(pack >> Int32(2))
                    ] = scale_byte.to(Uint8)


class Sm89SingleCtaMhcPostYNorm:
    """Wave 11B SM89 single-CTA PostYNorm: eliminates redundant BF16<->FP32 casts & uses NC norm loads."""

    def __init__(
        self,
        hidden: int,
        pre_only: bool,
        norm_eps: float,
        norm_is_bf16: bool,
        emit_mxfp8: bool = False,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        self.packs_per_thread = 1 if self.packs <= 640 else 2
        if self.packs % self.packs_per_thread != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by packs_per_thread ({self.packs_per_thread})"
            )
        self.threads = self.packs // self.packs_per_thread
        if self.threads % 32 != 0 or self.threads > 1024:
            raise ValueError(
                f"single-CTA threads ({self.threads}) must be a multiple of 32 in [32, 1024]"
            )
        self.num_warps = self.threads // 32
        self.emit_mxfp8 = bool(emit_mxfp8)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
        ).launch(
            grid=(1, tokens, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
    ):
        _, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)

        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        c00 = Float32(0)
        c01 = Float32(0)
        c02 = Float32(0)
        c03 = Float32(0)
        c10 = Float32(0)
        c11 = Float32(0)
        c12 = Float32(0)
        c13 = Float32(0)
        c20 = Float32(0)
        c21 = Float32(0)
        c22 = Float32(0)
        c23 = Float32(0)
        c30 = Float32(0)
        c31 = Float32(0)
        c32 = Float32(0)
        c33 = Float32(0)
        p0 = Float32(0)
        p1 = Float32(0)
        p2 = Float32(0)
        p3 = Float32(0)
        if const_expr(not self.pre_only):
            cv = (
                Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
                if lane < 16
                else Float32(0)
            )
            pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
            c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
            c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
            c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
            c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
            c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
            c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
            c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
            c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
            c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
            c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
            c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
            c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
            c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
            c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
            c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
            c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
            p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
            p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes

        y_reg = cute.make_rmem_tensor((self.packs_per_thread * 4,), Uint32)
        sq_y = Float32(0.0)
        for p_idx in cutlass.range_constexpr(self.packs_per_thread):
            pack = Int32(p_idx * self.threads) + tid
            boff = Int64(pack) * Int64(16)
            rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
            rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
            rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
            rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
            xw = (
                ld_global_v4_u32(x_base + boff)
                if const_expr(not self.pre_only)
                else rw0
            )
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo, r0_hi = _bf16x2_to_f32x2(rw0[wd])
                r1_lo, r1_hi = _bf16x2_to_f32x2(rw1[wd])
                r2_lo, r2_hi = _bf16x2_to_f32x2(rw2[wd])
                r3_lo, r3_hi = _bf16x2_to_f32x2(rw3[wd])
                if const_expr(not self.pre_only):
                    xv_lo, xv_hi = _bf16x2_to_f32x2(xw[wd])
                    w0_pk = _pack_bf16_pair(
                        p0 * xv_lo
                        + c00 * r0_lo
                        + c01 * r1_lo
                        + c02 * r2_lo
                        + c03 * r3_lo,
                        p0 * xv_hi
                        + c00 * r0_hi
                        + c01 * r1_hi
                        + c02 * r2_hi
                        + c03 * r3_hi,
                    )
                    w1_pk = _pack_bf16_pair(
                        p1 * xv_lo
                        + c10 * r0_lo
                        + c11 * r1_lo
                        + c12 * r2_lo
                        + c13 * r3_lo,
                        p1 * xv_hi
                        + c10 * r0_hi
                        + c11 * r1_hi
                        + c12 * r2_hi
                        + c13 * r3_hi,
                    )
                    w2_pk = _pack_bf16_pair(
                        p2 * xv_lo
                        + c20 * r0_lo
                        + c21 * r1_lo
                        + c22 * r2_lo
                        + c23 * r3_lo,
                        p2 * xv_hi
                        + c20 * r0_hi
                        + c21 * r1_hi
                        + c22 * r2_hi
                        + c23 * r3_hi,
                    )
                    w3_pk = _pack_bf16_pair(
                        p3 * xv_lo
                        + c30 * r0_lo
                        + c31 * r1_lo
                        + c32 * r2_lo
                        + c33 * r3_lo,
                        p3 * xv_hi
                        + c30 * r0_hi
                        + c31 * r1_hi
                        + c32 * r2_hi
                        + c33 * r3_hi,
                    )
                    o0[wd] = w0_pk
                    o1[wd] = w1_pk
                    o2[wd] = w2_pk
                    o3[wd] = w3_pk
                    r0_lo, r0_hi = _bf16x2_to_f32x2(w0_pk)
                    r1_lo, r1_hi = _bf16x2_to_f32x2(w1_pk)
                    r2_lo, r2_hi = _bf16x2_to_f32x2(w2_pk)
                    r3_lo, r3_hi = _bf16x2_to_f32x2(w3_pk)
                yw = _pack_bf16_pair(
                    _contract_four(in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo),
                    _contract_four(in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi),
                )
                y_reg[p_idx * 4 + wd] = yw
                yl, yh = _bf16x2_to_f32x2(yw)
                sq_y += yl * yl + yh * yh
            if const_expr(not self.pre_only):
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
                )
            else:
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff,
                    rw0[0],
                    rw0[1],
                    rw0[2],
                    rw0[3],
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff,
                    rw1[0],
                    rw1[1],
                    rw1[2],
                    rw1[3],
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff,
                    rw2[0],
                    rw2[1],
                    rw2[2],
                    rw2[3],
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff,
                    rw3[0],
                    rw3[1],
                    rw3[2],
                    rw3[3],
                )

        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
        tot = _warp_allreduce_sum(ct)
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        norm_aligned = (norm_base & Int64(15)) == Int64(0)

        for p_idx in cutlass.range_constexpr(self.packs_per_thread):
            pack = Int32(p_idx * self.threads) + tid
            boff = Int64(pack) * Int64(16)
            outw = cute.make_rmem_tensor((4,), Uint32)
            vals_f = cute.make_rmem_tensor((8,), Float32)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_nc_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        v0, v1 = _bf16x2_to_f32x2(y_reg[p_idx * 4 + wd])
                        w0, w1 = _bf16x2_to_f32x2(ww[wd])
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            q0, q1 = _bf16x2_to_f32x2(p_u32)
                            vals_f[wd * 2] = q0
                            vals_f[wd * 2 + 1] = q1
                else:
                    wlo = ld_global_nc_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_nc_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        v0, v1 = _bf16x2_to_f32x2(y_reg[p_idx * 4 + wd])
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            q0, q1 = _bf16x2_to_f32x2(p_u32)
                            vals_f[wd * 2] = q0
                            vals_f[wd * 2 + 1] = q1
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    v0, v1 = _bf16x2_to_f32x2(y_reg[p_idx * 4 + wd])
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        q0, q1 = _bf16x2_to_f32x2(p_u32)
                        vals_f[wd * 2] = q0
                        vals_f[wd * 2 + 1] = q1
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                )
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                )
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                a_values_u32[word_base] = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                a_values_u32[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                if (lane & Int32(3)) == Int32(0):
                    a_scales[
                        Int64(row) * Int64(self.hidden // 32) + Int64(pack >> Int32(2))
                    ] = scale_byte.to(Uint8)


class Sm89MultiCtaMhcPostYNorm:
    """Wave 11B SM89 multi-CTA PostYNorm: 0-false-sharing 128B-padded sync + 1-atomic acq_rel barrier.

    Replaces Wave 10's blocking ``threadfence()`` + 2-atomic arrive/done + 8 serial
    ``ld.global.cg`` + shared 8B ``sync_ctrl`` line with:
      1. 128B-padded per-row ``sync_ctrl`` ``(128, 32)`` and double-buffered ``sync_sq``
         ``(2, 128, 32)`` eliminating all cross-row L2 cache-line contention.
      2. Single GPU-scope ``atom.acq_rel.gpu.global.add.u32`` + generation release/acquire
         (zero ``.sys`` ``threadfence()``, zero ``done`` atomic).
      3. Coalesced parallel warp-0 ``ld.global.cg.f32`` + fixed-order butterfly reduction
         (100% deterministic for ``num_ctas`` in ``{2, 4, 5, 8}``).
      4. Direct ``_pack_bf16_pair`` + ``_bf16x2_to_f32x2`` (eliminating 112 redundant
         BF16<->FP32 conversions/thread) and ``ld.global.nc`` for read-only ``norm_weight``.
    """

    def __init__(
        self,
        hidden: int,
        pre_only: bool,
        norm_eps: float,
        norm_is_bf16: bool,
        num_ctas: int = 8,
        emit_mxfp8: bool = False,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.num_ctas = int(num_ctas)
        if not 2 <= self.num_ctas <= 8:
            raise ValueError(
                f"Sm89MultiCtaMhcPostYNorm requires num_ctas in [2, 8], got {self.num_ctas}"
            )
        self.packs = self.hidden // 8
        if self.packs % self.num_ctas != 0:
            raise ValueError(
                f"hidden packs ({self.packs}) must be divisible by num_ctas ({self.num_ctas})"
            )
        self.packs_per_cta = self.packs // self.num_ctas
        if self.packs_per_cta % 4 != 0:
            raise ValueError(
                f"packs_per_cta ({self.packs_per_cta}) must be a multiple of 4 for MXFP8 blocks"
            )
        self.threads = ((self.packs_per_cta + 31) // 32) * 32
        self.num_warps = self.threads // 32
        self.emit_mxfp8 = bool(emit_mxfp8)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        sync_sq_ptr: cute.Pointer,
        sync_ctrl_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            sync_sq_ptr,
            sync_ctrl_ptr,
        ).launch(
            grid=(self.num_ctas, tokens, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        sync_sq_ptr: cute.Pointer,
        sync_ctrl_ptr: cute.Pointer,
    ):
        c_rank, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        active = tid < Int32(self.packs_per_cta)
        pack = c_rank * Int32(self.packs_per_cta) + tid

        smem = utils.SmemAllocator()
        warp_sq = smem.allocate_tensor(Float32, cute.make_layout((32,)), 16)
        s_tot = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)

        row4 = Int64(row) * Int64(4)
        in0 = Float32(incoming[row4 + Int64(0)])
        in1 = Float32(incoming[row4 + Int64(1)])
        in2 = Float32(incoming[row4 + Int64(2)])
        in3 = Float32(incoming[row4 + Int64(3)])
        c00 = Float32(0)
        c01 = Float32(0)
        c02 = Float32(0)
        c03 = Float32(0)
        c10 = Float32(0)
        c11 = Float32(0)
        c12 = Float32(0)
        c13 = Float32(0)
        c20 = Float32(0)
        c21 = Float32(0)
        c22 = Float32(0)
        c23 = Float32(0)
        c30 = Float32(0)
        c31 = Float32(0)
        c32 = Float32(0)
        c33 = Float32(0)
        p0 = Float32(0)
        p1 = Float32(0)
        p2 = Float32(0)
        p3 = Float32(0)
        if const_expr(not self.pre_only):
            cv = (
                Float32(prev_comb[Int64(row) * Int64(16) + Int64(lane)])
                if lane < 16
                else Float32(0)
            )
            pv = Float32(prev_post[row4 + Int64(lane)]) if lane < 4 else Float32(0)
            c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
            c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
            c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
            c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
            c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
            c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
            c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
            c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
            c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
            c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
            c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
            c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
            c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
            c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
            c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
            c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
            p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
            p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
            p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
            p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

        row_bytes = Int64(self.hidden * 2)
        res_base = Int64(res_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        out_base = Int64(out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
        x_base = Int64(x_ptr.toint()) + Int64(row) * row_bytes

        y_reg = cute.make_rmem_tensor((4,), Uint32)
        sq_y = Float32(0.0)
        if active:
            boff = Int64(pack) * Int64(16)
            rw0 = ld_global_v4_u32(res_base + Int64(0) * row_bytes + boff)
            rw1 = ld_global_v4_u32(res_base + Int64(1) * row_bytes + boff)
            rw2 = ld_global_v4_u32(res_base + Int64(2) * row_bytes + boff)
            rw3 = ld_global_v4_u32(res_base + Int64(3) * row_bytes + boff)
            xw = (
                ld_global_v4_u32(x_base + boff)
                if const_expr(not self.pre_only)
                else rw0
            )
            o0 = cute.make_rmem_tensor((4,), Uint32)
            o1 = cute.make_rmem_tensor((4,), Uint32)
            o2 = cute.make_rmem_tensor((4,), Uint32)
            o3 = cute.make_rmem_tensor((4,), Uint32)
            for wd in cutlass.range_constexpr(4):
                r0_lo, r0_hi = _bf16x2_to_f32x2(rw0[wd])
                r1_lo, r1_hi = _bf16x2_to_f32x2(rw1[wd])
                r2_lo, r2_hi = _bf16x2_to_f32x2(rw2[wd])
                r3_lo, r3_hi = _bf16x2_to_f32x2(rw3[wd])
                if const_expr(not self.pre_only):
                    xv_lo, xv_hi = _bf16x2_to_f32x2(xw[wd])
                    w0_pk = _pack_bf16_pair(
                        p0 * xv_lo
                        + c00 * r0_lo
                        + c01 * r1_lo
                        + c02 * r2_lo
                        + c03 * r3_lo,
                        p0 * xv_hi
                        + c00 * r0_hi
                        + c01 * r1_hi
                        + c02 * r2_hi
                        + c03 * r3_hi,
                    )
                    w1_pk = _pack_bf16_pair(
                        p1 * xv_lo
                        + c10 * r0_lo
                        + c11 * r1_lo
                        + c12 * r2_lo
                        + c13 * r3_lo,
                        p1 * xv_hi
                        + c10 * r0_hi
                        + c11 * r1_hi
                        + c12 * r2_hi
                        + c13 * r3_hi,
                    )
                    w2_pk = _pack_bf16_pair(
                        p2 * xv_lo
                        + c20 * r0_lo
                        + c21 * r1_lo
                        + c22 * r2_lo
                        + c23 * r3_lo,
                        p2 * xv_hi
                        + c20 * r0_hi
                        + c21 * r1_hi
                        + c22 * r2_hi
                        + c23 * r3_hi,
                    )
                    w3_pk = _pack_bf16_pair(
                        p3 * xv_lo
                        + c30 * r0_lo
                        + c31 * r1_lo
                        + c32 * r2_lo
                        + c33 * r3_lo,
                        p3 * xv_hi
                        + c30 * r0_hi
                        + c31 * r1_hi
                        + c32 * r2_hi
                        + c33 * r3_hi,
                    )
                    o0[wd] = w0_pk
                    o1[wd] = w1_pk
                    o2[wd] = w2_pk
                    o3[wd] = w3_pk
                    r0_lo, r0_hi = _bf16x2_to_f32x2(w0_pk)
                    r1_lo, r1_hi = _bf16x2_to_f32x2(w1_pk)
                    r2_lo, r2_hi = _bf16x2_to_f32x2(w2_pk)
                    r3_lo, r3_hi = _bf16x2_to_f32x2(w3_pk)
                yw = _pack_bf16_pair(
                    _contract_four(in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo),
                    _contract_four(in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi),
                )
                y_reg[wd] = yw
                yl, yh = _bf16x2_to_f32x2(yw)
                sq_y += yl * yl + yh * yh
            if const_expr(not self.pre_only):
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
                )
            else:
                st_global_v4_u32(
                    out_base + Int64(0) * row_bytes + boff,
                    rw0[0],
                    rw0[1],
                    rw0[2],
                    rw0[3],
                )
                st_global_v4_u32(
                    out_base + Int64(1) * row_bytes + boff,
                    rw1[0],
                    rw1[1],
                    rw1[2],
                    rw1[3],
                )
                st_global_v4_u32(
                    out_base + Int64(2) * row_bytes + boff,
                    rw2[0],
                    rw2[1],
                    rw2[2],
                    rw2[3],
                )
                st_global_v4_u32(
                    out_base + Int64(3) * row_bytes + boff,
                    rw3[0],
                    rw3[1],
                    rw3[2],
                    rw3[3],
                )

        # CTA-local warp reduction -> 1-atomic L2 generation barrier -> parallel warp-0 sum
        wsum = _warp_allreduce_sum(sq_y)
        if lane == 0:
            warp_sq[warp] = wsum
        cute.arch.sync_threads()
        if warp == 0:
            ct = warp_sq[lane] if lane < self.num_warps else Float32(0.0)
            ct = _warp_allreduce_sum(ct)
            buf_i = Int32(0)
            if lane == 0:
                ctrl_row_base = Int64(sync_ctrl_ptr.toint()) + Int64(row) * Int64(128)
                arrive_addr = ctrl_row_base
                gen_addr = ctrl_row_base + Int64(4)
                gen = ld_relaxed_gpu_u32(gen_addr)
                buf_i = Int32(gen & Uint32(1))
                sq_row_base_l0 = Int64(sync_sq_ptr.toint()) + (
                    Int64(buf_i) * Int64(SPLIT_LAGGED_MAX_TOKENS) + Int64(row)
                ) * Int64(128)
                st_global_f32(sq_row_base_l0 + Int64(c_rank) * Int64(4), ct)
                prior = _atom_acq_rel_gpu_add_u32(arrive_addr, Uint32(1))
                if prior == Uint32(self.num_ctas - 1):
                    _st_relaxed_gpu_u32(arrive_addr, Uint32(0))
                    _st_release_gpu_u32(gen_addr, gen + Uint32(1))
                else:
                    spin_until_changed_acquire_gpu(gen_addr, gen)
            cute.arch.sync_warp()
            buf_w = Int32(cute.arch.shuffle_sync(buf_i, Int32(0)))
            sq_row_base = Int64(sync_sq_ptr.toint()) + (
                Int64(buf_w) * Int64(SPLIT_LAGGED_MAX_TOKENS) + Int64(row)
            ) * Int64(128)
            sq_val = (
                ld_global_cg_f32(sq_row_base + Int64(lane) * Int64(4))
                if lane < Int32(self.num_ctas)
                else Float32(0.0)
            )
            sq_val = sq_val + cute.arch.shuffle_sync_bfly(sq_val, offset=1)
            if const_expr(self.num_ctas > 2):
                sq_val = sq_val + cute.arch.shuffle_sync_bfly(sq_val, offset=2)
            if const_expr(self.num_ctas > 4):
                sq_val = sq_val + cute.arch.shuffle_sync_bfly(sq_val, offset=4)
            if lane == 0:
                s_tot[0] = sq_val
        cute.arch.sync_threads()
        tot = s_tot[0]
        inv = cute.math.rsqrt(
            tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
        )

        y_base = Int64(y_ptr.toint()) + Int64(row) * row_bytes
        norm_base = Int64(norm_ptr.toint())
        vals_f = cute.make_rmem_tensor((8,), Float32)
        max_abs = Float32(0.0)
        if active:
            boff = Int64(pack) * Int64(16)
            outw = cute.make_rmem_tensor((4,), Uint32)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if norm_aligned:
                if const_expr(self.norm_is_bf16):
                    ww = ld_global_nc_v4_u32(norm_base + boff)
                    for wd in cutlass.range_constexpr(4):
                        v0, v1 = _bf16x2_to_f32x2(y_reg[wd])
                        w0, w1 = _bf16x2_to_f32x2(ww[wd])
                        p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            q0, q1 = _bf16x2_to_f32x2(p_u32)
                            vals_f[wd * 2] = q0
                            vals_f[wd * 2 + 1] = q1
                else:
                    wlo = ld_global_nc_v4_u32(norm_base + Int64(pack) * Int64(32))
                    whi = ld_global_nc_v4_u32(
                        norm_base + Int64(pack) * Int64(32) + Int64(16)
                    )
                    ws = (
                        u32_as_f32(wlo[0]),
                        u32_as_f32(wlo[1]),
                        u32_as_f32(wlo[2]),
                        u32_as_f32(wlo[3]),
                        u32_as_f32(whi[0]),
                        u32_as_f32(whi[1]),
                        u32_as_f32(whi[2]),
                        u32_as_f32(whi[3]),
                    )
                    for wd in cutlass.range_constexpr(4):
                        v0, v1 = _bf16x2_to_f32x2(y_reg[wd])
                        p_u32 = _pack_bf16_pair(
                            v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                        )
                        outw[wd] = p_u32
                        if const_expr(self.emit_mxfp8):
                            q0, q1 = _bf16x2_to_f32x2(p_u32)
                            vals_f[wd * 2] = q0
                            vals_f[wd * 2 + 1] = q1
            else:
                col_base = Int64(pack) * Int64(8)
                for wd in cutlass.range_constexpr(4):
                    v0, v1 = _bf16x2_to_f32x2(y_reg[wd])
                    w0 = Float32(norm_t[col_base + Int64(wd * 2)])
                    w1 = Float32(norm_t[col_base + Int64(wd * 2 + 1)])
                    p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                    outw[wd] = p_u32
                    if const_expr(self.emit_mxfp8):
                        q0, q1 = _bf16x2_to_f32x2(p_u32)
                        vals_f[wd * 2] = q0
                        vals_f[wd * 2 + 1] = q1
            st_global_v4_u32(y_base + boff, outw[0], outw[1], outw[2], outw[3])
            if const_expr(self.emit_mxfp8):
                max_abs = fabs_f32(vals_f[0])
                for e in cutlass.range_constexpr(1, 8):
                    max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

        if const_expr(self.emit_mxfp8):
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            if active:
                _, scale_byte = pow2_ceil_ue8m0(
                    max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                )
                if max_abs == Float32(0.0):
                    scale_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(scale_byte)
                word_base = Int64(row) * Int64(self.hidden // 4) + Int64(pack * 2)
                a_values_u32[word_base] = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                a_values_u32[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                if (lane & Int32(3)) == Int32(0):
                    a_scales[
                        Int64(row) * Int64(self.hidden // 32) + Int64(pack >> Int32(2))
                    ] = scale_byte.to(Uint8)


class ReadOnlyFnSinkhornM8:
    """Fused 1-launch ``residual_out @ fn.T`` + deterministic split-K finalize + Sinkhorn (M <= 8).

    Eliminates the separate ``_SplitFinalize`` launch (86 launches/step in decode) via
    a lightweight last-CTA-finalizes arrival counter.  The final CTA resets the
    private counter to 0, reads all ``splits`` partials via ``ld.global.cg`` (bypassing
    L1 for CUDA Graph replay / dirty-scratch coherence) in fixed deterministic order,
    and runs Sinkhorn in parallel across warps ``0..tokens-1``.
    """

    def __init__(self, hidden: int, rms_eps: float, hc_eps: float, sinkhorn_iters: int):
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.splits = self.hidden // 32
        if self.splits % 8 != 0:
            raise ValueError(f"splits ({self.splits}) must be divisible by 8")
        self.splits_per_warp = self.splits // 8

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(res_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            fn_ptr,
            partials_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            counter_ptr,
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(pre_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
        ).launch(
            grid=(self.splits, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        residual_out: cute.Tensor,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        partials: cute.Tensor,
        counter_ptr: cute.Pointer,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
    ):
        split, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            BFloat16, cute.make_layout((8, 128), stride=(132, 1)), 16
        )
        b = smem.allocate_tensor(
            Float32, cute.make_layout((24, 128), stride=(132, 1)), 16
        )
        half_sum = smem.allocate_tensor(
            Float32, cute.make_layout((8, 24), stride=(24, 1)), 16
        )
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((8, 32), stride=(32, 1)), 16
        )
        my_row_smem = smem.allocate_tensor(Int32, cute.make_layout((1,)), 16)

        bbase = shared_ptr_to_u32(b.iterator)
        fn_base = Int64(fn_ptr.toint())
        hbase = split * 32
        for i in cutlass.range_constexpr(3):
            linear = i * 1024 + tid * 4
            n, k = linear // 128, linear % 128
            src = (
                Int64(n) * Int64(4 * self.hidden)
                + Int64(k // 32) * Int64(self.hidden)
                + Int64(hbase + k % 32)
            )
            dst = bbase + (n * 132 + k) * 4
            address = fn_base + src * Int64(4)
            if (address & Int64(15)) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + part * 4, address + Int64(part * 4)
                    )
        row = warp
        h = hbase + lane
        r0, r1, r2, r3 = Float32(0), Float32(0), Float32(0), Float32(0)
        sq_r_acc = Float32(0.0)
        if row < tokens:
            rbase = Int64(row) * Int64(4 * self.hidden) + Int64(h)
            r0 = Float32(residual_out[rbase + Int64(0 * self.hidden)])
            r1 = Float32(residual_out[rbase + Int64(1 * self.hidden)])
            r2 = Float32(residual_out[rbase + Int64(2 * self.hidden)])
            r3 = Float32(residual_out[rbase + Int64(3 * self.hidden)])
            sq_r_acc = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
        a[row, 0 + lane] = r0.to(BFloat16)
        a[row, 32 + lane] = r1.to(BFloat16)
        a[row, 64 + lane] = r2.to(BFloat16)
        a[row, 96 + lane] = r3.to(BFloat16)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        group, sub = lane // 4, lane % 4
        k_half = warp // 3
        n_grp = warp % 3
        mix = n_grp * 8 + group
        total0, total1 = Float32(0.0), Float32(0.0)
        if warp < 6:
            hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
            lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)
            for kk in cutlass.range_constexpr(8):
                k0 = (k_half * 8 + kk) * 8 + sub
                k1 = k0 + 4
                a0 = f32_to_raw_bits(Float32(a[group, k0]))
                a2 = f32_to_raw_bits(Float32(a[group, k1]))
                b0 = Float32(b[mix, k0])
                b1 = Float32(b[mix, k1])
                h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                    hi0, hi1, hi2, hi3, a0, Uint32(0), a2, Uint32(0), h0, h1
                )
                lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                    lo0,
                    lo1,
                    lo2,
                    lo3,
                    a0,
                    Uint32(0),
                    a2,
                    Uint32(0),
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                if const_expr(kk % 4 == 3):
                    total0 += hi0 + lo0
                    total1 += hi1 + lo1
                    hi0, hi1, hi2, hi3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    lo0, lo1, lo2, lo3 = Float32(0), Float32(0), Float32(0), Float32(0)

        if warp >= 3 and warp < 6:
            n0 = n_grp * 8 + sub * 2
            half_sum[group, n0] = total0
            half_sum[group, n0 + 1] = total1
        sq_r = _warp_allreduce_sum(sq_r_acc)
        cute.arch.sync_threads()
        if warp < 3 and group < tokens:
            n0 = n_grp * 8 + sub * 2
            pbase = (Int64(group) * Int64(self.splits) + Int64(split)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase + Int64(n0 + 1)] = total0 + half_sum[group, n0]
            partials[pbase + Int64(n0 + 2)] = total1 + half_sum[group, n0 + 1]
        if lane == 0 and row < tokens:
            pbase = (Int64(row) * Int64(self.splits) + Int64(split)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase] = sq_r

        # Publish this CTA's partial writes before signaling arrival.
        # The final ``tokens`` (<= 8) CTAs to arrive each claim one distinct row
        # ``my_row in [0, tokens)`` and finalize ALL rows in parallel across
        # ``tokens`` SMs (at most ``tokens - 1 <= 7`` CTAs wait after
        # ``splits - tokens`` CTAs have already exited, so co-residency is
        # guaranteed deadlock-free on every SM89/SM12x GPU).
        cute.arch.sync_threads()
        if tid == Int32(0):
            threadfence()
            arrive_addr = Int64(counter_ptr.toint())
            done_addr = arrive_addr + Int64(4)
            old = atomic_add_global_i32(arrive_addr, Int32(1))
            first_fin = Int32(self.splits) - tokens
            my_row_smem[0] = Int32(-1)
            if old >= first_fin:
                my_row_smem[0] = old - first_fin
                if old < Int32(self.splits - 1):
                    spin_wait_global_ge_i32(arrive_addr, Int32(self.splits))
                if tokens == Int32(1):
                    st_global_release_i32(arrive_addr, Int32(0))
                else:
                    old_done = atomic_add_global_i32(done_addr, Int32(1))
                    if old_done == tokens - Int32(1):
                        st_global_release_i32(arrive_addr, Int32(0))
                        st_global_release_i32(done_addr, Int32(0))
        cute.arch.sync_threads()

        my_row = my_row_smem[0]
        if my_row >= Int32(0):
            partials_base = Int64(partials_ptr.toint())
            if lane < 25:
                acc = Float32(0.0)
                row_base = Int64(my_row) * Int64(self.splits)
                split_base = warp * Int32(self.splits_per_warp)
                for s in cutlass.range_constexpr(self.splits_per_warp):
                    idx = (row_base + Int64(split_base + Int32(s))) * Int64(
                        _PARTIAL_STRIDE
                    ) + Int64(lane)
                    acc += ld_global_cg_f32(partials_base + idx * Int64(4))
                warp_partials[warp, lane] = acc
            cute.arch.sync_threads()

            if warp == 0:
                row_out = Int64(my_row)
                value = Float32(0.0)
                if lane < 25:
                    for w in cutlass.range_constexpr(8):
                        value += warp_partials[w, lane]
                square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
                inv = cute.math.rsqrt(
                    square / Float32(4 * self.hidden) + Float32(self.rms_eps),
                    fastmath=True,
                )
                prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
                postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
                cvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(9)))
                if lane < 4:
                    pre[row_out * Int64(4) + Int64(lane)] = Float32(1) / (
                        Float32(1)
                        + cute.math.exp(
                            -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                            fastmath=True,
                        )
                    ) + Float32(self.hc_eps)
                    post[row_out * Int64(4) + Int64(lane)] = Float32(2) / (
                        Float32(1)
                        + cute.math.exp(
                            -(
                                postvalue * inv * Float32(scale[1])
                                + Float32(bias[lane + 4])
                            ),
                            fastmath=True,
                        )
                    )
                if lane < 16:
                    cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
                rowmax = _warp_quad_allreduce_max(cvalue)
                cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
                rowsum = _warp_quad_allreduce_sum(cvalue)
                cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
                for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                    rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                    cvalue *= cute.arch.rcp_approx(rowsum)
                    colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                    cvalue *= cute.arch.rcp_approx(colsum)
                if lane < 16:
                    comb[row_out * Int64(16) + Int64(lane)] = cvalue


class Sm89ReadOnlyFnSinkhornM8:
    """Wave 11B SM89 single-wave streaming FP32 GEMV + Sinkhorn for M <= 8.

    Eliminates Wave 10's 160-CTA wave quantization on 114-SM AD102 (160 = 114 + 46 tail),
    removes SMEM/cp.async overhead on 1.97 MiB ``fn`` by issuing streaming
    ``ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32`` directly into
    registers before loading flat-K ``residual_out`` via 16B ``ld.global.v4.u32``,
    keeps all 8 warps 100% active on full-precision FP32 FMAs, and reduces 32 (not 160)
    partials via a GPU-scope ``acq_rel`` arrival counter (zero ``.sys`` ``threadfence``).
    """

    def __init__(
        self,
        hidden: int,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        n_splits: int = 3,
        k_splits: int = 32,
    ):
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.total_k = 4 * self.hidden
        self.total_k_stripes = self.total_k // 128
        self.n_splits = int(n_splits)
        self.k_splits = int(k_splits)
        if self.n_splits not in (1, 3, 6):
            raise ValueError(f"n_splits must be in (1, 3, 6), got {self.n_splits}")
        if not 1 <= self.k_splits <= min(self.total_k_stripes, self.hidden // 32):
            raise ValueError(
                f"invalid k_splits={self.k_splits} for hidden={self.hidden}"
            )
        self.n_rows_per_cta = 24 // self.n_splits
        self.warps_per_n_row = 2 if self.n_splits == 6 else 1
        self.n_rows_per_warp = 3 if self.n_splits == 1 else 1
        self.max_stripes_per_cta = (
            self.total_k_stripes + self.k_splits - 1
        ) // self.k_splits
        self.exact_k_div = (self.total_k_stripes % self.k_splits) == 0
        self.max_stripes_per_warp = (
            self.max_stripes_per_cta + self.warps_per_n_row - 1
        ) // self.warps_per_n_row
        self.exact_warp_div = self.exact_k_div and (
            (self.max_stripes_per_cta % self.warps_per_n_row) == 0
        )
        self.max_k_per_cta = self.max_stripes_per_cta * 128
        self.num_r_iters = (self.max_stripes_per_cta + 1) // 2
        self.total_ctas = self.k_splits * self.n_splits

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            res_ptr,
            fn_ptr,
            partials_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            counter_ptr,
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(pre_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
        ).launch(
            grid=(self.k_splits, self.n_splits, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        partials: cute.Tensor,
        counter_ptr: cute.Pointer,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
    ):
        k_blk, n_blk, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        s_res = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((8, self.max_k_per_cta), stride=(self.max_k_per_cta, 1)),
            16,
        )
        s_half = smem.allocate_tensor(
            Float32, cute.make_layout((4, 8), stride=(8, 1)), 16
        )
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((8, 32), stride=(32, 1)), 16
        )
        my_row_smem = smem.allocate_tensor(Int32, cute.make_layout((1,)), 16)

        if const_expr(self.exact_k_div):
            k_stripe_start = k_blk * Int32(self.max_stripes_per_cta)
            cta_stripes = Int32(self.max_stripes_per_cta)
        else:
            k_stripe_start = (k_blk * Int32(self.total_k_stripes)) // Int32(
                self.k_splits
            )
            k_stripe_end = ((k_blk + Int32(1)) * Int32(self.total_k_stripes)) // Int32(
                self.k_splits
            )
            cta_stripes = k_stripe_end - k_stripe_start

        # Phase 1a: Issue all streaming fn loads immediately into registers so GDDR6X
        # latency overlaps with flat-K vectorized residual_out staging into SMEM.
        l2_evict = create_l2_evict_first_policy()
        fn_base = Int64(fn_ptr.toint())
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        k_half_idx = (
            (warp >> Int32(2)) if const_expr(self.warps_per_n_row == 2) else Int32(0)
        )
        fn_w = cute.make_rmem_tensor(
            (self.n_rows_per_warp, self.max_stripes_per_warp, 4), Float32
        )
        for nr in cutlass.range_constexpr(self.n_rows_per_warp):
            if const_expr(self.n_splits == 3):
                n_row = n_blk * Int32(8) + warp
            elif const_expr(self.n_splits == 6):
                n_row = n_blk * Int32(4) + (warp & Int32(3))
            else:
                n_row = warp * Int32(3) + Int32(nr)
            row_fn_base = fn_base + Int64(n_row) * Int64(self.total_k) * Int64(4)
            for si in cutlass.range_constexpr(self.max_stripes_per_warp):
                local_s = (
                    Int32(si * 2) + k_half_idx
                    if const_expr(self.warps_per_n_row == 2)
                    else Int32(si)
                )
                if const_expr(self.exact_warp_div):
                    k_el = (k_stripe_start + local_s) * Int32(128) + lane * Int32(4)
                    addr = row_fn_base + Int64(k_el) * Int64(4)
                    if fn_aligned:
                        w0, w1, w2, w3 = _ld_global_evict_first_v4_u32(addr, l2_evict)
                        fn_w[nr, si, 0] = u32_as_f32(w0)
                        fn_w[nr, si, 1] = u32_as_f32(w1)
                        fn_w[nr, si, 2] = u32_as_f32(w2)
                        fn_w[nr, si, 3] = u32_as_f32(w3)
                    else:
                        fn_w[nr, si, 0] = ld_global_nc_f32(addr)
                        fn_w[nr, si, 1] = ld_global_nc_f32(addr + Int64(4))
                        fn_w[nr, si, 2] = ld_global_nc_f32(addr + Int64(8))
                        fn_w[nr, si, 3] = ld_global_nc_f32(addr + Int64(12))
                else:
                    if local_s < cta_stripes:
                        k_el = (k_stripe_start + local_s) * Int32(128) + lane * Int32(4)
                        addr = row_fn_base + Int64(k_el) * Int64(4)
                        if fn_aligned:
                            w0, w1, w2, w3 = _ld_global_evict_first_v4_u32(
                                addr, l2_evict
                            )
                            fn_w[nr, si, 0] = u32_as_f32(w0)
                            fn_w[nr, si, 1] = u32_as_f32(w1)
                            fn_w[nr, si, 2] = u32_as_f32(w2)
                            fn_w[nr, si, 3] = u32_as_f32(w3)
                        else:
                            fn_w[nr, si, 0] = ld_global_nc_f32(addr)
                            fn_w[nr, si, 1] = ld_global_nc_f32(addr + Int64(4))
                            fn_w[nr, si, 2] = ld_global_nc_f32(addr + Int64(8))
                            fn_w[nr, si, 3] = ld_global_nc_f32(addr + Int64(12))
                    else:
                        fn_w[nr, si, 0] = Float32(0.0)
                        fn_w[nr, si, 1] = Float32(0.0)
                        fn_w[nr, si, 2] = Float32(0.0)
                        fn_w[nr, si, 3] = Float32(0.0)

        # Phase 1b: Load flat-K residual_out[0..tokens-1] with 16B coalesced loads
        # into 0-bank-conflict s_res while computing sq_r on n_blk == 0.
        s_res_u32 = shared_ptr_to_u32(s_res.iterator)
        res_base = Int64(res_ptr.toint())
        sq_r = Float32(0.0)
        if warp < tokens:
            r_row_base = res_base + (
                Int64(warp) * Int64(self.total_k) + Int64(k_stripe_start) * Int64(128)
            ) * Int64(2)
            s_row_base = s_res_u32 + warp * Int32(self.max_k_per_cta * 2)
            cta_packs = cta_stripes * Int32(16)
            sq_acc = Float32(0.0)
            for pi in cutlass.range_constexpr(self.num_r_iters):
                p_idx = Int32(pi * 32) + lane
                if p_idx < cta_packs:
                    v0, v1, v2, v3 = ld_global_v4_u32(
                        r_row_base + Int64(p_idx) * Int64(16)
                    )
                    st_shared_v4_u32(s_row_base + p_idx * Int32(16), v0, v1, v2, v3)
                    if n_blk == Int32(0):
                        a0, a1 = _bf16x2_to_f32x2(v0)
                        a2, a3 = _bf16x2_to_f32x2(v1)
                        a4, a5 = _bf16x2_to_f32x2(v2)
                        a6, a7 = _bf16x2_to_f32x2(v3)
                        sq_acc += (
                            a0 * a0
                            + a1 * a1
                            + a2 * a2
                            + a3 * a3
                            + a4 * a4
                            + a5 * a5
                            + a6 * a6
                            + a7 * a7
                        )
            if n_blk == Int32(0):
                sq_r = _warp_allreduce_sum(sq_acc)
        cute.arch.sync_threads()

        # Phase 2: Full-precision FP32 SIMT FMAs across all 8 warps (zero idle warps).
        acc = cute.make_rmem_tensor((self.n_rows_per_warp, 8), Float32)
        for nr in cutlass.range_constexpr(self.n_rows_per_warp):
            for m in cutlass.range_constexpr(8):
                acc[nr, m] = Float32(0.0)

        for si in cutlass.range_constexpr(self.max_stripes_per_warp):
            local_s = (
                Int32(si * 2) + k_half_idx
                if const_expr(self.warps_per_n_row == 2)
                else Int32(si)
            )
            if const_expr(self.exact_warp_div):
                k_smem_off = (local_s * Int32(128) + lane * Int32(4)) * Int32(2)
                for m in cutlass.range_constexpr(8):
                    if Int32(m) < tokens:
                        ru0, ru1 = ld_shared_v2_u32(
                            s_res_u32 + Int32(m * self.max_k_per_cta * 2) + k_smem_off
                        )
                        x0, x1 = _bf16x2_to_f32x2(ru0)
                        x2, x3 = _bf16x2_to_f32x2(ru1)
                        for nr in cutlass.range_constexpr(self.n_rows_per_warp):
                            acc[nr, m] = (
                                acc[nr, m]
                                + x0 * fn_w[nr, si, 0]
                                + x1 * fn_w[nr, si, 1]
                                + x2 * fn_w[nr, si, 2]
                                + x3 * fn_w[nr, si, 3]
                            )
            else:
                if local_s < cta_stripes:
                    k_smem_off = (local_s * Int32(128) + lane * Int32(4)) * Int32(2)
                    for m in cutlass.range_constexpr(8):
                        if Int32(m) < tokens:
                            ru0, ru1 = ld_shared_v2_u32(
                                s_res_u32
                                + Int32(m * self.max_k_per_cta * 2)
                                + k_smem_off
                            )
                            x0, x1 = _bf16x2_to_f32x2(ru0)
                            x2, x3 = _bf16x2_to_f32x2(ru1)
                            for nr in cutlass.range_constexpr(self.n_rows_per_warp):
                                acc[nr, m] = (
                                    acc[nr, m]
                                    + x0 * fn_w[nr, si, 0]
                                    + x1 * fn_w[nr, si, 1]
                                    + x2 * fn_w[nr, si, 2]
                                    + x3 * fn_w[nr, si, 3]
                                )

        # Warp-reduce and write disjoint columns into partials[m, k_blk, 0..24].
        for nr in cutlass.range_constexpr(self.n_rows_per_warp):
            if const_expr(self.n_splits == 3):
                n_row = n_blk * Int32(8) + warp
            elif const_expr(self.n_splits == 6):
                n_row = n_blk * Int32(4) + (warp & Int32(3))
            else:
                n_row = warp * Int32(3) + Int32(nr)
            for m in cutlass.range_constexpr(8):
                if Int32(m) < tokens:
                    val = _warp_allreduce_sum(acc[nr, m])
                    if const_expr(self.warps_per_n_row == 2):
                        acc[nr, m] = val
                        if k_half_idx == Int32(1) and lane == Int32(0):
                            s_half[warp & Int32(3), m] = val
                    else:
                        if lane == Int32(0):
                            pbase = (
                                Int64(m) * Int64(self.k_splits) + Int64(k_blk)
                            ) * Int64(_PARTIAL_STRIDE)
                            partials[pbase + Int64(n_row + Int32(1))] = val

        if const_expr(self.warps_per_n_row == 2):
            cute.arch.sync_threads()
            if k_half_idx == Int32(0) and lane == Int32(0):
                n_row = n_blk * Int32(4) + warp
                for m in cutlass.range_constexpr(8):
                    if Int32(m) < tokens:
                        pbase = (
                            Int64(m) * Int64(self.k_splits) + Int64(k_blk)
                        ) * Int64(_PARTIAL_STRIDE)
                        partials[pbase + Int64(n_row + Int32(1))] = (
                            acc[0, m] + s_half[warp, m]
                        )

        if n_blk == Int32(0) and lane == Int32(0) and warp < tokens:
            pbase = (Int64(warp) * Int64(self.k_splits) + Int64(k_blk)) * Int64(
                _PARTIAL_STRIDE
            )
            partials[pbase] = sq_r

        # Phase 3: GPU-scope acq_rel arrival counter (zero .sys threadfence) + parallel Sinkhorn.
        cute.arch.sync_threads()
        if tid == Int32(0):
            arrive_addr = Int64(counter_ptr.toint())
            done_addr = arrive_addr + Int64(4)
            old = _atom_acq_rel_gpu_add_u32(arrive_addr, Uint32(1))
            first_fin = Uint32(self.total_ctas) - Uint32(tokens)
            my_row_smem[0] = Int32(-1)
            if old >= first_fin:
                my_row_smem[0] = Int32(old - first_fin)
                if old < Uint32(self.total_ctas - 1):
                    spin_wait_global_ge_i32(arrive_addr, Int32(self.total_ctas))
                if tokens == Int32(1):
                    _st_release_gpu_u32(arrive_addr, Uint32(0))
                else:
                    old_done = _atom_acq_rel_gpu_add_u32(done_addr, Uint32(1))
                    if old_done == Uint32(tokens - Int32(1)):
                        _st_relaxed_gpu_u32(arrive_addr, Uint32(0))
                        _st_release_gpu_u32(done_addr, Uint32(0))
        cute.arch.sync_threads()

        my_row = my_row_smem[0]
        if my_row >= Int32(0):
            partials_base = Int64(partials_ptr.toint())
            if lane < 25:
                r_acc = Float32(0.0)
                row_base = Int64(my_row) * Int64(self.k_splits)
                if const_expr(self.k_splits % 8 == 0):
                    spw = self.k_splits // 8
                    split_base = warp * Int32(spw)
                    for s in cutlass.range_constexpr(spw):
                        idx = (row_base + Int64(split_base + Int32(s))) * Int64(
                            _PARTIAL_STRIDE
                        ) + Int64(lane)
                        r_acc += ld_global_cg_f32(partials_base + idx * Int64(4))
                else:
                    s_idx = warp
                    while s_idx < Int32(self.k_splits):
                        idx = (row_base + Int64(s_idx)) * Int64(
                            _PARTIAL_STRIDE
                        ) + Int64(lane)
                        r_acc += ld_global_cg_f32(partials_base + idx * Int64(4))
                        s_idx += Int32(8)
                warp_partials[warp, lane] = r_acc
            cute.arch.sync_threads()

            if warp == 0:
                row_out = Int64(my_row)
                value = Float32(0.0)
                if lane < 25:
                    for w in cutlass.range_constexpr(8):
                        value += warp_partials[w, lane]
                square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
                inv = cute.math.rsqrt(
                    square / Float32(4 * self.hidden) + Float32(self.rms_eps),
                    fastmath=True,
                )
                prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
                postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
                cvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(9)))
                if lane < 4:
                    pre[row_out * Int64(4) + Int64(lane)] = Float32(1) / (
                        Float32(1)
                        + cute.math.exp(
                            -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                            fastmath=True,
                        )
                    ) + Float32(self.hc_eps)
                    post[row_out * Int64(4) + Int64(lane)] = Float32(2) / (
                        Float32(1)
                        + cute.math.exp(
                            -(
                                postvalue * inv * Float32(scale[1])
                                + Float32(bias[lane + 4])
                            ),
                            fastmath=True,
                        )
                    )
                if lane < 16:
                    cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
                rowmax = _warp_quad_allreduce_max(cvalue)
                cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
                rowsum = _warp_quad_allreduce_sum(cvalue)
                cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
                for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                    rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                    cvalue *= cute.arch.rcp_approx(rowsum)
                    colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                    cvalue *= cute.arch.rcp_approx(colsum)
                if lane < 16:
                    comb[row_out * Int64(16) + Int64(lane)] = cvalue


@dsl_user_op
def _selp_f32(a: Float32, b: Float32, cond: Int32, *, loc=None, ip=None) -> Float32:
    """Return ``a`` when ``cond != 0`` else ``b`` via branchless PTX ``selp.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Int32(cond).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .pred p;\n"
            "  setp.ne.s32 p, $3, 0;\n"
            "  selp.f32 $0, $1, $2, p;\n"
            "}\n",
            "=f,f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class Sm89ReadOnlyFnPartial:
    """SM89 single-wave M-looping ``residual_out @ fn.T`` partial projection for 1 <= M <= 256.

    Launches ``grid=(1, k_splits, 1)`` (``hidden // 64`` = 64/80/112 CTAs <= 114 SMs on
    AD102, zero cross-CTA spin) so every CTA owns one K-split (256 FP32 K-elements at
    default ``k_splits = hidden // 64``), streams its 24 x 256 FP32 ``fn`` slice from
    GDDR6X ONCE into registers (3 N-rows/warp across all 8 warps = 100% warp utilization,
    zero SMEM for ``fn``), and loops over double-buffered 8-row ``residual_out`` tiles in
    8 KiB SMEM using exact FP32 FMAs and a 9-shuffle 8-row reduce-scatter butterfly.
    """

    def __init__(self, hidden: int):
        self.hidden = int(hidden)
        self.total_k = 4 * self.hidden
        self.total_k_tiles = self.total_k // 128
        k_splits = _sm89_partial_count(1, self.hidden, adaptive=True)
        if self.total_k % 128 or self.total_k_tiles != 2 * k_splits:
            raise ValueError(
                f"Sm89ReadOnlyFnPartial requires exactly two 128-wide K-tiles per adaptive CTA; "
                f"hidden={self.hidden} gives total_k_tiles={self.total_k_tiles} for k_splits={k_splits}"
            )

    @cute.jit
    def _reduce_pair_bfly_f32(
        self,
        v_lo: Float32,
        v_hi: Float32,
        lane_bit: Int32,
        offset: cutlass.Constexpr[int],
    ) -> Float32:
        send_v = _selp_f32(v_lo, v_hi, lane_bit)
        keep_v = _selp_f32(v_hi, v_lo, lane_bit)
        return keep_v + cute.arch.shuffle_sync_bfly(send_v, offset=offset)

    @cute.jit
    def __call__(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials_ptr: cute.Pointer,
        tokens: Int32,
        k_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            res_ptr,
            fn_ptr,
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            tokens,
            k_splits,
        ).launch(
            grid=(1, k_splits, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        res_ptr: cute.Pointer,
        fn_ptr: cute.Pointer,
        partials: cute.Tensor,
        tokens: Int32,
        k_splits: Int32,
    ):
        _, split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        # Double-buffered 8-row x 256-BF16 residual_out staging (8 KiB total, 0 bank conflicts).
        s_res = smem.allocate_tensor(
            BFloat16, cute.make_layout((2, 8, 256), stride=(2048, 256, 1)), 16
        )
        s_res_u32 = shared_ptr_to_u32(s_res.iterator)
        res_base = Int64(res_ptr.toint())
        fn_base = Int64(fn_ptr.toint())
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        l2_evict = create_l2_evict_first_policy()

        k_tiles_per_cta = Int32(self.total_k_tiles) // k_splits
        k_tile_start = split * k_tiles_per_cta
        num_m_tiles = (tokens + Int32(7)) // Int32(8)
        b4 = lane & Int32(16)
        b3 = lane & Int32(8)
        b2 = lane & Int32(4)

        fn_w = cute.make_rmem_tensor((3, 2, 4), Float32)
        acc = cute.make_rmem_tensor((3, 8), Float32)
        nxt_v = cute.make_rmem_tensor((4,), Uint32)

        kt = Int32(0)
        while kt < k_tiles_per_cta:
            k_base = (k_tile_start + kt) * Int32(128)
            lane_k_limit = Int32(32)
            if kt + Int32(1) >= k_tiles_per_cta:
                lane_k_limit = Int32(16)

            # Phase 1a: Stream 24 x 256 FP32 fn slice directly into registers ONCE per CTA
            # (3 N-rows per warp across all 8 warps, L1::no_allocate + L2::evict_first).
            for nr in cutlass.range_constexpr(3):
                n_row = warp * Int32(3) + Int32(nr)
                row_fn_base = fn_base + Int64(n_row) * Int64(self.total_k) * Int64(4)
                addr0 = row_fn_base + Int64(k_base + lane * Int32(4)) * Int64(4)
                if fn_aligned:
                    w0, w1, w2, w3 = _ld_global_evict_first_v4_u32(addr0, l2_evict)
                    fn_w[nr, 0, 0] = u32_as_f32(w0)
                    fn_w[nr, 0, 1] = u32_as_f32(w1)
                    fn_w[nr, 0, 2] = u32_as_f32(w2)
                    fn_w[nr, 0, 3] = u32_as_f32(w3)
                else:
                    fn_w[nr, 0, 0] = ld_global_nc_f32(addr0)
                    fn_w[nr, 0, 1] = ld_global_nc_f32(addr0 + Int64(4))
                    fn_w[nr, 0, 2] = ld_global_nc_f32(addr0 + Int64(8))
                    fn_w[nr, 0, 3] = ld_global_nc_f32(addr0 + Int64(12))
                if kt + Int32(1) < k_tiles_per_cta:
                    addr1 = row_fn_base + Int64(
                        k_base + Int32(128) + lane * Int32(4)
                    ) * Int64(4)
                    if fn_aligned:
                        w4, w5, w6, w7 = _ld_global_evict_first_v4_u32(addr1, l2_evict)
                        fn_w[nr, 1, 0] = u32_as_f32(w4)
                        fn_w[nr, 1, 1] = u32_as_f32(w5)
                        fn_w[nr, 1, 2] = u32_as_f32(w6)
                        fn_w[nr, 1, 3] = u32_as_f32(w7)
                    else:
                        fn_w[nr, 1, 0] = ld_global_nc_f32(addr1)
                        fn_w[nr, 1, 1] = ld_global_nc_f32(addr1 + Int64(4))
                        fn_w[nr, 1, 2] = ld_global_nc_f32(addr1 + Int64(8))
                        fn_w[nr, 1, 3] = ld_global_nc_f32(addr1 + Int64(12))
                else:
                    fn_w[nr, 1, 0] = Float32(0.0)
                    fn_w[nr, 1, 1] = Float32(0.0)
                    fn_w[nr, 1, 2] = Float32(0.0)
                    fn_w[nr, 1, 3] = Float32(0.0)

            # Phase 1b: Overlap M-tile 0 residual_out load + sq_r with GDDR6X fn flight.
            if warp < tokens:
                nxt_v[0] = Uint32(0)
                nxt_v[1] = Uint32(0)
                nxt_v[2] = Uint32(0)
                nxt_v[3] = Uint32(0)
                if lane < lane_k_limit:
                    r_addr = res_base + (
                        Int64(warp) * Int64(self.total_k)
                        + Int64(k_base)
                        + Int64(lane * Int32(8))
                    ) * Int64(2)
                    lv0, lv1, lv2, lv3 = ld_global_v4_u32(r_addr)
                    nxt_v[0] = lv0
                    nxt_v[1] = lv1
                    nxt_v[2] = lv2
                    nxt_v[3] = lv3
                st_shared_v4_u32(
                    s_res_u32 + warp * Int32(512) + lane * Int32(16),
                    nxt_v[0],
                    nxt_v[1],
                    nxt_v[2],
                    nxt_v[3],
                )
                a0, a1 = _bf16x2_to_f32x2(nxt_v[0])
                a2, a3 = _bf16x2_to_f32x2(nxt_v[1])
                a4, a5 = _bf16x2_to_f32x2(nxt_v[2])
                a6, a7 = _bf16x2_to_f32x2(nxt_v[3])
                sq_part = (
                    a0 * a0
                    + a1 * a1
                    + a2 * a2
                    + a3 * a3
                    + a4 * a4
                    + a5 * a5
                    + a6 * a6
                    + a7 * a7
                )
                sq_r = _warp_allreduce_sum(sq_part)
                if lane == Int32(0):
                    pbase0 = (Int64(warp) * Int64(k_splits) + Int64(split)) * Int64(
                        _PARTIAL_STRIDE
                    )
                    if kt == Int32(0):
                        partials[pbase0] = sq_r
                    else:
                        partials[pbase0] = Float32(partials[pbase0]) + sq_r
            cute.arch.sync_threads()

            # Phase 2: Loop over all M-tiles (TM=8), prefetching next tile during compute.
            m_tile = Int32(0)
            while m_tile < num_m_tiles:
                cur_buf = m_tile & Int32(1)
                nxt_buf = Int32(1) - cur_buf
                m_base = m_tile * Int32(8)
                has_next = m_tile + Int32(1) < num_m_tiles
                nxt_row = m_base + Int32(8) + warp

                nxt_v[0] = Uint32(0)
                nxt_v[1] = Uint32(0)
                nxt_v[2] = Uint32(0)
                nxt_v[3] = Uint32(0)
                if has_next:
                    if nxt_row < tokens and lane < lane_k_limit:
                        nr_addr = res_base + (
                            Int64(nxt_row) * Int64(self.total_k)
                            + Int64(k_base)
                            + Int64(lane * Int32(8))
                        ) * Int64(2)
                        pv0, pv1, pv2, pv3 = ld_global_v4_u32(nr_addr)
                        nxt_v[0] = pv0
                        nxt_v[1] = pv1
                        nxt_v[2] = pv2
                        nxt_v[3] = pv3

                cur_s_base = s_res_u32 + cur_buf * Int32(4096) + lane * Int32(8)
                for m in cutlass.range_constexpr(8):
                    if m_base + Int32(m) < tokens:
                        row_s_off = cur_s_base + Int32(m * 512)
                        ru0, ru1 = ld_shared_v2_u32(row_s_off)
                        x0, x1 = _bf16x2_to_f32x2(ru0)
                        x2, x3 = _bf16x2_to_f32x2(ru1)
                        ru2, ru3 = ld_shared_v2_u32(row_s_off + Int32(256))
                        x4, x5 = _bf16x2_to_f32x2(ru2)
                        x6, x7 = _bf16x2_to_f32x2(ru3)
                        for nr in cutlass.range_constexpr(3):
                            acc[nr, m] = (
                                x0 * fn_w[nr, 0, 0]
                                + x1 * fn_w[nr, 0, 1]
                                + x2 * fn_w[nr, 0, 2]
                                + x3 * fn_w[nr, 0, 3]
                                + x4 * fn_w[nr, 1, 0]
                                + x5 * fn_w[nr, 1, 1]
                                + x6 * fn_w[nr, 1, 2]
                                + x7 * fn_w[nr, 1, 3]
                            )
                    else:
                        for nr in cutlass.range_constexpr(3):
                            acc[nr, m] = Float32(0.0)

                # 9-shuffle 8-row reduce-scatter butterfly: lane 4*g receives sum(acc[nr, g]).
                for nr in cutlass.range_constexpr(3):
                    u0 = self._reduce_pair_bfly_f32(acc[nr, 0], acc[nr, 4], b4, 16)
                    u1 = self._reduce_pair_bfly_f32(acc[nr, 1], acc[nr, 5], b4, 16)
                    u2 = self._reduce_pair_bfly_f32(acc[nr, 2], acc[nr, 6], b4, 16)
                    u3 = self._reduce_pair_bfly_f32(acc[nr, 3], acc[nr, 7], b4, 16)
                    w0 = self._reduce_pair_bfly_f32(u0, u2, b3, 8)
                    w1 = self._reduce_pair_bfly_f32(u1, u3, b3, 8)
                    z = self._reduce_pair_bfly_f32(w0, w1, b2, 4)
                    z = z + cute.arch.shuffle_sync_bfly(z, offset=2)
                    z = z + cute.arch.shuffle_sync_bfly(z, offset=1)
                    if (lane & Int32(3)) == Int32(0):
                        out_row = m_base + (lane >> Int32(2))
                        if out_row < tokens:
                            n_row = warp * Int32(3) + Int32(nr)
                            p_idx = (
                                Int64(out_row) * Int64(k_splits) + Int64(split)
                            ) * Int64(_PARTIAL_STRIDE) + Int64(n_row + Int32(1))
                            if kt == Int32(0):
                                partials[p_idx] = z
                            else:
                                partials[p_idx] = Float32(partials[p_idx]) + z

                if has_next:
                    if nxt_row < tokens:
                        st_shared_v4_u32(
                            s_res_u32
                            + nxt_buf * Int32(4096)
                            + warp * Int32(512)
                            + lane * Int32(16),
                            nxt_v[0],
                            nxt_v[1],
                            nxt_v[2],
                            nxt_v[3],
                        )
                        a0, a1 = _bf16x2_to_f32x2(nxt_v[0])
                        a2, a3 = _bf16x2_to_f32x2(nxt_v[1])
                        a4, a5 = _bf16x2_to_f32x2(nxt_v[2])
                        a6, a7 = _bf16x2_to_f32x2(nxt_v[3])
                        sq_part = (
                            a0 * a0
                            + a1 * a1
                            + a2 * a2
                            + a3 * a3
                            + a4 * a4
                            + a5 * a5
                            + a6 * a6
                            + a7 * a7
                        )
                        sq_r = _warp_allreduce_sum(sq_part)
                        if lane == Int32(0):
                            pbase_n = (
                                Int64(nxt_row) * Int64(k_splits) + Int64(split)
                            ) * Int64(_PARTIAL_STRIDE)
                            if kt == Int32(0):
                                partials[pbase_n] = sq_r
                            else:
                                partials[pbase_n] = Float32(partials[pbase_n]) + sq_r
                    cute.arch.sync_threads()

                m_tile += Int32(1)

            if kt + Int32(2) < k_tiles_per_cta:
                cute.arch.sync_threads()
            kt += Int32(2)


class Sm89SplitFinalize:
    """SM89 Sinkhorn finalize matching runtime ``k_splits`` from ``Sm89ReadOnlyFnPartial``."""

    def __init__(self, hidden: int, rms_eps: float, hc_eps: float, sinkhorn_iters: int):
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.num_warps = 8

    @cute.jit
    def __call__(
        self,
        partials_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        comb_ptr: cute.Pointer,
        tokens: Int32,
        k_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(partials_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(scale_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(bias_ptr, cute.make_layout((Int64(1) << Int64(16),))),
            cute.make_tensor(pre_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            k_splits,
        ).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        k_splits: Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )

        if lane < 25:
            acc = Float32(0.0)
            row_base = Int64(row) * Int64(k_splits)
            s_idx = warp
            while s_idx < k_splits:
                idx = (row_base + Int64(s_idx)) * Int64(_PARTIAL_STRIDE) + Int64(lane)
                acc += Float32(partials[idx])
                s_idx += Int32(self.num_warps)
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        if warp == 0:
            value = Float32(0.0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
            if lane < 4:
                pre[Int64(row) * Int64(4) + Int64(lane)] = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[Int64(row) * Int64(4) + Int64(lane)] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            # Register-only lane-0 4x4 Sinkhorn (zero warp-shuffle dependencies across iters).
            m00 = Float32(cute.arch.shuffle_sync(value, Int32(9)))
            m01 = Float32(cute.arch.shuffle_sync(value, Int32(10)))
            m02 = Float32(cute.arch.shuffle_sync(value, Int32(11)))
            m03 = Float32(cute.arch.shuffle_sync(value, Int32(12)))
            m10 = Float32(cute.arch.shuffle_sync(value, Int32(13)))
            m11 = Float32(cute.arch.shuffle_sync(value, Int32(14)))
            m12 = Float32(cute.arch.shuffle_sync(value, Int32(15)))
            m13 = Float32(cute.arch.shuffle_sync(value, Int32(16)))
            m20 = Float32(cute.arch.shuffle_sync(value, Int32(17)))
            m21 = Float32(cute.arch.shuffle_sync(value, Int32(18)))
            m22 = Float32(cute.arch.shuffle_sync(value, Int32(19)))
            m23 = Float32(cute.arch.shuffle_sync(value, Int32(20)))
            m30 = Float32(cute.arch.shuffle_sync(value, Int32(21)))
            m31 = Float32(cute.arch.shuffle_sync(value, Int32(22)))
            m32 = Float32(cute.arch.shuffle_sync(value, Int32(23)))
            m33 = Float32(cute.arch.shuffle_sync(value, Int32(24)))
            if lane == Int32(0):
                sc2 = Float32(scale[2])
                eps = Float32(self.hc_eps)
                m00 = m00 * inv * sc2 + Float32(bias[8])
                m01 = m01 * inv * sc2 + Float32(bias[9])
                m02 = m02 * inv * sc2 + Float32(bias[10])
                m03 = m03 * inv * sc2 + Float32(bias[11])
                m10 = m10 * inv * sc2 + Float32(bias[12])
                m11 = m11 * inv * sc2 + Float32(bias[13])
                m12 = m12 * inv * sc2 + Float32(bias[14])
                m13 = m13 * inv * sc2 + Float32(bias[15])
                m20 = m20 * inv * sc2 + Float32(bias[16])
                m21 = m21 * inv * sc2 + Float32(bias[17])
                m22 = m22 * inv * sc2 + Float32(bias[18])
                m23 = m23 * inv * sc2 + Float32(bias[19])
                m30 = m30 * inv * sc2 + Float32(bias[20])
                m31 = m31 * inv * sc2 + Float32(bias[21])
                m32 = m32 * inv * sc2 + Float32(bias[22])
                m33 = m33 * inv * sc2 + Float32(bias[23])

                rm0 = fmax_f32(fmax_f32(m00, m01), fmax_f32(m02, m03))
                rm1 = fmax_f32(fmax_f32(m10, m11), fmax_f32(m12, m13))
                rm2 = fmax_f32(fmax_f32(m20, m21), fmax_f32(m22, m23))
                rm3 = fmax_f32(fmax_f32(m30, m31), fmax_f32(m32, m33))

                m00 = cute.math.exp(m00 - rm0, fastmath=True)
                m01 = cute.math.exp(m01 - rm0, fastmath=True)
                m02 = cute.math.exp(m02 - rm0, fastmath=True)
                m03 = cute.math.exp(m03 - rm0, fastmath=True)
                m10 = cute.math.exp(m10 - rm1, fastmath=True)
                m11 = cute.math.exp(m11 - rm1, fastmath=True)
                m12 = cute.math.exp(m12 - rm1, fastmath=True)
                m13 = cute.math.exp(m13 - rm1, fastmath=True)
                m20 = cute.math.exp(m20 - rm2, fastmath=True)
                m21 = cute.math.exp(m21 - rm2, fastmath=True)
                m22 = cute.math.exp(m22 - rm2, fastmath=True)
                m23 = cute.math.exp(m23 - rm2, fastmath=True)
                m30 = cute.math.exp(m30 - rm3, fastmath=True)
                m31 = cute.math.exp(m31 - rm3, fastmath=True)
                m32 = cute.math.exp(m32 - rm3, fastmath=True)
                m33 = cute.math.exp(m33 - rm3, fastmath=True)

                r0 = cute.arch.rcp_approx((m00 + m01) + (m02 + m03))
                r1 = cute.arch.rcp_approx((m10 + m11) + (m12 + m13))
                r2 = cute.arch.rcp_approx((m20 + m21) + (m22 + m23))
                r3 = cute.arch.rcp_approx((m30 + m31) + (m32 + m33))
                m00 = m00 * r0 + eps
                m01 = m01 * r0 + eps
                m02 = m02 * r0 + eps
                m03 = m03 * r0 + eps
                m10 = m10 * r1 + eps
                m11 = m11 * r1 + eps
                m12 = m12 * r1 + eps
                m13 = m13 * r1 + eps
                m20 = m20 * r2 + eps
                m21 = m21 * r2 + eps
                m22 = m22 * r2 + eps
                m23 = m23 * r2 + eps
                m30 = m30 * r3 + eps
                m31 = m31 * r3 + eps
                m32 = m32 * r3 + eps
                m33 = m33 * r3 + eps

                c0 = cute.arch.rcp_approx(((m00 + m10) + (m20 + m30)) + eps)
                c1 = cute.arch.rcp_approx(((m01 + m11) + (m21 + m31)) + eps)
                c2 = cute.arch.rcp_approx(((m02 + m12) + (m22 + m32)) + eps)
                c3 = cute.arch.rcp_approx(((m03 + m13) + (m23 + m33)) + eps)
                m00 *= c0
                m10 *= c0
                m20 *= c0
                m30 *= c0
                m01 *= c1
                m11 *= c1
                m21 *= c1
                m31 *= c1
                m02 *= c2
                m12 *= c2
                m22 *= c2
                m32 *= c2
                m03 *= c3
                m13 *= c3
                m23 *= c3
                m33 *= c3

                for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                    r0 = cute.arch.rcp_approx(((m00 + m01) + (m02 + m03)) + eps)
                    r1 = cute.arch.rcp_approx(((m10 + m11) + (m12 + m13)) + eps)
                    r2 = cute.arch.rcp_approx(((m20 + m21) + (m22 + m23)) + eps)
                    r3 = cute.arch.rcp_approx(((m30 + m31) + (m32 + m33)) + eps)
                    m00 *= r0
                    m01 *= r0
                    m02 *= r0
                    m03 *= r0
                    m10 *= r1
                    m11 *= r1
                    m12 *= r1
                    m13 *= r1
                    m20 *= r2
                    m21 *= r2
                    m22 *= r2
                    m23 *= r2
                    m30 *= r3
                    m31 *= r3
                    m32 *= r3
                    m33 *= r3

                    c0 = cute.arch.rcp_approx(((m00 + m10) + (m20 + m30)) + eps)
                    c1 = cute.arch.rcp_approx(((m01 + m11) + (m21 + m31)) + eps)
                    c2 = cute.arch.rcp_approx(((m02 + m12) + (m22 + m32)) + eps)
                    c3 = cute.arch.rcp_approx(((m03 + m13) + (m23 + m33)) + eps)
                    m00 *= c0
                    m10 *= c0
                    m20 *= c0
                    m30 *= c0
                    m01 *= c1
                    m11 *= c1
                    m21 *= c1
                    m31 *= c1
                    m02 *= c2
                    m12 *= c2
                    m22 *= c2
                    m32 *= c2
                    m03 *= c3
                    m13 *= c3
                    m23 *= c3
                    m33 *= c3

                cbase = Int64(row) * Int64(16)
                comb[cbase + Int64(0)] = m00
                comb[cbase + Int64(1)] = m01
                comb[cbase + Int64(2)] = m02
                comb[cbase + Int64(3)] = m03
                comb[cbase + Int64(4)] = m10
                comb[cbase + Int64(5)] = m11
                comb[cbase + Int64(6)] = m12
                comb[cbase + Int64(7)] = m13
                comb[cbase + Int64(8)] = m20
                comb[cbase + Int64(9)] = m21
                comb[cbase + Int64(10)] = m22
                comb[cbase + Int64(11)] = m23
                comb[cbase + Int64(12)] = m30
                comb[cbase + Int64(13)] = m31
                comb[cbase + Int64(14)] = m32
                comb[cbase + Int64(15)] = m33


@program_cache
def _build_sm89_post_y_norm(
    ordinal: int,
    hidden: int,
    pre_only: bool,
    norm_eps: float,
    norm_dtype: torch.dtype,
    emit_mxfp8: bool,
    w11b: bool,
):
    hidden = int(hidden)
    pre_only = bool(pre_only)
    norm_eps = float(norm_eps)
    norm_is_bf16 = norm_dtype == torch.bfloat16
    emit_mxfp8 = bool(emit_mxfp8)
    norm_cute_dt = BFloat16 if norm_is_bf16 else Float32
    if hidden not in SPLIT_LAGGED_HIDDEN_SIZES or norm_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("unsupported SM89 split mHC width or norm dtype")
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(norm_cute_dt, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    # Single-CTA rows need no peer residency or mutable state in the cached runner.
    with torch.cuda.device(ordinal):
        if w11b:
            single_kernel = Sm89SingleCtaMhcPostYNorm(
                hidden,
                pre_only,
                norm_eps,
                norm_is_bf16,
                emit_mxfp8=emit_mxfp8,
            )
            single_spec = KernelCompileSpec.from_key(
                "norm.mhc.sm89_single_cta_post_y_norm_w11b",
                1,
                (
                    hidden,
                    pre_only,
                    norm_eps,
                    "bf16" if norm_is_bf16 else "fp32",
                    emit_mxfp8,
                ),
            )
        else:
            single_kernel = SingleCtaMhcPostYNorm(
                hidden,
                pre_only,
                norm_eps,
                norm_is_bf16,
                emit_mxfp8=emit_mxfp8,
            )
            single_spec = KernelCompileSpec.from_key(
                "norm.mhc.single_cta_post_y_norm",
                1,
                (
                    hidden,
                    pre_only,
                    norm_eps,
                    "bf16" if norm_is_bf16 else "fp32",
                    emit_mxfp8,
                ),
            )
        compiled_single = b12x_compile(
            single_kernel,
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=single_spec,
        )

    def run_sm89(
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        a_values=None,
        a_scales=None,
        stream=None,
    ):
        tokens = int(residual.shape[0])
        if tokens == 0:
            return
        x_t = residual if pre_only else x
        pp_t = incoming if pre_only else prev_post
        pc_t = incoming if pre_only else prev_comb
        if tokens > SPLIT_LAGGED_MAX_TOKENS:
            raise ValueError("too many rows for SM89 split mHC")
        if emit_mxfp8:
            _check_split_mxfp8(
                a_values, a_scales, tokens, hidden, residual,
                x_t, pp_t, pc_t, incoming, norm_weight, out, y,
            )
        av_t = a_values if emit_mxfp8 else y
        as_t = a_scales if emit_mxfp8 else y
        stream_int = (
            stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        )
        common = (
            make_ptr(
                BFloat16, x_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16,
                residual.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Float32, pp_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32, pc_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32,
                incoming.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                norm_cute_dt,
                norm_weight.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, y.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, av_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint8, as_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
        )
        cs = cuda_stream_from_int_or_current(stream_int)
        run_compiled(compiled_single, common + (Int32(tokens), cs))

    return attach_programs(run_sm89, compiled_single)


@program_cache
def _build_sm89_readonly_fn_sinkhorn(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    max_tokens: int | None,
    w11b: bool,
):
    hidden = int(hidden)
    rms_eps = float(rms_eps)
    hc_eps = float(hc_eps)
    sinkhorn_iters = int(sinkhorn_iters)
    if max_tokens is not None:
        max_tokens = int(max_tokens)
        if not 1 <= max_tokens <= SPLIT_LAGGED_MAX_TOKENS:
            raise ValueError(
                f"max_tokens must be in [1, {SPLIT_LAGGED_MAX_TOKENS}], got {max_tokens}"
            )
        need_m8 = max_tokens <= 8
        need_wide = max_tokens > 8
    else:
        need_m8 = True
        need_wide = True

    if hidden not in SPLIT_LAGGED_HIDDEN_SIZES:
        raise ValueError("unsupported SM89 split mHC width")
    use_sm89_w11b = bool(w11b)

    fake_p = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    fake_f = (
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    raw_partial_m8 = None
    raw_partial_wide = None
    raw_finalize = None
    raw_partial_wide_w11b = None
    raw_finalize_w11b = None
    programs = []

    with torch.cuda.device(ordinal):
        # Ordered launches publish all partials without a cross-CTA spin barrier.
        if use_sm89_w11b:
            raw_partial_wide_w11b = b12x_compile(
                Sm89ReadOnlyFnPartial(hidden),
                *fake_p,
                Int32(1),
                Int32(hidden // 64),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.sm89_readonly_fn_partial_w11b", 2, (hidden,)
                ),
            )
            programs.append(raw_partial_wide_w11b)
            raw_finalize_w11b = b12x_compile(
                Sm89SplitFinalize(hidden, rms_eps, hc_eps, sinkhorn_iters),
                *fake_f,
                Int32(1),
                Int32(hidden // 64),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "norm.mhc.sm89_split_finalize_w11b",
                    2,
                    (hidden, rms_eps, hc_eps, sinkhorn_iters),
                ),
            )
            programs.append(raw_finalize_w11b)
        else:
            if need_m8:
                raw_partial_m8 = b12x_compile(
                    ReadOnlyFnPartialM8(hidden, use_pdl=False),
                    *fake_p,
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "norm.mhc.readonly_fn_partial_m8", 1, (hidden,)
                    ),
                )
                programs.append(raw_partial_m8)
            if need_wide:
                raw_partial_wide = b12x_compile(
                    ReadOnlyFnPartial(hidden, use_pdl=False),
                    *fake_p,
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "norm.mhc.readonly_fn_partial", 1, (hidden,)
                    ),
                )
                programs.append(raw_partial_wide)
            if raw_partial_m8 is not None or raw_partial_wide is not None:
                k_finalize = _SplitFinalize(
                    hidden, rms_eps, hc_eps, sinkhorn_iters, use_pdl=False
                )
                raw_finalize = b12x_compile(
                    k_finalize,
                    *fake_f,
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "norm.mhc.split_finalize",
                        1,
                        (hidden, rms_eps, hc_eps, sinkhorn_iters),
                    ),
                )
                programs.append(raw_finalize)

    def run(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_out,
        post_out,
        comb_out,
        stream=None,
    ):
        tokens = int(residual_out.shape[0])
        if tokens == 0:
            return
        limit = max_tokens if max_tokens is not None else SPLIT_LAGGED_MAX_TOKENS
        if tokens > limit:
            raise ValueError(f"split-lagged mHC supports at most {limit} tokens, got {tokens}")
        adaptive = raw_partial_wide_w11b is not None

        k_splits_rt = _sm89_partial_count(tokens, hidden, adaptive=adaptive)
        _check_partials(
            partials, tokens, k_splits_rt, residual_out, fn, scale, bias,
            pre_out, post_out, comb_out,
        )
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        cs = cuda_stream_from_int_or_current(stream_int)
        p_ptr = make_ptr(
            Float32, partials.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        if adaptive:
            run_compiled(
                raw_partial_wide_w11b,
                (
                    make_ptr(
                        BFloat16,
                        residual_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                    ),
                    p_ptr,
                    Int32(tokens),
                    Int32(k_splits_rt),
                    cs,
                ),
            )
            run_compiled(
                raw_finalize_w11b,
                (
                    p_ptr,
                    make_ptr(
                        Float32,
                        scale.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        bias.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        pre_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        post_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        comb_out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    Int32(tokens),
                    Int32(k_splits_rt),
                    cs,
                ),
            )
            return
        if tokens <= 8 and raw_partial_m8 is not None:
            raw_partial = raw_partial_m8
        elif raw_partial_wide is not None:
            raw_partial = raw_partial_wide
        else:
            raise ValueError(
                f"split-lagged mHC runner was compiled for tokens <= 8, got {tokens}"
            )
        run_compiled(
            raw_partial,
            (
                make_ptr(
                    BFloat16,
                    residual_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                p_ptr,
                Int32(tokens),
                cs,
            ),
        )
        run_compiled(
            raw_finalize,
            (
                p_ptr,
                make_ptr(
                    Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, bias.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32, pre_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    post_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    comb_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int32(tokens),
                cs,
            ),
        )

    return attach_programs(run, *programs)


def max_fused_allreduce_mhc_tokens(
    device: torch.device,
    world_size: int,
) -> int:
    """Return the maximum supported token count for fused AllReduce+PostYNorm on ``device``."""
    if device.type != "cuda":
        return 0
    world_size = int(world_size)
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) in ((12, 0), (12, 1)):
        return (
            CLUSTER_AR_MHC_MAX_TOKENS if world_size in CLUSTER_AR_MHC_WORLD_SIZES else 0
        )
    # The SM89 fused transport waits on peers without a residency guarantee.
    return 0


class Hier4x2MhcAllReducePostYNorm:
    """SM89 TP8 fused 3-stage Hier-4+4 Lamport-sentinel AllReduce + PostYNorm (Wave 12D).

    Uses zero SM90/SM120 CTA clusters and zero Hopper+ PTX instructions. Fuses the
    Wave 11B/12D dual-socket ``hier4x2_sentinel_rsag`` transport (Socket 0
    ``(0, 1, 2, 3)``, Socket 1 ``(4, 6, 5, 7)``, xGMI twins ``0<->4, 1<->6, 2<->5, 3<->7``)
    directly into ``MultiCtaMhcPostYNorm`` residual update, lagged contraction,
    deterministic cross-CTA RMSNorm, and optional bit-exact MXFP8 quantization:

    - Eliminates 80 ``MultiCtaMhcPostYNorm`` kernel launches per decode step and 80
      intermediate ``[M, H]`` BF16 HBM write+read round-trips.
    - Wave 12D defaults to 20 CTAs x 128 threads on H=5120 (16 on H=4096, 28 on H=7168)
      so ``q_packs_per_cta = 8`` (32 packs/row = 1 exact warp/row, 4-pack MXFP8 aligned,
      2-pack INT7 aligned):
      * Loop-free 1-pack-per-thread Path A with T=0 4-quarter preload for ``M <= 16``
        (BF16) and ``M <= 32`` (INT7).
      * Arrival-order receive (Phase 2 ``s = 2 -> 1 -> 0``, Phase 4 ``d = 3 -> 2 -> 1``)
        with 11-op SWAR BF16 / 4-op MSB INT7 spin loops.
      * Zero prologue ``sync_threads()`` and zero ``threadfence_gpu()``: deferred 3-shard
        clear + ``plain_graph_epoch_arrive`` + mHC SMEM loads are hidden in the ~3.5 us
        xGMI RTT shadow, and RMSNorm uses ONE single ``atom.acq_rel.gpu`` barrier over a
        double-buffered 256B-per-row ``sync_sq`` scratchpad with parallel warp-lane sum.
    - Keeps ``y_pre`` in static SMEM (<= 24 KiB, covering ``M <= 48`` at 20 CTAs on
      H=5120) and falls back cleanly to L2-staged ``y_ptr`` up to ``M = 64``.
    - Optionally supports 2x wire-compressed symmetric INT7+FP12 (``quant="i7"``) with
      100% 8-rank bit-exact output.
    """

    def __init__(
        self,
        hidden: int,
        rank: int,
        norm_eps: float,
        norm_is_bf16: bool,
        *,
        num_ctas: int = 20,
        emit_mxfp8: bool = False,
        has_addend: bool = False,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        quant: str | None = None,
    ):
        self.hidden = int(hidden)
        self.world_size = 8
        self.rank = int(rank)
        if not 0 <= self.rank < 8:
            raise ValueError(f"rank ({self.rank}) must be in [0, 8)")
        self.norm_eps = float(norm_eps)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.packs = self.hidden // 8
        if self.packs % 4 != 0:
            raise ValueError(f"hidden packs ({self.packs}) must be divisible by 4")
        self.q_packs = self.packs // 4
        self.num_ctas = int(num_ctas)
        if not 1 <= self.num_ctas <= 64:
            raise ValueError(f"num_ctas must be in [1, 64], got {self.num_ctas}")
        if self.q_packs % self.num_ctas != 0:
            raise ValueError(
                f"q_packs ({self.q_packs}) must be divisible by num_ctas ({self.num_ctas})"
            )
        self.q_packs_per_cta = self.q_packs // self.num_ctas
        if self.q_packs_per_cta % 4 != 0:
            raise ValueError(
                f"q_packs_per_cta ({self.q_packs_per_cta}) must be a multiple of 4"
            )
        self.packs_per_cta = self.q_packs_per_cta * 4
        self.q_i7 = self.q_packs // 2
        self.q_i7_per_cta = self.q_packs_per_cta // 2
        self.threads = 128 if self.num_ctas >= 16 else 256
        self.num_warps = self.threads // 32
        self.emit_mxfp8 = bool(emit_mxfp8)
        self.has_addend = bool(has_addend)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        if quant not in (None, "i7"):
            raise ValueError(f"unsupported quant {quant!r}; expected None or 'i7'")
        self.use_i7 = quant == "i7"
        # Cap y_smem at <= 24 KiB so total static SMEM stays <= 31 KiB (< 48 KiB SM89 default).
        max_smem_rows = 24576 // (self.packs_per_cta * 16)
        self.has_smem_y = max_smem_rows >= 1
        self.smem_y_rows = (
            min(HIER4X2_AR_MHC_MAX_TOKENS, max_smem_rows) if self.has_smem_y else 1
        )

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post_ptr: cute.Pointer,
        prev_comb_ptr: cute.Pointer,
        incoming_ptr: cute.Pointer,
        norm_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32_ptr: cute.Pointer,
        a_scales_ptr: cute.Pointer,
        sync_sq_ptr: cute.Pointer,
        sync_ctrl_ptr: cute.Pointer,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            x_ptr,
            addend_ptr,
            res_ptr,
            cute.make_tensor(prev_post_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(prev_comb_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            cute.make_tensor(incoming_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            norm_ptr,
            cute.make_tensor(norm_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            out_ptr,
            y_ptr,
            cute.make_tensor(
                a_values_u32_ptr, cute.make_layout((Int64(1) << Int64(30),))
            ),
            cute.make_tensor(a_scales_ptr, cute.make_layout((Int64(1) << Int64(30),))),
            sync_sq_ptr,
            sync_ctrl_ptr,
            shard_packs,
            payload_ready_region_packs,
            tokens,
        ).launch(
            grid=(self.num_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _fast_phase_sync(
        self,
        arrive_addr: Int64,
        gen_addr: Int64,
        gdim: Int32,
    ) -> None:
        """Zero-fence cross-CTA phase lock (ordering only, no HBM flush needed)."""
        tid, _, _ = cute.arch.thread_idx()
        cute.arch.sync_threads()
        if tid == Int32(0):
            old_gen = ld_relaxed_gpu_u32(gen_addr)
            prior = _w12d_atom_relaxed_gpu_add_u32(arrive_addr, Uint32(1))
            if prior == Uint32(gdim - Int32(1)):
                _st_relaxed_gpu_u32(arrive_addr, Uint32(0))
                _st_release_gpu_u32(gen_addr, old_gen + Uint32(1))
            else:
                spin_until_changed_acquire_gpu(gen_addr, old_gen)
        cute.arch.sync_threads()

    @cute.jit
    def _fast_sq_barrier(
        self,
        arrive_addr: Int64,
        gen_addr: Int64,
        old_gen: Uint32,
        gdim: Int32,
    ) -> None:
        """Single-atomic acq_rel GPU barrier for RMSNorm sync_sq (zero threadfence_gpu)."""
        tid, _, _ = cute.arch.thread_idx()
        cute.arch.sync_threads()
        if tid == Int32(0):
            prior = _atom_acq_rel_gpu_add_u32(arrive_addr, Uint32(1))
            if prior == Uint32(gdim - Int32(1)):
                _st_relaxed_gpu_u32(arrive_addr, Uint32(0))
                _st_release_gpu_u32(gen_addr, old_gen + Uint32(1))
            else:
                spin_until_changed_acquire_gpu(gen_addr, old_gen)
        cute.arch.sync_threads()

    @cute.jit
    def _hier4x2_phase_sync(
        self,
        sync_ctrl_base: Int64,
        wire_packs: Int32,
        need_cta_sync: cutlass.Constexpr[bool] = True,
    ) -> None:
        """Keep all CTAs locked on one outbound peer at >= 160 KiB wire payloads."""
        if const_expr(self.num_ctas > 1):
            if wire_packs >= Int32(10240):
                self._fast_phase_sync(
                    sync_ctrl_base,
                    sync_ctrl_base + Int64(4),
                    Int32(self.num_ctas),
                )
            elif const_expr(need_cta_sync):
                cute.arch.sync_threads()
        elif const_expr(need_cta_sync):
            cute.arch.sync_threads()

    @cute.jit
    def _load_pack(self, input_base: Int64, addend_base: Int64, offset: Int64):
        words = ld_global_v4_u32(input_base + offset)
        if const_expr(self.has_addend):
            extra = ld_global_v4_u32(addend_base + offset)
            return (
                add_bf16x2(words[0], extra[0]),
                add_bf16x2(words[1], extra[1]),
                add_bf16x2(words[2], extra[2]),
                add_bf16x2(words[3], extra[3]),
            )
        return words

    @cute.jit
    def _accumulate_bf16_words(
        self,
        accumulator: cute.Tensor,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        initialize: cutlass.Constexpr[bool],
    ) -> None:
        words = (w0, w1, w2, w3)
        for wd in cutlass.range_constexpr(4):
            lo, hi = unpack_bf16x2(words[wd])
            lane = wd * 2
            if const_expr(initialize):
                accumulator[lane] = lo
                accumulator[lane + 1] = hi
            else:
                accumulator[lane] = accumulator[lane] + lo
                accumulator[lane + 1] = accumulator[lane + 1] + hi

    @cute.jit
    def _reduce_intra4_bf16_noclear(
        self,
        local_base: Int64,
        shard_bytes: Int64,
        wire_idx: Int64,
        self_words,
        accumulator: cute.Tensor,
    ) -> None:
        """Arrival-order (s=2->1->0) 11-op SWAR intra-socket 4-way FP32 reduce (deferred clear)."""
        local_lane = _HIER4X2_LANE[self.rank]
        incoming = cute.make_rmem_tensor((3, 4), Uint32)
        w_off = wire_idx * Int64(16)
        for s in cutlass.range_constexpr(2, -1, -1):
            w0, w1, w2, w3 = _w12d_spin_recv_bf16_pack_swar(
                local_base + Int64(s) * shard_bytes + w_off
            )
            incoming[s, 0] = w0
            incoming[s, 1] = w1
            incoming[s, 2] = w2
            incoming[s, 3] = w3
        enc_self0 = _w12d_encode_bf16_word_u32(self_words[0])
        enc_self1 = _w12d_encode_bf16_word_u32(self_words[1])
        enc_self2 = _w12d_encode_bf16_word_u32(self_words[2])
        enc_self3 = _w12d_encode_bf16_word_u32(self_words[3])
        for lr in cutlass.range_constexpr(4):
            if const_expr(lr == local_lane):
                self._accumulate_bf16_words(
                    accumulator, enc_self0, enc_self1, enc_self2, enc_self3, lr == 0
                )
            else:
                slot_idx = (lr - local_lane - 1) & 3
                self._accumulate_bf16_words(
                    accumulator,
                    incoming[slot_idx, 0],
                    incoming[slot_idx, 1],
                    incoming[slot_idx, 2],
                    incoming[slot_idx, 3],
                    lr == 0,
                )

    @cute.jit
    def _clear_3_shards(
        self,
        local_base: Int64,
        shard_bytes: Int64,
        wire_idx: Int64,
    ) -> None:
        w_off = wire_idx * Int64(16)
        for s in cutlass.range_constexpr(3):
            st_relaxed_sys_global_v4_u32(
                local_base + Int64(s) * shard_bytes + w_off,
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )

    @cute.jit
    def _recv_bf16_pack(self, addr: Int64):
        w0, w1, w2, w3 = _w12d_spin_recv_bf16_pack_swar(addr)
        st_relaxed_sys_global_v4_u32(addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        return (w0, w1, w2, w3)

    @cute.jit
    def _load_mhc_coeffs_and_epoch(
        self,
        tokens: Int32,
        tid: Int32,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        s_post: cute.Tensor,
        s_comb: cute.Tensor,
        s_in: cute.Tensor,
        self_signal: Int64,
        gdim_x: Int32,
    ) -> None:
        """Load mHC coefficients to SMEM and advance epoch inside the xGMI RTT shadow."""
        p_idx = Int32(tid)
        p_limit = tokens * Int32(4)
        while p_idx < p_limit:
            rr = p_idx >> Int32(2)
            cc = p_idx & Int32(3)
            s_post[rr, cc] = Float32(prev_post[Int64(p_idx)])
            s_in[rr, cc] = Float32(incoming[Int64(p_idx)])
            p_idx += Int32(self.threads)
        c_idx = Int32(tid)
        c_limit = tokens * Int32(16)
        while c_idx < c_limit:
            rr = c_idx >> Int32(4)
            cc = c_idx & Int32(15)
            s_comb[rr, cc] = Float32(prev_comb[Int64(c_idx)])
            c_idx += Int32(self.threads)
        # Single CTA sync serves both SMEM visibility AND guarantees every thread in
        # this CTA has already read generation before thread 0 arrives on epoch.
        cute.arch.sync_threads()
        if const_expr(self.device_slot_selection):
            if tid == Int32(0):
                plain_graph_epoch_arrive(
                    self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET),
                    self_signal + Int64(_LAMPORT_GRAPH_ARRIVED_OFFSET),
                    Uint32(gdim_x),
                )

    @cute.jit
    def _load_16_bf16_f32(
        self,
        input_base: Int64,
        addend_base: Int64,
        offset32: Int64,
        dst16: cute.Tensor,
    ) -> None:
        w_lo = ld_global_v4_u32(input_base + offset32)
        w_hi = ld_global_v4_u32(input_base + offset32 + Int64(16))
        if const_expr(self.has_addend):
            e_lo = ld_global_v4_u32(addend_base + offset32)
            e_hi = ld_global_v4_u32(addend_base + offset32 + Int64(16))
            for wi in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16x2(w_lo[wi])
                c0, c1 = unpack_bf16x2(e_lo[wi])
                dst16[wi * 2] = a0 + c0
                dst16[wi * 2 + 1] = a1 + c1
            for wi in cutlass.range_constexpr(4):
                b0, b1 = unpack_bf16x2(w_hi[wi])
                d0, d1 = unpack_bf16x2(e_hi[wi])
                dst16[8 + wi * 2] = b0 + d0
                dst16[8 + wi * 2 + 1] = b1 + d1
        else:
            for wi in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16x2(w_lo[wi])
                dst16[wi * 2] = a0
                dst16[wi * 2 + 1] = a1
            for wi in cutlass.range_constexpr(4):
                b0, b1 = unpack_bf16x2(w_hi[wi])
                dst16[8 + wi * 2] = b0
                dst16[8 + wi * 2 + 1] = b1

    @cute.jit
    def _i7_encode_16(self, vals: cute.Tensor):
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            amax = fmax_f32(amax, fabs_f32(vals[i]))
        sc = _i7_encode_scale_u32(amax)
        scale = u32_as_f32(sc << Uint32(19))
        inv_scale = div_rn_f32(Float32(1.0), scale)
        sc0 = Uint32(0x80000000) | ((sc & Uint32(7)) << Uint32(28))
        sc1 = Uint32(0x80000000) | (((sc >> Uint32(3)) & Uint32(7)) << Uint32(28))
        sc2 = Uint32(0x80000000) | (((sc >> Uint32(6)) & Uint32(7)) << Uint32(28))
        sc3 = Uint32(0x80000000) | (((sc >> Uint32(9)) & Uint32(7)) << Uint32(28))
        w0 = _pack_i7x4_with_sc3(
            vals[0] * inv_scale,
            vals[1] * inv_scale,
            vals[2] * inv_scale,
            vals[3] * inv_scale,
            sc0,
        )
        w1 = _pack_i7x4_with_sc3(
            vals[4] * inv_scale,
            vals[5] * inv_scale,
            vals[6] * inv_scale,
            vals[7] * inv_scale,
            sc1,
        )
        w2 = _pack_i7x4_with_sc3(
            vals[8] * inv_scale,
            vals[9] * inv_scale,
            vals[10] * inv_scale,
            vals[11] * inv_scale,
            sc2,
        )
        w3 = _pack_i7x4_with_sc3(
            vals[12] * inv_scale,
            vals[13] * inv_scale,
            vals[14] * inv_scale,
            vals[15] * inv_scale,
            sc3,
        )
        return (w0, w1, w2, w3)

    @cute.jit
    def _i7_decode_16(
        self,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        dst: cute.Tensor,
        initialize: cutlass.Constexpr[bool],
    ) -> None:
        sc = (
            ((w0 >> Uint32(28)) & Uint32(7))
            | (((w1 >> Uint32(28)) & Uint32(7)) << Uint32(3))
            | (((w2 >> Uint32(28)) & Uint32(7)) << Uint32(6))
            | (((w3 >> Uint32(28)) & Uint32(7)) << Uint32(9))
        )
        scale = u32_as_f32(sc << Uint32(19))
        words = (w0, w1, w2, w3)
        for wi in cutlass.range_constexpr(4):
            f0, f1, f2, f3 = _unpack_i7x4(words[wi], scale)
            base = wi * 4
            if const_expr(initialize):
                dst[base] = f0
                dst[base + 1] = f1
                dst[base + 2] = f2
                dst[base + 3] = f3
            else:
                dst[base] = dst[base] + f0
                dst[base + 1] = dst[base + 1] + f1
                dst[base + 2] = dst[base + 2] + f2
                dst[base + 3] = dst[base + 3] + f3

    @cute.jit
    def _recv_i7_pack(self, addr: Int64):
        w0, w1, w2, w3 = _w12d_spin_recv_i7_pack(addr)
        st_relaxed_sys_global_v4_u32(addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        return (w0, w1, w2, w3)

    @cute.jit
    def _reduce_intra4_i7_noclear(
        self,
        local_base: Int64,
        shard_bytes: Int64,
        wire_idx: Int64,
        self_vals: cute.Tensor,
        accumulator: cute.Tensor,
    ) -> None:
        """Arrival-order (s=2->1->0) 4-op MSB intra-socket 4-way INT7 reduce (deferred clear)."""
        local_lane = _HIER4X2_LANE[self.rank]
        incoming = cute.make_rmem_tensor((3, 4), Uint32)
        w_off = wire_idx * Int64(16)
        for s in cutlass.range_constexpr(2, -1, -1):
            w0, w1, w2, w3 = _w12d_spin_recv_i7_pack(
                local_base + Int64(s) * shard_bytes + w_off
            )
            incoming[s, 0] = w0
            incoming[s, 1] = w1
            incoming[s, 2] = w2
            incoming[s, 3] = w3
        for lr in cutlass.range_constexpr(4):
            if const_expr(lr == local_lane):
                for i in cutlass.range_constexpr(16):
                    if const_expr(lr == 0):
                        accumulator[i] = self_vals[i]
                    else:
                        accumulator[i] = accumulator[i] + self_vals[i]
            else:
                slot_idx = (lr - local_lane - 1) & 3
                self._i7_decode_16(
                    incoming[slot_idx, 0],
                    incoming[slot_idx, 1],
                    incoming[slot_idx, 2],
                    incoming[slot_idx, 3],
                    accumulator,
                    lr == 0,
                )

    @cute.jit
    def _apply_post_update_pack(
        self,
        row: Int32,
        q_lane: cutlass.Constexpr[int],
        c_idx: Int32,
        bidx: Int32,
        xw0: Uint32,
        xw1: Uint32,
        xw2: Uint32,
        xw3: Uint32,
        res_base_root: Int64,
        out_base_root: Int64,
        y_base_root: Int64,
        row_bytes: Int64,
        s_post: cute.Tensor,
        s_comb: cute.Tensor,
        s_in: cute.Tensor,
        y_smem: cute.Tensor,
        use_smem_y: cutlass.Boolean,
    ) -> None:
        col_pack = (
            Int32(q_lane * self.q_packs) + bidx * Int32(self.q_packs_per_cta) + c_idx
        )
        boff = Int64(col_pack) * Int64(16)
        res_row = res_base_root + Int64(row) * Int64(4) * row_bytes
        out_row = out_base_root + Int64(row) * Int64(4) * row_bytes
        rw0 = ld_global_v4_u32(res_row + Int64(0) * row_bytes + boff)
        rw1 = ld_global_v4_u32(res_row + Int64(1) * row_bytes + boff)
        rw2 = ld_global_v4_u32(res_row + Int64(2) * row_bytes + boff)
        rw3 = ld_global_v4_u32(res_row + Int64(3) * row_bytes + boff)

        p0 = s_post[row, 0]
        p1 = s_post[row, 1]
        p2 = s_post[row, 2]
        p3 = s_post[row, 3]
        in0 = s_in[row, 0]
        in1 = s_in[row, 1]
        in2 = s_in[row, 2]
        in3 = s_in[row, 3]
        c00 = s_comb[row, 0]
        c01 = s_comb[row, 4]
        c02 = s_comb[row, 8]
        c03 = s_comb[row, 12]
        c10 = s_comb[row, 1]
        c11 = s_comb[row, 5]
        c12 = s_comb[row, 9]
        c13 = s_comb[row, 13]
        c20 = s_comb[row, 2]
        c21 = s_comb[row, 6]
        c22 = s_comb[row, 10]
        c23 = s_comb[row, 14]
        c30 = s_comb[row, 3]
        c31 = s_comb[row, 7]
        c32 = s_comb[row, 11]
        c33 = s_comb[row, 15]

        x_words = (xw0, xw1, xw2, xw3)
        o0 = cute.make_rmem_tensor((4,), Uint32)
        o1 = cute.make_rmem_tensor((4,), Uint32)
        o2 = cute.make_rmem_tensor((4,), Uint32)
        o3 = cute.make_rmem_tensor((4,), Uint32)
        yp = cute.make_rmem_tensor((4,), Uint32)

        for wd in cutlass.range_constexpr(4):
            r0_lo, r0_hi = _bf16x2_to_f32x2(rw0[wd])
            r1_lo, r1_hi = _bf16x2_to_f32x2(rw1[wd])
            r2_lo, r2_hi = _bf16x2_to_f32x2(rw2[wd])
            r3_lo, r3_hi = _bf16x2_to_f32x2(rw3[wd])
            xv_lo, xv_hi = _bf16x2_to_f32x2(x_words[wd])
            o0_w = _pack_bf16_pair(
                p0 * xv_lo + c00 * r0_lo + c01 * r1_lo + c02 * r2_lo + c03 * r3_lo,
                p0 * xv_hi + c00 * r0_hi + c01 * r1_hi + c02 * r2_hi + c03 * r3_hi,
            )
            o1_w = _pack_bf16_pair(
                p1 * xv_lo + c10 * r0_lo + c11 * r1_lo + c12 * r2_lo + c13 * r3_lo,
                p1 * xv_hi + c10 * r0_hi + c11 * r1_hi + c12 * r2_hi + c13 * r3_hi,
            )
            o2_w = _pack_bf16_pair(
                p2 * xv_lo + c20 * r0_lo + c21 * r1_lo + c22 * r2_lo + c23 * r3_lo,
                p2 * xv_hi + c20 * r0_hi + c21 * r1_hi + c22 * r2_hi + c23 * r3_hi,
            )
            o3_w = _pack_bf16_pair(
                p3 * xv_lo + c30 * r0_lo + c31 * r1_lo + c32 * r2_lo + c33 * r3_lo,
                p3 * xv_hi + c30 * r0_hi + c31 * r1_hi + c32 * r2_hi + c33 * r3_hi,
            )
            o0[wd] = o0_w
            o1[wd] = o1_w
            o2[wd] = o2_w
            o3[wd] = o3_w
            r0_lo, r0_hi = _bf16x2_to_f32x2(o0_w)
            r1_lo, r1_hi = _bf16x2_to_f32x2(o1_w)
            r2_lo, r2_hi = _bf16x2_to_f32x2(o2_w)
            r3_lo, r3_hi = _bf16x2_to_f32x2(o3_w)
            yp[wd] = _pack_bf16_pair(
                _contract_four(in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo),
                _contract_four(in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi),
            )

        st_global_v4_u32(
            out_row + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
        )
        st_global_v4_u32(
            out_row + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
        )
        st_global_v4_u32(
            out_row + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
        )
        st_global_v4_u32(
            out_row + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
        )

        if const_expr(self.has_smem_y):
            if use_smem_y:
                local_p4 = (Int32(q_lane * self.q_packs_per_cta) + c_idx) * Int32(4)
                y_smem[row, local_p4 + Int32(0)] = yp[0]
                y_smem[row, local_p4 + Int32(1)] = yp[1]
                y_smem[row, local_p4 + Int32(2)] = yp[2]
                y_smem[row, local_p4 + Int32(3)] = yp[3]
            else:
                st_global_v4_u32(
                    y_base_root + Int64(row) * row_bytes + boff,
                    yp[0],
                    yp[1],
                    yp[2],
                    yp[3],
                )
        else:
            st_global_v4_u32(
                y_base_root + Int64(row) * row_bytes + boff,
                yp[0],
                yp[1],
                yp[2],
                yp[3],
            )

    @cute.jit
    def _decode_i7_and_post_update(
        self,
        row: Int32,
        q_lane: cutlass.Constexpr[int],
        c2: Int32,
        bidx: Int32,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        res_base_root: Int64,
        out_base_root: Int64,
        y_base_root: Int64,
        row_bytes: Int64,
        s_post: cute.Tensor,
        s_comb: cute.Tensor,
        s_in: cute.Tensor,
        y_smem: cute.Tensor,
        use_smem_y: cutlass.Boolean,
    ) -> None:
        acc16 = cute.make_rmem_tensor((16,), Float32)
        self._i7_decode_16(w0, w1, w2, w3, acc16, True)
        p_lo = cute.make_rmem_tensor((4,), Uint32)
        p_hi = cute.make_rmem_tensor((4,), Uint32)
        for wi in cutlass.range_constexpr(4):
            p_lo[wi] = pack_f32x2_to_bf16x2(acc16[wi * 2], acc16[wi * 2 + 1])
            p_hi[wi] = pack_f32x2_to_bf16x2(acc16[8 + wi * 2], acc16[8 + wi * 2 + 1])
        self._apply_post_update_pack(
            row,
            q_lane,
            c2,
            bidx,
            p_lo[0],
            p_lo[1],
            p_lo[2],
            p_lo[3],
            res_base_root,
            out_base_root,
            y_base_root,
            row_bytes,
            s_post,
            s_comb,
            s_in,
            y_smem,
            use_smem_y,
        )
        self._apply_post_update_pack(
            row,
            q_lane,
            c2 + Int32(1),
            bidx,
            p_hi[0],
            p_hi[1],
            p_hi[2],
            p_hi[3],
            res_base_root,
            out_base_root,
            y_base_root,
            row_bytes,
            s_post,
            s_comb,
            s_in,
            y_smem,
            use_smem_y,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        incoming: cute.Tensor,
        norm_ptr: cute.Pointer,
        norm_t: cute.Tensor,
        out_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        a_values_u32: cute.Tensor,
        a_scales: cute.Tensor,
        sync_sq_ptr: cute.Pointer,
        sync_ctrl_ptr: cute.Pointer,
        shard_packs: Int64,
        payload_ready_region_packs: Int64,
        tokens: Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        lane, warp = tid % 32, tid // 32

        smem = utils.SmemAllocator()
        s_post = smem.allocate_tensor(
            Float32,
            cute.make_layout((HIER4X2_AR_MHC_MAX_TOKENS, 4), stride=(4, 1)),
            16,
        )
        s_comb = smem.allocate_tensor(
            Float32,
            cute.make_layout((HIER4X2_AR_MHC_MAX_TOKENS, 16), stride=(16, 1)),
            16,
        )
        s_in = smem.allocate_tensor(
            Float32,
            cute.make_layout((HIER4X2_AR_MHC_MAX_TOKENS, 4), stride=(4, 1)),
            16,
        )
        s_row_sq = smem.allocate_tensor(
            Float32, cute.make_layout((HIER4X2_AR_MHC_MAX_TOKENS,)), 16
        )
        y_smem = smem.allocate_tensor(
            Uint32,
            cute.make_layout(
                (self.smem_y_rows, self.packs_per_cta * 4),
                stride=(self.packs_per_cta * 4, 1),
            ),
            16,
        )

        # Read generation with ZERO prologue sync_threads(); plain_graph_epoch_arrive
        # runs in the Phase 2 -> 3a xGMI RTT shadow after the SMEM coeff sync_threads().
        slot_table_addr = Int64(peer_ptrs.toint())
        self_signal = Int64(0)
        if const_expr(self.device_slot_selection):
            self_signal = _w12d_ld_global_nc_u64(
                Int64(signal_ptrs.toint()) + Int64(self.rank * 8)
            )
            generation = ld_relaxed_gpu_u32(
                self_signal + Int64(_LAMPORT_GRAPH_EPOCH_OFFSET)
            )
            slot = (generation + Uint32(self.slot_bias)) & Uint32(1)
            slot_table_addr = slot_table_addr + Int64(slot) * Int64(_MAX_RANKS * 8)

        row_bytes = Int64(self.hidden * 2)
        x_base = Int64(x_ptr.toint())
        addend_base = Int64(addend_ptr.toint())
        res_base_root = Int64(res_ptr.toint())
        out_base_root = Int64(out_ptr.toint())
        y_base_root = Int64(y_ptr.toint())
        norm_base = Int64(norm_ptr.toint())
        sync_sq_base = Int64(sync_sq_ptr.toint())
        sync_ctrl_base = Int64(sync_ctrl_ptr.toint())
        region_bytes = payload_ready_region_packs * Int64(16)
        shard_bytes = shard_packs * Int64(16)
        size_packs = tokens * Int32(self.packs)

        sock_id = 0 if self.rank < 4 else 1
        sock_ranks = _HIER4X2_SOCKET_RANKS[sock_id]
        local_lane = _HIER4X2_LANE[self.rank]
        partner_rank = _HIER4X2_PARTNER[self.rank]

        # Preload all 6 peer/local base pointers once via read-only .nc cache.
        local_base = (
            _w12d_ld_global_nc_u64(slot_table_addr + Int64(self.rank * 8))
            + region_bytes
        )
        my_shard3_base = local_base + Int64(3) * shard_bytes
        partner_shard3_base = (
            _w12d_ld_global_nc_u64(slot_table_addr + Int64(partner_rank * 8))
            + region_bytes
            + Int64(3) * shard_bytes
        )
        dst_rank_1 = sock_ranks[(local_lane + 1) & 3]
        dst_rank_2 = sock_ranks[(local_lane + 2) & 3]
        dst_rank_3 = sock_ranks[(local_lane + 3) & 3]
        peer_raw_1 = (
            _w12d_ld_global_nc_u64(slot_table_addr + Int64(dst_rank_1 * 8))
            + region_bytes
        )
        peer_raw_2 = (
            _w12d_ld_global_nc_u64(slot_table_addr + Int64(dst_rank_2 * 8))
            + region_bytes
        )
        peer_raw_3 = (
            _w12d_ld_global_nc_u64(slot_table_addr + Int64(dst_rank_3 * 8))
            + region_bytes
        )
        peer_raws = (peer_raw_1, peer_raw_2, peer_raw_3)

        use_smem_y = cutlass.Boolean(False)
        if const_expr(self.has_smem_y):
            use_smem_y = tokens <= Int32(self.smem_y_rows)

        if const_expr(not self.use_i7):
            # Exact lossless BF16 3-stage Hier-4+4 RSAG + in-kernel PostYNorm.
            cta_q_packs = tokens * Int32(self.q_packs_per_cta)
            q_wire_stride = Int64(tokens) * Int64(self.q_packs)
            cta_wire_off = Int64(bidx) * Int64(cta_q_packs)
            own_wire_base = Int64(local_lane) * q_wire_stride + cta_wire_off
            own_col_base = Int32(local_lane * self.q_packs) + Int32(bidx) * Int32(
                self.q_packs_per_cta
            )

            if cta_q_packs <= Int32(self.threads):
                # Path A: Loop-free 1-pack-per-thread fast path (covers M <= 16 at 20x128).
                active = Int32(tid) < cta_q_packs
                r = Int32(tid) // Int32(self.q_packs_per_cta)
                c = Int32(tid) - r * Int32(self.q_packs_per_cta)
                own_wire_idx = own_wire_base + Int64(tid)
                own_wire_off = own_wire_idx * Int64(16)
                q_buf = cute.make_rmem_tensor((4, 4), Uint32)
                reg_w = cute.make_rmem_tensor((4,), Uint32)

                # T=0 upfront 4-quarter preload from local HBM/L2 before touching PCIe.
                if active:
                    row_off = Int64(r) * row_bytes
                    for d in cutlass.range_constexpr(1, 4):
                        dst_lane = (local_lane + d) & 3
                        col_d = (
                            Int32(dst_lane * self.q_packs)
                            + Int32(bidx) * Int32(self.q_packs_per_cta)
                            + c
                        )
                        w_d = self._load_pack(
                            x_base, addend_base, row_off + Int64(col_d) * Int64(16)
                        )
                        q_buf[d - 1, 0] = w_d[0]
                        q_buf[d - 1, 1] = w_d[1]
                        q_buf[d - 1, 2] = w_d[2]
                        q_buf[d - 1, 3] = w_d[3]
                    w_own = self._load_pack(
                        x_base,
                        addend_base,
                        row_off + Int64(own_col_base + c) * Int64(16),
                    )
                    q_buf[3, 0] = w_own[0]
                    q_buf[3, 1] = w_own[1]
                    q_buf[3, 2] = w_own[2]
                    q_buf[3, 3] = w_own[3]

                # Phase 1: Intra-socket quarter scatter (d = 1, 2, 3), zero CTA sync < 160 KiB.
                for d in cutlass.range_constexpr(1, 4):
                    dst_lane = (local_lane + d) & 3
                    dst_slot = (local_lane - dst_lane - 1) & 3
                    dst_base = peer_raws[d - 1] + Int64(dst_slot) * shard_bytes
                    q_wire_base = Int64(dst_lane) * q_wire_stride + cta_wire_off
                    if active:
                        st_relaxed_sys_global_v4_u32(
                            dst_base + (q_wire_base + Int64(tid)) * Int64(16),
                            _w12d_encode_bf16_word_u32(q_buf[d - 1, 0]),
                            _w12d_encode_bf16_word_u32(q_buf[d - 1, 1]),
                            _w12d_encode_bf16_word_u32(q_buf[d - 1, 2]),
                            _w12d_encode_bf16_word_u32(q_buf[d - 1, 3]),
                        )
                    self._hier4x2_phase_sync(
                        sync_ctrl_base, size_packs, need_cta_sync=False
                    )

                # Phase 2: Arrival-order 4-way reduce (deferred clear) + twin xGMI push.
                if active:
                    acc = cute.make_rmem_tensor((8,), Float32)
                    self._reduce_intra4_bf16_noclear(
                        local_base,
                        shard_bytes,
                        own_wire_idx,
                        (q_buf[3, 0], q_buf[3, 1], q_buf[3, 2], q_buf[3, 3]),
                        acc,
                    )
                    for wd in cutlass.range_constexpr(4):
                        raw_w = pack_f32x2_to_bf16x2(acc[wd * 2], acc[wd * 2 + 1])
                        reg_w[wd] = _w12d_encode_bf16_word_u32(raw_w)
                    st_relaxed_sys_global_v4_u32(
                        partner_shard3_base + own_wire_off,
                        reg_w[0],
                        reg_w[1],
                        reg_w[2],
                        reg_w[3],
                    )

                # xGMI RTT shadow: clear 3 intra-socket slots + load mHC coeffs + epoch arrive.
                if active:
                    self._clear_3_shards(local_base, shard_bytes, own_wire_idx)
                self._load_mhc_coeffs_and_epoch(
                    tokens,
                    Int32(tid),
                    prev_post,
                    prev_comb,
                    incoming,
                    s_post,
                    s_comb,
                    s_in,
                    self_signal,
                    Int32(gdim_x),
                )

                # Phase 3a: Receive twin xGMI pack via 11-op SWAR + clear + final 8-way reduce.
                if active:
                    remote = self._recv_bf16_pack(my_shard3_base + own_wire_off)
                    acc = cute.make_rmem_tensor((8,), Float32)
                    self._accumulate_bf16_words(
                        acc, reg_w[0], reg_w[1], reg_w[2], reg_w[3], True
                    )
                    self._accumulate_bf16_words(
                        acc, remote[0], remote[1], remote[2], remote[3], False
                    )
                    for wd in cutlass.range_constexpr(4):
                        raw_w = pack_f32x2_to_bf16x2(acc[wd * 2], acc[wd * 2 + 1])
                        reg_w[wd] = _w12d_encode_bf16_word_u32(raw_w)

                # Phase 3b: Broadcast own quarter immediately to peers d = 1, 2, 3.
                self._hier4x2_phase_sync(
                    sync_ctrl_base, size_packs, need_cta_sync=False
                )
                for d in cutlass.range_constexpr(1, 4):
                    dst_ag_base = peer_raws[d - 1] + Int64(3) * shard_bytes
                    if active:
                        st_relaxed_sys_global_v4_u32(
                            dst_ag_base + own_wire_off,
                            reg_w[0],
                            reg_w[1],
                            reg_w[2],
                            reg_w[3],
                        )
                    if const_expr(d < 3):
                        self._hier4x2_phase_sync(
                            sync_ctrl_base, size_packs, need_cta_sync=False
                        )

                # Phase 3b -> 4 shadow: PostYNorm on own quarter while peer broadcasts arrive.
                if active:
                    self._apply_post_update_pack(
                        r,
                        local_lane,
                        c,
                        Int32(bidx),
                        reg_w[0],
                        reg_w[1],
                        reg_w[2],
                        reg_w[3],
                        res_base_root,
                        out_base_root,
                        y_base_root,
                        row_bytes,
                        s_post,
                        s_comb,
                        s_in,
                        y_smem,
                        use_smem_y,
                    )

                # Phase 4: Gather 3 remote quarters in arrival order (d = 3 -> 2 -> 1).
                for d in cutlass.range_constexpr(3, 0, -1):
                    src_lane = (local_lane + d) & 3
                    q_wire_base = Int64(src_lane) * q_wire_stride + cta_wire_off
                    if active:
                        gathered = self._recv_bf16_pack(
                            my_shard3_base + (q_wire_base + Int64(tid)) * Int64(16)
                        )
                        self._apply_post_update_pack(
                            r,
                            src_lane,
                            c,
                            Int32(bidx),
                            gathered[0],
                            gathered[1],
                            gathered[2],
                            gathered[3],
                            res_base_root,
                            out_base_root,
                            y_base_root,
                            row_bytes,
                            s_post,
                            s_comb,
                            s_in,
                            y_smem,
                            use_smem_y,
                        )
            else:
                # Phase 1 for Path B (regcache) / Path C (streaming): scatter d = 1, 2, 3.
                for d in cutlass.range_constexpr(1, 4):
                    dst_lane = (local_lane + d) & 3
                    dst_slot = (local_lane - dst_lane - 1) & 3
                    dst_base = peer_raws[d - 1] + Int64(dst_slot) * shard_bytes
                    q_wire_base = Int64(dst_lane) * q_wire_stride + cta_wire_off
                    col_base = Int32(dst_lane * self.q_packs) + Int32(bidx) * Int32(
                        self.q_packs_per_cta
                    )
                    k = Int32(tid)
                    while k < cta_q_packs:
                        r = k // Int32(self.q_packs_per_cta)
                        c = k - r * Int32(self.q_packs_per_cta)
                        off = Int64(r) * row_bytes + Int64(col_base + c) * Int64(16)
                        words = self._load_pack(x_base, addend_base, off)
                        st_relaxed_sys_global_v4_u32(
                            dst_base + (q_wire_base + Int64(k)) * Int64(16),
                            _w12d_encode_bf16_word_u32(words[0]),
                            _w12d_encode_bf16_word_u32(words[1]),
                            _w12d_encode_bf16_word_u32(words[2]),
                            _w12d_encode_bf16_word_u32(words[3]),
                        )
                        k += Int32(self.threads)
                    self._hier4x2_phase_sync(sync_ctrl_base, size_packs)

                if cta_q_packs <= Int32(
                    self.threads * _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                ):
                    # Path B: Register-cached fast path (covers up to M=64 at 20x128 & 8x256).
                    reg_words = cute.make_rmem_tensor(
                        (_HIER4X2_FUSED_REGCACHE_MAX_ITERS, 4), Uint32
                    )
                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_packs:
                            r = k // Int32(self.q_packs_per_cta)
                            c = k - r * Int32(self.q_packs_per_cta)
                            off = Int64(r) * row_bytes + Int64(
                                own_col_base + c
                            ) * Int64(16)
                            self_words = self._load_pack(x_base, addend_base, off)
                            acc = cute.make_rmem_tensor((8,), Float32)
                            self._reduce_intra4_bf16_noclear(
                                local_base,
                                shard_bytes,
                                own_wire_base + Int64(k),
                                self_words,
                                acc,
                            )
                            for wd in cutlass.range_constexpr(4):
                                raw_w = pack_f32x2_to_bf16x2(
                                    acc[wd * 2], acc[wd * 2 + 1]
                                )
                                reg_words[it, wd] = _w12d_encode_bf16_word_u32(raw_w)
                            st_relaxed_sys_global_v4_u32(
                                partner_shard3_base
                                + (own_wire_base + Int64(k)) * Int64(16),
                                reg_words[it, 0],
                                reg_words[it, 1],
                                reg_words[it, 2],
                                reg_words[it, 3],
                            )

                    # xGMI RTT shadow: clear 3 intra-socket slots + mHC coeffs + epoch arrive.
                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_packs:
                            self._clear_3_shards(
                                local_base, shard_bytes, own_wire_base + Int64(k)
                            )
                    self._load_mhc_coeffs_and_epoch(
                        tokens,
                        Int32(tid),
                        prev_post,
                        prev_comb,
                        incoming,
                        s_post,
                        s_comb,
                        s_in,
                        self_signal,
                        Int32(gdim_x),
                    )

                    # Phase 3a: Receive twin xGMI pack via SWAR + final 8-way reduce.
                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_packs:
                            remote = self._recv_bf16_pack(
                                my_shard3_base + (own_wire_base + Int64(k)) * Int64(16)
                            )
                            acc = cute.make_rmem_tensor((8,), Float32)
                            self._accumulate_bf16_words(
                                acc,
                                reg_words[it, 0],
                                reg_words[it, 1],
                                reg_words[it, 2],
                                reg_words[it, 3],
                                True,
                            )
                            self._accumulate_bf16_words(
                                acc, remote[0], remote[1], remote[2], remote[3], False
                            )
                            for wd in cutlass.range_constexpr(4):
                                raw_w = pack_f32x2_to_bf16x2(
                                    acc[wd * 2], acc[wd * 2 + 1]
                                )
                                reg_words[it, wd] = _w12d_encode_bf16_word_u32(raw_w)

                    # Phase 3b: Broadcast own quarter to peers d = 1, 2, 3.
                    self._hier4x2_phase_sync(sync_ctrl_base, size_packs)
                    for d in cutlass.range_constexpr(1, 4):
                        dst_ag_base = peer_raws[d - 1] + Int64(3) * shard_bytes
                        for it in cutlass.range_constexpr(
                            _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                        ):
                            k = Int32(tid) + Int32(it * self.threads)
                            if k < cta_q_packs:
                                st_relaxed_sys_global_v4_u32(
                                    dst_ag_base
                                    + (own_wire_base + Int64(k)) * Int64(16),
                                    reg_words[it, 0],
                                    reg_words[it, 1],
                                    reg_words[it, 2],
                                    reg_words[it, 3],
                                )
                        if const_expr(d < 3):
                            self._hier4x2_phase_sync(sync_ctrl_base, size_packs)

                    # Own-quarter PostYNorm in Phase 3b -> 4 shadow.
                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_packs:
                            r = k // Int32(self.q_packs_per_cta)
                            c = k - r * Int32(self.q_packs_per_cta)
                            self._apply_post_update_pack(
                                r,
                                local_lane,
                                c,
                                Int32(bidx),
                                reg_words[it, 0],
                                reg_words[it, 1],
                                reg_words[it, 2],
                                reg_words[it, 3],
                                res_base_root,
                                out_base_root,
                                y_base_root,
                                row_bytes,
                                s_post,
                                s_comb,
                                s_in,
                                y_smem,
                                use_smem_y,
                            )
                else:
                    # Path C: Streaming fallback (> 5 packs/thread).
                    k = Int32(tid)
                    while k < cta_q_packs:
                        r = k // Int32(self.q_packs_per_cta)
                        c = k - r * Int32(self.q_packs_per_cta)
                        off = Int64(r) * row_bytes + Int64(own_col_base + c) * Int64(16)
                        self_words = self._load_pack(x_base, addend_base, off)
                        acc = cute.make_rmem_tensor((8,), Float32)
                        self._reduce_intra4_bf16_noclear(
                            local_base,
                            shard_bytes,
                            own_wire_base + Int64(k),
                            self_words,
                            acc,
                        )
                        partial = cute.make_rmem_tensor((4,), Uint32)
                        for wd in cutlass.range_constexpr(4):
                            raw_w = pack_f32x2_to_bf16x2(acc[wd * 2], acc[wd * 2 + 1])
                            partial[wd] = _w12d_encode_bf16_word_u32(raw_w)
                        st_global_v4_u32(
                            out_base_root
                            + Int64(r) * Int64(4) * row_bytes
                            + Int64(own_col_base + c) * Int64(16),
                            partial[0],
                            partial[1],
                            partial[2],
                            partial[3],
                        )
                        st_relaxed_sys_global_v4_u32(
                            partner_shard3_base
                            + (own_wire_base + Int64(k)) * Int64(16),
                            partial[0],
                            partial[1],
                            partial[2],
                            partial[3],
                        )
                        k += Int32(self.threads)

                    k = Int32(tid)
                    while k < cta_q_packs:
                        self._clear_3_shards(
                            local_base, shard_bytes, own_wire_base + Int64(k)
                        )
                        k += Int32(self.threads)
                    self._load_mhc_coeffs_and_epoch(
                        tokens,
                        Int32(tid),
                        prev_post,
                        prev_comb,
                        incoming,
                        s_post,
                        s_comb,
                        s_in,
                        self_signal,
                        Int32(gdim_x),
                    )

                    k = Int32(tid)
                    while k < cta_q_packs:
                        r = k // Int32(self.q_packs_per_cta)
                        c = k - r * Int32(self.q_packs_per_cta)
                        w_off = (own_wire_base + Int64(k)) * Int64(16)
                        remote = self._recv_bf16_pack(my_shard3_base + w_off)
                        local_p = ld_global_v4_u32(
                            out_base_root
                            + Int64(r) * Int64(4) * row_bytes
                            + Int64(own_col_base + c) * Int64(16)
                        )
                        acc = cute.make_rmem_tensor((8,), Float32)
                        self._accumulate_bf16_words(
                            acc, local_p[0], local_p[1], local_p[2], local_p[3], True
                        )
                        self._accumulate_bf16_words(
                            acc, remote[0], remote[1], remote[2], remote[3], False
                        )
                        enc = cute.make_rmem_tensor((4,), Uint32)
                        for wd in cutlass.range_constexpr(4):
                            raw_w = pack_f32x2_to_bf16x2(acc[wd * 2], acc[wd * 2 + 1])
                            enc[wd] = _w12d_encode_bf16_word_u32(raw_w)
                        st_global_v4_u32(
                            my_shard3_base + w_off, enc[0], enc[1], enc[2], enc[3]
                        )
                        self._apply_post_update_pack(
                            r,
                            local_lane,
                            c,
                            Int32(bidx),
                            enc[0],
                            enc[1],
                            enc[2],
                            enc[3],
                            res_base_root,
                            out_base_root,
                            y_base_root,
                            row_bytes,
                            s_post,
                            s_comb,
                            s_in,
                            y_smem,
                            use_smem_y,
                        )
                        k += Int32(self.threads)

                    self._hier4x2_phase_sync(sync_ctrl_base, size_packs)
                    for d in cutlass.range_constexpr(1, 4):
                        dst_ag_base = peer_raws[d - 1] + Int64(3) * shard_bytes
                        k = Int32(tid)
                        while k < cta_q_packs:
                            w_off = (own_wire_base + Int64(k)) * Int64(16)
                            enc_w = ld_global_v4_u32(my_shard3_base + w_off)
                            st_relaxed_sys_global_v4_u32(
                                dst_ag_base + w_off,
                                enc_w[0],
                                enc_w[1],
                                enc_w[2],
                                enc_w[3],
                            )
                            if const_expr(d == 3):
                                st_relaxed_sys_global_v4_u32(
                                    my_shard3_base + w_off,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                            k += Int32(self.threads)
                        if const_expr(d < 3):
                            self._hier4x2_phase_sync(sync_ctrl_base, size_packs)
                        else:
                            cute.arch.sync_threads()

                # Phase 4 for Path B/C: arrival order d = 3 -> 2 -> 1.
                for d in cutlass.range_constexpr(3, 0, -1):
                    src_lane = (local_lane + d) & 3
                    q_wire_base = Int64(src_lane) * q_wire_stride + cta_wire_off
                    k = Int32(tid)
                    while k < cta_q_packs:
                        r = k // Int32(self.q_packs_per_cta)
                        c = k - r * Int32(self.q_packs_per_cta)
                        gathered = self._recv_bf16_pack(
                            my_shard3_base + (q_wire_base + Int64(k)) * Int64(16)
                        )
                        self._apply_post_update_pack(
                            r,
                            src_lane,
                            c,
                            Int32(bidx),
                            gathered[0],
                            gathered[1],
                            gathered[2],
                            gathered[3],
                            res_base_root,
                            out_base_root,
                            y_base_root,
                            row_bytes,
                            s_post,
                            s_comb,
                            s_in,
                            y_smem,
                            use_smem_y,
                        )
                        k += Int32(self.threads)
        else:
            # 2x wire-compressed INT7+FP12 3-stage Hier-4+4 RSAG + in-kernel PostYNorm.
            cta_q_i7 = tokens * Int32(self.q_i7_per_cta)
            q_i7_stride = Int64(tokens) * Int64(self.q_i7)
            cta_i7_off = Int64(bidx) * Int64(cta_q_i7)
            own_wire_base = Int64(local_lane) * q_i7_stride + cta_i7_off
            own_col_base = Int32(local_lane * self.q_packs) + Int32(bidx) * Int32(
                self.q_packs_per_cta
            )
            wire_sync_packs = size_packs >> Int32(1)

            if cta_q_i7 <= Int32(self.threads):
                # Path A: Loop-free 1-INT7-packet-per-thread (covers M <= 32 at 20x128).
                active = Int32(tid) < cta_q_i7
                r = Int32(tid) // Int32(self.q_i7_per_cta)
                c2 = (Int32(tid) - r * Int32(self.q_i7_per_cta)) * Int32(2)
                own_wire_idx = own_wire_base + Int64(tid)
                own_wire_off = own_wire_idx * Int64(16)
                own_vals = cute.make_rmem_tensor((16,), Float32)
                reg_pkt = cute.make_rmem_tensor((4,), Uint32)

                if active:
                    self._load_16_bf16_f32(
                        x_base,
                        addend_base,
                        Int64(r) * row_bytes + Int64(own_col_base + c2) * Int64(16),
                        own_vals,
                    )

                for d in cutlass.range_constexpr(1, 4):
                    dst_lane = (local_lane + d) & 3
                    dst_slot = (local_lane - dst_lane - 1) & 3
                    dst_base = peer_raws[d - 1] + Int64(dst_slot) * shard_bytes
                    q_wire_base = Int64(dst_lane) * q_i7_stride + cta_i7_off
                    col_base = Int32(dst_lane * self.q_packs) + Int32(bidx) * Int32(
                        self.q_packs_per_cta
                    )
                    if active:
                        vals = cute.make_rmem_tensor((16,), Float32)
                        self._load_16_bf16_f32(
                            x_base,
                            addend_base,
                            Int64(r) * row_bytes + Int64(col_base + c2) * Int64(16),
                            vals,
                        )
                        pkt = self._i7_encode_16(vals)
                        st_relaxed_sys_global_v4_u32(
                            dst_base + (q_wire_base + Int64(tid)) * Int64(16),
                            pkt[0],
                            pkt[1],
                            pkt[2],
                            pkt[3],
                        )
                    self._hier4x2_phase_sync(
                        sync_ctrl_base, wire_sync_packs, need_cta_sync=False
                    )

                if active:
                    acc16 = cute.make_rmem_tensor((16,), Float32)
                    self._reduce_intra4_i7_noclear(
                        local_base, shard_bytes, own_wire_idx, own_vals, acc16
                    )
                    s_pkt = self._i7_encode_16(acc16)
                    for wi in cutlass.range_constexpr(4):
                        reg_pkt[wi] = s_pkt[wi]
                    st_relaxed_sys_global_v4_u32(
                        partner_shard3_base + own_wire_off,
                        s_pkt[0],
                        s_pkt[1],
                        s_pkt[2],
                        s_pkt[3],
                    )

                if active:
                    self._clear_3_shards(local_base, shard_bytes, own_wire_idx)
                self._load_mhc_coeffs_and_epoch(
                    tokens,
                    Int32(tid),
                    prev_post,
                    prev_comb,
                    incoming,
                    s_post,
                    s_comb,
                    s_in,
                    self_signal,
                    Int32(gdim_x),
                )

                if active:
                    r_pkt = self._recv_i7_pack(my_shard3_base + own_wire_off)
                    acc16 = cute.make_rmem_tensor((16,), Float32)
                    self._i7_decode_16(
                        reg_pkt[0], reg_pkt[1], reg_pkt[2], reg_pkt[3], acc16, True
                    )
                    self._i7_decode_16(
                        r_pkt[0], r_pkt[1], r_pkt[2], r_pkt[3], acc16, False
                    )
                    f_pkt = self._i7_encode_16(acc16)
                    for wi in cutlass.range_constexpr(4):
                        reg_pkt[wi] = f_pkt[wi]

                self._hier4x2_phase_sync(
                    sync_ctrl_base, wire_sync_packs, need_cta_sync=False
                )
                for d in cutlass.range_constexpr(1, 4):
                    dst_ag_base = peer_raws[d - 1] + Int64(3) * shard_bytes
                    if active:
                        st_relaxed_sys_global_v4_u32(
                            dst_ag_base + own_wire_off,
                            reg_pkt[0],
                            reg_pkt[1],
                            reg_pkt[2],
                            reg_pkt[3],
                        )
                    if const_expr(d < 3):
                        self._hier4x2_phase_sync(
                            sync_ctrl_base, wire_sync_packs, need_cta_sync=False
                        )

                # Decode f_pkt identically on owner rank for 8-rank bit-exactness.
                if active:
                    self._decode_i7_and_post_update(
                        r,
                        local_lane,
                        c2,
                        Int32(bidx),
                        reg_pkt[0],
                        reg_pkt[1],
                        reg_pkt[2],
                        reg_pkt[3],
                        res_base_root,
                        out_base_root,
                        y_base_root,
                        row_bytes,
                        s_post,
                        s_comb,
                        s_in,
                        y_smem,
                        use_smem_y,
                    )

                for d in cutlass.range_constexpr(3, 0, -1):
                    src_lane = (local_lane + d) & 3
                    q_wire_base = Int64(src_lane) * q_i7_stride + cta_i7_off
                    if active:
                        f_pkt = self._recv_i7_pack(
                            my_shard3_base + (q_wire_base + Int64(tid)) * Int64(16)
                        )
                        self._decode_i7_and_post_update(
                            r,
                            src_lane,
                            c2,
                            Int32(bidx),
                            f_pkt[0],
                            f_pkt[1],
                            f_pkt[2],
                            f_pkt[3],
                            res_base_root,
                            out_base_root,
                            y_base_root,
                            row_bytes,
                            s_post,
                            s_comb,
                            s_in,
                            y_smem,
                            use_smem_y,
                        )
            else:
                for d in cutlass.range_constexpr(1, 4):
                    dst_lane = (local_lane + d) & 3
                    dst_slot = (local_lane - dst_lane - 1) & 3
                    dst_base = peer_raws[d - 1] + Int64(dst_slot) * shard_bytes
                    q_wire_base = Int64(dst_lane) * q_i7_stride + cta_i7_off
                    col_base = Int32(dst_lane * self.q_packs) + Int32(bidx) * Int32(
                        self.q_packs_per_cta
                    )
                    k = Int32(tid)
                    while k < cta_q_i7:
                        r = k // Int32(self.q_i7_per_cta)
                        c2 = (k - r * Int32(self.q_i7_per_cta)) * Int32(2)
                        off32 = Int64(r) * row_bytes + Int64(col_base + c2) * Int64(16)
                        vals = cute.make_rmem_tensor((16,), Float32)
                        self._load_16_bf16_f32(x_base, addend_base, off32, vals)
                        pkt = self._i7_encode_16(vals)
                        st_relaxed_sys_global_v4_u32(
                            dst_base + (q_wire_base + Int64(k)) * Int64(16),
                            pkt[0],
                            pkt[1],
                            pkt[2],
                            pkt[3],
                        )
                        k += Int32(self.threads)
                    self._hier4x2_phase_sync(sync_ctrl_base, wire_sync_packs)

                if cta_q_i7 <= Int32(self.threads * _HIER4X2_FUSED_REGCACHE_MAX_ITERS):
                    reg_pkt = cute.make_rmem_tensor(
                        (_HIER4X2_FUSED_REGCACHE_MAX_ITERS, 4), Uint32
                    )
                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_i7:
                            r = k // Int32(self.q_i7_per_cta)
                            c2 = (k - r * Int32(self.q_i7_per_cta)) * Int32(2)
                            off32 = Int64(r) * row_bytes + Int64(
                                own_col_base + c2
                            ) * Int64(16)
                            self_vals = cute.make_rmem_tensor((16,), Float32)
                            self._load_16_bf16_f32(
                                x_base, addend_base, off32, self_vals
                            )
                            acc16 = cute.make_rmem_tensor((16,), Float32)
                            self._reduce_intra4_i7_noclear(
                                local_base,
                                shard_bytes,
                                own_wire_base + Int64(k),
                                self_vals,
                                acc16,
                            )
                            s_pkt = self._i7_encode_16(acc16)
                            for wi in cutlass.range_constexpr(4):
                                reg_pkt[it, wi] = s_pkt[wi]
                            st_relaxed_sys_global_v4_u32(
                                partner_shard3_base
                                + (own_wire_base + Int64(k)) * Int64(16),
                                s_pkt[0],
                                s_pkt[1],
                                s_pkt[2],
                                s_pkt[3],
                            )

                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_i7:
                            self._clear_3_shards(
                                local_base, shard_bytes, own_wire_base + Int64(k)
                            )
                    self._load_mhc_coeffs_and_epoch(
                        tokens,
                        Int32(tid),
                        prev_post,
                        prev_comb,
                        incoming,
                        s_post,
                        s_comb,
                        s_in,
                        self_signal,
                        Int32(gdim_x),
                    )

                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_i7:
                            r_pkt = self._recv_i7_pack(
                                my_shard3_base + (own_wire_base + Int64(k)) * Int64(16)
                            )
                            acc16 = cute.make_rmem_tensor((16,), Float32)
                            self._i7_decode_16(
                                reg_pkt[it, 0],
                                reg_pkt[it, 1],
                                reg_pkt[it, 2],
                                reg_pkt[it, 3],
                                acc16,
                                True,
                            )
                            self._i7_decode_16(
                                r_pkt[0], r_pkt[1], r_pkt[2], r_pkt[3], acc16, False
                            )
                            f_pkt = self._i7_encode_16(acc16)
                            for wi in cutlass.range_constexpr(4):
                                reg_pkt[it, wi] = f_pkt[wi]

                    self._hier4x2_phase_sync(sync_ctrl_base, wire_sync_packs)
                    for d in cutlass.range_constexpr(1, 4):
                        dst_ag_base = peer_raws[d - 1] + Int64(3) * shard_bytes
                        for it in cutlass.range_constexpr(
                            _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                        ):
                            k = Int32(tid) + Int32(it * self.threads)
                            if k < cta_q_i7:
                                st_relaxed_sys_global_v4_u32(
                                    dst_ag_base
                                    + (own_wire_base + Int64(k)) * Int64(16),
                                    reg_pkt[it, 0],
                                    reg_pkt[it, 1],
                                    reg_pkt[it, 2],
                                    reg_pkt[it, 3],
                                )
                        if const_expr(d < 3):
                            self._hier4x2_phase_sync(sync_ctrl_base, wire_sync_packs)

                    for it in cutlass.range_constexpr(
                        _HIER4X2_FUSED_REGCACHE_MAX_ITERS
                    ):
                        k = Int32(tid) + Int32(it * self.threads)
                        if k < cta_q_i7:
                            r = k // Int32(self.q_i7_per_cta)
                            c2 = (k - r * Int32(self.q_i7_per_cta)) * Int32(2)
                            self._decode_i7_and_post_update(
                                r,
                                local_lane,
                                c2,
                                Int32(bidx),
                                reg_pkt[it, 0],
                                reg_pkt[it, 1],
                                reg_pkt[it, 2],
                                reg_pkt[it, 3],
                                res_base_root,
                                out_base_root,
                                y_base_root,
                                row_bytes,
                                s_post,
                                s_comb,
                                s_in,
                                y_smem,
                                use_smem_y,
                            )
                else:
                    # Streaming INT7 fallback when cta_q_i7 > 5 * threads.
                    k = Int32(tid)
                    while k < cta_q_i7:
                        r = k // Int32(self.q_i7_per_cta)
                        c2 = (k - r * Int32(self.q_i7_per_cta)) * Int32(2)
                        off32 = Int64(r) * row_bytes + Int64(own_col_base + c2) * Int64(
                            16
                        )
                        self_vals = cute.make_rmem_tensor((16,), Float32)
                        self._load_16_bf16_f32(x_base, addend_base, off32, self_vals)
                        acc16 = cute.make_rmem_tensor((16,), Float32)
                        self._reduce_intra4_i7_noclear(
                            local_base,
                            shard_bytes,
                            own_wire_base + Int64(k),
                            self_vals,
                            acc16,
                        )
                        s_pkt = self._i7_encode_16(acc16)
                        st_global_v4_u32(
                            out_base_root
                            + Int64(r) * Int64(4) * row_bytes
                            + Int64(own_col_base + c2) * Int64(16),
                            s_pkt[0],
                            s_pkt[1],
                            s_pkt[2],
                            s_pkt[3],
                        )
                        st_relaxed_sys_global_v4_u32(
                            partner_shard3_base
                            + (own_wire_base + Int64(k)) * Int64(16),
                            s_pkt[0],
                            s_pkt[1],
                            s_pkt[2],
                            s_pkt[3],
                        )
                        k += Int32(self.threads)

                    k = Int32(tid)
                    while k < cta_q_i7:
                        self._clear_3_shards(
                            local_base, shard_bytes, own_wire_base + Int64(k)
                        )
                        k += Int32(self.threads)
                    self._load_mhc_coeffs_and_epoch(
                        tokens,
                        Int32(tid),
                        prev_post,
                        prev_comb,
                        incoming,
                        s_post,
                        s_comb,
                        s_in,
                        self_signal,
                        Int32(gdim_x),
                    )

                    k = Int32(tid)
                    while k < cta_q_i7:
                        r = k // Int32(self.q_i7_per_cta)
                        c2 = (k - r * Int32(self.q_i7_per_cta)) * Int32(2)
                        w_off = (own_wire_base + Int64(k)) * Int64(16)
                        r_pkt = self._recv_i7_pack(my_shard3_base + w_off)
                        s_pkt = ld_global_v4_u32(
                            out_base_root
                            + Int64(r) * Int64(4) * row_bytes
                            + Int64(own_col_base + c2) * Int64(16)
                        )
                        acc16 = cute.make_rmem_tensor((16,), Float32)
                        self._i7_decode_16(
                            s_pkt[0], s_pkt[1], s_pkt[2], s_pkt[3], acc16, True
                        )
                        self._i7_decode_16(
                            r_pkt[0], r_pkt[1], r_pkt[2], r_pkt[3], acc16, False
                        )
                        f_pkt = self._i7_encode_16(acc16)
                        st_global_v4_u32(
                            my_shard3_base + w_off,
                            f_pkt[0],
                            f_pkt[1],
                            f_pkt[2],
                            f_pkt[3],
                        )
                        self._decode_i7_and_post_update(
                            r,
                            local_lane,
                            c2,
                            Int32(bidx),
                            f_pkt[0],
                            f_pkt[1],
                            f_pkt[2],
                            f_pkt[3],
                            res_base_root,
                            out_base_root,
                            y_base_root,
                            row_bytes,
                            s_post,
                            s_comb,
                            s_in,
                            y_smem,
                            use_smem_y,
                        )
                        k += Int32(self.threads)

                    self._hier4x2_phase_sync(sync_ctrl_base, wire_sync_packs)
                    for d in cutlass.range_constexpr(1, 4):
                        dst_ag_base = peer_raws[d - 1] + Int64(3) * shard_bytes
                        k = Int32(tid)
                        while k < cta_q_i7:
                            w_off = (own_wire_base + Int64(k)) * Int64(16)
                            f_pkt = ld_global_v4_u32(my_shard3_base + w_off)
                            st_relaxed_sys_global_v4_u32(
                                dst_ag_base + w_off,
                                f_pkt[0],
                                f_pkt[1],
                                f_pkt[2],
                                f_pkt[3],
                            )
                            if const_expr(d == 3):
                                st_relaxed_sys_global_v4_u32(
                                    my_shard3_base + w_off,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                            k += Int32(self.threads)
                        if const_expr(d < 3):
                            self._hier4x2_phase_sync(sync_ctrl_base, wire_sync_packs)
                        else:
                            cute.arch.sync_threads()

                for d in cutlass.range_constexpr(3, 0, -1):
                    src_lane = (local_lane + d) & 3
                    q_wire_base = Int64(src_lane) * q_i7_stride + cta_i7_off
                    k = Int32(tid)
                    while k < cta_q_i7:
                        r = k // Int32(self.q_i7_per_cta)
                        c2 = (k - r * Int32(self.q_i7_per_cta)) * Int32(2)
                        f_pkt = self._recv_i7_pack(
                            my_shard3_base + (q_wire_base + Int64(k)) * Int64(16)
                        )
                        self._decode_i7_and_post_update(
                            r,
                            src_lane,
                            c2,
                            Int32(bidx),
                            f_pkt[0],
                            f_pkt[1],
                            f_pkt[2],
                            f_pkt[3],
                            res_base_root,
                            out_base_root,
                            y_base_root,
                            row_bytes,
                            s_post,
                            s_comb,
                            s_in,
                            y_smem,
                            use_smem_y,
                        )
                        k += Int32(self.threads)

        # Make all y_pre writes visible to every warp in this CTA.
        cute.arch.sync_threads()

        # Deterministic warp-per-row sum-of-squares across this CTA's slice.
        row_r = Int32(warp)
        while row_r < tokens:
            row_sq = Float32(0.0)
            p = Int32(lane)
            while p < Int32(self.packs_per_cta):
                yw0 = Uint32(0)
                yw1 = Uint32(0)
                yw2 = Uint32(0)
                yw3 = Uint32(0)
                if const_expr(self.has_smem_y):
                    if use_smem_y:
                        p4 = p * Int32(4)
                        yw0 = y_smem[row_r, p4 + Int32(0)]
                        yw1 = y_smem[row_r, p4 + Int32(1)]
                        yw2 = y_smem[row_r, p4 + Int32(2)]
                        yw3 = y_smem[row_r, p4 + Int32(3)]
                    else:
                        q_idx = p // Int32(self.q_packs_per_cta)
                        c_idx = p - q_idx * Int32(self.q_packs_per_cta)
                        col_p = (
                            q_idx * Int32(self.q_packs)
                            + Int32(bidx) * Int32(self.q_packs_per_cta)
                            + c_idx
                        )
                        yw = ld_global_v4_u32(
                            y_base_root
                            + Int64(row_r) * row_bytes
                            + Int64(col_p) * Int64(16)
                        )
                        yw0, yw1, yw2, yw3 = yw[0], yw[1], yw[2], yw[3]
                else:
                    q_idx = p // Int32(self.q_packs_per_cta)
                    c_idx = p - q_idx * Int32(self.q_packs_per_cta)
                    col_p = (
                        q_idx * Int32(self.q_packs)
                        + Int32(bidx) * Int32(self.q_packs_per_cta)
                        + c_idx
                    )
                    yw = ld_global_v4_u32(
                        y_base_root
                        + Int64(row_r) * row_bytes
                        + Int64(col_p) * Int64(16)
                    )
                    yw0, yw1, yw2, yw3 = yw[0], yw[1], yw[2], yw[3]
                for yw_val in (yw0, yw1, yw2, yw3):
                    vl, vh = _bf16x2_to_f32x2(yw_val)
                    row_sq += vl * vl + vh * vh
                p += Int32(32)
            row_sq = _warp_allreduce_sum(row_sq)
            if lane == Int32(0):
                s_row_sq[row_r] = row_sq
            row_r += Int32(self.num_warps)

        cute.arch.sync_threads()

        # Publish all M row partial sums into double-buffered 256B-per-row sync_sq
        # and synchronize across all num_ctas CTAs in ONE acq_rel atomic (zero fence!).
        sq_buf_base = sync_sq_base
        if const_expr(self.num_ctas > 1):
            sq_gen = ld_relaxed_gpu_u32(sync_ctrl_base + Int64(12))
            sq_buf_base = sync_sq_base + Int64(sq_gen & Uint32(1)) * Int64(
                HIER4X2_AR_MHC_MAX_TOKENS * 64 * 4
            )
            if tid < tokens:
                st_global_f32(
                    sq_buf_base + (Int64(tid) * Int64(64) + Int64(bidx)) * Int64(4),
                    s_row_sq[tid],
                )
            self._fast_sq_barrier(
                sync_ctrl_base + Int64(8),
                sync_ctrl_base + Int64(12),
                sq_gen,
                Int32(self.num_ctas),
            )

        # Warp-per-row RMSNorm (+ optional bit-exact MXFP8 quantization) with
        # deterministic parallel warp-lane cross-CTA sum and .nc norm_weight loads.
        norm_aligned = (norm_base & Int64(15)) == Int64(0)
        row_r = Int32(warp)
        while row_r < tokens:
            tot = Float32(0.0)
            if const_expr(self.num_ctas > 1):
                row_sq_addr = sq_buf_base + Int64(row_r) * Int64(64 * 4)
                sq_part = Float32(0.0)
                if Int32(lane) < Int32(self.num_ctas):
                    sq_part = ld_global_cg_f32(row_sq_addr + Int64(lane) * Int64(4))
                if const_expr(self.num_ctas > 32):
                    if Int32(lane) + Int32(32) < Int32(self.num_ctas):
                        sq_part = sq_part + ld_global_cg_f32(
                            row_sq_addr + Int64(lane + 32) * Int64(4)
                        )
                tot = _warp_allreduce_sum(sq_part)
            else:
                tot = s_row_sq[row_r]
            inv = cute.math.rsqrt(
                tot / Float32(self.hidden) + Float32(self.norm_eps), fastmath=True
            )
            row_y_base = y_base_root + Int64(row_r) * row_bytes

            for base in cutlass.range_constexpr(0, self.packs_per_cta, 32):
                p = Int32(base) + Int32(lane)
                active_p = p < Int32(self.packs_per_cta)
                vals_f = cute.make_rmem_tensor((8,), Float32)
                max_abs = Float32(0.0)
                col_p = Int32(0)
                if active_p:
                    q_idx = p // Int32(self.q_packs_per_cta)
                    c_idx = p - q_idx * Int32(self.q_packs_per_cta)
                    col_p = (
                        q_idx * Int32(self.q_packs)
                        + Int32(bidx) * Int32(self.q_packs_per_cta)
                        + c_idx
                    )
                    boff = Int64(col_p) * Int64(16)
                    yw0 = Uint32(0)
                    yw1 = Uint32(0)
                    yw2 = Uint32(0)
                    yw3 = Uint32(0)
                    if const_expr(self.has_smem_y):
                        if use_smem_y:
                            p4 = p * Int32(4)
                            yw0 = y_smem[row_r, p4 + Int32(0)]
                            yw1 = y_smem[row_r, p4 + Int32(1)]
                            yw2 = y_smem[row_r, p4 + Int32(2)]
                            yw3 = y_smem[row_r, p4 + Int32(3)]
                        else:
                            yw = ld_global_v4_u32(row_y_base + boff)
                            yw0, yw1, yw2, yw3 = yw[0], yw[1], yw[2], yw[3]
                    else:
                        yw = ld_global_v4_u32(row_y_base + boff)
                        yw0, yw1, yw2, yw3 = yw[0], yw[1], yw[2], yw[3]
                    y_words = (yw0, yw1, yw2, yw3)
                    outw = cute.make_rmem_tensor((4,), Uint32)
                    if norm_aligned:
                        if const_expr(self.norm_is_bf16):
                            ww = ld_global_nc_v4_u32(norm_base + boff)
                            for wd in cutlass.range_constexpr(4):
                                v0, v1 = _bf16x2_to_f32x2(y_words[wd])
                                w0, w1 = _bf16x2_to_f32x2(ww[wd])
                                p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                                outw[wd] = p_u32
                                if const_expr(self.emit_mxfp8):
                                    vals_f[wd * 2], vals_f[wd * 2 + 1] = (
                                        _bf16x2_to_f32x2(p_u32)
                                    )
                        else:
                            wlo = ld_global_nc_v4_u32(
                                norm_base + Int64(col_p) * Int64(32)
                            )
                            whi = ld_global_nc_v4_u32(
                                norm_base + Int64(col_p) * Int64(32) + Int64(16)
                            )
                            ws = (
                                u32_as_f32(wlo[0]),
                                u32_as_f32(wlo[1]),
                                u32_as_f32(wlo[2]),
                                u32_as_f32(wlo[3]),
                                u32_as_f32(whi[0]),
                                u32_as_f32(whi[1]),
                                u32_as_f32(whi[2]),
                                u32_as_f32(whi[3]),
                            )
                            for wd in cutlass.range_constexpr(4):
                                v0, v1 = _bf16x2_to_f32x2(y_words[wd])
                                p_u32 = _pack_bf16_pair(
                                    v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
                                )
                                outw[wd] = p_u32
                                if const_expr(self.emit_mxfp8):
                                    vals_f[wd * 2], vals_f[wd * 2 + 1] = (
                                        _bf16x2_to_f32x2(p_u32)
                                    )
                    else:
                        col_base_el = Int64(col_p) * Int64(8)
                        for wd in cutlass.range_constexpr(4):
                            v0, v1 = _bf16x2_to_f32x2(y_words[wd])
                            w0 = Float32(norm_t[col_base_el + Int64(wd * 2)])
                            w1 = Float32(norm_t[col_base_el + Int64(wd * 2 + 1)])
                            p_u32 = _pack_bf16_pair(v0 * inv * w0, v1 * inv * w1)
                            outw[wd] = p_u32
                            if const_expr(self.emit_mxfp8):
                                vals_f[wd * 2], vals_f[wd * 2 + 1] = _bf16x2_to_f32x2(
                                    p_u32
                                )
                    st_global_v4_u32(
                        row_y_base + boff, outw[0], outw[1], outw[2], outw[3]
                    )
                    if const_expr(self.emit_mxfp8):
                        max_abs = fabs_f32(vals_f[0])
                        for e in cutlass.range_constexpr(1, 8):
                            max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))

                if const_expr(self.emit_mxfp8):
                    # Uniform across all 32 lanes; q_packs_per_cta % 4 == 0 guarantees
                    # every 4-lane quad holds 32 contiguous columns (1 exact MXFP8 block).
                    max_abs = fmax_f32(
                        max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                    )
                    max_abs = fmax_f32(
                        max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                    )
                    if active_p:
                        _, scale_byte = pow2_ceil_ue8m0(
                            max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if max_abs == Float32(0.0):
                            scale_byte = Uint32(127)
                        inv_sc = ue8m0_to_output_scale(scale_byte)
                        word_base = Int64(row_r) * Int64(self.hidden // 4) + Int64(
                            col_p * Int32(2)
                        )
                        a_values_u32[word_base] = cvt_f32x4_to_e4m3x4(
                            vals_f[0] * inv_sc,
                            vals_f[1] * inv_sc,
                            vals_f[2] * inv_sc,
                            vals_f[3] * inv_sc,
                        )
                        a_values_u32[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                            vals_f[4] * inv_sc,
                            vals_f[5] * inv_sc,
                            vals_f[6] * inv_sc,
                            vals_f[7] * inv_sc,
                        )
                        if (lane & Int32(3)) == Int32(0):
                            a_scales[
                                Int64(row_r) * Int64(self.hidden // 32)
                                + Int64(col_p >> Int32(2))
                            ] = scale_byte.to(Uint8)
            row_r += Int32(self.num_warps)
