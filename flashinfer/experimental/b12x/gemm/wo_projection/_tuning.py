"""Startup selection for W_o projection launch geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x._lib.sm80_pipeline import target_arch_major_minor
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)


@dataclass(frozen=True, kw_only=True)
class WoProjectionQuery:
    dtype: str
    recipe: str = "mxfp8"
    max_tokens: int
    dynamic_tokens: bool = False
    groups: int
    group_width: int
    rank: int
    hidden: int
    codegen: FrozenMapping = FrozenMapping()
    operation: str = "plain"
    heads_per_group: int | None = None
    nope_dim: int | None = None
    rope_dim: int | None = None
    return_3d: bool = False
    positions_dtype: str = "int64"
    cos_sin_dtype: str = "bfloat16"
    sfb_k_replicated: bool = False
    wo_a_tiled: bool = False
    wo_b_tiled: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(self, "codegen", FrozenMapping(self.codegen))
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


_SM89_WO_MXFP8_TILES = (
    "",
    "16x64",
    "32x64",
    "32x128",
    "64x64",
    "64x128",
    "128x64",
)


@dataclass(frozen=True, kw_only=True)
class WoProjectionConfig:
    backend: str = "mxfp8"
    decode_tile_n: int = 0
    wo_a_split_k: int = 1
    wo_b_split_k: int = 1
    wo_a_warps: int = 4
    wo_b_warps: int = 4
    wo_a_dsmem: bool | None = None
    wo_b_dsmem: bool | None = None
    wo_a_tile_n: int = 16
    wo_a_mxfp8_tile: str = ""
    wo_b_mxfp8_tile: str = ""
    wo_a_mma_tiler_mn: tuple[int, int] | None = None
    wo_b_mma_tiler_mn: tuple[int, int] | None = None
    wo_a_tile_k: int | None = None
    wo_b_tile_k: int | None = None
    wo_a_swap_ab: bool = False
    wo_b_swap_ab: bool = False
    wo_a_evict_first: bool = False
    wo_b_evict_first: bool = False
    wo_a_large_m_unroll: bool | None = None
    wo_b_large_m_unroll: bool | None = None
    wo_a_preserve_raster: bool | None = None
    wo_b_preserve_raster: bool | None = None
    wo_a_prefill_variant: str | None = None
    wo_b_prefill_variant: str | None = None
    programmatic_serialization: bool = False


from b12x._lib.dense_gemm.config import (
    PREFILL_128X256_VARIANTS as _WO_PREFILL_128X256_VARIANTS,
)

_WO_DENSE_CANDIDATE_TILES = ((128, 128), (128, 64), (64, 128))


def _ordered_first(first, items):
    return tuple(dict.fromkeys((first, *items)))


def _decode_wo_config(payload) -> WoProjectionConfig:
    data = dict(payload)
    for key in ("wo_a_mma_tiler_mn", "wo_b_mma_tiler_mn"):
        val = data.get(key)
        if isinstance(val, list):
            data[key] = tuple(val)
    return WoProjectionConfig(**data)


def _is_sm121(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        identity = getattr(device, "identity", None)
        cap = getattr(identity, "compute_capability", None)
    return (
        isinstance(cap, (tuple, list))
        and len(cap) == 2
        and all(type(v) is int and v >= 0 for v in cap)
        and (cap[0], cap[1]) == (12, 1)
    )


def _is_sm89(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        identity = getattr(device, "identity", None)
        cap = getattr(identity, "compute_capability", None)
    return (
        isinstance(cap, (tuple, list))
        and len(cap) == 2
        and all(type(v) is int and v >= 0 for v in cap)
        and (cap[0], cap[1]) == (8, 9)
    )


def _device_sm_count(device) -> int:
    if device is None:
        return 0
    raw = getattr(device, "sm_count", None)
    if raw is None:
        identity = getattr(device, "identity", None)
        raw = getattr(identity, "sm_count", None)
    return int(raw) if type(raw) is int and raw > 0 else 0


def _dense_autotune_geometry(query, device):
    """Return dense autotuning metadata for SM120/SM121 prefill WO, or None if ineligible."""
    if not (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.dtype == "bfloat16"
        and query.max_tokens >= 64
        and not query.wo_a_tiled
        and not query.wo_b_tiled
        and not query.sfb_k_replicated
        and query.group_width % 128 == 0
        and (query.groups * query.rank) % 128 == 0
        and query.rank >= 64
        and query.rank % 8 == 0
        and query.hidden >= 64
        and query.hidden % 8 == 0
    ):
        return None
    import cutlass
    from b12x._lib.dense_gemm.config import (
        _PREFILL_128X256_QUANTIZE_C,
        _dense_gemm_policy_for,
        _use_low_sm_dense_tactics,
    )
    from b12x._lib.dense_gemm.kernel import DenseGemmKernel
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
    )

    sm_count = _device_sm_count(device)
    if sm_count <= 0:
        return None
    m = query.max_tokens
    plan_a = _select_default_dense_gemm_plan(
        m,
        query.rank,
        query.group_width,
        sm_count,
        is_mxfp8=True,
        expected_m=m,
        batch=query.groups,
    )
    plan_b = _select_default_dense_gemm_plan(
        m,
        query.hidden,
        query.groups * query.rank,
        sm_count,
        is_mxfp8=True,
        expected_m=m,
        batch=1,
    )
    if (
        plan_a.load_path != "tma"
        or plan_a.swap_ab
        or plan_b.load_path != "tma"
        or plan_b.swap_ab
    ):
        return None
    def_a_tk = _select_mxfp8_tile_k(
        m, query.rank, query.group_width, m, sm_count, batch=query.groups
    )
    if plan_a.mma_tiler_mn[0] != 128 and query.group_width % 128 == 0:
        def_a_tk = 128
    def_b_tk = _select_mxfp8_tile_k(
        m, query.hidden, query.groups * query.rank, m, sm_count, batch=1
    )
    if plan_b.mma_tiler_mn[0] != 128 and (query.groups * query.rank) % 128 == 0:
        def_b_tk = 128
    policy_a = _dense_gemm_policy_for(
        m=m,
        n=query.rank,
        k=query.group_width,
        l=query.groups,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=plan_a.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=def_a_tk,
        expected_m=m,
        generalize_mxfp8_split_k=True,
    )
    policy_b = _dense_gemm_policy_for(
        m=m,
        n=query.hidden,
        k=query.groups * query.rank,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=plan_b.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=def_b_tk,
        expected_m=m,
        generalize_mxfp8_split_k=True,
    )
    if policy_a.split_k_slices != 1 or policy_b.split_k_slices != 1:
        return None

    def _legal_tiles(def_tile, n, k, batch, *, allow_128x256: bool = False):
        tiles = []
        swap_tiles = set()
        candidates = (
            (*_WO_DENSE_CANDIDATE_TILES, (128, 256))
            if allow_128x256
            else _WO_DENSE_CANDIDATE_TILES
        )
        for tile in _ordered_first(def_tile, candidates):
            if not DenseGemmKernel.can_implement(
                cutlass.Float8E4M3FN,
                cutlass.Float8E8M0FNU,
                32,
                cutlass.BFloat16,
                tile,
                (1, 1),
                n,
                k,
                batch,
                "k",
                "k",
                "n",
                load_path="tma",
                swap_ab=False,
                block_fp8=False,
            ):
                continue
            p_check = _dense_gemm_policy_for(
                m=m,
                n=n,
                k=k,
                l=batch,
                ab_dtype=cutlass.Float8E4M3FN,
                c_dtype=cutlass.BFloat16,
                mma_tiler_mn=tile,
                cluster_shape_mn=(1, 1),
                sm_count=sm_count,
                tile_k=64 if tile == (128, 256) else 128,
                expected_m=m,
                generalize_mxfp8_split_k=True,
            )
            if p_check.split_k_slices != 1:
                continue
            tiles.append(tile)
            if (
                batch == 1
                and tile != (128, 256)
                and DenseGemmKernel.can_implement(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E8M0FNU,
                    32,
                    cutlass.BFloat16,
                    tile,
                    (1, 1),
                    n,
                    k,
                    batch,
                    "k",
                    "k",
                    "n",
                    load_path="tma",
                    swap_ab=True,
                    block_fp8=False,
                )
            ):
                swap_tiles.add(tile)
        return tuple(tiles), frozenset(swap_tiles)

    # SM121 (GB10, 48 SMs, 99 KiB opt-in SMEM) fits the 94 KiB Prefill128x256
    # kernel at 1 CTA/SM and halves activation DRAM traffic per output tile.
    allow_128x256_device = not _use_low_sm_dense_tactics(sm_count) or _is_sm121(device)
    a_allow_128x256 = m >= 512 and allow_128x256_device and _PREFILL_128X256_QUANTIZE_C
    a_tiles, a_swap_tiles = _legal_tiles(
        plan_a.mma_tiler_mn,
        query.rank,
        query.group_width,
        query.groups,
        allow_128x256=a_allow_128x256,
    )
    b_allow_128x256 = m >= 512 and allow_128x256_device
    b_tiles, b_swap_tiles = _legal_tiles(
        plan_b.mma_tiler_mn,
        query.hidden,
        query.groups * query.rank,
        1,
        allow_128x256=b_allow_128x256,
    )
    a_tile_ks = (
        _ordered_first(def_a_tk, (64, 128))
        if any(t[0] == 128 for t in a_tiles)
        else (128,)
    )
    b_tile_ks = (
        _ordered_first(def_b_tk, (64, 128))
        if any(t[0] == 128 for t in b_tiles)
        else (128,)
    )
    return {
        "a_tiles": a_tiles,
        "b_tiles": b_tiles,
        "def_a_tile": plan_a.mma_tiler_mn,
        "def_b_tile": plan_b.mma_tiler_mn,
        "a_swap_tiles": a_swap_tiles,
        "b_swap_tiles": b_swap_tiles,
        "a_tile_ks": a_tile_ks,
        "b_tile_ks": b_tile_ks,
        "def_a_tk": def_a_tk,
        "def_b_tk": def_b_tk,
        "def_a_unroll": bool(policy_a.large_m_unroll),
        "def_b_unroll": bool(policy_b.large_m_unroll),
        "allow_preserve_raster": m >= 512,
        "def_a_preserve_raster": bool(policy_a.preserve_raster) if m >= 512 else None,
        "def_b_preserve_raster": bool(policy_b.preserve_raster) if m >= 512 else None,
    }


def _sm89_wo_mxfp8_tile_eligible(query, device) -> bool:
    if (
        device is None
        or device.compute_capability != (8, 9)
        or query.dynamic_tokens
        or query.wo_a_tiled
        or query.wo_b_tiled
        or query.max_tokens <= 8
    ):
        return False
    from b12x._lib.sm89_fp8 import sm89_dense_w13d_enabled

    return sm89_dense_w13d_enabled()


def _device_compute_capability(device) -> tuple[int, int] | None:
    if device is None:
        return None
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        cap = getattr(getattr(device, "identity", None), "compute_capability", None)
    if isinstance(cap, (tuple, list)) and len(cap) == 2:
        return (int(cap[0]), int(cap[1]))
    return None


def _a16_tc_gemv_eligible(query, device):
    if query.recipe == "mxfp4":
        if device is not None:
            dev_ok = _device_compute_capability(device) in ((12, 0), (12, 1))
        else:
            dev_ok = target_arch_major_minor() in ((12, 0), (12, 1))
        return (
            dev_ok
            and query.dtype == "bfloat16"
            and not query.wo_a_tiled
            and not query.wo_b_tiled
            and not query.sfb_k_replicated
            and 1 <= query.max_tokens <= 32
            and query.group_width % 64 == 0
            and (query.groups * query.rank) % 64 == 0
            and query.rank % 16 == 0
            and query.hidden % 8 == 0
            and (
                query.operation == "plain"
                or (
                    query.operation == "inv_rope"
                    and query.nope_dim % 16 == 0
                    and query.rope_dim > 0
                    and query.rope_dim % 16 == 0
                    and query.cos_sin_dtype == "float32"
                )
            )
        )
    return (
        device is not None
        and device.compute_capability in ((8, 9), (12, 0), (12, 1))
        and query.dtype == "bfloat16"
        and not query.wo_a_tiled
        and not query.wo_b_tiled
        and not query.sfb_k_replicated
        and 1 <= query.max_tokens <= 32
        and query.group_width % 64 == 0
        and (query.groups * query.rank) % 64 == 0
        and query.rank % 16 == 0
        and query.hidden % 8 == 0
        and (
            query.operation == "plain"
            or (
                query.operation == "inv_rope"
                and query.nope_dim % 16 == 0
                and query.rope_dim % 16 == 0
                and query.cos_sin_dtype == "float32"
            )
        )
    )


def _decode_domain(query):
    return (
        not query.dynamic_tokens
        and query.dtype == "bfloat16"
        and 1 <= query.max_tokens <= 8
        and query.groups * query.rank % 128 == 0
        and (query.groups == 1 or query.rank % 32 == 0)
    )


def _decode_tuning_geometry(query):
    return _decode_domain(query) and (
        query.groups,
        query.group_width,
        query.rank,
        query.hidden,
    ) == (2, 4096, 1024, 5120)


def _validate_query(query, device):
    if not isinstance(query, WoProjectionQuery):
        raise TypeError("WO query must be WoProjectionQuery")
    if query.recipe not in ("mxfp8", "mxfp4"):
        raise ValueError("WO recipe must be mxfp8 or mxfp4")
    if query.dtype not in ("bfloat16", "float16"):
        raise TypeError("WO input must be BF16 or FP16")
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.max_tokens,
            query.groups,
            query.group_width,
            query.rank,
            query.hidden,
        )
    ):
        raise ValueError("WO geometry must contain positive integer dimensions")
    if type(query.dynamic_tokens) is not bool:
        raise TypeError("WO dynamic_tokens must be a boolean")
    if any(
        type(value) is not bool
        for value in (query.sfb_k_replicated, query.wo_a_tiled, query.wo_b_tiled)
    ):
        raise TypeError("WO packed-weight contracts must be boolean")
    if query.wo_a_tiled and (query.groups, query.rank, query.group_width) != (
        4,
        1024,
        4096,
    ):
        raise ValueError("tiled WO-A requires four packed 1024-by-4096 weight groups")
    if query.wo_b_tiled and (query.hidden, query.groups * query.rank) != (4096, 4096):
        raise ValueError("tiled WO-B requires the packed 4096-by-4096 weight layout")
    if query.groups > 1 and (query.rank * 2) % 16 != 0:
        raise ValueError(
            "grouped WO-A requires a 16-byte-aligned rank row stride "
            f"(rank % 8 == 0 for {query.dtype}); got groups={query.groups}, rank={query.rank}"
        )
    if query.operation not in ("plain", "inv_rope", "prequantized"):
        raise ValueError("WO operation must be plain, inv_rope, or prequantized")
    if query.operation == "inv_rope" and (
        any(
            type(value) is not int or value <= 0
            for value in (query.heads_per_group, query.nope_dim, query.rope_dim)
        )
        or query.heads_per_group * (query.nope_dim + query.rope_dim)
        != query.group_width
        or query.rope_dim % 2
        or query.positions_dtype not in ("int32", "int64")
        or query.cos_sin_dtype not in ("bfloat16", "float16", "float32")
    ):
        raise ValueError("inverse-RoPE WO geometry or pointer dtypes are invalid")
    if query.recipe == "mxfp4":
        if device is not None:
            dev_ok = _device_compute_capability(device) in ((12, 0), (12, 1))
        else:
            dev_ok = target_arch_major_minor() in ((12, 0), (12, 1))
        if not dev_ok:
            raise ValueError("WO MXFP4 requires an SM120 or SM121 device")
        if (
            query.dtype != "bfloat16"
            or query.operation not in ("plain", "inv_rope")
            or not (1 <= query.max_tokens <= 32)
            or query.group_width % 64 != 0
            or (query.groups * query.rank) % 64 != 0
            or query.rank % 16 != 0
            or query.hidden % 8 != 0
            or query.wo_a_tiled
            or query.wo_b_tiled
            or query.sfb_k_replicated
            or (
                query.operation == "inv_rope"
                and (
                    query.cos_sin_dtype != "float32"
                    or query.nope_dim % 16 != 0
                    or query.rope_dim <= 0
                    or query.rope_dim % 16 != 0
                )
            )
        ):
            raise ValueError(
                "WO MXFP4 requires BF16 plain/inv_rope with M<=32, "
                "64-aligned K, 16-aligned rank, 8-aligned hidden, 16-aligned "
                "inv_rope dims with float32 cos_sin, and non-tiled/non-replicated weights"
            )


def _validate(query, config, device):
    _validate_query(query, device)
    if not isinstance(config, WoProjectionConfig) or config.backend not in (
        "mxfp8",
        "a16_tc_gemv",
    ):
        raise ValueError("WO projection requires an MXFP8 or A16 TC-GEMV configuration")
    if query.recipe == "mxfp4" and config.backend != "a16_tc_gemv":
        raise ValueError("WO MXFP4 projection requires backend='a16_tc_gemv'")
    if config.backend == "a16_tc_gemv":
        if not _a16_tc_gemv_eligible(query, device):
            raise ValueError("WO A16 TC-GEMV backend is ineligible for this query")
        if query.recipe == "mxfp4" and (
            type(config.wo_a_split_k) is not int
            or config.wo_a_split_k <= 0
            or type(config.wo_b_split_k) is not int
            or config.wo_b_split_k <= 0
            or config.wo_a_tile_n != 16
            or type(config.decode_tile_n) is not int
            or config.decode_tile_n not in (16, 32)
        ):
            raise ValueError(
                "invalid WO MXFP4 A16 TC-GEMV configuration: non-positive "
                "split_k, wo_a_tile_n != 16, or decode_tile_n not in (16, 32)"
            )
        if query.operation == "plain" and query.codegen.get("wo_b_fused_tile", ""):
            raise ValueError(
                "WO A16 TC-GEMV backend cannot override explicit wo_b_fused_tile"
            )
        sm89_dev = device is not None and device.compute_capability == (8, 9)
        valid_tile_n = (8, 16, 32) if sm89_dev else (16, 32)
        valid_woa_tn = (8, 16) if sm89_dev else (16,)
        woa_is_streamk = (
            type(config.wo_a_split_k) is int and config.wo_a_split_k in (-1, -2)
        )
        wob_is_streamk = (
            type(config.wo_b_split_k) is int and config.wo_b_split_k in (-1, -2, -4)
        )
        if (
            type(config.decode_tile_n) is not int
            or config.decode_tile_n not in valid_tile_n
            or type(config.wo_a_tile_n) is not int
            or config.wo_a_tile_n not in valid_woa_tn
            or type(config.wo_a_split_k) is not int
            or (
                (not sm89_dev or config.wo_a_tile_n != 8)
                if woa_is_streamk
                else (
                    config.wo_a_split_k not in (1, 2, 4)
                    or (query.group_width // 64) % config.wo_a_split_k != 0
                )
            )
            # Explicit overrides permit wo_b_split_k=2 / wo_*_dsmem across legal
            # decode_tile_n and non-SM121 devices, broader than SM121 candidate search.
            or type(config.wo_b_split_k) is not int
            or (
                (not sm89_dev or config.decode_tile_n != 8)
                if wob_is_streamk
                else (
                    config.wo_b_split_k not in (1, 2)
                    or ((query.groups * query.rank) // 64) % config.wo_b_split_k != 0
                )
            )
            or type(config.wo_a_warps) is not int
            or config.wo_a_warps not in (4, 8)
            or type(config.wo_b_warps) is not int
            or config.wo_b_warps not in ((2, 4, 8) if sm89_dev else (4, 8))
            or config.wo_a_mxfp8_tile != ""
            or config.wo_b_mxfp8_tile != ""
            or (
                config.wo_a_dsmem is not None
                and (
                    type(config.wo_a_dsmem) is not bool
                    or config.wo_a_split_k not in (2, 4)
                )
            )
            or (
                config.wo_b_dsmem is not None
                and (type(config.wo_b_dsmem) is not bool or config.wo_b_split_k != 2)
            )
            or config.wo_a_mma_tiler_mn is not None
            or config.wo_b_mma_tiler_mn is not None
            or config.wo_a_tile_k is not None
            or config.wo_b_tile_k is not None
            or config.wo_a_swap_ab
            or config.wo_b_swap_ab
            or config.wo_a_evict_first
            or config.wo_b_evict_first
            or config.wo_a_large_m_unroll is not None
            or config.wo_b_large_m_unroll is not None
            or config.wo_a_preserve_raster is not None
            or config.wo_b_preserve_raster is not None
            or config.wo_a_prefill_variant is not None
            or config.wo_b_prefill_variant is not None
            or config.programmatic_serialization
        ):
            raise ValueError("invalid WO A16 TC-GEMV configuration")
        return
    if (
        config.wo_a_split_k != 1
        or config.wo_b_split_k != 1
        or config.wo_a_warps != 4
        or config.wo_b_warps != 4
        or config.wo_a_tile_n != 16
        or config.wo_a_dsmem is not None
        or config.wo_b_dsmem is not None
    ):
        raise ValueError("WO A16 TC-GEMV knobs require backend='a16_tc_gemv'")
    if (
        config.wo_a_mxfp8_tile not in _SM89_WO_MXFP8_TILES
        or config.wo_b_mxfp8_tile not in _SM89_WO_MXFP8_TILES
    ):
        raise ValueError("invalid SM89 WO MXFP8 tile selection")
    if (config.wo_a_mxfp8_tile != "" or config.wo_b_mxfp8_tile != "") and not (
        _sm89_wo_mxfp8_tile_eligible(query, device)
    ):
        raise ValueError("SM89 WO MXFP8 tile knobs require static SM89 W13D M>8")
    if type(config.decode_tile_n) is not int or config.decode_tile_n not in (
        0,
        64,
        128,
    ):
        raise ValueError("WO decode_tile_n must be 0, 64 or 128")
    if config.decode_tile_n and not _decode_domain(query):
        raise ValueError("WO decode tile requires static BF16 M1..8 and aligned K/span")
    override = query.codegen.get("wo_b_fused_tile", "")
    if override and config.decode_tile_n not in (0, int(override.split("x")[1])):
        raise ValueError("WO decode tile conflicts with the captured tile control")
    has_dense_override = (
        config.wo_a_mma_tiler_mn is not None
        or config.wo_b_mma_tiler_mn is not None
        or config.wo_a_tile_k is not None
        or config.wo_b_tile_k is not None
        or config.wo_a_swap_ab
        or config.wo_b_swap_ab
        or config.wo_a_evict_first
        or config.wo_b_evict_first
        or config.wo_a_large_m_unroll is not None
        or config.wo_b_large_m_unroll is not None
        or config.wo_a_preserve_raster is not None
        or config.wo_b_preserve_raster is not None
        or config.wo_a_prefill_variant is not None
        or config.wo_b_prefill_variant is not None
        or config.programmatic_serialization
    )
    if (
        type(config.wo_a_swap_ab) is not bool
        or type(config.wo_b_swap_ab) is not bool
        or type(config.wo_a_evict_first) is not bool
        or type(config.wo_b_evict_first) is not bool
        or type(config.programmatic_serialization) is not bool
        or (
            config.wo_a_large_m_unroll is not None
            and type(config.wo_a_large_m_unroll) is not bool
        )
        or (
            config.wo_b_large_m_unroll is not None
            and type(config.wo_b_large_m_unroll) is not bool
        )
        or (
            config.wo_a_preserve_raster is not None
            and type(config.wo_a_preserve_raster) is not bool
        )
        or (
            config.wo_b_preserve_raster is not None
            and type(config.wo_b_preserve_raster) is not bool
        )
    ):
        raise ValueError("WO dense launch flags must be booleans or None")
    if has_dense_override:
        dense_geo = _dense_autotune_geometry(query, device)
        if dense_geo is None:
            raise ValueError(
                "WO dense launch overrides require SM120 BF16 prefill (max_tokens >= 64)"
            )
        if config.wo_a_mma_tiler_mn is not None and (
            type(config.wo_a_mma_tiler_mn) is not tuple
            or config.wo_a_mma_tiler_mn not in dense_geo["a_tiles"]
        ):
            raise ValueError("invalid wo_a_mma_tiler_mn for WO dense configuration")
        if config.wo_b_mma_tiler_mn is not None and (
            type(config.wo_b_mma_tiler_mn) is not tuple
            or config.wo_b_mma_tiler_mn not in dense_geo["b_tiles"]
        ):
            raise ValueError("invalid wo_b_mma_tiler_mn for WO dense configuration")
        eff_a_tile = (
            dense_geo["def_a_tile"]
            if config.wo_a_mma_tiler_mn is None
            else config.wo_a_mma_tiler_mn
        )
        eff_b_tile = (
            dense_geo["def_b_tile"]
            if config.wo_b_mma_tiler_mn is None
            else config.wo_b_mma_tiler_mn
        )
        if config.wo_a_swap_ab and (
            eff_a_tile not in dense_geo["a_swap_tiles"] or config.wo_a_evict_first
        ):
            raise ValueError("invalid wo_a_swap_ab for WO dense configuration")
        if config.wo_b_swap_ab and (
            eff_b_tile not in dense_geo["b_swap_tiles"] or config.wo_b_evict_first
        ):
            raise ValueError("invalid wo_b_swap_ab for WO dense configuration")
        a_allowed_tks = (
            (64,)
            if eff_a_tile == (128, 256)
            else (64, 128)
            if (eff_a_tile[0] == 128 and not config.wo_a_swap_ab)
            else (128,)
        )
        b_allowed_tks = (
            (64,)
            if eff_b_tile == (128, 256)
            else (64, 128)
            if (eff_b_tile[0] == 128 and not config.wo_b_swap_ab)
            else (128,)
        )
        if eff_a_tile == (128, 256) and (
            config.wo_a_swap_ab
            or config.wo_a_evict_first
            or config.programmatic_serialization
        ):
            raise ValueError(
                "wo_a (128, 256) requires unswapped BK64 TMA without evict-first or PDL"
            )
        if eff_b_tile == (128, 256) and (
            config.wo_b_swap_ab
            or config.wo_b_evict_first
            or config.programmatic_serialization
        ):
            raise ValueError(
                "wo_b (128, 256) requires unswapped BK64 TMA without evict-first or PDL"
            )
        if config.wo_a_tile_k is not None and (
            type(config.wo_a_tile_k) is not int
            or config.wo_a_tile_k not in a_allowed_tks
        ):
            raise ValueError("invalid wo_a_tile_k for WO dense configuration")
        if config.wo_b_tile_k is not None and (
            type(config.wo_b_tile_k) is not int
            or config.wo_b_tile_k not in b_allowed_tks
        ):
            raise ValueError("invalid wo_b_tile_k for WO dense configuration")
        eff_a_tk = (
            (
                128
                if eff_a_tile[0] != 128 or config.wo_a_swap_ab
                else dense_geo["def_a_tk"]
            )
            if config.wo_a_tile_k is None
            else config.wo_a_tile_k
        )
        eff_b_tk = (
            (
                128
                if eff_b_tile[0] != 128 or config.wo_b_swap_ab
                else dense_geo["def_b_tk"]
            )
            if config.wo_b_tile_k is None
            else config.wo_b_tile_k
        )
        if config.programmatic_serialization and (
            eff_a_tk != 128
            or eff_b_tk != 128
            or config.wo_a_swap_ab
            or config.wo_b_swap_ab
        ):
            raise ValueError(
                "WO programmatic_serialization requires unswapped tile_k=128 on both wo_a and wo_b"
            )
        if not dense_geo["allow_preserve_raster"] and (
            config.wo_a_preserve_raster is not None
            or config.wo_b_preserve_raster is not None
        ):
            raise ValueError("WO preserve_raster overrides require max_tokens >= 512")
        if config.wo_a_preserve_raster is True and (
            eff_a_tile not in ((128, 128), (128, 256))
            or eff_a_tk != 64
            or config.wo_a_swap_ab
            or config.wo_a_large_m_unroll is False
        ):
            raise ValueError(
                "wo_a_preserve_raster=True requires unswapped (128, 128/256) BK64 without large_m_unroll=False"
            )
        if config.wo_b_preserve_raster is True and (
            eff_b_tile not in ((128, 128), (128, 256))
            or eff_b_tk != 64
            or config.wo_b_swap_ab
            or config.wo_b_large_m_unroll is False
        ):
            raise ValueError(
                "wo_b_preserve_raster=True requires unswapped (128, 128/256) BK64 without large_m_unroll=False"
            )
        for pv_name, pv_val, eff_tile, n_dim, k_dim, l_dim in (
            (
                "wo_a_prefill_variant",
                config.wo_a_prefill_variant,
                eff_a_tile,
                query.rank,
                query.group_width,
                query.groups,
            ),
            (
                "wo_b_prefill_variant",
                config.wo_b_prefill_variant,
                eff_b_tile,
                query.hidden,
                query.groups * query.rank,
                1,
            ),
        ):
            if pv_val is not None:
                if pv_val not in _WO_PREFILL_128X256_VARIANTS:
                    raise ValueError(f"invalid {pv_name}: {pv_val!r}")
                if eff_tile != (128, 256):
                    raise ValueError(f"{pv_name} requires (128, 256) tile")
                if pv_val == "v15_241_sk":
                    from b12x._lib.dense_gemm._prefill_128x256 import (
                        streamk_required_bytes,
                    )

                    sm_count = _device_sm_count(device) or 188
                    if (
                        streamk_required_bytes(
                            query.max_tokens, n_dim, l_dim, k_dim, sm_count
                        )
                        <= 0
                    ):
                        raise ValueError(
                            f"{pv_name}='v15_241_sk' requires Stream-K eligible geometry"
                        )


def _sm121_plain_a16_default_eligible(query, device) -> bool:
    """Return True when SM121/SM89 plain WO decode benefits from A16 TC-GEMV default."""
    return (
        (_is_sm121(device) or _is_sm89(device))
        and _a16_tc_gemv_eligible(query, device)
        and query.operation == "plain"
        and not query.dynamic_tokens
        and not query.codegen.get("wo_b_fused_tile", "")
        and query.group_width >= 2048
        and query.hidden >= 2048
        and query.groups * (query.rank // 16) >= 64
    )


def _sm121_dense_default_config(query, device, dense_geo):
    """Select SM121 (GB10, 48 SMs, 24 MiB L2) prefill WO defaults."""
    m = query.max_tokens
    sm_count = _device_sm_count(device)
    a_256_ctas = query.groups * ((m + 127) // 128) * ((query.rank + 255) // 256)
    b_256_ctas = ((m + 127) // 128) * ((query.hidden + 255) // 256)
    if (
        not query.dynamic_tokens
        and m >= 3072
        and query.group_width >= 4096
        and query.rank >= 1024
        and query.rank % 32 == 0
        and query.groups * query.rank >= 4096
        and query.hidden >= 3712
        and a_256_ctas >= 2 * sm_count
        and b_256_ctas >= 2 * sm_count
        and (128, 256) in dense_geo["a_tiles"]
        and (128, 256) in dense_geo["b_tiles"]
        and 64 in dense_geo["a_tile_ks"]
        and 64 in dense_geo["b_tile_ks"]
    ):
        return WoProjectionConfig(
            wo_a_mma_tiler_mn=(128, 256),
            wo_b_mma_tiler_mn=(128, 256),
            wo_a_tile_k=64,
            wo_b_tile_k=64,
            wo_a_swap_ab=False,
            wo_b_swap_ab=False,
            wo_a_evict_first=False,
            wo_b_evict_first=False,
            wo_a_large_m_unroll=True,
            wo_b_large_m_unroll=True,
            wo_a_preserve_raster=True,
            wo_b_preserve_raster=True,
            wo_a_prefill_variant="v15_241_dp",
            wo_b_prefill_variant="v15_241_dp",
            programmatic_serialization=False,
        )
    a_128_ctas = query.groups * ((m + 127) // 128) * ((query.rank + 127) // 128)
    b_128_ctas = ((m + 127) // 128) * ((query.hidden + 127) // 128)
    if (
        m >= 1024
        and sm_count > 0
        and a_128_ctas >= 2 * sm_count
        and b_128_ctas >= 2 * sm_count
        and (128, 128) in dense_geo["a_tiles"]
        and (128, 128) in dense_geo["b_tiles"]
        and 64 in dense_geo["a_tile_ks"]
        and 64 in dense_geo["b_tile_ks"]
    ):
        return WoProjectionConfig(
            wo_a_mma_tiler_mn=(128, 128),
            wo_b_mma_tiler_mn=(128, 128),
            wo_a_tile_k=64,
            wo_b_tile_k=64,
            wo_a_swap_ab=False,
            wo_b_swap_ab=False,
            wo_a_evict_first=False,
            wo_b_evict_first=False,
            wo_a_large_m_unroll=True,
            wo_b_large_m_unroll=True,
            wo_a_preserve_raster=True,
            wo_b_preserve_raster=True,
            programmatic_serialization=False,
        )
    def_a_tile = dense_geo["def_a_tile"]
    def_b_tile = dense_geo["def_b_tile"]
    def_a_tk = dense_geo["def_a_tk"]
    def_b_tk = dense_geo["def_b_tk"]
    can_evict = m <= 1024 and def_a_tile != (128, 256) and def_b_tile != (128, 256)
    can_pdl = (
        def_a_tk == 128
        and def_b_tk == 128
        and def_a_tile != (128, 256)
        and def_b_tile != (128, 256)
    )
    return WoProjectionConfig(
        wo_a_mma_tiler_mn=def_a_tile,
        wo_b_mma_tiler_mn=def_b_tile,
        wo_a_tile_k=def_a_tk,
        wo_b_tile_k=def_b_tk,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=can_evict,
        wo_b_evict_first=can_evict,
        wo_a_large_m_unroll=dense_geo["def_a_unroll"],
        wo_b_large_m_unroll=dense_geo["def_b_unroll"],
        wo_a_preserve_raster=dense_geo["def_a_preserve_raster"],
        wo_b_preserve_raster=dense_geo["def_b_preserve_raster"],
        programmatic_serialization=can_pdl,
    )


def _mxfp4_default_config(query):
    k_b = query.groups * query.rank
    wo_b_split_k = 2 if (k_b >= 2048 and (k_b // 64) % 2 == 0) else 1
    wo_a_ctas = query.groups * (query.rank // 16)
    return WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=wo_b_split_k,
        wo_a_warps=8 if (query.max_tokens <= 24 or wo_a_ctas <= 64) else 4,
        wo_b_warps=8 if query.max_tokens <= 8 else 4,
    )


def _default(query, device):
    _validate_query(query, device)
    if query.recipe == "mxfp4":
        return _mxfp4_default_config(query)
    use_inv_rope_a16 = (
        _a16_tc_gemv_eligible(query, device)
        and not query.dynamic_tokens
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    )
    if use_inv_rope_a16 or _sm121_plain_a16_default_eligible(query, device):
        if _is_sm121(device):
            # On 48-SM SM121 (GB10), decode_tile_n=16 avoids halving WO-B CTA count
            # at M >= 25, wo_b_split_k=2 enables split-K for K_b >= 2048 (auto-DSMEM
            # on full-device SM121, falling back to non-DSMEM split_k=2 via the
            # aliased scratch tail under B12X_TC_GEMV_DSMEM_SPLIT=0 or partitioned
            # green contexts), and keeping wo_a_warps=8 up to M=24 (or when WO-A has
            # <= 64 CTAs and cannot fill 2 CTAs/SM across 48 SMs) hides LPDDR5x latency.
            wo_a_ctas = query.groups * (query.rank // 16)
            k_b = query.groups * query.rank
            wo_b_split_k = 2 if (k_b >= 2048 and (k_b // 64) % 2 == 0) else 1
            return WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=16,
                wo_a_split_k=1,
                wo_b_split_k=wo_b_split_k,
                wo_a_warps=8 if (query.max_tokens <= 24 or wo_a_ctas <= 64) else 4,
                wo_b_warps=8 if query.max_tokens <= 8 else 4,
            )
        wo_b_tn = 32 if query.max_tokens >= 25 else 16
        warps = 8 if query.max_tokens <= 8 else 4
        sm89 = _is_sm89(device)
        sm_count = _device_sm_count(device)
        n_blocks = query.groups * ((query.rank + 15) // 16)
        wo_a_split_k = (
            2
            if (
                sm89
                and sm_count > 0
                and (query.group_width // 64) % 2 == 0
                and n_blocks < sm_count
                and n_blocks <= 192
            )
            else 1
        )
        wo_b_n_blocks = (query.hidden + wo_b_tn - 1) // wo_b_tn
        wo_b_chunks = (query.groups * query.rank) // 64
        wo_b_warps = (
            2
            if (
                sm89
                and sm_count > 0
                and wo_b_tn == 16
                and wo_b_n_blocks >= 2 * sm_count
                and wo_b_chunks <= 16
                and wo_b_chunks % 2 == 0
            )
            else warps
        )
        return WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=wo_b_tn,
            wo_a_split_k=wo_a_split_k,
            wo_a_warps=warps,
            wo_b_warps=wo_b_warps,
        )
    dense_geo = _dense_autotune_geometry(query, device)
    if dense_geo is not None:
        if _is_sm121(device):
            return _sm121_dense_default_config(query, device, dense_geo)
        return WoProjectionConfig(
            wo_a_mma_tiler_mn=dense_geo["def_a_tile"],
            wo_b_mma_tiler_mn=dense_geo["def_b_tile"],
            wo_a_tile_k=dense_geo["def_a_tk"],
            wo_b_tile_k=dense_geo["def_b_tk"],
            wo_a_swap_ab=False,
            wo_b_swap_ab=False,
            wo_a_evict_first=False,
            wo_b_evict_first=False,
            wo_a_large_m_unroll=dense_geo["def_a_unroll"],
            wo_b_large_m_unroll=dense_geo["def_b_unroll"],
            wo_a_preserve_raster=dense_geo["def_a_preserve_raster"],
            wo_b_preserve_raster=dense_geo["def_b_preserve_raster"],
            programmatic_serialization=False,
        )
    if not _decode_tuning_geometry(query):
        if _sm89_wo_mxfp8_tile_eligible(query, device):
            from b12x._lib.sm89_fp8 import select_sm89_w13d_tile

            a_t = select_sm89_w13d_tile(
                query.max_tokens,
                query.rank,
                query.group_width,
                query.groups,
                device.sm_count,
            )
            b_t = select_sm89_w13d_tile(
                query.max_tokens,
                query.hidden,
                query.groups * query.rank,
                1,
                device.sm_count,
            )
            return WoProjectionConfig(
                wo_a_mxfp8_tile=f"{a_t[0]}x{a_t[1]}",
                wo_b_mxfp8_tile=f"{b_t[0]}x{b_t[1]}",
            )
        return WoProjectionConfig()
    override = query.codegen.get("wo_b_fused_tile", "")
    tile_n = (
        int(override.split("x")[1])
        if override
        else (64 if query.max_tokens == 1 else 128)
    )
    return WoProjectionConfig(decode_tile_n=tile_n)


def _parameters(query, device):
    if query.recipe == "mxfp4":
        _validate_query(query, device)
        a16_ok = _a16_tc_gemv_eligible(query, device)
        wo_a_chunks = query.group_width // 64
        splits_list = [1]
        if a16_ok:
            if wo_a_chunks % 2 == 0:
                splits_list.append(2)
            if wo_a_chunks % 4 == 0:
                splits_list.append(4)
        a16_splits = tuple(splits_list)
        k_b = query.groups * query.rank
        wo_b_splits = (1, 2) if (k_b // 64) % 2 == 0 else (1,)

        def eligible_mxfp4(choice):
            if not a16_ok or choice["backend"] != "a16_tc_gemv":
                return False
            if choice["decode_tile_n"] not in (16, 32):
                return False
            if choice["wo_a_tile_n"] != 16:
                return False
            if choice["wo_a_split_k"] not in a16_splits:
                return False
            if choice["wo_b_split_k"] not in wo_b_splits:
                return False
            if choice["wo_a_warps"] not in (4, 8) or choice["wo_b_warps"] not in (
                4,
                8,
            ):
                return False
            if (
                choice["wo_a_mxfp8_tile"] != ""
                or choice["wo_b_mxfp8_tile"] != ""
                or choice["wo_a_mma_tiler_mn"] is not None
                or choice["wo_b_mma_tiler_mn"] is not None
                or choice["wo_a_tile_k"] is not None
                or choice["wo_b_tile_k"] is not None
                or choice["wo_a_swap_ab"]
                or choice["wo_b_swap_ab"]
                or choice["wo_a_evict_first"]
                or choice["wo_b_evict_first"]
                or choice["wo_a_large_m_unroll"] is not None
                or choice["wo_b_large_m_unroll"] is not None
                or choice["wo_a_preserve_raster"] is not None
                or choice["wo_b_preserve_raster"] is not None
                or choice["wo_a_prefill_variant"] is not None
                or choice["wo_b_prefill_variant"] is not None
                or choice["programmatic_serialization"]
            ):
                return False
            if choice["wo_a_split_k"] == 1 and choice["wo_a_dsmem"] is not None:
                return False
            if choice["wo_b_split_k"] == 1 and choice["wo_b_dsmem"] is not None:
                return False
            if choice["wo_a_dsmem"] is True and choice["wo_a_split_k"] not in (2, 4):
                return False
            if choice["wo_b_dsmem"] is True and choice["wo_b_split_k"] != 2:
                return False
            return True

        values = {
            "backend": ("a16_tc_gemv",),
            "decode_tile_n": (16, 32),
            "wo_a_split_k": a16_splits,
            "wo_b_split_k": wo_b_splits,
            "wo_a_warps": (4, 8),
            "wo_b_warps": (4, 8),
            "wo_a_tile_n": (16,),
            "wo_a_mxfp8_tile": ("",),
            "wo_b_mxfp8_tile": ("",),
            "wo_a_dsmem": (None, False, True),
            "wo_b_dsmem": (None, False, True),
            "wo_a_mma_tiler_mn": (None,),
            "wo_b_mma_tiler_mn": (None,),
            "wo_a_tile_k": (None,),
            "wo_b_tile_k": (None,),
            "wo_a_swap_ab": (False,),
            "wo_b_swap_ab": (False,),
            "wo_a_evict_first": (False,),
            "wo_b_evict_first": (False,),
            "wo_a_large_m_unroll": (None,),
            "wo_b_large_m_unroll": (None,),
            "wo_a_preserve_raster": (None,),
            "wo_b_preserve_raster": (None,),
            "wo_a_prefill_variant": (None,),
            "wo_b_prefill_variant": (None,),
            "programmatic_serialization": (False,),
        }
        return ParameterSpace.create(
            TUNING.knobs,
            values=values,
            predicates=(eligible_mxfp4,),
            autotune_effort=query.autotune_effort,
        )
    override = query.codegen.get("wo_b_fused_tile", "")
    mxfp8_tiles = (0, int(override.split("x")[1])) if override else (0, 64, 128)
    mxfp8_tiles = mxfp8_tiles if _decode_domain(query) else (0,)
    inv_rope_a16_ok = (
        _a16_tc_gemv_eligible(query, device)
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    )
    sm121_plain_a16_ok = (
        (_is_sm121(device) or _is_sm89(device))
        and _a16_tc_gemv_eligible(query, device)
        and query.operation == "plain"
        and not override
    )
    sm121_plain_a16_default_ok = _sm121_plain_a16_default_eligible(query, device)
    a16_ok = inv_rope_a16_ok or sm121_plain_a16_ok
    dense_geo = _dense_autotune_geometry(query, device)
    from b12x.gemm.bf16_gemv._tensor_core import sm89_w12d_gemv_enabled

    sm89 = device is not None and device.compute_capability == (8, 9)
    w12d = sm89 and sm89_w12d_gemv_enabled()
    a16_tiles = (
        (
            (8, 16, 32)
            if (query.max_tokens >= 17 or (w12d and query.max_tokens >= 8))
            else (8, 16)
        )
        if sm89
        else ((16, 32) if query.max_tokens >= 17 else (16,))
    )
    n_blocks = query.groups * ((query.rank + 15) // 16)
    wo_a_chunks = query.group_width // 64
    a16_splits_list = [1]
    if a16_ok and n_blocks <= 192:
        if wo_a_chunks % 2 == 0:
            a16_splits_list.append(2)
        if wo_a_chunks % 4 == 0 and (not sm89 or n_blocks * 4 <= 384):
            a16_splits_list.append(4)
    if a16_ok and w12d:
        a16_splits_list.extend((-1, -2))
    a16_splits = tuple(a16_splits_list)
    k_b = query.groups * query.rank
    a16_b_splits = (
        (1, 2)
        if (a16_ok and _is_sm121(device) and k_b >= 2048 and (k_b // 64) % 2 == 0)
        else (1,)
    )
    sm121_a16_dsmem_race = a16_ok and _is_sm121(device)
    wo_a_tile_choices = (8, 16) if (a16_ok and w12d) else (16,)
    wo_b_n_blocks_8 = (query.hidden + 7) // 8
    wo_b_split_choices = (
        ((1, -2, -4) if wo_b_n_blocks_8 >= 4 * device.sm_count else (1, -2))
        if (a16_ok and w12d)
        else a16_b_splits
    )
    wo_b_warp_choices = (2, 4, 8) if sm89 else (4, 8)
    wo_b_chunks = k_b // 64
    wo_b_n_blocks_16 = (query.hidden + 15) // 16
    sm89_mxfp8_tiles_on = _sm89_wo_mxfp8_tile_eligible(query, device)
    if sm89_mxfp8_tiles_on:
        from b12x._lib.sm89_fp8 import select_sm89_w13d_tile

        def_a = select_sm89_w13d_tile(
            query.max_tokens,
            query.rank,
            query.group_width,
            query.groups,
            device.sm_count,
        )
        def_b = select_sm89_w13d_tile(
            query.max_tokens,
            query.hidden,
            k_b,
            1,
            device.sm_count,
        )
        a_list = [f"{def_a[0]}x{def_a[1]}", "64x64", "64x128", "32x64"]
        if query.max_tokens <= 128 or query.groups == 1:
            a_list.append("16x64")
        if query.max_tokens <= 256 and query.rank >= 128:
            a_list.append("32x128")
        wo_a_mxfp8_choices = tuple(dict.fromkeys(a_list))
        b_list = [f"{def_b[0]}x{def_b[1]}", "64x64", "64x128", "32x64"]
        if query.max_tokens <= 128:
            b_list.append("16x64")
        if query.max_tokens <= 256:
            b_list.append("32x128")
        if query.max_tokens >= 512:
            b_list.append("128x64")
        wo_b_mxfp8_choices = tuple(dict.fromkeys(b_list))
    else:
        wo_a_mxfp8_choices = ("",)
        wo_b_mxfp8_choices = ("",)
    backends = ("mxfp8", "a16_tc_gemv") if a16_ok else ("mxfp8",)
    all_tiles = tuple(dict.fromkeys((*mxfp8_tiles, *(a16_tiles if a16_ok else ()))))

    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

    race_wo_variants = dense_geo is not None
    raw_sm_count = _device_sm_count(device)
    sm_c = raw_sm_count or 188
    a_has_sk = (
        race_wo_variants
        and (128, 256) in dense_geo["a_tiles"]
        and streamk_required_bytes(
            query.max_tokens, query.rank, query.groups, query.group_width, sm_c
        )
        > 0
    )
    b_has_sk = (
        race_wo_variants
        and (128, 256) in dense_geo["b_tiles"]
        and streamk_required_bytes(
            query.max_tokens, query.hidden, 1, query.groups * query.rank, sm_c
        )
        > 0
    )
    a_pv_active = (
        _WO_PREFILL_128X256_VARIANTS if a_has_sk else _WO_PREFILL_128X256_VARIANTS[:2]
    )
    b_pv_active = (
        _WO_PREFILL_128X256_VARIANTS if b_has_sk else _WO_PREFILL_128X256_VARIANTS[:2]
    )

    def eligible(choice):
        if choice["backend"] == "mxfp8":
            base_ok = (
                choice["decode_tile_n"] in mxfp8_tiles
                and choice["wo_a_split_k"] == 1
                and choice["wo_b_split_k"] == 1
                and choice["wo_a_warps"] == 4
                and choice["wo_b_warps"] == 4
                and choice["wo_a_dsmem"] is None
                and choice["wo_b_dsmem"] is None
                and choice["wo_a_tile_n"] == 16
                and choice["wo_a_mxfp8_tile"] in wo_a_mxfp8_choices
                and choice["wo_b_mxfp8_tile"] in wo_b_mxfp8_choices
            )
            if not base_ok:
                return False
            if dense_geo is None:
                return (
                    choice["wo_a_mma_tiler_mn"] is None
                    and choice["wo_b_mma_tiler_mn"] is None
                    and choice["wo_a_tile_k"] is None
                    and choice["wo_b_tile_k"] is None
                    and not choice["wo_a_swap_ab"]
                    and not choice["wo_b_swap_ab"]
                    and not choice["wo_a_evict_first"]
                    and not choice["wo_b_evict_first"]
                    and choice["wo_a_large_m_unroll"] is None
                    and choice["wo_b_large_m_unroll"] is None
                    and choice["wo_a_preserve_raster"] is None
                    and choice["wo_b_preserve_raster"] is None
                    and choice["wo_a_prefill_variant"] is None
                    and choice["wo_b_prefill_variant"] is None
                    and not choice["programmatic_serialization"]
                )
            a_tile = choice["wo_a_mma_tiler_mn"]
            b_tile = choice["wo_b_mma_tiler_mn"]
            if a_tile not in dense_geo["a_tiles"] or b_tile not in dense_geo["b_tiles"]:
                return False
            if race_wo_variants and a_tile == (128, 256):
                if choice["wo_a_prefill_variant"] not in a_pv_active:
                    return False
            elif choice["wo_a_prefill_variant"] is not None:
                return False
            if race_wo_variants and b_tile == (128, 256):
                if choice["wo_b_prefill_variant"] not in b_pv_active:
                    return False
            elif choice["wo_b_prefill_variant"] is not None:
                return False
            if choice["wo_a_swap_ab"] and (
                a_tile not in dense_geo["a_swap_tiles"]
                or choice["wo_a_tile_k"] != 128
                or choice["wo_a_evict_first"]
            ):
                return False
            if choice["wo_b_swap_ab"] and (
                b_tile not in dense_geo["b_swap_tiles"]
                or choice["wo_b_tile_k"] != 128
                or choice["wo_b_evict_first"]
            ):
                return False
            if a_tile == (128, 256):
                if (
                    choice["wo_a_tile_k"] != 64
                    or choice["wo_a_swap_ab"]
                    or choice["wo_a_evict_first"]
                    or choice["programmatic_serialization"]
                ):
                    return False
            elif a_tile[0] != 128 and choice["wo_a_tile_k"] != 128:
                return False
            if b_tile == (128, 256):
                if (
                    choice["wo_b_tile_k"] != 64
                    or choice["wo_b_swap_ab"]
                    or choice["wo_b_evict_first"]
                    or choice["programmatic_serialization"]
                ):
                    return False
            elif b_tile[0] != 128 and choice["wo_b_tile_k"] != 128:
                return False
            if choice["wo_a_preserve_raster"] is True and (
                a_tile not in ((128, 128), (128, 256))
                or choice["wo_a_tile_k"] != 64
                or choice["wo_a_swap_ab"]
                or choice["wo_a_large_m_unroll"] is False
            ):
                return False
            if choice["wo_b_preserve_raster"] is True and (
                b_tile not in ((128, 128), (128, 256))
                or choice["wo_b_tile_k"] != 64
                or choice["wo_b_swap_ab"]
                or choice["wo_b_large_m_unroll"] is False
            ):
                return False
            if choice["programmatic_serialization"] and (
                choice["wo_a_tile_k"] != 128
                or choice["wo_b_tile_k"] != 128
                or choice["wo_a_swap_ab"]
                or choice["wo_b_swap_ab"]
            ):
                return False
            return True
        if not (
            a16_ok
            and choice["decode_tile_n"] in a16_tiles
            and choice["wo_a_split_k"] in a16_splits
            and choice["wo_a_tile_n"] in wo_a_tile_choices
            and choice["wo_b_split_k"] in wo_b_split_choices
            and choice["wo_a_warps"] in (4, 8)
            and choice["wo_b_warps"] in wo_b_warp_choices
            and choice["wo_a_mxfp8_tile"] == ""
            and choice["wo_b_mxfp8_tile"] == ""
            and choice["wo_a_mma_tiler_mn"] is None
            and choice["wo_b_mma_tiler_mn"] is None
            and choice["wo_a_tile_k"] is None
            and choice["wo_b_tile_k"] is None
            and not choice["wo_a_swap_ab"]
            and not choice["wo_b_swap_ab"]
            and not choice["wo_a_evict_first"]
            and not choice["wo_b_evict_first"]
            and choice["wo_a_large_m_unroll"] is None
            and choice["wo_b_large_m_unroll"] is None
            and choice["wo_a_preserve_raster"] is None
            and choice["wo_b_preserve_raster"] is None
            and choice["wo_a_prefill_variant"] is None
            and choice["wo_b_prefill_variant"] is None
            and not choice["programmatic_serialization"]
        ):
            return False
        if choice["wo_b_split_k"] > 1 and choice["decode_tile_n"] != 16:
            return False
        if choice["wo_a_split_k"] < 0:
            if choice["wo_a_tile_n"] != 8:
                return False
            if choice["wo_a_split_k"] == -2 and choice["wo_a_warps"] != 4:
                return False
        elif choice["wo_a_tile_n"] == 8 and choice["wo_a_split_k"] == 4:
            return False
        if choice["wo_b_split_k"] < 0:
            if choice["decode_tile_n"] != 8:
                return False
            if choice["wo_b_split_k"] == -2 and choice["wo_b_warps"] != 4:
                return False
            if choice["wo_b_split_k"] == -4 and choice["wo_b_warps"] not in (2, 4):
                return False
        if sm121_a16_dsmem_race:
            if choice["wo_a_split_k"] == 1:
                if choice["wo_a_dsmem"] is not None:
                    return False
            elif (
                choice["wo_a_dsmem"] is True
                and raw_sm_count > 0
                and raw_sm_count < choice["wo_a_split_k"]
            ):
                return False
            if choice["wo_b_split_k"] == 1:
                if choice["wo_b_dsmem"] is not None:
                    return False
            elif (
                choice["wo_b_dsmem"] is True
                and raw_sm_count > 0
                and raw_sm_count < choice["wo_b_split_k"]
            ):
                return False
        elif choice["wo_a_dsmem"] is not None or choice["wo_b_dsmem"] is not None:
            return False
        return True

    def sm89_wo_occupancy(choice):
        if not (sm89 and a16_ok and choice["backend"] == "a16_tc_gemv"):
            return True
        if (
            choice["wo_a_tile_n"] == 16
            and n_blocks < device.sm_count
            and any(sk > 1 for sk in a16_splits)
        ):
            if choice["wo_a_split_k"] == 1:
                return False
        if (
            choice["wo_b_split_k"] == 1
            and choice["decode_tile_n"] in (8, 16)
            and wo_b_n_blocks_16 >= 2 * device.sm_count
            and wo_b_chunks <= 16
            and wo_b_chunks % 2 == 0
            and choice["wo_b_warps"] == 8
        ):
            return False
        return True

    def prefer_a16(choice):
        # Single-launch grouped A16 TC-GEMV streams WO-A and WO-B once from DRAM
        # without activation quantization, consistently beating MXFP8 DenseGemm
        # in cold DRAM for M <= 32 even when hot-L2 single-layer tuning prefers MXFP8.
        # Keep MXFP8 candidates reachable for admitted SM121 plain WO while pruning
        # unpromoted small/dynamic SM121 plain shapes from default-effort A16 search
        # (audit remains free to explore legal small/dynamic A16 candidates).
        if sm121_plain_a16_ok and not sm121_plain_a16_default_ok:
            return choice["backend"] != "a16_tc_gemv"
        return (
            not inv_rope_a16_ok
            or query.dynamic_tokens
            or choice["backend"] == "a16_tc_gemv"
        )

    def compact_a16_dsmem(choice):
        if choice["backend"] != "a16_tc_gemv":
            return True
        # Under default effort on SM121, race auto-DSMEM (None) against explicit
        # high-occupancy non-DSMEM (False) for WO-A split-K, and race WO-B sk=1
        # against sk=2 auto-DSMEM (None); explicit True and WO-B non-DSMEM sk=2
        # remain reachable under audit effort.
        if choice["wo_a_dsmem"] is True:
            return False
        if choice["wo_b_dsmem"] is not None:
            return False
        return True

    def compact_dense_search(choice):
        if dense_geo is None or choice["backend"] != "mxfp8":
            return True
        if (
            _is_sm121(device)
            and query.max_tokens < 2048
            and (
                choice["wo_a_mma_tiler_mn"] == (128, 256)
                or choice["wo_b_mma_tiler_mn"] == (128, 256)
            )
        ):
            return False
        def_a_tile = dense_geo["def_a_tile"]
        def_b_tile = dense_geo["def_b_tile"]
        def_a_tk = dense_geo["def_a_tk"]
        def_b_tk = dense_geo["def_b_tk"]
        def_a_unroll = dense_geo["def_a_unroll"]
        def_b_unroll = dense_geo["def_b_unroll"]
        is_def_tiles = (
            choice["wo_a_mma_tiler_mn"] == def_a_tile
            and choice["wo_b_mma_tiler_mn"] == def_b_tile
        )
        if choice["wo_a_evict_first"] or choice["wo_b_evict_first"]:
            if (
                not is_def_tiles
                or choice["wo_a_evict_first"] != choice["wo_b_evict_first"]
                or choice["wo_a_preserve_raster"] != dense_geo["def_a_preserve_raster"]
                or choice["wo_b_preserve_raster"] != dense_geo["def_b_preserve_raster"]
            ):
                return False
            return choice["wo_a_large_m_unroll"] == choice["wo_b_large_m_unroll"] or (
                choice["wo_a_large_m_unroll"] == def_a_unroll
                and choice["wo_b_large_m_unroll"] == def_b_unroll
            )
        if choice["programmatic_serialization"]:
            if (
                not is_def_tiles
                or choice["wo_a_preserve_raster"] != dense_geo["def_a_preserve_raster"]
                or choice["wo_b_preserve_raster"] != dense_geo["def_b_preserve_raster"]
            ):
                return False
            return choice["wo_a_large_m_unroll"] == choice["wo_b_large_m_unroll"] or (
                choice["wo_a_large_m_unroll"] == def_a_unroll
                and choice["wo_b_large_m_unroll"] == def_b_unroll
            )
        if choice["wo_a_swap_ab"] or choice["wo_b_swap_ab"]:
            if (
                choice["wo_a_swap_ab"]
                and choice["wo_b_swap_ab"]
                or choice["wo_a_preserve_raster"] is True
                or choice["wo_b_preserve_raster"] is True
            ):
                return False
            if choice["wo_a_swap_ab"]:
                return (
                    choice["wo_b_mma_tiler_mn"] == def_b_tile
                    and choice["wo_b_tile_k"] == def_b_tk
                    and choice["wo_a_large_m_unroll"] == def_a_unroll
                    and choice["wo_b_large_m_unroll"] == def_b_unroll
                )
            return (
                choice["wo_a_mma_tiler_mn"] == def_a_tile
                and choice["wo_a_tile_k"] == def_a_tk
                and choice["wo_a_large_m_unroll"] == def_a_unroll
                and choice["wo_b_large_m_unroll"] == def_b_unroll
            )
        unroll_ok = choice["wo_a_large_m_unroll"] == choice["wo_b_large_m_unroll"] or (
            choice["wo_a_large_m_unroll"] == def_a_unroll
            and choice["wo_b_large_m_unroll"] == def_b_unroll
        )
        if not unroll_ok:
            return False
        if dense_geo["allow_preserve_raster"]:
            pr_a = choice["wo_a_preserve_raster"]
            pr_b = choice["wo_b_preserve_raster"]
            if (pr_a is True or pr_b is True) and not (
                pr_a == pr_b
                or (
                    choice["wo_a_mma_tiler_mn"] == def_a_tile
                    and choice["wo_a_tile_k"] == def_a_tk
                    and choice["wo_b_mma_tiler_mn"] == def_b_tile
                    and choice["wo_b_tile_k"] == def_b_tk
                )
                or choice["wo_b_mma_tiler_mn"] == (128, 256)
            ):
                return False
        return True

    a_unroll_vals = (
        _ordered_first(dense_geo["def_a_unroll"], (False, True))
        if dense_geo is not None
        else (None,)
    )
    b_unroll_vals = (
        _ordered_first(dense_geo["def_b_unroll"], (False, True))
        if dense_geo is not None
        else (None,)
    )
    a_pr_vals = (
        _ordered_first(dense_geo["def_a_preserve_raster"], (False, True))
        if (dense_geo is not None and dense_geo["allow_preserve_raster"])
        else (None,)
    )
    b_pr_vals = (
        _ordered_first(dense_geo["def_b_preserve_raster"], (False, True))
        if (dense_geo is not None and dense_geo["allow_preserve_raster"])
        else (None,)
    )
    values = {
        "backend": backends,
        "decode_tile_n": all_tiles,
        "wo_a_split_k": a16_splits if a16_ok else (1,),
        "wo_b_split_k": wo_b_split_choices if a16_ok else (1,),
        "wo_a_warps": (4, 8) if a16_ok else (4,),
        "wo_b_warps": wo_b_warp_choices if a16_ok else (4,),
        "wo_a_tile_n": wo_a_tile_choices,
        "wo_a_mxfp8_tile": (
            tuple(dict.fromkeys(("", *wo_a_mxfp8_choices)))
            if a16_ok
            else wo_a_mxfp8_choices
        ),
        "wo_b_mxfp8_tile": (
            tuple(dict.fromkeys(("", *wo_b_mxfp8_choices)))
            if a16_ok
            else wo_b_mxfp8_choices
        ),
        "wo_a_dsmem": (
            (None, False, True)
            if (sm121_a16_dsmem_race and len(a16_splits) > 1)
            else (None,)
        ),
        "wo_b_dsmem": (
            (None, False, True)
            if (sm121_a16_dsmem_race and len(a16_b_splits) > 1)
            else (None,)
        ),
        "wo_a_mma_tiler_mn": (
            dense_geo["a_tiles"] if dense_geo is not None else (None,)
        ),
        "wo_b_mma_tiler_mn": (
            dense_geo["b_tiles"] if dense_geo is not None else (None,)
        ),
        "wo_a_tile_k": dense_geo["a_tile_ks"] if dense_geo is not None else (None,),
        "wo_b_tile_k": dense_geo["b_tile_ks"] if dense_geo is not None else (None,),
        "wo_a_swap_ab": (
            (False, True)
            if (dense_geo is not None and dense_geo["a_swap_tiles"])
            else (False,)
        ),
        "wo_b_swap_ab": (
            (False, True)
            if (dense_geo is not None and dense_geo["b_swap_tiles"])
            else (False,)
        ),
        "wo_a_evict_first": (False, True) if dense_geo is not None else (False,),
        "wo_b_evict_first": (False, True) if dense_geo is not None else (False,),
        "wo_a_large_m_unroll": a_unroll_vals,
        "wo_b_large_m_unroll": b_unroll_vals,
        "wo_a_preserve_raster": a_pr_vals,
        "wo_b_preserve_raster": b_pr_vals,
        "wo_a_prefill_variant": (
            (None, *a_pv_active)
            if (race_wo_variants and (128, 256) in dense_geo["a_tiles"])
            else (None,)
        ),
        "wo_b_prefill_variant": (
            (None, *b_pv_active)
            if (race_wo_variants and (128, 256) in dense_geo["b_tiles"])
            else (None,)
        ),
        "programmatic_serialization": (
            (False, True) if dense_geo is not None else (False,)
        ),
    }
    from b12x._lib.dense_gemm.config import _is_high_sm_sm120_device

    eff_preds: list = [
        prefer_a16,
        sm89_wo_occupancy,
        compact_a16_dsmem,
        compact_dense_search,
    ]
    high_sm = _is_high_sm_sm120_device(device)
    if high_sm and dense_geo is not None and query.max_tokens >= 512:
        compact_a_tiles = tuple(
            t for t in dense_geo["a_tiles"] if t in ((128, 128), (128, 256))
        )
        compact_b_tiles = tuple(
            t for t in dense_geo["b_tiles"] if t in ((128, 128), (128, 256))
        )
        lock_a_tk64 = 64 in dense_geo["a_tile_ks"]
        lock_b_tk64 = 64 in dense_geo["b_tile_ks"]
        drop_a_v15_421 = len(a_pv_active) > 1 and "v15_421_dp" in a_pv_active

        def compact_wo_prefill(choice):
            if choice["backend"] != "mxfp8":
                return True
            if compact_a_tiles and choice["wo_a_mma_tiler_mn"] not in compact_a_tiles:
                return False
            if compact_b_tiles and choice["wo_b_mma_tiler_mn"] not in compact_b_tiles:
                return False
            if lock_a_tk64 and choice["wo_a_tile_k"] != 64:
                return False
            if lock_b_tk64 and choice["wo_b_tile_k"] != 64:
                return False
            if choice["wo_a_swap_ab"] or choice["wo_b_swap_ab"]:
                return False
            if choice["programmatic_serialization"]:
                return False
            if drop_a_v15_421 and choice["wo_a_prefill_variant"] == "v15_421_dp":
                return False
            return True

        default_payload = asdict(_default(query, device))
        if compact_wo_prefill(default_payload):
            eff_preds.append(compact_wo_prefill)

    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        predicates=(eligible,),
        efficiency_predicates=tuple(eff_preds),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.wo_projection",
    query_schema_version=24,
    config_schema_version=28,
    query_fields=frozenset(WoProjectionQuery.__dataclass_fields__),
    config_fields=frozenset(WoProjectionConfig.__dataclass_fields__),
    encode_query=lambda query: {
        name: getattr(query, name) for name in query.__dataclass_fields__
    },
    encode_config=asdict,
    decode_config=_decode_wo_config,
    validate_query=_validate_query,
    validate_config=_validate,
    default_config=_default,
    knobs=(
        Knob(
            name="backend",
            values=("mxfp8", "a16_tc_gemv"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="decode_tile_n", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="wo_a_split_k",
            values=(1, 2, 4, -1, -2),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="wo_a_warps", values=(4, 8), binding=ParameterBinding.COMPILE),
        Knob(name="wo_b_warps", values=(2, 4, 8), binding=ParameterBinding.COMPILE),
        Knob(name="wo_a_tile_n", values=(8, 16), binding=ParameterBinding.COMPILE),
        Knob(
            name="wo_b_split_k",
            values=(1, 2, -1, -2, -4),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_mxfp8_tile",
            values=_SM89_WO_MXFP8_TILES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_mxfp8_tile",
            values=_SM89_WO_MXFP8_TILES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_dsmem",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_dsmem",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_mma_tiler_mn",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_mma_tiler_mn",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_tile_k",
            values=(None, 64, 128),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_tile_k",
            values=(None, 64, 128),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_swap_ab",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_swap_ab",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_evict_first",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_evict_first",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_preserve_raster",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_preserve_raster",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_prefill_variant",
            values=(None, *_WO_PREFILL_128X256_VARIANTS),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_prefill_variant",
            values=(None, *_WO_PREFILL_128X256_VARIANTS),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="programmatic_serialization",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=19,
    parameters=_parameters,
    materialize=lambda query, device, choice: _decode_wo_config(choice),
)


__all__ = ["TUNING", "WoProjectionConfig", "WoProjectionQuery"]
