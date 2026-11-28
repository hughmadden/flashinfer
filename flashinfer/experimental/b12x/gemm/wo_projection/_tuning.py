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
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)


@dataclass(frozen=True, kw_only=True)
class WoProjectionQuery:
    dtype: str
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
    wo_a_warps: int = 4
    wo_b_warps: int = 4
    wo_a_tile_n: int = 16
    wo_b_split_k: int = 1
    wo_a_mxfp8_tile: str = ""
    wo_b_mxfp8_tile: str = ""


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


def _a16_tc_gemv_eligible(query, device):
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
                query.nope_dim % 16 == 0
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
    if query.operation not in ("plain", "inv_rope"):
        raise ValueError("WO operation must be plain or inv_rope")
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


def _validate(query, config, device):
    if not isinstance(config, WoProjectionConfig) or config.backend not in (
        "mxfp8",
        "a16_tc_gemv",
    ):
        raise ValueError("WO projection requires an MXFP8 or A16 TC-GEMV configuration")
    if config.backend == "a16_tc_gemv":
        if not _a16_tc_gemv_eligible(query, device):
            raise ValueError("WO A16 TC-GEMV backend is ineligible for this query")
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
            or type(config.wo_b_split_k) is not int
            or (
                (not sm89_dev or config.decode_tile_n != 8)
                if wob_is_streamk
                else config.wo_b_split_k != 1
            )
            or type(config.wo_a_warps) is not int
            or config.wo_a_warps not in (4, 8)
            or type(config.wo_b_warps) is not int
            or config.wo_b_warps not in (2, 4, 8)
            or config.wo_a_mxfp8_tile != ""
            or config.wo_b_mxfp8_tile != ""
        ):
            raise ValueError("invalid WO A16 TC-GEMV configuration")
        return
    if (
        config.wo_a_split_k != 1
        or config.wo_a_warps != 4
        or config.wo_b_warps != 4
        or config.wo_a_tile_n != 16
        or config.wo_b_split_k != 1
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


def _default(query, device):
    if (
        _a16_tc_gemv_eligible(query, device)
        and not query.dynamic_tokens
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    ):
        wo_b_tn = 32 if query.max_tokens >= 25 else 16
        warps = 8 if query.max_tokens <= 8 else 4
        n_blocks = query.groups * ((query.rank + 15) // 16)
        sm89 = device is not None and device.compute_capability == (8, 9)
        wo_a_split_k = (
            2
            if (
                sm89
                and (query.group_width // 64) % 2 == 0
                and n_blocks < device.sm_count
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
                and wo_b_tn == 16
                and wo_b_n_blocks >= 2 * device.sm_count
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
    from b12x.gemm.bf16_gemv._tensor_core import sm89_w12d_gemv_enabled

    override = query.codegen.get("wo_b_fused_tile", "")
    mxfp8_tiles = (0, int(override.split("x")[1])) if override else (0, 64, 128)
    mxfp8_tiles = mxfp8_tiles if _decode_domain(query) else (0,)
    a16_ok = (
        _a16_tc_gemv_eligible(query, device)
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    )
    sm89 = device is not None and device.compute_capability == (8, 9)
    w12d = sm89 and sm89_w12d_gemv_enabled()
    a16_tiles = (
        ((8, 16, 32) if (query.max_tokens >= 17 or (w12d and query.max_tokens >= 8)) else (8, 16))
        if sm89
        else ((16, 32) if query.max_tokens >= 17 else (16,))
    )
    n_blocks = query.groups * ((query.rank + 15) // 16)
    wo_a_chunks = query.group_width // 64
    a16_splits_list = [1]
    if a16_ok and wo_a_chunks % 2 == 0 and n_blocks <= 192:
        a16_splits_list.append(2)
    if a16_ok and wo_a_chunks % 4 == 0 and n_blocks * 4 <= 384:
        a16_splits_list.append(4)
    if a16_ok and w12d:
        a16_splits_list.extend((-1, -2))
    a16_splits = tuple(a16_splits_list)
    wo_a_tile_choices = (8, 16) if (a16_ok and w12d) else (16,)
    wo_b_n_blocks_8 = (query.hidden + 7) // 8
    wo_b_split_choices = (
        ((1, -2, -4) if wo_b_n_blocks_8 >= 4 * device.sm_count else (1, -2))
        if (a16_ok and w12d)
        else (1,)
    )
    backends = ("mxfp8", "a16_tc_gemv") if a16_ok else ("mxfp8",)
    all_tiles = tuple(dict.fromkeys((*mxfp8_tiles, *(a16_tiles if a16_ok else ()))))

    wo_b_warp_choices = (2, 4, 8) if sm89 else (4, 8)
    wo_b_chunks = (query.groups * query.rank) // 64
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
            query.groups * query.rank,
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

    def eligible(choice):
        if choice["backend"] == "mxfp8":
            return (
                choice["decode_tile_n"] in mxfp8_tiles
                and choice["wo_a_split_k"] == 1
                and choice["wo_a_warps"] == 4
                and choice["wo_b_warps"] == 4
                and choice["wo_a_tile_n"] == 16
                and choice["wo_b_split_k"] == 1
                and choice["wo_a_mxfp8_tile"] in wo_a_mxfp8_choices
                and choice["wo_b_mxfp8_tile"] in wo_b_mxfp8_choices
            )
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
        ):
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
        return True

    def prefer_a16(choice):
        # Single-launch grouped A16 TC-GEMV streams WO-A and WO-B once from DRAM
        # without activation quantization, consistently beating MXFP8 DenseGemm
        # in cold DRAM for M <= 32 even when hot-L2 single-layer autotuning prefers MXFP8.
        return not a16_ok or query.dynamic_tokens or choice["backend"] == "a16_tc_gemv"

    def sm89_wo_occupancy(choice):
        # On SM89 (114 SMs), single-layer hot-L2 autotuning picks wo_a_split_k=1
        # with tile_n=16 (64 CTAs on 114 SMs = 56% SM util) and wo_b_warps=8 (8-warp SMEM
        # reduction overhead on 320-block short-K WO-B), both slower in cold DRAM.
        # Note: wo_a_tile_n=8 at split_k=1 already launches 128 CTAs (> 114 SMs),
        # and negative split_k launches wave-exact Stream-K (114/228 CTAs).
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

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": backends,
            "decode_tile_n": all_tiles,
            "wo_a_split_k": a16_splits if a16_ok else (1,),
            "wo_a_warps": (4, 8) if a16_ok else (4,),
            "wo_b_warps": wo_b_warp_choices if a16_ok else (4,),
            "wo_a_tile_n": wo_a_tile_choices,
            "wo_b_split_k": wo_b_split_choices,
            "wo_a_mxfp8_tile": tuple(dict.fromkeys(("", *wo_a_mxfp8_choices)))
            if a16_ok
            else wo_a_mxfp8_choices,
            "wo_b_mxfp8_tile": tuple(dict.fromkeys(("", *wo_b_mxfp8_choices)))
            if a16_ok
            else wo_b_mxfp8_choices,
        },
        predicates=(eligible,),
        efficiency_predicates=(prefer_a16, sm89_wo_occupancy),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.wo_projection",
    query_schema_version=23,
    config_schema_version=25,
    query_fields=frozenset(WoProjectionQuery.__dataclass_fields__),
    config_fields=frozenset(WoProjectionConfig.__dataclass_fields__),
    encode_query=lambda query: {
        name: getattr(query, name) for name in query.__dataclass_fields__
    },
    encode_config=asdict,
    decode_config=lambda payload: WoProjectionConfig(**dict(payload)),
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
            values=(1, -1, -2, -4),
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
    ),
    candidate_contract_version=13,
    parameters=_parameters,
    materialize=lambda query, device, choice: WoProjectionConfig(**dict(choice)),
)


__all__ = ["TUNING", "WoProjectionConfig", "WoProjectionQuery"]
