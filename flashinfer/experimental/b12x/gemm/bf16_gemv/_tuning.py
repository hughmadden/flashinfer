"""Startup selection for unquantized BF16 and FP32 projections."""

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import Knob, ParameterBinding, ParameterSpace, TuningContract
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)


@dataclass(frozen=True, kw_only=True)
class GemvQuery:
    source_dtype: str
    weight_dtype: str
    max_rows: int
    in_features: int
    out_features: int
    source_contiguous: bool
    source_aligned: bool
    weight_contiguous: bool
    weight_aligned: bool
    output_dtype: str = "bfloat16"
    output_contiguous: bool = True
    output_aligned: bool = True
    bias_dtype: str | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class GemvConfig:
    backend: str
    rows_per_tile: int = 8
    block_threads: int = 128
    split_k: int = 1


def validate_query(query):
    if not isinstance(query, GemvQuery):
        raise TypeError("projection query must be GemvQuery")
    if any(
        dtype not in ("bfloat16", "float32")
        for dtype in (
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
        )
    ) or query.bias_dtype not in (None, "bfloat16", "float32"):
        raise ValueError("unquantized projection requires BF16 or FP32 operands")
    if (
        not 0 < query.max_rows < 2**31
        or min(query.in_features, query.out_features) <= 0
    ):
        raise ValueError(
            "projection geometry must be positive and row capacity fit Int32"
        )
    for name in (
        "source_contiguous",
        "source_aligned",
        "weight_contiguous",
        "weight_aligned",
        "output_contiguous",
        "output_aligned",
    ):
        if type(getattr(query, name)) is not bool:
            raise TypeError(f"projection {name} must be a boolean")


def _mma_eligible(query):
    return query.source_dtype == query.weight_dtype == "bfloat16"


def _mma_preferred(query):
    return query.out_features >= 256 and query.in_features >= 16


def _tc_eligible(query):
    from ._tensor_core import TC_K_MULTIPLE, TC_MAX_ROWS

    return (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.output_dtype in ("bfloat16", "float32")
        and query.bias_dtype is None
        and query.max_rows <= TC_MAX_ROWS
        and query.in_features % TC_K_MULTIPLE == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
    )


def _torch_eligible(query):
    if query.source_dtype != "bfloat16" or query.weight_dtype != "bfloat16":
        return False
    if query.output_dtype == "bfloat16":
        return query.bias_dtype in (None, "bfloat16")
    import torch

    return (
        query.output_dtype == "float32"
        and query.bias_dtype is None
        and hasattr(torch.ops.aten.mm, "dtype_out")
    )


def _prefill_eligible(query):
    return (
        query.bias_dtype is None
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features % 64 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
        and query.output_aligned
    )


def _tc_default_split_k(query, device, tile_n: int = 16):
    from ._tensor_core import tc_chunk_k

    tile_n = int(tile_n)
    cands = _tc_split_k_candidates(query, tile_n=tile_n)
    n_blocks = (query.out_features + tile_n - 1) // tile_n
    chunks = query.in_features // tc_chunk_k(query.in_features)
    sms = 128 if device is None else device.sm_count
    sm89 = device is not None and device.compute_capability == (8, 9)
    weight_bytes = query.in_features * query.out_features * 2
    dram_floor = 96
    max_dram_ctas = int(2.5 * sms) if sm89 else 1024
    if sms >= 96 and weight_bytes >= (1 << 20):
        bounded = [
            sk
            for sk in cands
            if sk == 1
            or (
                n_blocks * sk <= max_dram_ctas
                and (not sm89 or sk < 8 or (chunks // sk) >= 8)
            )
        ] or list(cands)
        if any(n_blocks * sk >= dram_floor for sk in bounded):
            min_dram_ctas = dram_floor
        else:
            min_dram_ctas = 0
        elig = [sk for sk in bounded if n_blocks * sk >= min_dram_ctas] or bounded
    else:
        elig = list(cands)

    def _score(sk: int) -> float:
        ctas = n_blocks * sk
        waves = (ctas + sms - 1) // sms
        cps = chunks // sk
        split_pen = 0.0 if sk == 1 else (0.015 + 0.008 * (sk - 1))
        short_pen = 0.05 if cps < 4 else 0.0
        return waves / sk + split_pen + short_pen

    return min(elig, key=_score)


def default_config(query, device):
    if device is not None and device.compute_capability == (8, 9):
        if (
            query.source_dtype == query.weight_dtype == "bfloat16"
            and query.max_rows <= 4
            and query.out_features >= 384
            and query.source_contiguous
            and query.source_aligned
            and query.weight_contiguous
            and query.weight_aligned
        ):
            return GemvConfig(backend="simt", rows_per_tile=4, block_threads=128)
        if _tc_eligible(query) and query.max_rows <= 16:
            if query.out_features <= 1024:
                sk8 = _tc_default_split_k(query, device, tile_n=8)
                n_blocks8 = (query.out_features + 7) // 8
                if n_blocks8 * sk8 >= min(16, query.out_features):
                    return GemvConfig(backend="tc_n8", split_k=sk8)
            sk = _tc_default_split_k(query, device, tile_n=16)
            n_blocks = (query.out_features + 15) // 16
            if n_blocks * sk >= min(16, query.out_features):
                return GemvConfig(backend="tc", split_k=sk)
    if (
        device is not None
        and device.sm_count >= 128
        and _tc_eligible(query)
        and query.max_rows <= 16
        and query.out_features <= 4096
    ):
        n_blocks = (query.out_features + 15) // 16
        if n_blocks < device.sm_count // 2:
            tc_splits = _tc_split_k_candidates(query)
            if any(sk > 1 for sk in tc_splits):
                target_ctas = min(96, device.sm_count // 2)
                best_sk = next(
                    (sk for sk in tc_splits if n_blocks * sk >= target_ctas),
                    tc_splits[-1],
                )
                return GemvConfig(backend="tc", split_k=best_sk)
    if _torch_eligible(query) and query.max_rows > 8:
        return GemvConfig(backend="torch")
    n_tiles = (query.out_features + 63) // 64
    minimum_mma_rows = 24 if n_tiles >= 64 else ((64 + n_tiles - 1) // n_tiles) * 32
    if (
        _mma_eligible(query)
        and _mma_preferred(query)
        and query.max_rows >= minimum_mma_rows
    ):
        return GemvConfig(backend="mma")
    rows_per_tile = 8
    if (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features == 5120
        and query.out_features in (32, 384, 512)
        and query.max_rows <= 8
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
    ):
        rows_per_tile = 2 if query.out_features == 32 else 4
    return GemvConfig(backend="simt", rows_per_tile=rows_per_tile)


def _tc_split_k_candidates(query, tile_n: int = 16):
    from ._tensor_core import TC_SPLIT_K_VALUES, tc_chunk_k

    tile_n = int(tile_n)
    n_blocks = (query.out_features + tile_n - 1) // tile_n
    chunks = query.in_features // tc_chunk_k(query.in_features)
    cands = []
    if n_blocks >= 32:
        cands.append(1)
    min_ctas = 16 if n_blocks < 8 else 32
    if n_blocks < 256:
        for sk in TC_SPLIT_K_VALUES:
            if sk == 1:
                continue
            if chunks % sk == 0 and min_ctas <= n_blocks * sk <= 1024:
                cands.append(sk)
    if not cands:
        cands.append(1)
    return tuple(cands)


def _validate_query(query, device):
    validate_query(query)


def validate_config(query, config, device):
    from ._tensor_core import TC_SPLIT_K_VALUES, tc_chunk_k

    if not isinstance(config, GemvConfig):
        raise TypeError("projection config must be GemvConfig")
    if config.backend in ("simt", "simt_n2", "simt_n4", "mixed_vector"):
        if config.backend == "mixed_vector" and not (
            query.source_dtype == "bfloat16" and query.weight_dtype == "float32"
        ):
            raise ValueError(
                "mixed vector projection requires BF16 source and FP32 weights"
            )
        if config.backend in ("simt_n2", "simt_n4") and not (
            query.source_dtype == query.weight_dtype == "bfloat16"
            and query.in_features % 8 == 0
            and query.source_contiguous
            and query.source_aligned
            and query.weight_contiguous
            and query.weight_aligned
        ):
            raise ValueError(
                f"projection backend {config.backend!r} is ineligible for this query"
            )
        if type(config.rows_per_tile) is not int or config.rows_per_tile not in (
            1,
            2,
            4,
            8,
            16,
        ):
            raise ValueError("SIMT projection rows_per_tile must be 1, 2, 4, 8 or 16")
        if config.backend == "mixed_vector" and config.rows_per_tile == 16:
            raise ValueError("mixed_vector projection supports rows_per_tile up to 8")
        allowed_threads = (
            (128, 256)
            if config.backend == "mixed_vector"
            else (64, 128, 160, 256, 320)
        )
        if (
            type(config.block_threads) is not int
            or config.block_threads not in allowed_threads
        ):
            raise ValueError(
                f"SIMT projection block_threads must be in {allowed_threads}"
            )
        if config.split_k != 1:
            raise ValueError("split_k only configures tensor-core projection")
        return
    if config.backend in ("simt_streamk", "simt_streamk_n2", "simt_streamk_n4"):
        if not (
            query.source_dtype == query.weight_dtype == "bfloat16"
            and query.output_dtype in ("bfloat16", "float32")
            and query.max_rows <= 16
            and query.in_features % 256 == 0
            and query.source_contiguous
            and query.source_aligned
            and query.weight_contiguous
            and query.weight_aligned
            and query.output_contiguous
        ):
            raise ValueError(
                f"projection backend {config.backend!r} is ineligible for this query"
            )
        if (
            type(config.rows_per_tile) is not int
            or config.rows_per_tile not in (1, 2, 4, 8, 16)
            or config.rows_per_tile < query.max_rows
        ):
            raise ValueError(
                "SIMT Stream-K rows_per_tile must be in (1, 2, 4, 8, 16) and >= max_rows"
            )
        if type(config.block_threads) is not int or config.block_threads not in (
            64,
            128,
            256,
        ):
            raise ValueError("SIMT Stream-K block_threads must be 64, 128, or 256")
        if type(config.split_k) is not int or config.split_k not in (1, 2):
            raise ValueError(
                "SIMT Stream-K split_k (SM wave multiplier) must be 1 or 2"
            )
        return
    if config.rows_per_tile != 8:
        raise ValueError("rows_per_tile only configures SIMT projection")
    if config.block_threads != 128:
        raise ValueError("block_threads only configures SIMT projection")
    if config.backend in ("tc", "tc_n8"):
        if not _tc_eligible(query):
            raise ValueError(
                f"projection backend {config.backend!r} is ineligible for this query"
            )
        chunks = query.in_features // tc_chunk_k(query.in_features)
        if (
            type(config.split_k) is not int
            or config.split_k not in TC_SPLIT_K_VALUES
            or chunks % config.split_k != 0
        ):
            raise ValueError("invalid split_k for tensor-core projection")
        return
    if config.backend in ("tc_streamk", "tc_streamk_n16"):
        if not (_tc_eligible(query) and query.in_features % 64 == 0):
            raise ValueError(
                f"projection backend {config.backend!r} is ineligible for this query"
            )
        if type(config.split_k) is not int or config.split_k not in (1, 2):
            raise ValueError(
                f"{config.backend} split_k (SM wave multiplier) must be 1 or 2"
            )
        return
    if config.split_k != 1:
        raise ValueError("split_k only configures tensor-core projection")
    if config.backend == "mma" and _mma_eligible(query):
        return
    if config.backend == "torch" and _torch_eligible(query):
        return
    if config.backend == "prefill" and _prefill_eligible(query):
        return
    raise ValueError(
        f"projection backend {config.backend!r} is ineligible for this query"
    )


def _parameters(query, device):
    from ._tensor_core import sm89_w12d_gemv_enabled, tc_chunk_k

    sm89 = device is not None and device.compute_capability == (8, 9)
    w12d = sm89 and sm89_w12d_gemv_enabled()
    backends = ["simt"]
    sm89_simt_multi_ok = (
        sm89
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.max_rows <= 16
        and query.in_features % 8 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
    )
    if sm89_simt_multi_ok:
        backends.extend(("simt_n2", "simt_n4"))
    w12d_simt_streamk_ok = (
        w12d
        and sm89_simt_multi_ok
        and query.output_dtype in ("bfloat16", "float32")
        and query.output_contiguous
        and query.in_features % 256 == 0
        and query.out_features <= 2048
    )
    simt_streamk_splits = ()
    if w12d_simt_streamk_ok:
        backends.extend(("simt_streamk", "simt_streamk_n2", "simt_streamk_n4"))
        simt_streamk_splits = (1, 2)
    if query.source_dtype == "bfloat16" and query.weight_dtype == "float32":
        backends.append("mixed_vector")
    if _mma_eligible(query):
        backends.append("mma")
    tc_splits = (1,)
    tc_n8_splits = ()
    tc_streamk_splits = ()
    tc_streamk_n16_splits = ()
    if _tc_eligible(query):
        backends.append("tc")
        tc_splits = _tc_split_k_candidates(query, tile_n=16)
        if sm89 and query.out_features <= 2048:
            backends.append("tc_n8")
            tc_n8_splits = _tc_split_k_candidates(query, tile_n=8)
        if sm89 and query.in_features % 64 == 0 and query.out_features <= 1024:
            backends.append("tc_streamk")
            tc_streamk_splits = (1, 2)
        if w12d and query.in_features % 64 == 0 and query.out_features <= 2048:
            backends.append("tc_streamk_n16")
            tc_streamk_n16_splits = (1, 2)
    if _prefill_eligible(query):
        backends.append("prefill")
    if _torch_eligible(query):
        backends.append("torch")
    split_values = tuple(
        dict.fromkeys(
            (
                1,
                *tc_splits,
                *tc_n8_splits,
                *tc_streamk_splits,
                *tc_streamk_n16_splits,
                *simt_streamk_splits,
            )
        )
    )
    sm89_allow_rpt16 = (
        sm89
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.max_rows >= 9
    )
    rpt_values = (1, 2, 4, 8, 16) if sm89_allow_rpt16 else (1, 2, 4, 8)
    sm89_multi_rpt = (
        1
        if query.max_rows == 1
        else (
            2
            if query.max_rows <= 2
            else (4 if query.max_rows <= 4 else (8 if query.max_rows <= 8 else 16))
        )
    )
    num_vecs = query.in_features // 8
    sm89_exact_extra_threads = tuple(
        t for t in (160, 320) if num_vecs >= t and num_vecs % t == 0
    )
    simt_threads = (
        tuple(dict.fromkeys((64, 128, *sm89_exact_extra_threads, 256)))
        if sm89_simt_multi_ok
        else (128, 256)
    )

    def eligible(choice):
        if choice["backend"] == "simt":
            if choice["split_k"] != 1:
                return False
            if choice["block_threads"] in (160, 320):
                return (
                    sm89_simt_multi_ok
                    and choice["block_threads"] in sm89_exact_extra_threads
                    and choice["rows_per_tile"] == sm89_multi_rpt
                )
            return True
        if choice["backend"] in ("simt_n2", "simt_n4"):
            return (
                choice["split_k"] == 1
                and choice["rows_per_tile"] == sm89_multi_rpt
            )
        if choice["backend"] in ("simt_streamk", "simt_streamk_n2", "simt_streamk_n4"):
            if choice["rows_per_tile"] != sm89_multi_rpt:
                return False
            if choice["split_k"] == 1:
                return choice["block_threads"] in (128, 256)
            if choice["split_k"] == 2:
                return choice["block_threads"] == 128
            return False
        if choice["backend"] == "mixed_vector":
            return (
                choice["split_k"] == 1
                and choice["rows_per_tile"] != 16
                and choice["block_threads"] in (128, 256)
            )
        if choice["backend"] == "tc":
            return (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_splits
            )
        if choice["backend"] == "tc_n8":
            return (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_n8_splits
            )
        if choice["backend"] == "tc_streamk":
            return (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_streamk_splits
            )
        if choice["backend"] == "tc_streamk_n16":
            return (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_streamk_n16_splits
            )
        return (
            choice["rows_per_tile"] == 8
            and choice["block_threads"] == 128
            and choice["split_k"] == 1
        )

    n_blocks = (query.out_features + 15) // 16
    n_blocks8 = (query.out_features + 7) // 8
    chunks = (
        query.in_features // tc_chunk_k(query.in_features)
        if _tc_eligible(query)
        else 1
    )
    weight_bytes = query.in_features * query.out_features * 2
    sms = 0 if device is None else device.sm_count

    def _tc_dram_bounds(nb, splits):
        if not (device is not None and sms >= 96 and weight_bytes >= (1 << 20)):
            return 0, 1024, False
        max_ctas = int(2.5 * sms) if sm89 else 1024
        bounded = [
            sk
            for sk in splits
            if sk == 1
            or (nb * sk <= max_ctas and (not sm89 or sk < 8 or (chunks // sk) >= 8))
        ]
        enforce_upper = bool(bounded) and sm89
        pool = bounded or list(splits)
        if any(nb * sk >= 96 for sk in pool):
            min_ctas = 96
        else:
            min_ctas = 0
        return min_ctas, max_ctas, enforce_upper

    min_dram_ctas_16, max_dram_ctas_16, cap_sm89_16 = _tc_dram_bounds(
        n_blocks, tc_splits
    )
    min_dram_ctas_8, max_dram_ctas_8, cap_sm89_8 = _tc_dram_bounds(
        n_blocks8, tc_n8_splits
    )
    min_sm89_simt_rpt = (
        min(4, query.max_rows)
        if (
            sm89
            and query.source_dtype == query.weight_dtype == "bfloat16"
            and weight_bytes >= (1 << 20)
            and query.out_features >= 384
        )
        else 1
    )

    def _tc_split_ok(choice):
        b = choice["backend"]
        sk = choice["split_k"]
        if b == "tc":
            ctas = n_blocks * sk
            if min_dram_ctas_16 > 0 and ctas < min_dram_ctas_16:
                return False
            if cap_sm89_16 and sk > 1 and (
                ctas > max_dram_ctas_16 or (sk >= 8 and (chunks // sk) < 8)
            ):
                return False
            return True
        if b == "tc_n8":
            ctas = n_blocks8 * sk
            if min_dram_ctas_8 > 0 and ctas < min_dram_ctas_8:
                return False
            if cap_sm89_8 and sk > 1 and (
                ctas > max_dram_ctas_8 or (sk >= 8 and (chunks // sk) < 8)
            ):
                return False
            return True
        return True

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": tuple(backends),
            "rows_per_tile": rpt_values,
            "block_threads": simt_threads,
            "split_k": split_values,
        },
        predicates=(eligible,),
        # The prefill GEMM is raced only by the audit; it never came within 2%
        # of a winner on the shapes it was preferred for.  Likewise, for
        # small-M decode shapes (M <= 16, N <= 4096) where single-launch
        # TC-GEMV is eligible, hot-L2 benchmarking over-favors cuBLASLt
        # two-kernel split-K which is slower in cold DRAM across 93 layers.
        # At M >= 17 cuBLASLt TMA beats TC-GEMV even in cold DRAM.
        # Similarly, on >=96-SM GPUs (including 114-SM RTX 4090 D), DRAM-bound
        # weights (>=1 MiB) need at least 96 CTAs to hide DRAM latency without
        # hot-L2 over-splitting into 3+ waves / 16-way split-K reduction.
        efficiency_predicates=(
            lambda choice: (
                (choice["backend"] != "mma" or _mma_preferred(query))
                and choice["backend"] != "prefill"
                and not (
                    choice["backend"] == "torch"
                    and _tc_eligible(query)
                    and query.max_rows <= 16
                    and query.out_features <= 4096
                )
                and _tc_split_ok(choice)
                and not (
                    choice["backend"] == "simt"
                    and choice["rows_per_tile"] < min_sm89_simt_rpt
                )
            ),
        ),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bf16_gemv",
    query_schema_version=23,
    config_schema_version=25,
    query_fields=frozenset(field.name for field in fields(GemvQuery)),
    config_fields=frozenset(field.name for field in fields(GemvConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: GemvConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="backend", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="rows_per_tile",
            values=(1, 2, 4, 8, 16),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="block_threads",
            values=(64, 128, 160, 256, 320),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="split_k",
            values=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 28, 56),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=25,
    parameters=_parameters,
    materialize=lambda query, device, choice: GemvConfig(**dict(choice)),
)
