"""Host launch contract for Trellis linear."""

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import Knob, ParameterBinding, ParameterSpace, TuningContract
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort
from b12x.moe._shared.kernels.w4a16.kernel.launch_geometry import (
    _reduction_shared_bytes,
    _trellis256_dense_launch_geometry,
    _w4a16_num_regs,
    packed_gemm_scratch_elements,
    w4a16_workspace_elements,
)


_POST_MODES = ("flat", "split", "swiglu_pre")


@dataclass(frozen=True, kw_only=True)
class TrellisQuery:
    max_rows: int
    in_features: int
    out_features: int
    input_dtype: str
    compute_dtype: str
    output_dtype: str
    codebook: str
    bits: int
    weight_layout: str = "native"
    pair_kind: str | None = None
    rate_axis: str | None = None
    output_mode: str = "functional"
    c_tmp_mode: str = "internal"
    transform_mode: str = "extension"
    gemm_output_provided: bool = False
    input_f16_provided: bool = False
    rotated_f16_provided: bool = False
    rotated_compute_provided: bool = False
    gemm_output_f16_provided: bool = False
    output_f16_provided: bool = False
    multi_a_n_bounds: tuple[int, ...] = ()
    skip_input_hadamard: bool = False
    post_mode: str = "flat"
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        bounds = self.multi_a_n_bounds
        if isinstance(bounds, (list, tuple)):
            if any(type(v) is not int for v in bounds):
                raise TypeError("multi_a_n_bounds must contain only integers")
            object.__setattr__(self, "multi_a_n_bounds", tuple(bounds))
        else:
            raise TypeError("multi_a_n_bounds must be a tuple of integers")


@dataclass(frozen=True, kw_only=True)
class TrellisConfig:
    backend: str
    block_rows: int
    tile_k: int
    tile_n: int

    @classmethod
    def from_config(cls, payload):
        return cls(**dict(payload))


def _tile_n_divides_bounds(query: TrellisQuery, tile_n: int) -> bool:
    return all(bound % tile_n == 0 for bound in query.multi_a_n_bounds)


def validate_query(query):
    if (
        query.max_rows <= 0
        or min(query.in_features, query.out_features) <= 0
        or query.in_features % 128
        or query.out_features % 128
        or query.input_dtype not in ("float16", "bfloat16")
        or query.compute_dtype not in ("float16", "bfloat16")
        or query.output_dtype not in ("float16", "bfloat16")
        or query.output_mode not in ("functional", "provided")
        or query.c_tmp_mode not in ("internal", "provided")
        or query.transform_mode not in ("extension", "supplied")
        or query.post_mode not in _POST_MODES
        or type(query.skip_input_hadamard) is not bool
        or any(
            type(value) is not bool
            for value in (
                query.gemm_output_provided,
                query.input_f16_provided,
                query.rotated_f16_provided,
                query.rotated_compute_provided,
                query.gemm_output_f16_provided,
                query.output_f16_provided,
            )
        )
        or query.weight_layout not in ("native", "p24_k", "p24_n", "p33_k", "p33_n")
    ):
        raise ValueError(
            "Trellis plan requires positive BF16/FP16 rows, matching output dtype, "
            "128-aligned N/K, and supported output/workspace/transform semantics"
        )
    if query.skip_input_hadamard:
        if query.input_dtype != query.compute_dtype:
            raise ValueError(
                "skip_input_hadamard requires input_dtype to match compute_dtype"
            )
        if query.rotated_compute_provided:
            raise ValueError(
                "skip_input_hadamard=True cannot be combined with rotated_compute_provided=True"
            )
        if query.multi_a_n_bounds:
            raise ValueError(
                "skip_input_hadamard cannot be combined with multi_a_n_bounds"
            )
        if query.post_mode != "flat":
            raise ValueError(
                "skip_input_hadamard requires post_mode='flat'"
            )
    elif query.post_mode != "swiglu_pre" and query.output_dtype != query.input_dtype:
        raise ValueError(
            "Trellis plan requires output_dtype to match input_dtype unless "
            "skip_input_hadamard=True or post_mode='swiglu_pre'"
        )
    if query.multi_a_n_bounds:
        if query.weight_layout != "native":
            raise ValueError(
                "multi_a_n_bounds requires weight_layout='native'"
            )
        if len(query.multi_a_n_bounds) not in (1, 2):
            raise ValueError(
                "multi_a_n_bounds supports 2 or 3 slices (1 or 2 boundaries), "
                f"got {query.multi_a_n_bounds}"
            )
        prev_bound = 0
        for bound in query.multi_a_n_bounds:
            if bound <= prev_bound or bound >= query.out_features:
                raise ValueError(
                    "multi_a_n_bounds must be strictly increasing with "
                    f"0 < b < out_features ({query.out_features}), "
                    f"got {query.multi_a_n_bounds}"
                )
            if bound % 128 != 0:
                raise ValueError(
                    "multi_a_n_bounds entries must be multiples of 128, "
                    f"got {query.multi_a_n_bounds}"
                )
            prev_bound = bound
    if query.post_mode == "split":
        if not query.multi_a_n_bounds:
            raise ValueError(
                "post_mode='split' requires non-empty multi_a_n_bounds"
            )
    elif query.post_mode == "swiglu_pre":
        if query.weight_layout != "native":
            raise ValueError(
                "post_mode='swiglu_pre' requires weight_layout='native'"
            )
        if query.out_features % 256 != 0:
            raise ValueError(
                "post_mode='swiglu_pre' requires out_features = 2 * I with I "
                f"divisible by 128, got out_features={query.out_features}"
            )
        if query.multi_a_n_bounds not in ((), (query.out_features // 2,)):
            raise ValueError(
                "post_mode='swiglu_pre' requires multi_a_n_bounds to be () or "
                f"({query.out_features // 2},), got {query.multi_a_n_bounds}"
            )
    from b12x.moe._shared.trellis_codebooks import (
        normalize_codebook,
        validate_codebook_bits,
    )

    if normalize_codebook(query.codebook) != query.codebook or query.bits not in (
        2,
        3,
        4,
        5,
        6,
    ):
        raise ValueError(
            "Trellis queries require a canonical codebook and supported native rate"
        )
    validate_codebook_bits(query.codebook, query.bits)
    if query.weight_layout == "native":
        if query.pair_kind is not None or query.rate_axis is not None:
            raise ValueError("native Trellis layout cannot carry pair metadata")
        return
    pair_kind, rate_axis = query.weight_layout.split("_")
    if query.pair_kind != pair_kind.upper() or query.rate_axis != rate_axis:
        raise ValueError("Trellis pair layout and explicit pair/rate metadata differ")
    size = query.in_features if rate_axis == "k" else query.out_features
    if (
        query.bits != 3
        or size != 256
        or query.codebook not in ("mcg", "mul1", "lut_e4m3")
    ):
        raise ValueError(
            "compact Trellis pairs require three stored bits per weight, a 256-channel "
            "rate axis, and the mcg, mul1, or lut_e4m3 codebook"
        )


def _shared_memory_bytes(query, config):
    """Size the native dense allocation used by W4A16GemmKernel."""
    stages = 4
    rows = ((config.block_rows + 15) // 16) * 16
    bits = 4 if query.rate_axis == "k" else query.bits
    weights = stages * config.tile_k * config.tile_n * bits // 8
    reduction = rows * (2 * config.tile_n + 16)
    bias = config.tile_n * 2
    weight_reduction = max(max(weights, reduction), min(weights, reduction) + bias)
    scales = stages * (config.tile_k // 32) * config.tile_n
    activations = stages * rows * config.tile_k * 2
    metadata = config.block_rows * 16
    return max(
        metadata + weight_reduction + scales + activations,
        metadata
        + _reduction_shared_bytes(config.tile_n, config.tile_k, config.block_rows == 8),
    )


def validate_config(query, config, device):
    if (
        not isinstance(config, TrellisConfig)
        or config.backend != "cutedsl"
        or config.block_rows not in (8, 16, 32, 48, 64)
        or config.tile_k not in (64, 128)
        or config.tile_n not in (64, 128, 256)
    ):
        raise ValueError("invalid native Trellis launch decision")
    if query.weight_layout.endswith("_n") and config.tile_n != 256:
        raise ValueError("N-axis Trellis pairs require a complete 256-column tile")
    threads = config.tile_n * config.tile_k // 64
    if threads not in (128, 256):
        raise ValueError("Trellis requires 128 or 256 CTA threads")
    if (
        query.out_features % config.tile_n
        or query.in_features % config.tile_k
        or not _tile_n_divides_bounds(query, config.tile_n)
        or _shared_memory_bytes(query, config) > 101_376 - 512
    ):
        raise ValueError("native Trellis tile exceeds shape or shared-memory limits")
    _w4a16_num_regs(
        cta_threads=threads,
        cta_m_blocks=(config.block_rows + 15) // 16,
        cta_n_blocks=config.tile_n // 16,
        cta_k_blocks=config.tile_k // 16,
        uses_m_block_8=config.block_rows == 8,
        weight_layout="trellis_t256",
    )


def _better_wave_utilization(tasks_a: int, tasks_b: int, sms: int) -> bool:
    """Return whether tasks_a fills SM waves strictly better than tasks_b."""
    waves_a = (tasks_a + sms - 1) // sms
    waves_b = (tasks_b + sms - 1) // sms
    return tasks_a * waves_b > tasks_b * waves_a


def _first_valid_trellis_config(
    query: TrellisQuery,
    device,
    block_rows: int,
    tile_candidates: tuple[tuple[int, int], ...],
) -> TrellisConfig | None:
    for tile_k, tile_n in tile_candidates:
        if query.out_features % tile_n != 0 or query.in_features % tile_k != 0:
            continue
        candidate = TrellisConfig(
            backend="cutedsl",
            block_rows=block_rows,
            tile_k=tile_k,
            tile_n=tile_n,
        )
        try:
            validate_config(query, candidate, device)
        except ValueError:
            continue
        return candidate
    return None


_SM121_OPT_IN_SHARED_BYTES = 101_376


def _sm121_prefill_default(
    query: TrellisQuery, device, sms: int
) -> TrellisConfig | None:
    """Select an SM121 launch tile when max_rows > 128 underfills or over-spills.

    When the M64 base tile launches fewer than ``sms`` CTAs, narrow projections
    leave SMs idle; picking the legal config with the largest single-wave CTA
    count (breaking ties toward larger block_rows, tile_n, then tile_k) fills
    the wave without spilling. When M64/N256 lands in the 3-wave spill window
    handled by the generic launch heuristic, stay on M64/N256 if shrinking
    block_rows to 48 would push the grid past 3 waves into 4 waves.
    """
    base_tile_n = (
        256
        if (
            (query.out_features % 256 == 0 and _tile_n_divides_bounds(query, 256))
            or query.weight_layout.endswith("_n")
        )
        else 128
    )
    base_tasks = ((query.max_rows + 63) // 64) * (query.out_features // base_tile_n)
    if base_tasks < sms:
        prefill_tiles = (
            ((64, 256),)
            if query.weight_layout.endswith("_n")
            else ((64, 256), (128, 128), (64, 128), (128, 64))
        )
        best: tuple[tuple[int, int, int, int], TrellisConfig] | None = None
        for rows in (64, 48, 32, 16):
            m_blocks = (query.max_rows + rows - 1) // rows
            for tile_k, tile_n in prefill_tiles:
                if query.out_features % tile_n != 0 or query.in_features % tile_k != 0:
                    continue
                tasks = m_blocks * (query.out_features // tile_n)
                if tasks <= base_tasks or tasks > sms:
                    continue
                candidate = TrellisConfig(
                    backend="cutedsl",
                    block_rows=rows,
                    tile_k=tile_k,
                    tile_n=tile_n,
                )
                try:
                    validate_config(query, candidate, device)
                except ValueError:
                    continue
                key = (tasks, rows, tile_n, tile_k)
                if best is None or key > best[0]:
                    best = (key, candidate)
        if best is not None:
            return best[1]
    if (
        query.out_features % 256 == 0
        and _tile_n_divides_bounds(query, 256)
        and 2 * sms < base_tasks <= 2 * sms + max(16, sms // 10)
        and ((query.max_rows + 47) // 48) * (query.out_features // 256) > 3 * sms
    ):
        return _first_valid_trellis_config(query, device, 64, ((64, 256),))
    return None


def _sm121_wave_filling_default(query: TrellisQuery, device) -> TrellisConfig | None:
    """Select a wave-filling launch tile for SM121 (48-SM GB10).

    For prefill (max_rows > 128), fill single-wave SM underfill and prevent
    3-wave spills from overflowing into 4 waves. For decode and mid-batch
    (max_rows <= 128), first pick the smallest legal block_rows covering
    max_rows (up to 64) and the narrowest legal (tile_k, tile_n) whose CTA grid
    fits within one SM wave. When the projection spans multiple SM121 waves,
    keep a tight row tile (16/32/48/64 for M <= 64, 48 for 65 <= M <= 96, and
    48 with M48/K64/N128 when two CTAs fit per SM within two resident waves at
    97 <= M <= 128, otherwise 64) and narrow tile_n only when doing so strictly
    improves SM wave utilization.
    """
    sm_count = getattr(device, "sm_count", None)
    if (
        getattr(device, "compute_capability", None) != (12, 1)
        or not isinstance(sm_count, int)
        or isinstance(sm_count, bool)
        or sm_count <= 0
    ):
        return None
    sms = sm_count
    if query.max_rows > 128:
        return _sm121_prefill_default(query, device, sms)

    block_rows = next(
        (rows for rows in (8, 16, 32, 48, 64) if query.max_rows <= rows),
        64,
    )
    m_tiles = (query.max_rows + block_rows - 1) // block_rows
    tile_candidates = (
        ((64, 256),)
        if query.weight_layout.endswith("_n")
        else ((128, 64), (64, 128), (64, 256))
    )
    single_wave_tiles = tuple(
        (tile_k, tile_n)
        for tile_k, tile_n in tile_candidates
        if query.out_features % tile_n == 0
        and query.in_features % tile_k == 0
        and m_tiles * (query.out_features // tile_n) <= sms
    )
    single_wave = _first_valid_trellis_config(
        query, device, block_rows, single_wave_tiles
    )
    if single_wave is not None:
        return single_wave

    # Multi-wave projections: native m16n8k16 (block_rows >= 16) outperforms
    # uses_m_block_8 once all SMs are saturated, and two M48 tiles cover 65..96
    # rows with 25% fewer MMA rows than two M64 tiles.
    if query.max_rows <= 64:
        wide_block_rows = next(
            rows for rows in (16, 32, 48, 64) if query.max_rows <= rows
        )
        wide_m_tiles = 1
    elif query.max_rows <= 96:
        wide_block_rows = 48
        wide_m_tiles = 2
    else:
        wide_block_rows = 64
        wide_m_tiles = 2

    # Paired N-axis layouts require out_features == 256 and already return via
    # the single-wave path above, so only unrestricted tile_n layouts reach here.
    prefer_n128 = (
        query.out_features % 256 != 0
        or not _tile_n_divides_bounds(query, 256)
        or _better_wave_utilization(
            wide_m_tiles * (query.out_features // 128),
            wide_m_tiles * (query.out_features // 256),
            sms,
        )
    )
    if prefer_n128:
        # At 97..128 rows on narrow-to-medium N (3 * (N // 128) <= 4 * sms,
        # i.e. N <= 8192 on 48-SM GB10), M48/K64/N128 runs 2 CTAs/SM whenever
        # its shared memory fits twice per SM (bits <= 5), fitting in <= 2
        # resident waves and avoiding the 1-CTA/SM occupancy limit of M64/K64/N128.
        if query.max_rows > 96 and 3 * (query.out_features // 128) <= 4 * sms:
            m48_n128 = TrellisConfig(
                backend="cutedsl", block_rows=48, tile_k=64, tile_n=128
            )
            if _shared_memory_bytes(query, m48_n128) * 2 <= _SM121_OPT_IN_SHARED_BYTES:
                cfg = _first_valid_trellis_config(query, device, 48, ((64, 128),))
                if cfg is not None:
                    return cfg
        # For N <= sms * 256 (<= 2 * sms N128 tiles), block_rows in (16, 32, 48)
        # run 2-3 CTAs/SM on (64, 128) so one resident wave already covers the
        # projection; only block_rows == 64 (1 CTA/SM) gains from narrowing to
        # (128, 64).
        allow_n64_rows = (
            wide_block_rows >= 32
            if query.out_features > sms * 256
            else wide_block_rows == 64
        )
        prefer_n64 = (
            wide_m_tiles == 1
            and allow_n64_rows
            and _better_wave_utilization(
                query.out_features // 64,
                query.out_features // 128,
                sms,
            )
        )
        wide_tiles: tuple[tuple[int, int], ...] = (
            ((128, 64), (64, 128), (64, 256)) if prefer_n64 else ((64, 128), (64, 256))
        )
    else:
        wide_tiles = ((64, 256), (64, 128))
    return _first_valid_trellis_config(query, device, wide_block_rows, wide_tiles)


def _sm120_decode_default(query: TrellisQuery, device) -> TrellisConfig | None:
    """Select the SM120 (188-SM) decode launch tile.

    SM120 decode is weight-bandwidth bound. Use the smallest legal row tile
    covering ``max_rows`` (never M8, so Stream-K uses the native M16 row path)
    and narrow N tiles to expose enough mn-tiles across the full SM grid before
    splitting K. Wide prefill keeps the high-throughput generic geometry.
    """
    sm_count = getattr(device, "sm_count", None)
    if (
        getattr(device, "compute_capability", None) != (12, 0)
        or not isinstance(sm_count, int)
        or isinstance(sm_count, bool)
        or sm_count <= 0
    ):
        return None
    if (
        query.weight_layout != "native"
        or query.pair_kind is not None
        or query.rate_axis is not None
        or query.max_rows > 64
    ):
        return None
    block_rows = next(
        rows for rows in (16, 32, 48, 64) if query.max_rows <= rows
    )
    sms = sm_count
    out_features = query.out_features
    if out_features % 64 == 0 and out_features // 64 <= 2 * sms:
        tile_candidates: tuple[tuple[int, int], ...] = (
            (128, 64),
            (64, 128),
            (64, 256),
        )
    elif out_features % 128 == 0 and out_features // 128 <= 2 * sms:
        tile_candidates = ((64, 128), (64, 256), (128, 64))
    else:
        tile_candidates = ((64, 256), (64, 128), (128, 64))
    return _first_valid_trellis_config(
        query, device, block_rows, tile_candidates
    )


def _sm120_midrow_streamk_geometry(
    query: TrellisQuery, config, sm_count: int
) -> tuple[int, int, int, int] | None:
    """Return the expanding SM120 mid-row Stream-K geometry, if eligible.

    The dedicated mid-row candidate covers native unpaired queries with
    ``64 < max_rows <= 256`` using ``block_rows=64`` (route blocks 2..4),
    ``tile_k=128`` and ``tile_n in {64, 128}``. Stream-K splits K only when
    the candidate's whole-tile grid underfills the device, the K axis has
    more than one tile, and both lock and c_tmp capacity cover every
    ``global_mn_tiles`` slot. Otherwise the historical whole-tile schedule
    remains in force.
    """
    if (
        not isinstance(sm_count, int)
        or isinstance(sm_count, bool)
        or sm_count <= 0
        or not (64 < query.max_rows <= 256)
        or query.weight_layout != "native"
        or query.pair_kind is not None
        or query.rate_axis is not None
    ):
        return None
    if (
        int(config.block_rows) != 64
        or int(config.tile_k) != 128
        or int(config.tile_n) not in (64, 128)
    ):
        return None
    if (
        query.out_features % int(config.tile_n) != 0
        or query.in_features % int(config.tile_k) != 0
    ):
        return None
    route_blocks = (query.max_rows + config.block_rows - 1) // config.block_rows
    if route_blocks not in (2, 3, 4):
        return None
    n_tiles = query.out_features // int(config.tile_n)
    k_tiles = query.in_features // int(config.tile_k)
    global_mn_tiles = route_blocks * n_tiles
    if k_tiles <= 1 or global_mn_tiles >= sm_count:
        return None
    required_scratch = global_mn_tiles * int(config.block_rows) * int(config.tile_n)
    c_tmp_elements = _c_tmp_elements(query, config, sm_count)
    if c_tmp_elements < required_scratch:
        return None
    lock_capacity = w4a16_workspace_elements(
        sm_count,
        max_blocks_per_sm=4,
        min_elements=query.out_features // 16,
    )
    if lock_capacity <= global_mn_tiles:
        return None
    return route_blocks, n_tiles, k_tiles, global_mn_tiles


def _sm120_underfill_streamk_default(
    query: TrellisQuery, device
) -> TrellisConfig | None:
    """Select an SM120 mid-row tile only when its whole-tile grid underfills.

    ``64 < max_rows <= 256`` otherwise drops back to whole-tile scheduling
    with only a handful of CTAs on a 188-SM GPU. Try the narrow N64 tile
    first (it exposes the most mn-tiles and is legal for every rate), then
    N128 (legal at lower bitrates where its larger shared-memory footprint
    fits). Return ``None`` when neither candidate expands Stream-K or when
    the shape is outside the mid-row native/unpaired contract.
    """
    sm_count = getattr(device, "sm_count", None)
    if (
        getattr(device, "compute_capability", None) != (12, 0)
        or not isinstance(sm_count, int)
        or isinstance(sm_count, bool)
        or sm_count <= 0
        or not (64 < query.max_rows <= 256)
        or query.weight_layout != "native"
        or query.pair_kind is not None
        or query.rate_axis is not None
    ):
        return None
    if query.in_features % 128 != 0 or query.out_features % 128 != 0:
        return None
    for tile_n in (64, 128):
        if query.out_features % tile_n != 0:
            continue
        candidate = TrellisConfig(
            backend="cutedsl",
            block_rows=64,
            tile_k=128,
            tile_n=tile_n,
        )
        try:
            validate_config(query, candidate, device)
        except ValueError:
            continue
        if (
            _sm120_midrow_streamk_geometry(query, candidate, sm_count)
            is not None
        ):
            return candidate
    return None


def _sm120_streamk_schedule(
    query: TrellisQuery,
    config,
    compute_capability,
    sm_count: int = 188,
) -> bool:
    """Whether dense Trellis compiles an unpaird SM120 Stream-K schedule.

    Decode (``max_rows <= 64``) keeps its existing M16+ Stream-K contract.
    Mid-row queries (``64 < max_rows <= 256``) enable the split-K schedule
    only for the dedicated underfilled-grid N64/N128 candidate, and only when
    the candidate's whole-tile grid underfills ``sm_count`` with adequate
    lock and c_tmp capacity. Pair-rate layouts, M8 configs, SM121 and prefill
    retain their existing schedule exactly.
    """
    if (
        compute_capability is None
        or tuple(compute_capability) != (12, 0)
        or query.weight_layout != "native"
        or query.pair_kind is not None
        or query.rate_axis is not None
    ):
        return False
    if query.max_rows <= 64:
        return int(config.block_rows) >= 16
    if query.max_rows > 256:
        return False
    return (
        _sm120_midrow_streamk_geometry(query, config, sm_count) is not None
    )


def _c_tmp_elements(query: TrellisQuery, config: TrellisConfig, sm_count: int) -> int:
    route_slots = (
        (query.max_rows + config.block_rows - 1) // config.block_rows
    ) * config.block_rows
    return packed_gemm_scratch_elements(
        size_n=query.out_features,
        route_slots=route_slots,
        moe_block_size=config.block_rows,
        sms=sm_count,
    )


def default_config(query, device):
    if device is None:
        raise ValueError("Trellis launch selection requires the device SM count")
    sm121_default = _sm121_wave_filling_default(query, device)
    if sm121_default is not None:
        return sm121_default
    sm120_default = _sm120_decode_default(query, device)
    if sm120_default is not None:
        return sm120_default
    sm120_underfill = _sm120_underfill_streamk_default(query, device)
    if sm120_underfill is not None:
        return sm120_underfill
    block_rows, (tile_k, tile_n) = _trellis256_dense_launch_geometry(
        size_m=query.max_rows,
        size_k=query.in_features,
        size_n=query.out_features,
        sms=device.sm_count,
    )
    if query.rate_axis == "n":
        tile_n = 256
    candidate = TrellisConfig(
        backend="cutedsl", block_rows=block_rows, tile_k=tile_k, tile_n=tile_n
    )
    if query.multi_a_n_bounds and not _tile_n_divides_bounds(query, tile_n):
        fallback = _first_valid_trellis_config(
            query,
            device,
            block_rows,
            ((64, 128), (128, 64), (128, 128)),
        )
        if fallback is not None:
            return fallback
    return candidate


def _validate_query(query, device) -> None:
    if not isinstance(query, TrellisQuery):
        raise TypeError("query must be TrellisQuery")
    validate_query(query)


def launch_options(query, config):
    return {
        "_moe_block_size": config.block_rows,
        "_force_tile_config": (config.tile_k, config.tile_n),
    }


def _tuning_parameters(query, device):
    # These axes are the native override domain; validate_config checks the
    # interdependent CTA-thread, register, shared-memory and packed-layout constraints.
    base_tile_ns = (256,) if query.weight_layout.endswith("_n") else (64, 128, 256)
    legal_tile_ns = (
        tuple(tn for tn in base_tile_ns if _tile_n_divides_bounds(query, tn))
        if query.multi_a_n_bounds
        else base_tile_ns
    )
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "tile_n": legal_tile_ns,
        },
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.trellis_linear",
    query_schema_version=24,
    config_schema_version=22,
    semantic_version=1,
    query_fields=frozenset(field.name for field in fields(TrellisQuery)),
    config_fields=frozenset(field.name for field in fields(TrellisConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=TrellisConfig.from_config,
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    candidate_contract_version=5,
    knobs=(
        Knob(name="backend", values=("cutedsl",), binding=ParameterBinding.COMPILE),
        Knob(
            name="block_rows",
            values=(8, 16, 32, 48, 64),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="tile_k", values=(64, 128), binding=ParameterBinding.COMPILE),
        Knob(name="tile_n", values=(64, 128, 256), binding=ParameterBinding.COMPILE),
    ),
    parameters=_tuning_parameters,
)
