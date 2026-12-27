"""Tunable collective contract for an existing caller-owned RoCE communicator.

Declaration and host enumeration do not discover HCAs, connect a proxy, or
qualify remote topology. In particular, two local GPUs provide no evidence of
remote RoCE support. Peer hosts and HCA selection remain caller metadata.

The established ABI-15 proxy binds rail striping at connect time and does not
expose a per-op polling backoff control, so ``comm.roce`` advertises only the
runtime's established rail mode and ``poll_backoff_ns=0`` until the underlying
transport implements those knobs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from b12x.preparation import (
    AutotuneEffort,
    CollectiveBucket,
    CollectiveGrid,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort


SURFACES = (
    "AllReduce.all_reduce",
    "AllReduce.all_gather",
    "AllReduce.all_gather_varlen",
    "AllReduce.reduce_scatter",
    "AllReduce.gather_shards",
)

PACK_BYTES = 16
THREADS_CANDIDATES = (128, 256, 512)
RAIL_MODES = ("single_rail", "dual_stripe")
ALGORITHMS = ("oneshot", "twoshot")
POLL_BACKOFF_NS_CANDIDATES = (0,)

PAYLOAD_TOKEN_BUCKETS: tuple[tuple[int, int], ...] = (
    (1, 16),
    (17, 128),
    (129, 1024),
    (1025, 8192),
)


@dataclass(frozen=True, kw_only=True)
class RoceQuery:
    surface: str
    world_size: int
    rank: int
    topology: str
    peer_hosts: tuple[str, ...]
    hca_names: tuple[str, ...]
    # Tensor geometry, dtype, gather layout and communicator capacity/launch
    # settings are supplied verbatim; optional payload_bytes / token_count /
    # aligned in call and max_size / pipe_bytes / pipe_threshold /
    # link_speed_gbps / traffic_class in setup enrich eligibility, bucketing,
    # and cache isolation.
    call: FrozenMapping
    setup: FrozenMapping


@dataclass(frozen=True, kw_only=True)
class RoceConfig:
    """Selected launch, striping, algorithm, and poll-backoff settings for RoCE."""

    backend: str = "native"
    threads: int = 512
    rail_mode: str = "single_rail"
    algorithm: str = "oneshot"
    poll_backoff_ns: int = 0

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "RoceConfig":
        return cls(**dict(payload))


def _strict_optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer or None, got {value!r}")
    return value


def _hca_count(query: RoceQuery) -> int:
    raw = _strict_optional_int(query.setup.get("hca_count"), "hca_count")
    if raw is not None:
        return max(1, raw)
    return max(1, len(query.hca_names))


def _link_speed_gbps(query: RoceQuery) -> int | None:
    val = _strict_optional_int(query.setup.get("link_speed_gbps"), "link_speed_gbps")
    if val is not None and val <= 0:
        raise ValueError(f"link_speed_gbps must be positive or None, got {val!r}")
    return val


def _traffic_class(query: RoceQuery) -> int | None:
    val = _strict_optional_int(query.setup.get("traffic_class"), "traffic_class")
    if val is not None and not 0 <= val <= 255:
        raise ValueError(f"traffic_class must be in 0..255 or None, got {val!r}")
    return val


def _payload_bytes(query: RoceQuery) -> int | None:
    raw = _strict_optional_int(query.call.get("payload_bytes"), "payload_bytes")
    if raw is None:
        return None
    if raw <= 0:
        raise ValueError(f"payload_bytes must be positive or None, got {raw!r}")
    return raw


def _max_size(query: RoceQuery) -> int | None:
    raw = _strict_optional_int(query.setup.get("max_size"), "max_size")
    if raw is not None and raw < 0:
        raise ValueError(f"max_size must be non-negative or None, got {raw!r}")
    return raw


def _pipe_bytes(query: RoceQuery) -> int | None:
    raw = _strict_optional_int(query.setup.get("pipe_bytes"), "pipe_bytes")
    if raw is not None and raw < 0:
        raise ValueError(f"pipe_bytes must be non-negative or None, got {raw!r}")
    return raw


def _pipe_chunks(query: RoceQuery) -> int:
    raw = _strict_optional_int(query.setup.get("pipe_chunks", 0), "pipe_chunks")
    if raw is None or raw < 0:
        raise ValueError(f"pipe_chunks must be a non-negative integer, got {raw!r}")
    return raw


def _aligned(query: RoceQuery) -> bool:
    if "aligned" in query.call:
        return bool(query.call["aligned"])
    return bool(query.setup.get("aligned", True))


def _is_legal_thread_width(threads: int, query: RoceQuery) -> bool:
    min_threads = query.world_size * _hca_count(query)
    return 32 <= threads <= 1024 and threads % 32 == 0 and threads >= min_threads


def _allowed_threads(query: RoceQuery) -> tuple[int, ...]:
    candidates = set(t for t in THREADS_CANDIDATES if _is_legal_thread_width(t, query))
    setup_threads = _strict_optional_int(query.setup.get("threads"), "threads")
    if setup_threads is not None and _is_legal_thread_width(setup_threads, query):
        candidates.add(setup_threads)
    return tuple(sorted(candidates))


def _allowed_rails(query: RoceQuery) -> tuple[str, ...]:
    # ABI-15 fixes n_rail at connect time and waits for all rails per stripe;
    # exclude unimplemented per-op rail switching until the proxy supports it.
    if _hca_count(query) >= 2:
        return ("dual_stripe",)
    return ("single_rail",)


def _allowed_poll_backoffs(query: RoceQuery) -> tuple[int, ...]:
    del query
    # ABI-15 exposes no per-op poll-backoff control in the proxy or kernel.
    return POLL_BACKOFF_NS_CANDIDATES


def _allowed_algorithms(query: RoceQuery) -> tuple[str, ...]:
    if query.surface != "AllReduce.all_reduce":
        return ("oneshot",)
    pipe_chunks = _pipe_chunks(query)
    max_size = _max_size(query)
    pipe_bytes = _pipe_bytes(query)
    size_bytes = _payload_bytes(query)
    aligned = _aligned(query)
    if size_bytes is not None:
        if size_bytes % PACK_BYTES != 0:
            return ()
        oneshot_ok = max_size is None or size_bytes <= max_size
        twoshot_ok = (
            pipe_chunks > 0
            and aligned
            and (pipe_bytes is None or (pipe_bytes > 0 and size_bytes <= pipe_bytes))
        )
        return tuple(
            alg
            for alg, ok in (("oneshot", oneshot_ok), ("twoshot", twoshot_ok))
            if ok
        )
    if pipe_chunks > 0 and (pipe_bytes is None or pipe_bytes > 0):
        return ALGORITHMS
    return ("oneshot",)


def _validate_query(query: RoceQuery, _device) -> None:
    if not isinstance(query, RoceQuery):
        raise TypeError("query must be RoceQuery")
    if query.surface not in SURFACES:
        raise ValueError(f"unknown RoCE execution surface {query.surface!r}")
    if isinstance(query.world_size, bool) or query.world_size not in range(2, 17):
        raise ValueError("RoCE supports world sizes 2 through 16")
    if isinstance(query.rank, bool) or not 0 <= query.rank < query.world_size:
        raise ValueError("rank must belong to the caller's process group")
    if query.topology != "roce_rdma":
        raise ValueError("RoCE requires caller-established RDMA topology")
    if len(query.peer_hosts) != query.world_size or not all(
        isinstance(host, str) and host for host in query.peer_hosts
    ):
        raise ValueError("peer_hosts must identify every rank's host")
    # Validate optional metadata domains early so invalid values never enter cache keys.
    _link_speed_gbps(query)
    _traffic_class(query)
    _pipe_chunks(query)
    _max_size(query)
    _pipe_bytes(query)
    _payload_bytes(query)
    if not _allowed_threads(query):
        raise ValueError(
            f"no legal RoCE thread width for world_size={query.world_size} "
            f"and hca_count={_hca_count(query)}"
        )
    if not _allowed_algorithms(query):
        raise ValueError(
            f"no eligible RoCE algorithm for surface={query.surface!r}, "
            f"payload_bytes={_payload_bytes(query)}, max_size={_max_size(query)}, "
            f"pipe_bytes={_pipe_bytes(query)}, pipe_chunks={_pipe_chunks(query)}, "
            f"aligned={_aligned(query)}"
        )


def _validate_config(query: RoceQuery, config: RoceConfig, _device) -> None:
    if not isinstance(config, RoceConfig):
        raise TypeError("config must be RoceConfig")
    if config.backend != "native":
        raise ValueError(f"unsupported RoCE backend {config.backend!r}")
    allowed_threads = _allowed_threads(query)
    if (
        isinstance(config.threads, bool)
        or not isinstance(config.threads, int)
        or config.threads not in allowed_threads
    ):
        raise ValueError(
            f"threads must be one of {allowed_threads}, got {config.threads!r}"
        )
    allowed_rails = _allowed_rails(query)
    if config.rail_mode not in allowed_rails:
        raise ValueError(
            f"rail_mode {config.rail_mode!r} is ineligible for hca_count={_hca_count(query)} "
            f"(supported: {allowed_rails})"
        )
    allowed_algs = _allowed_algorithms(query)
    if config.algorithm not in allowed_algs:
        raise ValueError(
            f"algorithm {config.algorithm!r} is ineligible for surface={query.surface!r}, "
            f"payload_bytes={_payload_bytes(query)}, max_size={_max_size(query)}, "
            f"pipe_bytes={_pipe_bytes(query)}, pipe_chunks={_pipe_chunks(query)}"
        )
    allowed_backoffs = _allowed_poll_backoffs(query)
    if (
        isinstance(config.poll_backoff_ns, bool)
        or not isinstance(config.poll_backoff_ns, int)
        or config.poll_backoff_ns not in allowed_backoffs
    ):
        raise ValueError(
            f"poll_backoff_ns must be one of {allowed_backoffs}, "
            f"got {config.poll_backoff_ns!r}"
        )


def _default_config(query: RoceQuery, _device) -> RoceConfig:
    allowed_threads = _allowed_threads(query)
    if not allowed_threads:
        raise ValueError("no legal RoCE thread width available")
    setup_threads = _strict_optional_int(query.setup.get("threads"), "threads")
    if setup_threads is not None and setup_threads in allowed_threads:
        threads = setup_threads
    elif 512 in allowed_threads:
        threads = 512
    else:
        threads = allowed_threads[-1]
    rail_mode = _allowed_rails(query)[0]
    allowed_algs = _allowed_algorithms(query)
    if not allowed_algs:
        raise ValueError(
            f"no eligible RoCE algorithm for payload_bytes={_payload_bytes(query)}"
        )
    size_bytes = _payload_bytes(query)
    pipe_threshold = _strict_optional_int(
        query.setup.get("pipe_threshold"), "pipe_threshold"
    )
    if "oneshot" not in allowed_algs:
        algorithm = "twoshot"
    elif (
        "twoshot" in allowed_algs
        and size_bytes is not None
        and pipe_threshold is not None
        and size_bytes >= pipe_threshold
    ):
        algorithm = "twoshot"
    else:
        algorithm = "oneshot"
    return RoceConfig(
        backend="native",
        threads=threads,
        rail_mode=rail_mode,
        algorithm=algorithm,
        poll_backoff_ns=0,
    )


def _parameters(query: RoceQuery, device) -> ParameterSpace:
    effort = capture_autotune_effort()
    if effort is AutotuneEffort.OFF:
        default = _default_config(query, device)
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "backend": (default.backend,),
                "threads": (default.threads,),
                "rail_mode": (default.rail_mode,),
                "algorithm": (default.algorithm,),
                "poll_backoff_ns": (default.poll_backoff_ns,),
            },
            autotune_effort=effort,
        )
    allowed_threads = _allowed_threads(query)
    allowed_algs = _allowed_algorithms(query)
    if not allowed_threads:
        raise ValueError("no legal RoCE thread width available")
    if not allowed_algs:
        raise ValueError(
            f"no eligible RoCE algorithm for payload_bytes={_payload_bytes(query)}"
        )
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": ("native",),
            "threads": allowed_threads,
            "rail_mode": _allowed_rails(query),
            "algorithm": allowed_algs,
            "poll_backoff_ns": _allowed_poll_backoffs(query),
        },
        autotune_effort=effort,
    )


def _canonical_peers(query: RoceQuery) -> tuple[str, ...]:
    """Rank-ordered peer identities (rank-invariant across callers, order-sensitive)."""
    return tuple(str(host) for host in query.peer_hosts)


def _collective_signature(query: RoceQuery) -> dict[str, object]:
    dtypes = tuple(str(d) for d in query.call.get("dtypes", ()))
    return {
        "topology": query.topology,
        "world_size": query.world_size,
        "peer_hosts": _canonical_peers(query),
        "hca_count": _hca_count(query),
        "link_speed_gbps": _link_speed_gbps(query),
        "traffic_class": _traffic_class(query),
        "surface": query.surface,
        "dtypes": dtypes,
        "payload_bytes": _payload_bytes(query) or 0,
    }


def _token_bucket_bounds(tokens: int) -> tuple[int, int]:
    tokens = max(1, int(tokens))
    for low, high in PAYLOAD_TOKEN_BUCKETS:
        if low <= tokens <= high:
            return (low, high)
    upper = 1 << (tokens - 1).bit_length()
    return (upper // 2 + 1, upper)


def _collective_bucket(query: RoceQuery) -> CollectiveBucket | None:
    size_bytes = _payload_bytes(query)
    if size_bytes is None:
        return None
    raw_tokens = _strict_optional_int(query.call.get("token_count"), "token_count")
    if raw_tokens is not None and raw_tokens > 0:
        tokens = raw_tokens
        low, high = _token_bucket_bounds(tokens)
        bytes_per_token: int | None = max(1, -(-size_bytes // tokens))
        upper_bytes = max(size_bytes, high * bytes_per_token)
        band = (
            PAYLOAD_TOKEN_BUCKETS.index((low, high))
            if (low, high) in PAYLOAD_TOKEN_BUCKETS
            else len(PAYLOAD_TOKEN_BUCKETS)
        )
        token_band = [low, high]
    else:
        step = max(16, (1 << (size_bytes.bit_length() - 1)) // 16)
        bytes_per_token = None
        upper_bytes = -(-size_bytes // step) * step
        band = (size_bytes.bit_length() - 1) // 2
        token_band = [0, upper_bytes]
    return CollectiveBucket(
        identity={
            "version": 3,
            "topology": query.topology,
            "world_size": query.world_size,
            "peer_hosts": _canonical_peers(query),
            "hca_count": _hca_count(query),
            "link_speed_gbps": _link_speed_gbps(query),
            "traffic_class": _traffic_class(query),
            "surface": query.surface,
            "dtypes": tuple(str(d) for d in query.call.get("dtypes", ())),
            "max_size": _max_size(query),
            "pipe_bytes": _pipe_bytes(query),
            "pipe_chunks": _pipe_chunks(query),
            "aligned": _aligned(query),
            "bytes_per_token": bytes_per_token,
            "token_band": token_band,
        },
        size_bytes=size_bytes,
        limit=16,
        grid=CollectiveGrid(upper_bytes=upper_bytes, band=band),
    )


def _encode_query(query: RoceQuery) -> dict[str, object]:
    return {
        "surface": query.surface,
        "world_size": query.world_size,
        "rank": query.rank,
        "topology": query.topology,
        "peer_hosts": query.peer_hosts,
        "hca_names": query.hca_names,
        "call": query.call,
        "setup": query.setup,
    }


TUNING = TuningContract(
    component_id="comm.roce",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(RoceQuery.__dataclass_fields__),
    config_fields=frozenset(RoceConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=asdict,
    decode_config=RoceConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=("native",), binding=ParameterBinding.COMPILE),
        Knob(name="threads", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="rail_mode", values=None, binding=ParameterBinding.RUNTIME),
        Knob(name="algorithm", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="poll_backoff_ns", values=None, binding=ParameterBinding.RUNTIME),
    ),
    parameters=_parameters,
    collective_signature=_collective_signature,
    collective_bucket=_collective_bucket,
)


__all__ = [
    "ALGORITHMS",
    "PACK_BYTES",
    "PAYLOAD_TOKEN_BUCKETS",
    "POLL_BACKOFF_NS_CANDIDATES",
    "RAIL_MODES",
    "RoceConfig",
    "RoceQuery",
    "SURFACES",
    "THREADS_CANDIDATES",
    "TUNING",
]
