"""Tunable collective contract for hub-and-spoke RoCE transport.

Covers asymmetric coordinator-to-compute-peer dispatch/combine exchanges without
assuming symmetric all-to-all QPs or peer-to-peer collective links. Declaration
and validation never discover HCAs, open sockets, or connect a proxy.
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


HUB_SPOKE_SURFACES = (
    "HubSpokeTransport.dispatch",
    "HubSpokeTransport.combine",
)

COPY_THREADS_CANDIDATES = (128, 256, 512)
COPY_BLOCKS_CANDIDATES = (1, 2, 4, 8, 16, 32, 64, 128)
RAIL_MODES = ("single_rail", "dual_stripe")
POLL_BACKOFF_NS_CANDIDATES = (0, 32, 64, 128)
TRANSFER_PATHS = ("sm_copy",)
WIRE_DTYPES = ("bf16", "fp8")

# Coarse token-regime intervals matching decode, verify, short prefill, and bulk prefill.
PAYLOAD_TOKEN_BUCKETS: tuple[tuple[int, int], ...] = (
    (1, 16),
    (17, 128),
    (129, 1024),
    (1025, 8192),
)


@dataclass(frozen=True, kw_only=True)
class RoceHubSpokeQuery:
    """Topology, link, and payload metadata for one hub-and-spoke exchange."""

    surface: str
    world_size: int
    rank: int
    topology: str
    peer_identities: tuple[str, ...]
    hca_count: int
    link_speed_gbps: int
    traffic_class: int
    payload_bytes: int
    token_count: int
    call: FrozenMapping
    setup: FrozenMapping


@dataclass(frozen=True, kw_only=True)
class RoceHubSpokeConfig:
    """Selected launch and striping parameters for a hub-and-spoke exchange."""

    backend: str = "native"
    copy_threads: int = 256
    copy_blocks: int = 8
    rail_mode: str = "single_rail"
    poll_backoff_ns: int = 0
    transfer_path: str = "sm_copy"
    wire_dtype: str = "bf16"

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "RoceHubSpokeConfig":
        return cls(**dict(payload))


def _token_bucket_bounds(token_count: int) -> tuple[int, int]:
    tokens = max(1, int(token_count))
    for low, high in PAYLOAD_TOKEN_BUCKETS:
        if low <= tokens <= high:
            return (low, high)
    # Above 8192 tokens, bucket in power-of-two upper intervals.
    upper = 1 << (tokens - 1).bit_length()
    return (upper // 2 + 1, upper)


def _validate_query(query: RoceHubSpokeQuery, _device) -> None:
    if not isinstance(query, RoceHubSpokeQuery):
        raise TypeError("query must be RoceHubSpokeQuery")
    if query.surface not in HUB_SPOKE_SURFACES:
        raise ValueError(f"unknown hub-and-spoke RoCE surface {query.surface!r}")
    if type(query.world_size) is not int or query.world_size not in range(2, 17):
        raise ValueError("hub-and-spoke RoCE supports world sizes 2 through 16")
    if type(query.rank) is not int or not 0 <= query.rank < query.world_size:
        raise ValueError("rank must belong to the caller's process group")
    if query.topology != "hub_spoke":
        raise ValueError("hub-and-spoke RoCE requires topology='hub_spoke'")
    if (
        len(query.peer_identities) != query.world_size
        or not all(isinstance(p, str) and p for p in query.peer_identities)
    ):
        raise ValueError("peer_identities must identify every rank with a non-empty string")
    if type(query.hca_count) is not int or query.hca_count < 1:
        raise ValueError("hca_count must be a positive integer")
    if type(query.link_speed_gbps) is not int or query.link_speed_gbps < 1:
        raise ValueError("link_speed_gbps must be a positive integer")
    if type(query.traffic_class) is not int or not 0 <= query.traffic_class <= 255:
        raise ValueError("traffic_class must be in 0..255")
    if type(query.payload_bytes) is not int or query.payload_bytes <= 0:
        raise ValueError("payload_bytes must be a positive integer")
    if type(query.token_count) is not int or query.token_count <= 0:
        raise ValueError("token_count must be a positive integer")


def _allowed_rails(query: RoceHubSpokeQuery) -> tuple[str, ...]:
    if query.hca_count >= 2:
        return RAIL_MODES
    return ("single_rail",)


def _allowed_transfer_paths(query: RoceHubSpokeQuery) -> tuple[str, ...]:
    del query
    # Stage 2a/2b use SM mapped-memory staging only; copy-engine DMA plugs in
    # here once graph capture supports H2D/D2H copy nodes.
    return TRANSFER_PATHS


def _allowed_wire_dtypes(query: RoceHubSpokeQuery) -> tuple[str, ...]:
    explicit = query.call.get("wire_dtypes")
    if explicit is not None:
        items = tuple(str(x) for x in explicit)
        if not items or any(x not in WIRE_DTYPES for x in items):
            raise ValueError(
                f"call.wire_dtypes must be a non-empty subset of {WIRE_DTYPES}, got {explicit!r}"
            )
        return items
    single = query.call.get("wire_dtype")
    if single is not None:
        val = str(single)
        if val not in WIRE_DTYPES:
            raise ValueError(f"call.wire_dtype must be one of {WIRE_DTYPES}, got {single!r}")
        return (val,)
    if bool(query.setup.get("tune_wire_dtype", False)):
        return WIRE_DTYPES
    return ("bf16",)


def _validate_config(
    query: RoceHubSpokeQuery, config: RoceHubSpokeConfig, _device
) -> None:
    if not isinstance(config, RoceHubSpokeConfig):
        raise TypeError("config must be RoceHubSpokeConfig")
    if config.backend != "native":
        raise ValueError(f"unsupported hub-and-spoke RoCE backend {config.backend!r}")
    if config.copy_threads not in COPY_THREADS_CANDIDATES:
        raise ValueError(
            f"copy_threads must be one of {COPY_THREADS_CANDIDATES}, got {config.copy_threads!r}"
        )
    if config.copy_blocks not in COPY_BLOCKS_CANDIDATES:
        raise ValueError(
            f"copy_blocks must be one of {COPY_BLOCKS_CANDIDATES}, got {config.copy_blocks!r}"
        )
    if config.rail_mode not in _allowed_rails(query):
        raise ValueError(
            f"rail_mode {config.rail_mode!r} is ineligible for hca_count={query.hca_count}"
        )
    if config.poll_backoff_ns not in POLL_BACKOFF_NS_CANDIDATES:
        raise ValueError(
            f"poll_backoff_ns must be one of {POLL_BACKOFF_NS_CANDIDATES}, "
            f"got {config.poll_backoff_ns!r}"
        )
    if config.transfer_path not in _allowed_transfer_paths(query):
        raise ValueError(
            f"transfer_path {config.transfer_path!r} is unavailable in this build"
        )
    if config.wire_dtype not in _allowed_wire_dtypes(query):
        raise ValueError(
            f"wire_dtype {config.wire_dtype!r} is ineligible for this query"
        )


def _default_config(query: RoceHubSpokeQuery, _device) -> RoceHubSpokeConfig:
    setup = query.setup
    threads = int(setup.get("copy_threads", 256))
    if threads not in COPY_THREADS_CANDIDATES:
        threads = 256
    blocks = int(setup.get("copy_blocks", 8))
    if blocks not in COPY_BLOCKS_CANDIDATES:
        blocks = 8
    rail = "dual_stripe" if query.hca_count >= 2 else "single_rail"
    if str(setup.get("rail_mode", "")) in _allowed_rails(query):
        rail = str(setup["rail_mode"])
    allowed_wire = _allowed_wire_dtypes(query)
    wire = str(setup.get("wire_dtype", allowed_wire[0]))
    if wire not in allowed_wire:
        wire = allowed_wire[0]
    return RoceHubSpokeConfig(
        backend="native",
        copy_threads=threads,
        copy_blocks=blocks,
        rail_mode=rail,
        poll_backoff_ns=0,
        transfer_path="sm_copy",
        wire_dtype=wire,
    )


def _parameters(query: RoceHubSpokeQuery, device) -> ParameterSpace:
    effort = capture_autotune_effort()
    if effort is AutotuneEffort.OFF:
        default = _default_config(query, device)
        return ParameterSpace.create(
            HUB_SPOKE_TUNING.knobs,
            values={
                "backend": (default.backend,),
                "copy_threads": (default.copy_threads,),
                "copy_blocks": (default.copy_blocks,),
                "rail_mode": (default.rail_mode,),
                "poll_backoff_ns": (default.poll_backoff_ns,),
                "transfer_path": (default.transfer_path,),
                "wire_dtype": (default.wire_dtype,),
            },
            autotune_effort=effort,
        )
    return ParameterSpace.create(
        HUB_SPOKE_TUNING.knobs,
        values={
            "backend": ("native",),
            "copy_threads": COPY_THREADS_CANDIDATES,
            "copy_blocks": COPY_BLOCKS_CANDIDATES,
            "rail_mode": _allowed_rails(query),
            "poll_backoff_ns": POLL_BACKOFF_NS_CANDIDATES,
            "transfer_path": _allowed_transfer_paths(query),
            "wire_dtype": _allowed_wire_dtypes(query),
        },
        autotune_effort=effort,
    )


def _collective_signature(query: RoceHubSpokeQuery) -> dict[str, object]:
    """Isolate collective cache records by link, rail, rank-ordered peers, and payload."""
    return {
        "topology": query.topology,
        "world_size": query.world_size,
        "peer_identities": tuple(query.peer_identities),
        "hca_count": query.hca_count,
        "link_speed_gbps": query.link_speed_gbps,
        "traffic_class": query.traffic_class,
        "surface": query.surface,
        "dtype": str(query.call.get("dtype", "bfloat16")),
        "payload_bytes": query.payload_bytes,
    }


def _collective_bucket(query: RoceHubSpokeQuery) -> CollectiveBucket:
    low, high = _token_bucket_bounds(query.token_count)
    bytes_per_token = max(1, -(-query.payload_bytes // query.token_count))
    upper_bytes = max(query.payload_bytes, high * bytes_per_token)
    band = PAYLOAD_TOKEN_BUCKETS.index((low, high)) if (low, high) in PAYLOAD_TOKEN_BUCKETS else len(PAYLOAD_TOKEN_BUCKETS)
    return CollectiveBucket(
        identity={
            "version": 2,
            "topology": query.topology,
            "world_size": query.world_size,
            "peer_identities": tuple(query.peer_identities),
            "hca_count": query.hca_count,
            "link_speed_gbps": query.link_speed_gbps,
            "traffic_class": query.traffic_class,
            "surface": query.surface,
            "dtype": str(query.call.get("dtype", "bfloat16")),
            "bytes_per_token": bytes_per_token,
            "token_band": [low, high],
        },
        size_bytes=query.payload_bytes,
        limit=16,
        grid=CollectiveGrid(upper_bytes=upper_bytes, band=band),
    )


def _encode_query(query: RoceHubSpokeQuery) -> dict[str, object]:
    return {
        "surface": query.surface,
        "world_size": query.world_size,
        "rank": query.rank,
        "topology": query.topology,
        "peer_identities": query.peer_identities,
        "hca_count": query.hca_count,
        "link_speed_gbps": query.link_speed_gbps,
        "traffic_class": query.traffic_class,
        "payload_bytes": query.payload_bytes,
        "token_count": query.token_count,
        "call": query.call,
        "setup": query.setup,
    }


HUB_SPOKE_TUNING = TuningContract(
    component_id="comm.roce_hub_spoke",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(RoceHubSpokeQuery.__dataclass_fields__),
    config_fields=frozenset(RoceHubSpokeConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=asdict,
    decode_config=RoceHubSpokeConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=("native",), binding=ParameterBinding.COMPILE),
        Knob(name="copy_threads", values=COPY_THREADS_CANDIDATES, binding=ParameterBinding.COMPILE),
        Knob(name="copy_blocks", values=COPY_BLOCKS_CANDIDATES, binding=ParameterBinding.RUNTIME),
        Knob(name="rail_mode", values=None, binding=ParameterBinding.RUNTIME),
        Knob(name="poll_backoff_ns", values=POLL_BACKOFF_NS_CANDIDATES, binding=ParameterBinding.RUNTIME),
        Knob(name="transfer_path", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="wire_dtype", values=None, binding=ParameterBinding.COMPILE),
    ),
    parameters=_parameters,
    collective_signature=_collective_signature,
    collective_bucket=_collective_bucket,
)


__all__ = [
    "COPY_BLOCKS_CANDIDATES",
    "COPY_THREADS_CANDIDATES",
    "HUB_SPOKE_SURFACES",
    "HUB_SPOKE_TUNING",
    "PAYLOAD_TOKEN_BUCKETS",
    "POLL_BACKOFF_NS_CANDIDATES",
    "RAIL_MODES",
    "RoceHubSpokeConfig",
    "RoceHubSpokeQuery",
    "TRANSFER_PATHS",
    "WIRE_DTYPES",
]
