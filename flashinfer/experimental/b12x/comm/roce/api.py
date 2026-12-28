"""Public surface for caller-owned prepared RoCE runtimes."""

from __future__ import annotations
from ._hub_spoke_preparation import HUB_SPOKE_ABI_VERSION, plan_hub_spoke
from ._preparation import plan, query_from_runtime
from ._proxy import ABI_VERSION as PROXY_ABI_VERSION
from ._hub_spoke_tuning import HUB_SPOKE_TUNING, RoceHubSpokeConfig, RoceHubSpokeQuery, WIRE_DTYPES
from ._tuning import RoceConfig, RoceQuery
from .roce_hub_spoke import RoceHubSpokeRuntime
from .roce_oneshot import (
    API_VERSION,
    DEFAULT_MAX_GATHER_BYTES,
    DEFAULT_MAX_SIZE,
    SUPPORTED_DTYPES,
    SUPPORTED_WORLD_SIZES,
    RoceOneshotAllReduce as AllReduce,
    default_gid_index,
    discover_hcas,
    is_supported,
)

__all__ = [
    "API_VERSION",
    "PROXY_ABI_VERSION",
    "AllReduce",
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "HUB_SPOKE_ABI_VERSION",
    "HUB_SPOKE_TUNING",
    "RoceConfig",
    "RoceHubSpokeConfig",
    "RoceHubSpokeQuery",
    "RoceHubSpokeRuntime",
    "RoceQuery",
    "WIRE_DTYPES",
    "plan",
    "plan_hub_spoke",
    "query_from_runtime",
    "default_gid_index",
    "discover_hcas",
    "is_supported",
]
