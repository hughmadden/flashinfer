# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public surface for :mod:`b12x.moe.persistent`."""

from __future__ import annotations

from b12x.preparation import DeviceIdentity, Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from ..._lib.utils.device import get_active_sm_count
from .._shared.kernels.trellismx_persistent_layer import (
    TRELLISMX_SUPPORTED_INTERS,
    TRELLISMX_SUPPORTED_OA,
    TRELLISMX_SUPPORTED_WORLD_SIZES,
    compile_trellismx_post_ffn,
    compile_trellismx_pre_ffn,
    default_trellismx_oa_for_intermediate,
    launch_trellismx_post_ffn,
    launch_trellismx_pre_ffn,
    trellismx_persistent_layer_workspace_nbytes,
)
from .._shared.kernels.w4a8_persistent_ffn import (
    PERSISTENT_FFN_HIDDEN,
    PERSISTENT_FFN_MAX_ROWS,
    PERSISTENT_FFN_SUPPORTED_INTERS,
    compile_w4a8_persistent_ffn,
    launch_w4a8_persistent_ffn,
    persistent_ffn_workspace_nbytes,
)
from .._shared.kernels.w4a8_persistent_layer import (
    LAYER_HIDDEN,
    LAYER_MAX_ROWS,
    LAYER_ROPE_DIM,
    LAYER_SUPPORTED_INTERS,
    LAYER_SUPPORTED_OA,
    PUSH_V2_SUPPORTED_WORLD_SIZES,
    allocate_persistent_layer_inbox,
    compile_w4a8_persistent_layer,
    default_oa_for_intermediate,
    launch_w4a8_persistent_layer,
    pack_peer_ptrs_tensor,
    persistent_layer_inbox_nbytes,
    persistent_layer_workspace_nbytes,
    resolve_layer_max_rows,
    resolve_layer_max_rows as resolve_regime_max_rows,
)
from . import META
from ._ops import prepared_trellismx_ffn_out, prepared_w4a8_ffn_out
from ._preparation import (
    Binding,
    describe_p8_persistent_contract,
    inbox_nbytes_for_query,
    make_plan,
    workspace_nbytes_for_query,
)
from ._tuning import (
    PERSISTENT_KINDS,
    PersistentConfig,
    PersistentQuery,
    min_grid_ctas,
    normalize_query,
    validate_query,
)

_COMPONENT = "moe.persistent"


def plan(
    query: PersistentQuery,
    *,
    device=None,
    invocation=None,
    override: PersistentConfig | None = None,
) -> Plan:
    """Declare a prepared SM120/SM121 persistent MoE megakernel plan."""
    return make_plan(
        query,
        device=device,
        invocation={} if invocation is None else invocation,
        override=override,
    )


def bind(plan: Plan, *, scratch=(), workspace=None, **kwargs) -> Binding:
    """Bind caller-owned scratch workspace and tensors to a prepared persistent plan."""
    state = require_prepared(plan, _COMPONENT)
    return state.bind(plan=plan, scratch=scratch, workspace=workspace, **kwargs)


def run(binding: Binding):
    """Execute a bound prepared persistent MoE megakernel plan."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be moe.persistent.Binding")
    return require_prepared(binding.plan, _COMPONENT, binding.workspace.device).run(
        binding
    )


def is_supported(device=None) -> bool:
    """Return True if the target CUDA device supports SM120/SM121 persistent MoE.

    Per-kind grid CTA floors (120/160 CTAs for ``w4a8_layer`` and
    ``trellismx_pre_ffn``) are enforced by :func:`supports`.
    """
    return default_is_supported(device, requires=META.requires)


def supports(query: PersistentQuery, device=None) -> bool:
    """Return True if ``query`` satisfies persistent megakernel geometry, mode, and device limits."""
    try:
        if device is None:
            validate_query(query)
        else:
            identity = getattr(device, "identity", device)
            if isinstance(identity, DeviceIdentity):
                if identity.compute_capability not in ((12, 0), (12, 1)):
                    return False
                validate_query(query, identity)
            else:
                if not default_is_supported(device, requires=META.requires):
                    return False
                normalized = normalize_query(query)
                if int(get_active_sm_count(device)) * 2 < min_grid_ctas(normalized):
                    return False
    except (TypeError, ValueError):
        return False
    return True


def clear_caches() -> None:
    """Compiled programs live on prepared plans and b12x program caches."""


__all__ = list(META.entry_points)
