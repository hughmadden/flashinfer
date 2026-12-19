"""T077 review remediation: cache-hit path and dynamic residency geometry.

Reproduces the two K1 Astra review blockers for DSF-B077:
1. A dynamic MoE kernel cache hit referenced ``kernel`` before assignment.
2. The dynamic MoE residency guard subtracted ``reserve_sms`` a second time
   even though the launch passes zero reserve after folding it into ``mac``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import torch


def test_t077_dynamic_cache_hit_does_not_reference_kernel(monkeypatch):
    from b12x.moe.fused_moe import _impl

    class RecordingCache(dict):
        def __init__(self):
            super().__init__()
            self.requested_keys = []
            self.sentinel = object()

        def get(self, key, default=None):
            self.requested_keys.append(key)
            return self.sentinel

    cache = RecordingCache()
    monkeypatch.setattr(_impl, "_DYNAMIC_KERNEL_CACHE", cache)

    cached, mac = _impl._get_dynamic_kernel(
        E=8,
        m=1,
        k=128,
        n=128,
        num_topk=2,
        max_rows=16,
        topk_ids_dtype=torch.int32,
        fast_math=False,
        mac_override=106,
    )

    assert cached is cache.sentinel
    assert mac == 106
    assert len(cache.requested_keys) == 1


def _launch_reserve_sms_contract():
    """Extract the reserve expressions used at the dynamic MoE launch sites."""
    from b12x.moe.fused_moe import _impl

    path = Path(_impl.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))

    guard_reserve = None
    compiled_reserve = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            fn = sub.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if name == "require_dynamic_min_compute_sms":
                for kw in sub.keywords:
                    if kw.arg == "reserve_sms":
                        guard_reserve = kw.value
            elif name == "compiled":
                # The dynamic MoE compiled launch passes positional
                # ... max_active_clusters, reserve_sms, skip_zero_scatter(int(bool(...))).
                for idx, arg in enumerate(sub.args):
                    if (
                        isinstance(arg, ast.Call)
                        and isinstance(arg.func, ast.Name)
                        and arg.func.id == "int"
                    ):
                        if idx > 0:
                            compiled_reserve = sub.args[idx - 1]
                        break
    return guard_reserve, compiled_reserve


def test_t077_residency_guard_matches_dynamic_launch_geometry(monkeypatch):
    from b12x._lib.utils import device as device_utils
    import b12x.moe._shared.kernels.dynamic.kernel as dynamic_kernel
    from b12x.moe.fused_moe import _impl

    # Static call-site agreement: guard reserve argument and the positional
    # reserve passed to the compiled launch must be the same variable/expression.
    guard_reserve, compiled_reserve = _launch_reserve_sms_contract()
    assert guard_reserve is not None and compiled_reserve is not None
    assert ast.dump(guard_reserve) == ast.dump(compiled_reserve), (
        "require_dynamic_min_compute_sms reserve argument differs from the "
        "reserve passed to the compiled dynamic launch"
    )
    recorded = []
    monkeypatch.setattr(
        dynamic_kernel,
        "require_min_compute_sms",
        lambda required, device=None, stream=None, owner=None: recorded.append(int(required)),
    )
    h = object()

    # Geometry: 114 active SMs, 8 reserved, 1 CTA/SM. _apply_dynamic_reserve_sms
    # clamps mac to 106 CTAs, and the compiled launch receives max=106, reserve=0.
    mac = _impl._apply_dynamic_reserve_sms(
        114, num_sm=114, blocks_per_sm=1, reserve_sms=8
    )
    assert mac == 106
    required = dynamic_kernel.require_dynamic_min_compute_sms(
        h,
        max_active_clusters=mac,
        reserve_sms=0,
        device=torch.device("cuda", 0),
        stream=None,
        ctas_per_sm=1,
        external_materialized_fc1=False,
    )
    frontend = dynamic_kernel._compute_dynamic_frontend_clusters(
        mac, 0, w4a8_repacked=False, tile_m=128, external_materialized_fc1=False
    )
    assert required == 106
    assert frontend == 106
    assert required == frontend
    assert recorded == [106]

    # The old double-subtraction (reserve_sms=8 again) would under-report 98.
    recorded.clear()
    misreported = dynamic_kernel.require_dynamic_min_compute_sms(
        h,
        max_active_clusters=mac,
        reserve_sms=8,
        device=torch.device("cuda", 0),
        stream=None,
        ctas_per_sm=1,
        external_materialized_fc1=False,
    )
    assert misreported == 98
    assert recorded == [98]
