"""KDA prefill declaration and shared native pipeline materialization."""

from b12x._lib.intrinsics.arch import get_sm_version

from .._shared.delta_prefill.preparation import invocation_from_tensors
from .._shared.delta_prefill.preparation import make_plan as _make_plan
from . import _impl, _tuning


def make_plan(caps, *, invocation, override):
    if caps.device.type == "cuda" and get_sm_version(caps.device) == 89:
        from ._sm89_triton import make_sm89_plan

        return make_sm89_plan(caps, invocation=invocation, override=override)
    return _make_plan(caps, _impl, _tuning, invocation=invocation, override=override)
