"""Prepared public API for native CSA compression."""

from b12x.preparation import Plan
from b12x._lib.gating import has_cutlass_dsl
from . import reference
from ._impl import (
    SUPPORTS_STRIDED_VG,
    Binding,
    Caps,
    _run_ratio1 as run_ratio1,
    _run_ratio2 as run_ratio2,
    bind,
    run,
    supports_strided_vg,
)
from ._preparation import make_plan as plan
from ._tuning import MlaCompressQuery, TUNING


def is_supported(device=None):
    del device
    return has_cutlass_dsl()


__all__ = [
    "SUPPORTS_STRIDED_VG",
    "Caps",
    "Plan",
    "Binding",
    "MlaCompressQuery",
    "TUNING",
    "plan",
    "bind",
    "run",
    "run_ratio1",
    "run_ratio2",
    "reference",
    "is_supported",
    "supports_strided_vg",
]
