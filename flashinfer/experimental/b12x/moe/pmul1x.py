"""EXLR8 v4 PMUL1X-F16 block projections for SM89."""

from ._shared.kernels.exlr8_pmul1x import (
    pmul1x_moe_out,
    pmul1x_workspace,
    prepare_pmul1x,
    unpack_pmul1x_tiles,
)

__all__ = [
    "pmul1x_moe_out",
    "pmul1x_workspace",
    "prepare_pmul1x",
    "unpack_pmul1x_tiles",
]
