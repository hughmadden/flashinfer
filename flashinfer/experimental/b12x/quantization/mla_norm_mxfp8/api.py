"""Public prepared split RMS-normalization and query-encoding interface.

Allocate ``values_base``, ``scale_rows_base``, and ``scale_mma_base`` with
``mxfp8.dense_rows_storage_shapes(rows, 1280)`` and keep them live through
the last graph replay. ``mxfp8.dense_rows_from_bases`` supplies the canonical
views for a prepared MXFP8 GEMM. ``run`` writes both BF16 normalization
outputs and every logical encoded query value and scale, with optional fused
KV RoPE, block-32 SWA MXFP8 quantization, and split-K ``qkv_a`` partial
reduction + SWA cache writing.
"""

from ..._lib.gating import default_is_supported
from . import META
from ._tuning import Query, Config
from ._preparation import plan, run, run_swa_quant
from ._reduce_norm import (
    SUPPORTED_SPLIT_K_SLICES,
    prepare_reduce_norm,
    reduce_norm_partials,
    run_reduce_norm,
    run_reduce_norm_with_swa,
    supports_reduce_norm,
)


def is_supported(device=None):
    return default_is_supported(device, requires=META.requires, allow_sm89=True)


__all__ = [
    "Query",
    "Config",
    "plan",
    "run",
    "run_swa_quant",
    "SUPPORTED_SPLIT_K_SLICES",
    "supports_reduce_norm",
    "prepare_reduce_norm",
    "reduce_norm_partials",
    "run_reduce_norm",
    "run_reduce_norm_with_swa",
    "is_supported",
]
