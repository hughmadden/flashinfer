"""Prepared public surface for compressed DSV4 sparse MLA."""

from __future__ import annotations

from b12x._lib.gating import default_is_supported
from b12x.preparation import Plan

from .._shared.mla.api import clear_mla_caches as clear_caches
from .._shared.mla.h24_decode import (
    H24_HEADS,
    H24DecodeKernel,
    compute_balanced_split_ranges as compute_h24_balanced_split_ranges,
    run_h24_decode,
)
from .._shared.mla.h24_prefill import (
    H24PrefillKernel,
    H24PrefillLaunch,
    H24PrefillMxfp8Kernel,
    H24PrefillSplitKernel,
    run_h24_prefill,
)
from .._shared.mla.prefill_mg import (
    MLA_PREFILL_MG_SUPPORTS_DSV41_BLK320,
    MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT,
    MLA_PREFILL_MG_SUPPORTS_Q_ANGLES,
    MLA_PREFILL_MG_SUPPORTS_SWA32_PIPE,
)
from .._shared.mla.compressed_config import (
    compressed_sparse_mla_split_chunks_for_contract as split_chunks_for_contract,
)
from . import META
from ._preparation import (
    bind,
    invocation_from_descriptors,
    invocation_from_tensors,
    plan,
    run,
)
from .cache_writer import (
    CacheWriterQuery,
    page_nbytes,
    plan as plan_cache_writer,
    write_cache,
)
from ._scratch import (
    B12XCompressedSparseMLABinding as Binding,
    B12XCompressedSparseMLAScratch as Scratch,
    B12XCompressedSparseMLAScratchCaps as Caps,
)
from ._tuning import SparseMlaConfig, SparseMlaQuery


def is_supported(device=None) -> bool:
    """True on SM89/SM120/SM121 with nvidia-cutlass-dsl and Triton available."""

    return default_is_supported(device, requires=META.requires, allow_sm89=True)


__all__ = [
    "CacheWriterQuery",
    "Binding",
    "Caps",
    "H24_HEADS",
    "H24DecodeKernel",
    "H24PrefillKernel",
    "H24PrefillLaunch",
    "H24PrefillMxfp8Kernel",
    "H24PrefillSplitKernel",
    "MLA_PREFILL_MG_SUPPORTS_DSV41_BLK320",
    "MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT",
    "MLA_PREFILL_MG_SUPPORTS_Q_ANGLES",
    "MLA_PREFILL_MG_SUPPORTS_SWA32_PIPE",
    "Plan",
    "Scratch",
    "SparseMlaConfig",
    "SparseMlaQuery",
    "bind",
    "compute_h24_balanced_split_ranges",
    "page_nbytes",
    "plan_cache_writer",
    "clear_caches",
    "invocation_from_descriptors",
    "invocation_from_tensors",
    "is_supported",
    "run_h24_decode",
    "run_h24_prefill",
    "write_cache",
    "plan",
    "run",
    "split_chunks_for_contract",
]
