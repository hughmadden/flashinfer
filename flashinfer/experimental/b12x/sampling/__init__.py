"""Experimental b12x sampling kernels (SM89 1-pass uint4 pigeonhole top-k)."""

from ._sm89_pigeonhole_topk import (
    Sm89CubinProgram,
    compile_sm89_pigeonhole_topk_cubin,
    is_sm89_pigeonhole_topk_supported,
    load_sm89_pigeonhole_topk_functions,
    prepare_sm89_pigeonhole_topk_program,
    recommended_num_slices,
    recommended_slice_stride,
    sm89_pigeonhole_topk,
    sm89_pigeonhole_topk_enabled,
    sm89_pigeonhole_topk_mask_logits_inplace,
    sm89_pigeonhole_topk_mask_logits_out,
    sm89_pigeonhole_topk_out,
    sm89_pigeonhole_topk_workspace_bytes,
    source_digest,
)

__all__ = [
    "Sm89CubinProgram",
    "compile_sm89_pigeonhole_topk_cubin",
    "is_sm89_pigeonhole_topk_supported",
    "load_sm89_pigeonhole_topk_functions",
    "prepare_sm89_pigeonhole_topk_program",
    "recommended_num_slices",
    "recommended_slice_stride",
    "sm89_pigeonhole_topk",
    "sm89_pigeonhole_topk_enabled",
    "sm89_pigeonhole_topk_mask_logits_inplace",
    "sm89_pigeonhole_topk_mask_logits_out",
    "sm89_pigeonhole_topk_out",
    "sm89_pigeonhole_topk_workspace_bytes",
    "source_digest",
]
