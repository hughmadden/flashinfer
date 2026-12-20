"""Public surface for gemm.blockscaled (docs in the op ``__init__``)."""

from __future__ import annotations

import torch
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared
from ._preparation import plan, plan_regimes, query_from_call
from ._tuning import BlockscaledQuery, BlockscaledConfig, FixedBlockscaledQuery

from ..._lib.gating import default_is_supported
from ._linear import (
    MXFP4LinearWeight,
    MXFP8LinearWeight,
    TensorFP8LinearWeight,
    Weight,
    _validate_bias as validate_bias,
    blockscaled_mm as mm,
    pack_mxfp8_linear_weight,
    pack_weight,
)
from . import META
from ._a16 import (
    NVFP4LinearWeight,
    _check_tensor as check_tensor,
    _overlap as overlap,
    _stream_context as stream_context,
    _weight_parts as weight_parts,
    scale_storage,
    w4a16,
    w8a16,
)
from ._epilogues import (
    SUPPORTS_DENSE_RESIDUAL_EPILOGUE,
    SUPPORTS_DENSE_ROPE_EPILOGUE,
    SUPPORTS_K_ALIGNMENT_64,
    SUPPORTS_SWIGLU_QUANTIZE_ROWS,
    SUPPORTS_SWIGLU_QUANT_MTAIL_127,
    SWIGLU_DOWN_COMPONENT,
    DenseResidualRunner,
    DenseRopeRunner,
    FusedSwiGLUDownQuery,
    SwiGLUDownQuery,
    SwiGLUDownState,
    TcGemvRopeRunner,
    dense_rope_lowering,
    plan_swiglu_down,
    swiglu_down_streamk_bytes,
    prepare_dense_residual,
    prepare_dense_rope,
    prepare_tc_gemv_rope,
    run_encoded_dense_rope,
    run_quantized_dense_residual,
    run_quantized_dense_rope,
    run_swiglu_down,
    run_tc_gemv_rope,
    should_fuse_dense_rope,
    should_pack_unpadded_k64,
    supports_swiglu_down_policy,
)
from ._iq2_xs import IQ2XSLinearWeight, BlockQuantLinearWeight
from ._nvfp4_tc_gemv import MXFP4_RMSNORM_SUPPORTED_CAPABILITIES
from ._ops import _out_workspace as out_workspace
from ._quantize import _quantize as _quantize_kernel
from ._quantize import _scale_offset as mxfp8_scale_offset

SUPPORTS_MXFP4_FUSED_RMSNORM = True


def quantize_warmup(*args, **kwargs):
    """Warm up the blockscaled activation quantizer without launching."""
    return _quantize_kernel.warmup(*args, **kwargs)


def workspace_size(plan: Plan) -> int:
    return require_prepared(plan, "gemm.blockscaled_precision").required_workspace


def is_supported(device=None) -> bool:
    """True on SM89/SM120/SM121 with nvidia-cutlass-dsl >= 4.6.0 and triton."""

    return default_is_supported(device, requires=META.requires, allow_sm89=True)


def is_mxfp4_rmsnorm_supported(device=None) -> bool:
    """True only on SM120/SM121 for MXFP4 A16 TC-GEMV with fused RMSNorm."""
    from b12x._lib.sm80_pipeline import target_arch_major_minor

    if target_arch_major_minor() not in MXFP4_RMSNORM_SUPPORTED_CAPABILITIES:
        return False
    if isinstance(device, int) and not isinstance(device, bool):
        dev = torch.device("cuda", int(device))
    elif device is None:
        dev = torch.device("cuda")
    else:
        try:
            dev = torch.device(device)
        except (TypeError, RuntimeError, ValueError):
            return False
    if dev.type != "cuda":
        return False
    if not default_is_supported(dev, requires=META.requires, allow_sm89=False):
        return False
    try:
        cap = torch.cuda.get_device_capability(dev)
    except Exception:
        return False
    return (
        isinstance(cap, (tuple, list))
        and len(cap) == 2
        and (int(cap[0]), int(cap[1])) in MXFP4_RMSNORM_SUPPORTED_CAPABILITIES
    )


def _output_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError(f"block-scaled output must be bf16/fp16, got {dtype}")


def mm_mxfp4(
    lhs_values: torch.Tensor,
    lhs_scale_storage: torch.Tensor,
    rhs_values: torch.Tensor,
    rhs_scale_storage: torch.Tensor,
    *,
    plan: Plan | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    stream: object = None,
) -> torch.Tensor:
    """Run serialized MXFP4 operands through ``blockscaled.mm``."""
    return mm(
        (lhs_values, lhs_scale_storage),
        (rhs_values, rhs_scale_storage),
        plan=plan,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype=_output_dtype_name(out_dtype),
        sf_vec_size=32,
        stream=stream,
    )


def mm_nvfp4(
    lhs_values: torch.Tensor,
    lhs_scale_storage: torch.Tensor,
    rhs_values: torch.Tensor,
    rhs_scale_storage: torch.Tensor,
    alpha: torch.Tensor,
    *,
    plan: Plan | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    stream: object = None,
) -> torch.Tensor:
    """Run serialized NVFP4 operands through ``blockscaled.mm``."""
    return mm(
        (lhs_values, lhs_scale_storage),
        (rhs_values, rhs_scale_storage),
        plan=plan,
        alpha=alpha.reshape(1),
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype=_output_dtype_name(out_dtype),
        sf_vec_size=16,
        stream=stream,
    )


def mm_block_fp8(
    lhs_values: torch.Tensor,
    lhs_scale: torch.Tensor,
    rhs_values: torch.Tensor,
    rhs_scale: torch.Tensor,
    *,
    plan: Plan | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    stream: object = None,
) -> torch.Tensor:
    """Run compact 128x128 block-FP8 operands."""
    return mm(
        (lhs_values, lhs_scale),
        (rhs_values, rhs_scale),
        plan=plan,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float32",
        c_dtype=_output_dtype_name(out_dtype),
        sf_vec_size=128,
        block_fp8=True,
        stream=stream,
    )


__all__ = [
    "BlockscaledQuery",
    "BlockscaledConfig",
    "FixedBlockscaledQuery",
    "plan",
    "plan_regimes",
    "query_from_call",
    "Weight",
    "MXFP4LinearWeight",
    "MXFP8LinearWeight",
    "TensorFP8LinearWeight",
    "NVFP4LinearWeight",
    "IQ2XSLinearWeight",
    "BlockQuantLinearWeight",
    "SUPPORTS_DENSE_RESIDUAL_EPILOGUE",
    "SUPPORTS_DENSE_ROPE_EPILOGUE",
    "SUPPORTS_MXFP4_FUSED_RMSNORM",
    "MXFP4_RMSNORM_SUPPORTED_CAPABILITIES",
    "SUPPORTS_K_ALIGNMENT_64",
    "SUPPORTS_SWIGLU_QUANTIZE_ROWS",
    "SUPPORTS_SWIGLU_QUANT_MTAIL_127",
    "SWIGLU_DOWN_COMPONENT",
    "DenseResidualRunner",
    "DenseRopeRunner",
    "FusedSwiGLUDownQuery",
    "SwiGLUDownQuery",
    "SwiGLUDownState",
    "TcGemvRopeRunner",
    "check_tensor",
    "dense_rope_lowering",
    "is_mxfp4_rmsnorm_supported",
    "is_supported",
    "mm",
    "mm_block_fp8",
    "mm_mxfp4",
    "mm_nvfp4",
    "mxfp8_scale_offset",
    "out_workspace",
    "overlap",
    "pack_mxfp8_linear_weight",
    "pack_weight",
    "plan_swiglu_down",
    "swiglu_down_streamk_bytes",
    "prepare_dense_residual",
    "prepare_dense_rope",
    "prepare_tc_gemv_rope",
    "quantize_warmup",
    "run_encoded_dense_rope",
    "run_quantized_dense_residual",
    "run_quantized_dense_rope",
    "run_swiglu_down",
    "run_tc_gemv_rope",
    "scale_storage",
    "should_fuse_dense_rope",
    "should_pack_unpadded_k64",
    "stream_context",
    "supports_swiglu_down_policy",
    "validate_bias",
    "w4a16",
    "w8a16",
    "weight_parts",
    "workspace_size",
]
