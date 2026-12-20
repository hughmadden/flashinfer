"""Public surface for gemm.bf16_gemv (docs in the op ``__init__``)."""

from __future__ import annotations

import os

import torch

from ..._lib.gating import default_is_supported
from ...preparation import Plan
from ...preparation.types import require_prepared
from . import META
from ._kernel import SMALL_M_MAX
from ._preparation import (  # noqa: F401
    bf16_gemv_masked_out,
    bf16_gemv_masked_out_flags,
    bf16_gemv_masked_out_workspace,
    bf16_gemv_masked_out_workspace_flags,
    bf16_gemv_small_n,
    bf16_gemv_small_n_flags,
    bf16_gemv_small_n_out,
    bf16_gemv_small_n_out_flags,
    bf16_gemv_small_n_out_workspace,
    bf16_gemv_small_n_out_workspace_flags,
    bf16_gemv_small_n_workspace,
    bf16_gemv_small_n_workspace_flags,
)
from ._preparation import plan, query_from_call
from ._tensor_core import tc_cta_mask_tiles
from ._tuning import GemvConfig, GemvQuery
from ._dual_tc import (
    DUAL_TC_SUPPORTS_FP32_OUT_A,
    bf16_dual_gemv_out,
    compile_dual_tc_projection,
    dual_tc_flags_numel,
    dual_tc_scratch_numel,
    dual_tc_split_k,
)
from ._vocab_summary import (
    VocabSummaryBuffers,
    VocabSummaryResult,
    allocate_vocab_summary_outputs,
    bf16_gemv_vocab_summary,
    bf16_gemv_vocab_summary_stage1,
    reduce_vocab_tile_summaries,
    vocab_summary_num_tiles,
    vocab_summary_tile_n,
)

# Routing thresholds for integrations (canonical home; formerly the vLLM
# plugin's constants). Unquantized bf16 linears with N <= MAX_OUT and
# K >= MIN_IN are worth routing through this small-N GEMV: catches narrow
# projections like the GDN ``in_proj_ba`` while excluding lm_head (N = vocab)
# and anything wide enough that cuBLAS tiles efficiently.
SMALL_N_GEMV_MAX_OUT = 1024
SMALL_N_GEMV_MIN_IN = 1024


def is_disabled() -> bool:
    """True when ``B12X_DISABLE_BF16_GEMV`` turns the routing off
    entirely (debug isolation switch)."""
    return os.environ.get("B12X_DISABLE_BF16_GEMV", "").lower() in (
        "1",
        "true",
        "yes",
    )


def bind(
    plan: Plan,
    x: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alpha: float | None = None,
    workspace: torch.Tensor | None = None,
    flags: torch.Tensor | None = None,
    cta_mask: torch.Tensor | None = None,
):
    """Create a per-call binding with its own dedicated persistent_flags buffer."""
    device = x.device if x is not None else (out.device if out is not None else None)
    state = require_prepared(plan, "gemm.bf16_gemv", device)
    return state.bind(
        x,
        weight,
        out=out,
        bias=bias,
        alpha=alpha,
        workspace=workspace,
        flags=flags,
        cta_mask=cta_mask,
    )


def mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    plan: Plan,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    alpha: float | None = None,
    workspace: torch.Tensor | None = None,
    flags: torch.Tensor | None = None,
    cta_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the selected native projection; caller-owned output supports replay."""
    if alpha is not None and float(alpha) != plan.query.alpha:
        raise ValueError("alpha differs from preparation")
    if output_dtype is None:
        output_dtype = getattr(torch, plan.query.output_dtype)
    if cta_mask is None:
        if plan.query.use_cta_mask:
            raise ValueError("plan prepared with use_cta_mask=True requires cta_mask")
    else:
        if not plan.query.use_cta_mask:
            raise ValueError("cta_mask requires a plan prepared with use_cta_mask=True")
        if out is None:
            raise ValueError(
                "cta_mask requires caller-owned out tensor (pre-filled for skipped tiles)"
            )
    if out is None:
        if flags is not None:
            if workspace is not None:
                return torch.ops.b12x.bf16_gemv_small_n_workspace_flags(
                    x, weight, workspace, flags, plan.handle, bias, output_dtype
                )
            return torch.ops.b12x.bf16_gemv_small_n_flags(
                x, weight, flags, plan.handle, bias, output_dtype
            )
        if workspace is not None:
            return torch.ops.b12x.bf16_gemv_small_n_workspace(
                x, weight, workspace, plan.handle, bias, output_dtype
            )
        return torch.ops.b12x.bf16_gemv_small_n(
            x, weight, plan.handle, bias, output_dtype
        )
    if output_dtype is not None and out.dtype != output_dtype:
        raise ValueError("output_dtype disagrees with caller-owned output")
    if cta_mask is not None:
        if flags is not None:
            if workspace is not None:
                torch.ops.b12x.bf16_gemv_masked_out_workspace_flags(
                    x, weight, out, workspace, flags, cta_mask, plan.handle, bias
                )
                return out
            torch.ops.b12x.bf16_gemv_masked_out_flags(
                x, weight, out, flags, cta_mask, plan.handle, bias
            )
            return out
        if workspace is not None:
            torch.ops.b12x.bf16_gemv_masked_out_workspace(
                x, weight, out, workspace, cta_mask, plan.handle, bias
            )
            return out
        torch.ops.b12x.bf16_gemv_masked_out(
            x, weight, out, cta_mask, plan.handle, bias
        )
        return out
    if flags is not None:
        if workspace is not None:
            torch.ops.b12x.bf16_gemv_small_n_out_workspace_flags(
                x, weight, out, workspace, flags, plan.handle, bias
            )
            return out
        torch.ops.b12x.bf16_gemv_small_n_out_flags(
            x, weight, out, flags, plan.handle, bias
        )
        return out
    if workspace is not None:
        torch.ops.b12x.bf16_gemv_small_n_out_workspace(
            x, weight, out, workspace, plan.handle, bias
        )
        return out
    torch.ops.b12x.bf16_gemv_small_n_out(x, weight, out, plan.handle, bias)
    return out


def bf16_gemv_masked(
    x: torch.Tensor,
    weight: torch.Tensor,
    cta_mask: torch.Tensor,
    *,
    out: torch.Tensor,
    plan: Plan,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    alpha: float | None = None,
    workspace: torch.Tensor | None = None,
    flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a CTA-masked BF16 projection writing caller-owned ``out`` in place."""
    return mm(
        x,
        weight,
        plan=plan,
        bias=bias,
        out=out,
        output_dtype=output_dtype,
        alpha=alpha,
        workspace=workspace,
        flags=flags,
        cta_mask=cta_mask,
    )


def is_supported(device=None) -> bool:
    """True on SM89/SM120/SM121 with nvidia-cutlass-dsl >= 4.6.0, unless disabled
    via ``B12X_DISABLE_BF16_GEMV``."""

    if is_disabled():
        return False
    return default_is_supported(device, requires=META.requires, allow_sm89=True)


__all__ = [
    "Plan",
    "GemvQuery",
    "GemvConfig",
    "plan",
    "bind",
    "query_from_call",
    "mm",
    "bf16_gemv_masked",
    "tc_cta_mask_tiles",
    "is_supported",
    "is_disabled",
    "SMALL_M_MAX",
    "SMALL_N_GEMV_MAX_OUT",
    "SMALL_N_GEMV_MIN_IN",
    "VocabSummaryBuffers",
    "VocabSummaryResult",
    "vocab_summary_tile_n",
    "vocab_summary_num_tiles",
    "allocate_vocab_summary_outputs",
    "bf16_gemv_vocab_summary_stage1",
    "reduce_vocab_tile_summaries",
    "bf16_gemv_vocab_summary",
    "DUAL_TC_SUPPORTS_FP32_OUT_A",
    "compile_dual_tc_projection",
    "dual_tc_flags_numel",
    "dual_tc_scratch_numel",
    "dual_tc_split_k",
    "bf16_dual_gemv_out",
]
