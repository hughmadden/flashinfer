"""Prepared public surface for native MXFP8 WO projection."""

from __future__ import annotations
from dataclasses import dataclass

import torch
from ..._lib.gating import default_is_supported
from ..._lib.scratch import require_disjoint
from ...preparation import Plan
from ...preparation.types import plan_from_handle, require_prepared
from .._shared.wo_mxfp8 import MXFP8Rows
from .._shared.wo_mxfp8 import WOProjectionBinding as Binding
from .._shared.wo_mxfp8 import WOProjectionInvRopeBinding as InvRopeBinding
from .._shared.wo_mxfp8 import WOProjectionMXFP8Weights as Weights
from .._shared.wo_mxfp8 import WOProjectionScratchCaps as Caps
from .._shared.wo_mxfp8 import (
    mxfp8_rows_from_bases,
    pack_wo_projection_fp8_block_scaled_weights_mxfp8 as pack_weights,
)
from ..._lib.scratch_layout import wo_mxfp8_row_storage_shapes
from .._shared import wo_mxfp8 as _shared
from ._preparation import plan
from ._tuning import WoProjectionConfig, WoProjectionQuery
from . import META


def _scale_bytes(scale):
    if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError("WO scales require UE8M0 bytes")
    return scale.view(torch.uint8)


def _unpack_weights_args(
    weights: Weights,
    plan: Plan | None = None,
) -> tuple[
    list[torch.Tensor],
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    q = getattr(plan, "query", None)
    if q is not None:
        if (weights.groups, weights.group_width, weights.rank, weights.hidden) != (
            q.groups,
            q.group_width,
            q.rank,
            q.hidden,
        ):
            raise ValueError("WO weights geometry differs from scratch caps")
        if q.sfb_k_replicated and not weights.sfb_k_replicated:
            raise ValueError("WO weights do not guarantee replicated block scales")
    operands = [
        tensor
        for packed in (weights.wo_a, weights.wo_b)
        for tensor in (
            packed.values,
            _scale_bytes(packed.scale_mma),
        )
    ]
    scale_rows_a = (
        None
        if weights.wo_a.scale_rows is None
        else weights.wo_a.scale_rows.view(torch.uint8)
    )
    scale_rows_b = (
        None
        if weights.wo_b.scale_rows is None
        else weights.wo_b.scale_rows.view(torch.uint8)
    )
    return (
        operands,
        scale_rows_a,
        scale_rows_b,
        weights.wo_a.values_tiled,
        weights.wo_b.values_tiled,
    )


def _pack_weights_from_parts(
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    q: WoProjectionQuery,
) -> Weights:
    return Weights(
        _single_matrix_parts(weights[0], weights[1], scale_rows_a, tiled_a),
        _single_matrix_parts(weights[2], weights[3], scale_rows_b, tiled_b),
        q.groups,
        q.group_width,
        q.rank,
        q.hidden,
        q.sfb_k_replicated,
    )


def _pack_persistent_flags_list(
    woa_flags: torch.Tensor | None,
    wob_flags: torch.Tensor | None,
) -> tuple[list[torch.Tensor], bool, bool]:
    flags: list[torch.Tensor] = []
    has_woa = woa_flags is not None
    has_wob = wob_flags is not None
    if has_woa:
        flags.append(woa_flags)
    if has_wob:
        flags.append(wob_flags)
    return flags, has_woa, has_wob


def _unpack_persistent_flags_list(
    flags: list[torch.Tensor],
    has_woa: bool,
    has_wob: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    idx = 0
    woa_flags = None
    wob_flags = None
    if has_woa:
        woa_flags = flags[idx]
        idx += 1
    if has_wob:
        wob_flags = flags[idx]
        idx += 1
    if idx != len(flags):
        raise ValueError("WO persistent flags list length differs from flag indicators")
    return woa_flags, wob_flags


@torch.library.custom_op("b12x::wo_projection_out", mutates_args=("out", "scratch"))
def _run_out(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        out,
        (
            source,
            scratch,
            *weights,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
        ),
        owner="WO output",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", source.device)
    q = plan.query
    packed = _pack_weights_from_parts(
        weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, q
    )
    binding = state.bind(
        source_tgd=source,
        weights=packed,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
        persistent_flags=False,
    )
    state.run(binding)


@_run_out.register_fake
def _run_out_fake(
    source,
    weights,
    scale_rows_a,
    scale_rows_b,
    tiled_a,
    tiled_b,
    out,
    scratch,
    handle,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::wo_projection_out_flags", mutates_args=("out", "scratch", "flags")
)
def _run_out_flags(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    flags: list[torch.Tensor],
    has_woa_flags: bool,
    has_wob_flags: bool,
    handle: int,
) -> None:
    woa_flags, wob_flags = _unpack_persistent_flags_list(
        flags, has_woa_flags, has_wob_flags
    )
    require_disjoint(
        out,
        (
            source,
            scratch,
            *flags,
            *weights,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
        ),
        owner="WO output",
    )
    for flag in flags:
        require_disjoint(
            flag,
            (source, scratch, *weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b),
            owner="WO persistent flags",
        )
    if woa_flags is not None and wob_flags is not None:
        require_disjoint(woa_flags, (wob_flags,), owner="WO-A persistent flags")
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", source.device)
    q = plan.query
    packed = _pack_weights_from_parts(
        weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, q
    )
    binding = state.bind(
        source_tgd=source,
        weights=packed,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
        woa_flags=woa_flags,
        wob_flags=wob_flags,
        persistent_flags=False,
    )
    state.run(binding)


@_run_out_flags.register_fake
def _run_out_flags_fake(
    source,
    weights,
    scale_rows_a,
    scale_rows_b,
    tiled_a,
    tiled_b,
    out,
    scratch,
    flags,
    has_woa_flags,
    has_wob_flags,
    handle,
) -> None:
    pass


def run_out(
    source,
    weights: Weights,
    *,
    out,
    scratch,
    plan: Plan,
    woa_flags: torch.Tensor | None = None,
    wob_flags: torch.Tensor | None = None,
):
    """Write a prepared projection into output with caller-owned private scratch."""
    operands, scale_rows_a, scale_rows_b, tiled_a, tiled_b = _unpack_weights_args(
        weights, plan
    )
    if woa_flags is not None or wob_flags is not None:
        flags, has_woa, has_wob = _pack_persistent_flags_list(woa_flags, wob_flags)
        _run_out_flags(
            source,
            operands,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
            out,
            scratch,
            flags,
            has_woa,
            has_wob,
            plan.handle,
        )
        return out
    _run_out(
        source,
        operands,
        scale_rows_a,
        scale_rows_b,
        tiled_a,
        tiled_b,
        out,
        scratch,
        plan.handle,
    )
    return out


@torch.library.custom_op(
    "b12x::wo_projection_inv_rope_out", mutates_args=("out", "scratch")
)
def _run_inv_rope_out(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        out,
        (
            o,
            positions,
            cos_sin_cache,
            scratch,
            *weights,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
        ),
        owner="WO inverse-RoPE output",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", o.device)
    q = plan.query
    packed = _pack_weights_from_parts(
        weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, q
    )
    binding = state.bind_inv_rope(
        o=o,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        weights=packed,
        heads_per_group=q.heads_per_group,
        nope_dim=q.nope_dim,
        rope_dim=q.rope_dim,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
        persistent_flags=False,
    )
    state.run_inv_rope(binding)


@_run_inv_rope_out.register_fake
def _run_inv_rope_out_fake(
    o,
    positions,
    cos_sin_cache,
    weights,
    scale_rows_a,
    scale_rows_b,
    tiled_a,
    tiled_b,
    out,
    scratch,
    handle,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::wo_projection_inv_rope_out_flags",
    mutates_args=("out", "scratch", "flags"),
)
def _run_inv_rope_out_flags(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    flags: list[torch.Tensor],
    has_woa_flags: bool,
    has_wob_flags: bool,
    handle: int,
) -> None:
    woa_flags, wob_flags = _unpack_persistent_flags_list(
        flags, has_woa_flags, has_wob_flags
    )
    require_disjoint(
        out,
        (
            o,
            positions,
            cos_sin_cache,
            scratch,
            *flags,
            *weights,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
        ),
        owner="WO inverse-RoPE output",
    )
    for flag in flags:
        require_disjoint(
            flag,
            (
                o,
                positions,
                cos_sin_cache,
                scratch,
                *weights,
                scale_rows_a,
                scale_rows_b,
                tiled_a,
                tiled_b,
            ),
            owner="WO inverse-RoPE persistent flags",
        )
    if woa_flags is not None and wob_flags is not None:
        require_disjoint(woa_flags, (wob_flags,), owner="WO-A persistent flags")
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", o.device)
    q = plan.query
    packed = _pack_weights_from_parts(
        weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, q
    )
    binding = state.bind_inv_rope(
        o=o,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        weights=packed,
        heads_per_group=q.heads_per_group,
        nope_dim=q.nope_dim,
        rope_dim=q.rope_dim,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
        woa_flags=woa_flags,
        wob_flags=wob_flags,
        persistent_flags=False,
    )
    state.run_inv_rope(binding)


@_run_inv_rope_out_flags.register_fake
def _run_inv_rope_out_flags_fake(
    o,
    positions,
    cos_sin_cache,
    weights,
    scale_rows_a,
    scale_rows_b,
    tiled_a,
    tiled_b,
    out,
    scratch,
    flags,
    has_woa_flags,
    has_wob_flags,
    handle,
) -> None:
    pass


def run_inv_rope_out(
    o,
    positions,
    cos_sin_cache,
    weights: Weights,
    *,
    out,
    scratch,
    plan: Plan,
    woa_flags: torch.Tensor | None = None,
    wob_flags: torch.Tensor | None = None,
):
    """Write into caller-owned output using private scratch.

    Producers must keep every position, including padding, in [0, cache rows)
    on each replay. Only metadata can be checked without device synchronization.
    """
    operands, scale_rows_a, scale_rows_b, tiled_a, tiled_b = _unpack_weights_args(
        weights, plan
    )
    if woa_flags is not None or wob_flags is not None:
        flags, has_woa, has_wob = _pack_persistent_flags_list(woa_flags, wob_flags)
        _run_inv_rope_out_flags(
            o,
            positions,
            cos_sin_cache,
            operands,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
            out,
            scratch,
            flags,
            has_woa,
            has_wob,
            plan.handle,
        )
        return out
    _run_inv_rope_out(
        o,
        positions,
        cos_sin_cache,
        operands,
        scale_rows_a,
        scale_rows_b,
        tiled_a,
        tiled_b,
        out,
        scratch,
        plan.handle,
    )
    return out


def input_storage_shapes(
    tokens: int, groups: int, group_width: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return contiguous base shapes ``(values, scale_rows, scale_mma)`` for WO-A MXFP8 inputs."""
    return wo_mxfp8_row_storage_shapes(
        tokens=tokens, groups=groups, group_width=group_width
    )


def input_rows_from_bases(
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_mma_base: torch.Tensor,
    *,
    groups: int,
) -> MXFP8Rows:
    """Build canonical dense-GEMM ``MXFP8Rows`` views over contiguous WO-A input bases."""
    groups = int(groups)
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if groups == 1:
        if values_base.ndim != 2:
            raise ValueError(
                f"singleton-group WO MXFP8 values base must be 2D [M, K], got {tuple(values_base.shape)}"
            )
        tokens, group_width = int(values_base.shape[0]), int(values_base.shape[1])
    else:
        if values_base.ndim != 3 or int(values_base.shape[0]) != groups:
            raise ValueError(
                f"grouped WO MXFP8 values base must have shape [{groups}, M, K], got {tuple(values_base.shape)}"
            )
        tokens, group_width = int(values_base.shape[1]), int(values_base.shape[2])
    expected = input_storage_shapes(tokens, groups, group_width)
    for name, tensor, shape, dtype in (
        ("values", values_base, expected[0], torch.float8_e4m3fn),
        ("scale_rows", scale_rows_base, expected[1], torch.uint8),
        ("scale_mma", scale_mma_base, expected[2], torch.uint8),
    ):
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                f"WO MXFP8 {name} base differs from storage contract {shape} ({dtype}), "
                f"got {tuple(tensor.shape)} ({tensor.dtype})"
            )
        if tensor.device != values_base.device:
            raise ValueError("WO MXFP8 input bases must share one device")
    return mxfp8_rows_from_bases(
        values_base,
        scale_rows_base,
        scale_mma_base,
        tokens,
        group_width,
        num_groups=groups,
    )


@torch.library.custom_op(
    "b12x::wo_projection_prequantized_out", mutates_args=("out", "scratch")
)
def _run_prequantized_out(
    x_q_values: torch.Tensor,
    x_q_scale_rows: torch.Tensor | None,
    x_q_scale_mma: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
    is_bases: bool = False,
) -> None:
    require_disjoint(
        out,
        (
            x_q_values,
            x_q_scale_rows,
            x_q_scale_mma,
            scratch,
            *weights,
            scale_rows_a,
            scale_rows_b,
            tiled_a,
            tiled_b,
        ),
        owner="WO prequantized output",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", x_q_values.device)
    q = plan.query
    packed = _pack_weights_from_parts(
        weights, scale_rows_a, scale_rows_b, tiled_a, tiled_b, q
    )
    if is_bases:
        if x_q_scale_rows is None:
            raise ValueError(
                "prequantized WO base invocation requires values, scale_rows, and scale_mma"
            )
        x_q = input_rows_from_bases(
            x_q_values, x_q_scale_rows, x_q_scale_mma, groups=q.groups
        )
    else:
        x_q = MXFP8Rows(
            x_q_values,
            (
                None
                if x_q_scale_rows is None
                else x_q_scale_rows.view(torch.float8_e8m0fnu)
            ),
            _scale_bytes(x_q_scale_mma).view(torch.float8_e8m0fnu),
        )
    state.run_prequantized(
        x_q=x_q,
        weights=packed,
        scratch=scratch,
        out=out,
        return_3d=q.return_3d,
    )


@_run_prequantized_out.register_fake
def _run_prequantized_out_fake(
    x_q_values: torch.Tensor,
    x_q_scale_rows: torch.Tensor | None,
    x_q_scale_mma: torch.Tensor,
    weights: list[torch.Tensor],
    scale_rows_a: torch.Tensor | None,
    scale_rows_b: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
    is_bases: bool = False,
) -> None:
    pass


# Public alias of the unpacked ``b12x::wo_projection_prequantized_out`` custom
# op for downstream custom-op wrappers that already hold flat weight/scale
# tensor lists and a plan handle.
run_prequantized_out_op = _run_prequantized_out


def run_prequantized_out(
    x_q: MXFP8Rows | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor,
    weights_or_scale_mma: Weights | torch.Tensor,
    weights: Weights | None = None,
    *,
    out: torch.Tensor,
    scratch: torch.Tensor,
    plan: Plan,
):
    """Write a prepared prequantized WO projection into output with caller-owned scratch.

    Accepts either:
    - ``run_prequantized_out(x_q, weights, *, out, scratch, plan)`` where ``x_q`` is an
      ``MXFP8Rows`` view bundle or a 3-tuple of contiguous base tensors
      ``(values_base, scale_rows_base, scale_mma_base)`` matching
      ``input_storage_shapes(tokens, weights.groups, weights.group_width)``; or
    - ``run_prequantized_out(x_q_values, x_q_scale_mma, weights, *, out, scratch, plan)``.
    """
    if isinstance(x_q, torch.Tensor):
        if weights is None or not isinstance(weights_or_scale_mma, torch.Tensor):
            raise TypeError(
                "run_prequantized_out(x_q_values, x_q_scale_mma, weights, ...) "
                "requires x_q_scale_mma tensor and weights"
            )
        x_q_values = x_q
        x_q_scale_rows = None
        x_q_scale_mma = _scale_bytes(weights_or_scale_mma)
        resolved_weights = weights
        is_bases = False
    else:
        if weights is not None:
            raise TypeError(
                "run_prequantized_out(x_q, weights, ...) received an unexpected third positional argument"
            )
        resolved_weights = weights_or_scale_mma
        if isinstance(x_q, tuple):
            if len(x_q) != 3:
                raise ValueError(
                    "prequantized WO base tuple must contain (values_base, scale_rows_base, scale_mma_base)"
                )
            x_q_values, x_q_scale_rows, x_q_scale_mma = x_q
            if x_q_scale_rows.dtype == torch.float8_e8m0fnu:
                x_q_scale_rows = x_q_scale_rows.view(torch.uint8)
            if x_q_scale_mma.dtype == torch.float8_e8m0fnu:
                x_q_scale_mma = _scale_bytes(x_q_scale_mma)
            is_bases = True
        else:
            x_q_values = x_q.values
            x_q_scale_rows = (
                None if x_q.scale_rows is None else x_q.scale_rows.view(torch.uint8)
            )
            x_q_scale_mma = _scale_bytes(x_q.scale_mma)
            is_bases = False
    operands, scale_rows_a, scale_rows_b, tiled_a, tiled_b = _unpack_weights_args(
        resolved_weights, plan
    )
    _run_prequantized_out(
        x_q_values,
        x_q_scale_rows,
        x_q_scale_mma,
        operands,
        scale_rows_a,
        scale_rows_b,
        tiled_a,
        tiled_b,
        out,
        scratch,
        plan.handle,
        is_bases,
    )
    return out


def allocate_persistent_flags(
    plan: Plan, *, device=None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Allocate dedicated pre-zeroed self-resetting split-K flags ``(woa_flags, wob_flags)`` for one call site."""
    state = require_prepared(plan, "gemm.wo_projection", device)
    return state.allocate_persistent_flags()


def bind(plan: Plan, **kwargs) -> Binding:
    """Bind caller-owned WO tensors and scratch to a ready plan."""
    source = kwargs.get("source_tgd")
    state = require_prepared(
        plan, "gemm.wo_projection", source.device if source is not None else None
    )
    return state.bind(plan=plan, **kwargs)


def bind_inv_rope(plan: Plan, **kwargs) -> InvRopeBinding:
    """Bind inverse-RoPE tensors and caller-owned scratch to a ready plan.

    The producer must keep every position in [0, cache rows), including
    padding, through replay. No device values are inspected here.
    """
    source = kwargs.get("o")
    state = require_prepared(
        plan, "gemm.wo_projection", source.device if source is not None else None
    )
    return state.bind_inv_rope(plan=plan, **kwargs)


def run(*, binding: Binding, plan: Plan, stream=None):
    """Run a prepared WO projection; declarations and raw bindings are rejected."""
    if not isinstance(binding, Binding) or binding.plan is not plan:
        raise ValueError("WO projection binding belongs to a different prepared plan")
    state = require_prepared(plan, "gemm.wo_projection", binding.source_tgd.device)
    return state.run(binding, stream=stream)


def run_inv_rope(
    *, binding: InvRopeBinding, plan: Plan, stream=None, skip_quantize_a: bool = False
):
    """Run a prepared inverse-RoPE WO projection."""
    if not isinstance(binding, InvRopeBinding) or binding.plan is not plan:
        raise ValueError(
            "WO projection inverse-RoPE binding belongs to a different prepared plan"
        )
    state = require_prepared(plan, "gemm.wo_projection", binding.o.device)
    return state.run_inv_rope(binding, stream=stream, skip_quantize_a=skip_quantize_a)


def run_prequantized(
    *,
    x_q: MXFP8Rows,
    weights: Weights,
    scratch,
    plan: Plan,
    out=None,
    return_3d: bool = False,
    stream=None,
):
    """Run a prepared WO projection directly from prequantized MXFP8Rows.

    Caller must supply ``weights`` and ``scratch`` allocated for this ``plan``.
    """
    state = require_prepared(plan, "gemm.wo_projection", x_q.values.device)
    return state.run_prequantized(
        x_q=x_q,
        weights=weights,
        scratch=scratch,
        out=out,
        return_3d=return_3d,
        stream=stream,
    )


def quantize_input(source_tgd, *, plan: Plan, out=None):
    state = require_prepared(plan, "gemm.wo_projection", source_tgd.device)
    return state.quantize_a(source_tgd, out=out)


def quantize_input_inv_rope(
    o,
    positions,
    cos_sin_cache,
    *,
    groups,
    heads_per_group,
    nope_dim=448,
    rope_dim=64,
    plan: Plan,
    out=None,
):
    state = require_prepared(plan, "gemm.wo_projection", o.device)
    return state.quantize_a_inv_rope(
        o,
        positions,
        cos_sin_cache,
        groups=groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        out=out,
    )


def quantize_input_b(tmp_trg, *, plan: Plan, out=None):
    state = require_prepared(plan, "gemm.wo_projection", tmp_trg.device)
    return state.quantize_b(tmp_trg, out=out)


SUPPORTS_QUANTIZE_C_MULTIROW = True
WOProjectionMXFP8Weights = Weights
WO_PROJECTION_SUPPORTS_PREQUANTIZED_OUT = True
WO_PROJECTION_SUPPORTS_SPLIT_WO_AB = True


def _single_matrix_parts(
    values: torch.Tensor,
    scale_mma: torch.Tensor,
    scale_rows: torch.Tensor | None,
    tiled: torch.Tensor | None,
) -> MXFP8Rows:
    return MXFP8Rows(
        values,
        None if scale_rows is None else scale_rows.view(torch.float8_e8m0fnu),
        _scale_bytes(scale_mma).view(torch.float8_e8m0fnu),
        tiled,
    )


@dataclass(frozen=True)
class _SplitInput:
    """Keep A's exact mutable operand and immutable dispatch metadata through B.

    The caller grants exclusive use of this slice from A through B. Use the
    same tensor object in both calls. FX orders the two mutations of scratch;
    functionalization may clone a separately passed read-only alias.
    """

    scratch: torch.Tensor
    tokens: int
    handle: int
    generation: int
    prequantized: bool
    address: int | None


def _split_input(plan, scratch, tokens, prequantized):
    # Dynamo guards object identity; a traced pointer must not become a constant.
    address = None if torch.compiler.is_compiling() else scratch.data_ptr()
    return _SplitInput(
        scratch,
        tokens,
        plan.handle,
        plan.prepared.state.generation,
        prequantized,
        address,
    )


def _check_split(dep, plan, scratch, out, prequantized):
    if (
        not isinstance(dep, _SplitInput)
        or dep.scratch is not scratch
        or (dep.address is not None and dep.address != scratch.data_ptr())
        or dep.handle != plan.handle
        or dep.tokens != out.shape[0]
        or dep.prequantized != prequantized
    ):
        raise ValueError("WO-B must consume WO-A's scratch, plan and token count")


@torch.library.custom_op(
    "b12x::wo_projection_prequantized_wo_a", mutates_args=("scratch",)
)
def _run_prequantized_wo_a(
    x_q_values: torch.Tensor,
    x_q_scale_mma: torch.Tensor,
    wo_a_values: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    scale_rows_a: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        scratch,
        (wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a),
        owner="WO prequantized wo_a scratch",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", x_q_values.device)
    wo_a = _single_matrix_parts(wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a)
    state.run_prequantized_wo_a(
        x_q_values=x_q_values,
        x_q_scale_mma=x_q_scale_mma,
        wo_a=wo_a,
        scratch=scratch,
    )


@_run_prequantized_wo_a.register_fake
def _run_prequantized_wo_a_fake(
    x_q_values,
    x_q_scale_mma,
    wo_a_values,
    wo_a_scale_mma,
    scale_rows_a,
    tiled_a,
    scratch,
    handle,
) -> None:
    pass


def run_prequantized_wo_a(
    x_q_values: torch.Tensor,
    x_q_scale_mma: torch.Tensor,
    wo_a: MXFP8Rows,
    *,
    scratch: torch.Tensor,
    plan: Plan,
) -> _SplitInput:
    """Run prequantized WO-A. Keep scratch exclusive and unchanged through WO-B."""
    scale_rows_a = (
        None if wo_a.scale_rows is None else wo_a.scale_rows.view(torch.uint8)
    )
    _run_prequantized_wo_a(
        x_q_values,
        _scale_bytes(x_q_scale_mma),
        wo_a.values,
        _scale_bytes(wo_a.scale_mma),
        scale_rows_a,
        wo_a.values_tiled,
        scratch,
        plan.handle,
    )
    return _split_input(plan, scratch, x_q_values.shape[0], True)


@torch.library.custom_op(
    "b12x::wo_projection_prequantized_wo_b", mutates_args=("out", "scratch")
)
def _run_prequantized_wo_b(
    tokens: int,
    generation: int,
    wo_b_values: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    scale_rows_b: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        out,
        (
            scratch,
            wo_b_values,
            wo_b_scale_mma,
            scale_rows_b,
            tiled_b,
        ),
        owner="WO prequantized wo_b output",
    )
    require_disjoint(
        scratch,
        (wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b),
        owner="WO prequantized wo_b scratch",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", out.device)
    if state.generation != generation or out.shape[0] != tokens:
        raise ValueError("WO-B producer generation or token count changed")
    q = plan.query
    wo_b = _single_matrix_parts(wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b)
    state.run_prequantized_wo_b(
        wo_b=wo_b,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
    )


@_run_prequantized_wo_b.register_fake
def _run_prequantized_wo_b_fake(
    tokens,
    generation,
    wo_b_values,
    wo_b_scale_mma,
    scale_rows_b,
    tiled_b,
    out,
    scratch,
    handle,
) -> None:
    pass


def run_prequantized_wo_b(
    wo_a_dep: _SplitInput,
    wo_b: MXFP8Rows,
    *,
    out: torch.Tensor,
    scratch: torch.Tensor,
    plan: Plan,
) -> torch.Tensor:
    """Run ONLY WO-B into ``out`` after ``run_prequantized_wo_a`` (ordered via ``wo_a_dep``)."""
    _check_split(wo_a_dep, plan, scratch, out, True)
    scale_rows_b = (
        None if wo_b.scale_rows is None else wo_b.scale_rows.view(torch.uint8)
    )
    _run_prequantized_wo_b(
        wo_a_dep.tokens,
        wo_a_dep.generation,
        wo_b.values,
        _scale_bytes(wo_b.scale_mma),
        scale_rows_b,
        wo_b.values_tiled,
        out,
        scratch,
        plan.handle,
    )
    return out


@torch.library.custom_op("b12x::wo_projection_wo_a", mutates_args=("scratch",))
def _run_wo_a(
    source: torch.Tensor,
    wo_a_values: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    scale_rows_a: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        scratch,
        (source, wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a),
        owner="WO wo_a scratch",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", source.device)
    wo_a = _single_matrix_parts(wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a)
    state.run_wo_a(source_tgd=source, wo_a=wo_a, scratch=scratch)


@_run_wo_a.register_fake
def _run_wo_a_fake(
    source,
    wo_a_values,
    wo_a_scale_mma,
    scale_rows_a,
    tiled_a,
    scratch,
    handle,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::wo_projection_wo_a_flags", mutates_args=("scratch", "flags")
)
def _run_wo_a_flags(
    source: torch.Tensor,
    wo_a_values: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    scale_rows_a: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        scratch,
        (source, flags, wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a),
        owner="WO wo_a scratch",
    )
    require_disjoint(
        flags,
        (source, wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a),
        owner="WO wo_a persistent flags",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", source.device)
    wo_a = _single_matrix_parts(wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a)
    state.run_wo_a(source_tgd=source, wo_a=wo_a, scratch=scratch, flags=flags)


@_run_wo_a_flags.register_fake
def _run_wo_a_flags_fake(
    source,
    wo_a_values,
    wo_a_scale_mma,
    scale_rows_a,
    tiled_a,
    scratch,
    flags,
    handle,
) -> None:
    pass


def run_wo_a(
    source: torch.Tensor,
    wo_a: MXFP8Rows,
    *,
    scratch: torch.Tensor,
    plan: Plan,
    flags: torch.Tensor | None = None,
) -> _SplitInput:
    """Run plain WO-A and return an opaque binding. Keep scratch exclusive through B."""
    scale_rows_a = (
        None if wo_a.scale_rows is None else wo_a.scale_rows.view(torch.uint8)
    )
    if flags is not None:
        _run_wo_a_flags(
            source,
            wo_a.values,
            wo_a.scale_mma.view(torch.uint8),
            scale_rows_a,
            wo_a.values_tiled,
            scratch,
            flags,
            plan.handle,
        )
        return _split_input(plan, scratch, source.shape[0], False)
    _run_wo_a(
        source,
        wo_a.values,
        _scale_bytes(wo_a.scale_mma),
        scale_rows_a,
        wo_a.values_tiled,
        scratch,
        plan.handle,
    )
    return _split_input(plan, scratch, source.shape[0], False)


@torch.library.custom_op("b12x::wo_projection_inv_rope_wo_a", mutates_args=("scratch",))
def _run_inv_rope_wo_a(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a_values: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    scale_rows_a: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        scratch,
        (
            o,
            positions,
            cos_sin_cache,
            wo_a_values,
            wo_a_scale_mma,
            scale_rows_a,
            tiled_a,
        ),
        owner="WO inverse-RoPE wo_a scratch",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", o.device)
    q = plan.query
    wo_a = _single_matrix_parts(wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a)
    state.run_inv_rope_wo_a(
        o=o,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        wo_a=wo_a,
        heads_per_group=q.heads_per_group,
        nope_dim=q.nope_dim,
        rope_dim=q.rope_dim,
        scratch=scratch,
    )


@_run_inv_rope_wo_a.register_fake
def _run_inv_rope_wo_a_fake(
    o,
    positions,
    cos_sin_cache,
    wo_a_values,
    wo_a_scale_mma,
    scale_rows_a,
    tiled_a,
    scratch,
    handle,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::wo_projection_inv_rope_wo_a_flags", mutates_args=("scratch", "flags")
)
def _run_inv_rope_wo_a_flags(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a_values: torch.Tensor,
    wo_a_scale_mma: torch.Tensor,
    scale_rows_a: torch.Tensor | None,
    tiled_a: torch.Tensor | None,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        scratch,
        (
            o,
            positions,
            cos_sin_cache,
            flags,
            wo_a_values,
            wo_a_scale_mma,
            scale_rows_a,
            tiled_a,
        ),
        owner="WO inverse-RoPE wo_a scratch",
    )
    require_disjoint(
        flags,
        (
            o,
            positions,
            cos_sin_cache,
            wo_a_values,
            wo_a_scale_mma,
            scale_rows_a,
            tiled_a,
        ),
        owner="WO inverse-RoPE wo_a persistent flags",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", o.device)
    q = plan.query
    wo_a = _single_matrix_parts(wo_a_values, wo_a_scale_mma, scale_rows_a, tiled_a)
    state.run_inv_rope_wo_a(
        o=o,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        wo_a=wo_a,
        heads_per_group=q.heads_per_group,
        nope_dim=q.nope_dim,
        rope_dim=q.rope_dim,
        scratch=scratch,
        flags=flags,
    )


@_run_inv_rope_wo_a_flags.register_fake
def _run_inv_rope_wo_a_flags_fake(
    o,
    positions,
    cos_sin_cache,
    wo_a_values,
    wo_a_scale_mma,
    scale_rows_a,
    tiled_a,
    scratch,
    flags,
    handle,
) -> None:
    pass


def run_inv_rope_wo_a(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wo_a: MXFP8Rows,
    *,
    scratch: torch.Tensor,
    plan: Plan,
    flags: torch.Tensor | None = None,
) -> _SplitInput:
    """Run inverse-RoPE WO-A. Keep scratch exclusive and unchanged through WO-B.

    Every device position must index a cache row, including padded tokens.
    """
    scale_rows_a = (
        None if wo_a.scale_rows is None else wo_a.scale_rows.view(torch.uint8)
    )
    if flags is not None:
        _run_inv_rope_wo_a_flags(
            o,
            positions,
            cos_sin_cache,
            wo_a.values,
            wo_a.scale_mma.view(torch.uint8),
            scale_rows_a,
            wo_a.values_tiled,
            scratch,
            flags,
            plan.handle,
        )
        return _split_input(plan, scratch, o.shape[0], False)
    _run_inv_rope_wo_a(
        o,
        positions,
        cos_sin_cache,
        wo_a.values,
        _scale_bytes(wo_a.scale_mma),
        scale_rows_a,
        wo_a.values_tiled,
        scratch,
        plan.handle,
    )
    return _split_input(plan, scratch, o.shape[0], False)


@torch.library.custom_op("b12x::wo_projection_wo_b", mutates_args=("out", "scratch"))
def _run_wo_b(
    tokens: int,
    generation: int,
    wo_b_values: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    scale_rows_b: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        out,
        (
            scratch,
            wo_b_values,
            wo_b_scale_mma,
            scale_rows_b,
            tiled_b,
        ),
        owner="WO wo_b output",
    )
    require_disjoint(
        scratch,
        (wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b),
        owner="WO wo_b scratch",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", out.device)
    if state.generation != generation or out.shape[0] != tokens:
        raise ValueError("WO-B producer generation or token count changed")
    q = plan.query
    wo_b = _single_matrix_parts(wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b)
    state.run_wo_b(
        wo_b=wo_b,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
    )


@_run_wo_b.register_fake
def _run_wo_b_fake(
    tokens,
    generation,
    wo_b_values,
    wo_b_scale_mma,
    scale_rows_b,
    tiled_b,
    out,
    scratch,
    handle,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::wo_projection_wo_b_flags", mutates_args=("out", "scratch", "flags")
)
def _run_wo_b_flags(
    tokens: int,
    generation: int,
    wo_b_values: torch.Tensor,
    wo_b_scale_mma: torch.Tensor,
    scale_rows_b: torch.Tensor | None,
    tiled_b: torch.Tensor | None,
    out: torch.Tensor,
    scratch: torch.Tensor,
    flags: torch.Tensor,
    handle: int,
) -> None:
    require_disjoint(
        out,
        (
            scratch,
            flags,
            wo_b_values,
            wo_b_scale_mma,
            scale_rows_b,
            tiled_b,
        ),
        owner="WO wo_b output",
    )
    require_disjoint(
        scratch,
        (flags, wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b),
        owner="WO wo_b scratch",
    )
    require_disjoint(
        flags,
        (wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b),
        owner="WO wo_b persistent flags",
    )
    plan = plan_from_handle(handle)
    state = require_prepared(plan, "gemm.wo_projection", out.device)
    if state.generation != generation or out.shape[0] != tokens:
        raise ValueError("WO-B producer generation or token count changed")
    q = plan.query
    wo_b = _single_matrix_parts(wo_b_values, wo_b_scale_mma, scale_rows_b, tiled_b)
    state.run_wo_b(
        wo_b=wo_b,
        out=out,
        scratch=scratch,
        return_3d=q.return_3d,
        flags=flags,
    )


@_run_wo_b_flags.register_fake
def _run_wo_b_flags_fake(
    tokens,
    generation,
    wo_b_values,
    wo_b_scale_mma,
    scale_rows_b,
    tiled_b,
    out,
    scratch,
    flags,
    handle,
) -> None:
    pass


def run_wo_b(
    wo_a_dep: _SplitInput,
    wo_b: MXFP8Rows,
    *,
    out: torch.Tensor,
    scratch: torch.Tensor,
    plan: Plan,
    flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ONLY WO-B into ``out`` after ``run_wo_a`` or ``run_inv_rope_wo_a``."""
    _check_split(wo_a_dep, plan, scratch, out, False)
    scale_rows_b = (
        None if wo_b.scale_rows is None else wo_b.scale_rows.view(torch.uint8)
    )
    if flags is not None:
        _run_wo_b_flags(
            wo_a_dep.tokens,
            wo_a_dep.generation,
            wo_b.values,
            wo_b.scale_mma.view(torch.uint8),
            scale_rows_b,
            wo_b.values_tiled,
            out,
            scratch,
            flags,
            plan.handle,
        )
        return out
    _run_wo_b(
        wo_a_dep.tokens,
        wo_a_dep.generation,
        wo_b.values,
        _scale_bytes(wo_b.scale_mma),
        scale_rows_b,
        wo_b.values_tiled,
        out,
        scratch,
        plan.handle,
    )
    return out


run_inv_rope_wo_b = run_wo_b


def prequantized_x_q_views(
    plan: Plan, *, scratch: torch.Tensor, tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x_q.values, x_q.scale_mma) views backed by WO scratch."""
    state = require_prepared(plan, "gemm.wo_projection", scratch.device)
    return state.prequantized_x_q_views(scratch=scratch, tokens=tokens)


def supports_prequantized(plan: Plan, device=None) -> bool:
    """Return True if this prepared WO plan consumes pre-quantized MXFP8 inputs."""
    state = require_prepared(plan, "gemm.wo_projection", device)
    return bool(state.supports_prequantized)


def is_supported(device=None) -> bool:
    return default_is_supported(device, requires=META.requires, allow_sm89=True)


__all__ = [
    "Caps",
    "Plan",
    "Binding",
    "InvRopeBinding",
    "Weights",
    "WOProjectionMXFP8Weights",
    "MXFP8Rows",
    "SUPPORTS_QUANTIZE_C_MULTIROW",
    "WO_PROJECTION_SUPPORTS_PREQUANTIZED_OUT",
    "WO_PROJECTION_SUPPORTS_SPLIT_WO_AB",
    "WoProjectionConfig",
    "WoProjectionQuery",
    "plan",
    "allocate_persistent_flags",
    "bind",
    "bind_inv_rope",
    "run",
    "run_out",
    "run_wo_a",
    "run_wo_b",
    "run_inv_rope",
    "run_inv_rope_out",
    "run_inv_rope_wo_a",
    "run_inv_rope_wo_b",
    "run_prequantized",
    "run_prequantized_out",
    "run_prequantized_out_op",
    "input_storage_shapes",
    "input_rows_from_bases",
    "run_prequantized_wo_a",
    "run_prequantized_wo_b",
    "prequantized_x_q_views",
    "supports_prequantized",
    "pack_weights",
    "quantize_input",
    "quantize_input_inv_rope",
    "quantize_input_b",
    "is_supported",
]
