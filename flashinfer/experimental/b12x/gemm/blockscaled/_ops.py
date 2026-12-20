"""Opaque prepared packed calls with exact caller-buffer mutation effects."""

from __future__ import annotations

import torch

from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x._lib.utils.device import cuda_stream_to_int
from ._preparation import (
    _resolve_plan_query,
    _rmsnorm_weight_dtype_name,
    _validate_rmsnorm_eps,
    resolve_blockscaled_output_dtype,
)


def _execute(
    source,
    values,
    scales,
    global_scale,
    activation_scale,
    workspace,
    out,
    global_scale_kind,
    stream,
    plan_handle,
    required_mode,
    expected_m=None,
    rmsnorm_weight=None,
    rmsnorm_eps=1e-6,
):
    rmsnorm_dtype = None
    if rmsnorm_weight is not None:
        if not isinstance(rmsnorm_weight, torch.Tensor):
            raise ValueError("rmsnorm_weight must be a torch.Tensor")
        rmsnorm_dtype = _rmsnorm_weight_dtype_name(rmsnorm_weight.dtype)
        _validate_rmsnorm_eps(rmsnorm_eps)
    declaration = plan_from_handle(plan_handle) if plan_handle else None
    if declaration is None:
        from ._preparation import heuristic_plan
        from ._tuning import BlockscaledQuery

        declaration = heuristic_plan(
            BlockscaledQuery(
                recipe="mxfp8"
                if values.dtype == torch.float8_e4m3fn
                else "mxfp4"
                if global_scale_kind == "none"
                else "nvfp4",
                num_tokens=source.numel() // source.shape[-1],
                in_features=source.shape[-1],
                padded_in_features=values.shape[-1]
                * (2 if values.dtype == torch.uint8 else 1),
                out_features=values.shape[0],
                output_dtype=(
                    str(out.dtype).removeprefix("torch.")
                    if out is not None
                    else "bfloat16"
                ),
                global_scale_kind=global_scale_kind,
                expected_m=expected_m,
                activation_mode=(
                    "a16"
                    if (
                        required_mode == "a16"
                        or (out is not None and out.dtype == torch.float32)
                    )
                    else "auto"
                ),
                activation_scale_available=activation_scale is not None,
                source_contiguous=source.is_contiguous(),
                source_aligned=(
                    source.data_ptr() % 16 == 0
                    and (
                        source.is_contiguous()
                        or (
                            source.ndim == 2
                            and source.stride(1) == 1
                            and source.stride(0) % 8 == 0
                        )
                    )
                ),
                output_mode="functional" if out is None else "provided",
                workspace_form="owned" if workspace is None else "provided",
                workspace_nbytes=None if workspace is None else workspace.numel(),
                rmsnorm_weight_dtype=rmsnorm_dtype,
            ),
            source.device,
        )
    state = require_prepared(declaration, "gemm.blockscaled_precision", source.device)
    resolve = getattr(state, "resolve", None)
    if resolve is not None:
        state = resolve(source)
    if required_mode != "any" and state.config.mode != required_mode:
        raise ValueError("this entry point requires an A16 prepared plan")
    if global_scale_kind != state.query.global_scale_kind:
        raise ValueError("weight scale semantics differ from prepared invocation")
    if state.query.recipe in ("mxfp8", "mxfp4") and scales.dtype == torch.uint8:
        scales = scales.view(torch.float8_e8m0fnu)
    return state.run(
        source,
        values,
        scales,
        global_scale,
        activation_scale=activation_scale,
        workspace=workspace,
        out=out,
        stream=stream,
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=rmsnorm_eps,
    )


def _metadata(source, values, plan_handle=0):
    declaration = plan_from_handle(plan_handle) if plan_handle != 0 else None
    if declaration is None:
        dtype = torch.bfloat16
    else:
        rows = (
            int(source.numel() // source.shape[-1])
            if source.ndim >= 1 and int(source.shape[-1]) > 0
            else None
        )
        query = _resolve_plan_query(declaration, rows=rows)
        recipe = getattr(query, "recipe", None)
        dtype = resolve_blockscaled_output_dtype(
            is_mxfp8_bf16=(recipe == "mxfp8"),
            plan=declaration,
            rows=rows,
        )
    return source.new_empty((*source.shape[:-1], values.shape[0]), dtype=dtype)


@torch.library.custom_op("b12x::blockscaled_bf16", mutates_args=())
def _functional(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        None,
        None,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_functional.register_fake
def _functional_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _metadata(source, values, plan_handle)


@torch.library.custom_op(
    "b12x::blockscaled_bf16_workspace", mutates_args=("workspace",)
)
def _functional_workspace(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        workspace,
        None,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_functional_workspace.register_fake
def _functional_workspace_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _metadata(source, values, plan_handle)


@torch.library.custom_op("b12x::blockscaled_bf16_out", mutates_args=("out",))
def _out(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        None,
        out,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_out.register_fake
def _out_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    del (
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        out,
        global_scale_kind,
        stream,
        plan_handle,
    )


@torch.library.custom_op(
    "b12x::blockscaled_bf16_out_workspace", mutates_args=("out", "workspace")
)
def _out_workspace(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        workspace,
        out,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@_out_workspace.register_fake
def _out_workspace_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    workspace: torch.Tensor,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    del (
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        out,
        workspace,
        global_scale_kind,
        stream,
        plan_handle,
    )


@torch.library.custom_op("b12x::blockscaled_bf16_rmsnorm", mutates_args=())
def _functional_rmsnorm(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        None,
        None,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=rmsnorm_eps,
    )


@_functional_rmsnorm.register_fake
def _functional_rmsnorm_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    del scales, global_scale, activation_scale, rmsnorm_weight, rmsnorm_eps
    del global_scale_kind, stream, required_mode, expected_m
    return _metadata(source, values, plan_handle)


@torch.library.custom_op(
    "b12x::blockscaled_bf16_rmsnorm_workspace", mutates_args=("workspace",)
)
def _functional_rmsnorm_workspace(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    return _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        workspace,
        None,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=rmsnorm_eps,
    )


@_functional_rmsnorm_workspace.register_fake
def _functional_rmsnorm_workspace_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    workspace: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> torch.Tensor:
    del scales, global_scale, activation_scale, workspace
    del rmsnorm_weight, rmsnorm_eps, global_scale_kind, stream, required_mode
    del expected_m
    return _metadata(source, values, plan_handle)


@torch.library.custom_op(
    "b12x::blockscaled_bf16_rmsnorm_out", mutates_args=("out",)
)
def _out_rmsnorm(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        None,
        out,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=rmsnorm_eps,
    )


@_out_rmsnorm.register_fake
def _out_rmsnorm_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    del (
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        out,
        rmsnorm_weight,
        rmsnorm_eps,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


@torch.library.custom_op(
    "b12x::blockscaled_bf16_rmsnorm_out_workspace",
    mutates_args=("out", "workspace"),
)
def _out_workspace_rmsnorm(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    workspace: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    _execute(
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        workspace,
        out,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
        rmsnorm_weight=rmsnorm_weight,
        rmsnorm_eps=rmsnorm_eps,
    )


@_out_workspace_rmsnorm.register_fake
def _out_workspace_rmsnorm_fake(
    source: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    activation_scale: torch.Tensor | None,
    out: torch.Tensor,
    workspace: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    global_scale_kind: str,
    stream: int | None,
    plan_handle: int,
    required_mode: str,
    expected_m: int | None = None,
) -> None:
    del (
        source,
        values,
        scales,
        global_scale,
        activation_scale,
        out,
        workspace,
        rmsnorm_weight,
        rmsnorm_eps,
        global_scale_kind,
        stream,
        plan_handle,
        required_mode,
        expected_m,
    )


def linear(
    source,
    values,
    scales,
    global_scale,
    *,
    plan: Plan,
    global_scale_kind: str,
    activation_global_scale=None,
    out=None,
    workspace=None,
    stream=None,
    required_mode="any",
    expected_m=None,
    rmsnorm_weight=None,
    rmsnorm_eps=1e-6,
):
    if scales.dtype == torch.float8_e8m0fnu:
        scales = scales.view(torch.uint8)
    args = (source, values, scales, global_scale, activation_global_scale)
    handle = 0 if plan is None else plan.handle
    if rmsnorm_weight is not None:
        from ._nvfp4_tc_gemv import _normalize_and_validate_stream
        from ._preparation import _validate_rmsnorm_weight_tensor

        _validate_rmsnorm_weight_tensor(
            rmsnorm_weight,
            in_features=source.shape[-1],
            device=source.device,
        )
        rmsnorm_eps_value = _validate_rmsnorm_eps(rmsnorm_eps)
        if (
            source.device.type == "cuda"
            and not hasattr(source, "fake_mode")
        ):
            stream_int = _normalize_and_validate_stream(
                stream,
                expected_device=source.device,
                ordinal=0 if source.device.index is None else int(source.device.index),
            )
        else:
            stream_int = cuda_stream_to_int(stream)
        if out is None:
            if workspace is None:
                return torch.ops.b12x.blockscaled_bf16_rmsnorm(
                    *args,
                    rmsnorm_weight,
                    rmsnorm_eps_value,
                    global_scale_kind,
                    stream_int,
                    handle,
                    required_mode,
                    expected_m,
                )
            return torch.ops.b12x.blockscaled_bf16_rmsnorm_workspace(
                *args,
                workspace,
                rmsnorm_weight,
                rmsnorm_eps_value,
                global_scale_kind,
                stream_int,
                handle,
                required_mode,
                expected_m,
            )
        if workspace is None:
            torch.ops.b12x.blockscaled_bf16_rmsnorm_out(
                *args,
                out,
                rmsnorm_weight,
                rmsnorm_eps_value,
                global_scale_kind,
                stream_int,
                handle,
                required_mode,
                expected_m,
            )
        else:
            torch.ops.b12x.blockscaled_bf16_rmsnorm_out_workspace(
                *args,
                out,
                workspace,
                rmsnorm_weight,
                rmsnorm_eps_value,
                global_scale_kind,
                stream_int,
                handle,
                required_mode,
                expected_m,
            )
        return out
    stream_int = cuda_stream_to_int(stream)
    if out is None:
        if workspace is None:
            return torch.ops.b12x.blockscaled_bf16(
                *args, global_scale_kind, stream_int, handle, required_mode, expected_m
            )
        return torch.ops.b12x.blockscaled_bf16_workspace(
            *args,
            workspace,
            global_scale_kind,
            stream_int,
            handle,
            required_mode,
            expected_m,
        )
    if workspace is None:
        torch.ops.b12x.blockscaled_bf16_out(
            *args, out, global_scale_kind, stream_int, handle, required_mode, expected_m
        )
    else:
        torch.ops.b12x.blockscaled_bf16_out_workspace(
            *args,
            out,
            workspace,
            global_scale_kind,
            stream_int,
            handle,
            required_mode,
            expected_m,
        )
    return out
