"""Compilation boundaries for mHC with fully caller-owned storage."""

import torch

from b12x.preparation.types import plan_from_handle, require_prepared

_BUFFER_FIELDS = ("partials", "y", "post_buffer", "comb_buffer", "out")


@torch.library.custom_op("b12x::mhc_bound", mutates_args=("buffers",))
def _bound(
    inputs: list[torch.Tensor],
    buffers: list[torch.Tensor],
    norm_weight: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    fn_bf16: torch.Tensor | None,
    operation: str,
    plan_handle: int,
    expected_m: int | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
) -> None:
    from . import _impl

    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "norm.mhc")
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=plan,
        expected_m=expected_m,
        pre_out=buffers[5] if len(buffers) == 6 else None,
        **dict(zip(_BUFFER_FIELDS, buffers[:5], strict=True)),
    )
    options = dict(
        binding=binding,
        _state=state,
        norm_weight=norm_weight,
        pre_mix=pre_mix,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
    )
    if operation == "pre":
        _impl._b12x_mhc_pre_impl(*inputs, **options)
    elif operation == "post_pre":
        _impl._b12x_mhc_post_pre_impl(*inputs, fn_bf16=fn_bf16, **options)
    else:
        raise ValueError("bound mHC requires pre or post_pre")


@_bound.register_fake
def _fake_bound(
    inputs,
    buffers,
    norm_weight,
    pre_mix,
    fn_bf16,
    operation,
    plan_handle,
    expected_m,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    pass


@torch.library.custom_op(
    "b12x::mhc_bound_mxfp8",
    mutates_args=("buffers", "fp8_values", "fp8_scale_mma"),
)
def _bound_mxfp8(
    inputs: list[torch.Tensor],
    buffers: list[torch.Tensor],
    norm_weight: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    fn_bf16: torch.Tensor | None,
    fp8_values: torch.Tensor,
    fp8_scale_mma: torch.Tensor,
    write_bf16: bool,
    min_amax: float,
    operation: str,
    plan_handle: int,
    expected_m: int | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
) -> None:
    from . import _impl

    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "norm.mhc")
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=plan,
        expected_m=expected_m,
        pre_out=buffers[5] if len(buffers) == 6 else None,
        **dict(zip(_BUFFER_FIELDS, buffers[:5], strict=True)),
    )
    options = dict(
        binding=binding,
        _state=state,
        norm_weight=norm_weight,
        pre_mix=pre_mix,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        fp8_values=fp8_values,
        fp8_scale_mma=fp8_scale_mma,
        write_bf16=write_bf16,
        min_amax=min_amax,
    )
    if operation == "pre":
        _impl._b12x_mhc_pre_impl(*inputs, **options)
    elif operation == "post_pre":
        _impl._b12x_mhc_post_pre_impl(*inputs, fn_bf16=fn_bf16, **options)
    else:
        raise ValueError("bound mHC MXFP8 requires pre or post_pre")


@_bound_mxfp8.register_fake
def _fake_bound_mxfp8(
    inputs,
    buffers,
    norm_weight,
    pre_mix,
    fn_bf16,
    fp8_values,
    fp8_scale_mma,
    write_bf16,
    min_amax,
    operation,
    plan_handle,
    expected_m,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    pass


@torch.library.custom_op(
    "b12x::mhc_post_pre_lagged_planned_inplace",
    mutates_args=("residual", "partials", "y", "post_out", "comb_out", "pre_out"),
)
def post_pre_lagged_inplace(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor | None,
    partials: torch.Tensor,
    y: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    pre_out: torch.Tensor,
    plan_handle: int,
    expected_m: int | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
) -> None:
    from . import _impl

    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "norm.mhc")
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=plan,
        expected_m=expected_m,
        partials=partials,
        y=y,
        post_buffer=post_out,
        comb_buffer=comb_out,
        out=residual,
        pre_out=pre_out,
    )
    _impl._b12x_mhc_post_pre_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        fn_bf16=fn_bf16,
        norm_weight=norm_weight,
        pre_mix=pre_mix,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        binding=binding,
        _state=state,
    )


@post_pre_lagged_inplace.register_fake
def _fake_post_pre_lagged_inplace(
    x,
    residual,
    prev_post,
    prev_comb,
    fn,
    hc_scale,
    hc_base,
    fn_bf16,
    pre_mix,
    norm_weight,
    partials,
    y,
    post_out,
    comb_out,
    pre_out,
    plan_handle,
    expected_m,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    pass


@torch.library.custom_op(
    "b12x::mhc_post_pre_planned_inplace",
    mutates_args=("residual", "partials", "y", "post_out", "comb_out"),
)
def post_pre_inplace(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    partials: torch.Tensor,
    y: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    plan_handle: int,
    expected_m: int | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
) -> None:
    from . import _impl

    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "norm.mhc")
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=plan,
        expected_m=expected_m,
        partials=partials,
        y=y,
        post_buffer=post_out,
        comb_buffer=comb_out,
        out=residual,
        pre_out=None,
    )
    _impl._b12x_mhc_post_pre_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        fn_bf16=fn_bf16,
        norm_weight=norm_weight,
        pre_mix=None,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        binding=binding,
        _state=state,
    )


@post_pre_inplace.register_fake
def _fake_post_pre_inplace(
    x,
    residual,
    prev_post,
    prev_comb,
    fn,
    hc_scale,
    hc_base,
    fn_bf16,
    norm_weight,
    partials,
    y,
    post_out,
    comb_out,
    plan_handle,
    expected_m,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    pass


@torch.library.custom_op(
    "b12x::mhc_post_pre_lagged_planned_inplace_mxfp8",
    mutates_args=(
        "residual",
        "partials",
        "y",
        "post_out",
        "comb_out",
        "pre_out",
        "fp8_values",
        "fp8_scale_mma",
    ),
)
def post_pre_lagged_inplace_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    fn_bf16: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor | None,
    partials: torch.Tensor,
    y: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    pre_out: torch.Tensor,
    fp8_values: torch.Tensor,
    fp8_scale_mma: torch.Tensor,
    write_bf16: bool,
    min_amax: float,
    plan_handle: int,
    expected_m: int | None,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_eps: float,
) -> None:
    from . import _impl

    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "norm.mhc")
    binding = _impl.B12XMHCBinding(
        state=state,
        plan=plan,
        expected_m=expected_m,
        partials=partials,
        y=y,
        post_buffer=post_out,
        comb_buffer=comb_out,
        out=residual,
        pre_out=pre_out,
    )
    _impl._b12x_mhc_post_pre_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        hc_scale,
        hc_base,
        fn_bf16=fn_bf16,
        norm_weight=norm_weight,
        pre_mix=pre_mix,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        norm_eps=norm_eps,
        binding=binding,
        fp8_values=fp8_values,
        fp8_scale_mma=fp8_scale_mma,
        write_bf16=write_bf16,
        min_amax=min_amax,
        _state=state,
    )


@post_pre_lagged_inplace_mxfp8.register_fake
def _fake_post_pre_lagged_inplace_mxfp8(
    x,
    residual,
    prev_post,
    prev_comb,
    fn,
    hc_scale,
    hc_base,
    fn_bf16,
    pre_mix,
    norm_weight,
    partials,
    y,
    post_out,
    comb_out,
    pre_out,
    fp8_values,
    fp8_scale_mma,
    write_bf16,
    min_amax,
    plan_handle,
    expected_m,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    pass


def _is_same_tensor_inplace(out: torch.Tensor, residual: torch.Tensor) -> bool:
    from ._impl import is_same_row_inplace

    return is_same_row_inplace(out, residual)


def complete(binding, pre_mix):
    return (
        binding is not None
        and all(getattr(binding, field) is not None for field in _BUFFER_FIELDS)
        and (pre_mix is None or binding.pre_out is not None)
    )


def run(
    binding,
    inputs,
    *,
    operation,
    norm_weight,
    pre_mix,
    fn_bf16=None,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
    **outputs,
):
    if binding.state is not require_prepared(binding.plan, "norm.mhc"):
        raise ValueError("binding and plan have different prepared states")
    extras = [name for name, value in outputs.items() if value is not None]
    if extras:
        raise ValueError(
            "mHC binding owns scratch and output buffers; do not also pass "
            + ", ".join(extras)
        )
    if operation == "post_pre" and _is_same_tensor_inplace(binding.out, inputs[1]):
        x, residual, prev_post, prev_comb, fn, hc_scale, hc_base = inputs
        if pre_mix is not None:
            post_pre_lagged_inplace(
                x,
                residual,
                prev_post,
                prev_comb,
                fn,
                hc_scale,
                hc_base,
                fn_bf16,
                pre_mix,
                norm_weight,
                binding.partials,
                binding.y,
                binding.post_buffer,
                binding.comb_buffer,
                binding.pre_out,
                binding.plan.handle,
                binding.expected_m,
                float(rms_eps),
                float(hc_eps),
                int(sinkhorn_iters),
                float(norm_eps),
            )
        else:
            post_pre_inplace(
                x,
                residual,
                prev_post,
                prev_comb,
                fn,
                hc_scale,
                hc_base,
                fn_bf16,
                norm_weight,
                binding.partials,
                binding.y,
                binding.post_buffer,
                binding.comb_buffer,
                binding.plan.handle,
                binding.expected_m,
                float(rms_eps),
                float(hc_eps),
                int(sinkhorn_iters),
                float(norm_eps),
            )
    else:
        buffers = [getattr(binding, field) for field in _BUFFER_FIELDS]
        if binding.pre_out is not None:
            buffers.append(binding.pre_out)
        _bound(
            list(inputs),
            buffers,
            norm_weight,
            pre_mix,
            fn_bf16,
            operation,
            binding.plan.handle,
            binding.expected_m,
            float(rms_eps),
            float(hc_eps),
            int(sinkhorn_iters),
            float(norm_eps),
        )
    tokens = inputs[0 if operation == "pre" else 1].shape[0]
    return tuple(
        value if value.shape[0] == tokens else value[:tokens]
        for value in (binding.out, binding.post_buffer, binding.comb_buffer, binding.y)
    )


@torch.library.custom_op("b12x::mhc_post_out", mutates_args=("out",))
def post(
    x: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    out: torch.Tensor,
    plan_handle: int,
) -> None:
    from . import _impl

    _impl._b12x_mhc_post_impl(
        x,
        residual,
        prev_post,
        prev_comb,
        out=out,
        _state=_impl._prepared_state(
            plan_from_handle(plan_handle), output_mode="provided"
        ),
    )


@post.register_fake
def _fake_post(x, residual, prev_post, prev_comb, out, plan_handle):
    pass
