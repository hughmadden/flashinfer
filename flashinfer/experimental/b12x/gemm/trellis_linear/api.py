"""Public prepared API for :mod:`b12x.gemm.trellis_linear`."""

from __future__ import annotations

from typing import Optional

import torch

from ..._lib.gating import default_is_supported
from ...preparation import Plan
from ...preparation.types import require_prepared
from . import META
from ._hadamard import (
    hadamard_128,
    hadamard_128_multi_pre,
    hadamard_128_multi_pre_ref,
    hadamard_128_post_split,
    hadamard_128_post_split_ref,
    hadamard_128_ref,
    hadamard_128_swiglu_pre,
    hadamard_128_swiglu_pre_ref,
)
from ._tuning import TrellisQuery


def __getattr__(name):
    if name == "PreparedWeight":
        from ...moe._shared.kernels.w4a16.prepare import (
            PreparedTrellis256DenseWeight,
        )

        globals()["PreparedWeight"] = PreparedTrellis256DenseWeight
        return PreparedTrellis256DenseWeight
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def query_from_weight(*args, **kwargs):
    """Describe every fixed dense-Trellis execution semantic before preparation."""
    from ._preparation import query_from_weight as _impl

    return _impl(*args, **kwargs)


def plan(*args, **kwargs):
    """Declare an exact-M Trellis plan; all code is loaded by the session."""
    from ._preparation import plan as _impl

    return _impl(*args, **kwargs)


def prepare_weight(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    mcg: Optional[torch.Tensor] = None,
    mul1: Optional[torch.Tensor] = None,
    mul1_e4m3: Optional[torch.Tensor] = None,
    codebook: Optional[str | int] = None,
    params_dtype: torch.dtype = torch.float16,
    dummy_scale: Optional[torch.Tensor] = None,
    suh_down: Optional[torch.Tensor] = None,
) -> PreparedWeight:
    """Validate one native EXL3 dense weight and retain zero-copy views."""
    from ...moe._shared.kernels.w4a16.prepare import prepare_trellis256_dense_weight

    return prepare_trellis256_dense_weight(
        trellis,
        suh,
        svh,
        mcg=mcg,
        mul1=mul1,
        mul1_e4m3=mul1_e4m3,
        codebook=codebook,
        params_dtype=params_dtype,
        dummy_scale=dummy_scale,
        suh_down=suh_down,
    )


def prepare_pair_weight(
    payload: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    pair_kind: str,
    rate_axis: str,
    mcg: Optional[torch.Tensor] = None,
    mul1: Optional[torch.Tensor] = None,
    mul1_e4m3: Optional[torch.Tensor] = None,
    codebook: Optional[str | int] = None,
    params_dtype: torch.dtype = torch.float16,
    dummy_scale: Optional[torch.Tensor] = None,
) -> PreparedWeight:
    """Prepare one compact TP12 P24/P33 pair for the SM12x decoder."""
    from ...moe._shared.kernels.w4a16.prepare import (
        prepare_trellis256_pair_dense_weight,
    )

    return prepare_trellis256_pair_dense_weight(
        payload,
        suh,
        svh,
        pair_kind=pair_kind,
        rate_axis=rate_axis,
        mcg=mcg,
        mul1=mul1,
        mul1_e4m3=mul1_e4m3,
        codebook=codebook,
        params_dtype=params_dtype,
        dummy_scale=dummy_scale,
    )


def run(
    x: torch.Tensor,
    *,
    plan: Plan,
    output: Optional[torch.Tensor | tuple[torch.Tensor, ...]] = None,
    gemm_output: Optional[torch.Tensor] = None,
    input_f16: Optional[torch.Tensor] = None,
    rotated_f16: Optional[torch.Tensor] = None,
    rotated_compute: Optional[torch.Tensor] = None,
    gemm_output_f16: Optional[torch.Tensor] = None,
    output_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Run a session-prepared exact-M Trellis declaration."""
    state = require_prepared(plan, "gemm.trellis_linear", x.device)
    return state.run(
        x,
        output=output,
        gemm_output=gemm_output,
        input_f16=input_f16,
        rotated_f16=rotated_f16,
        rotated_compute=rotated_compute,
        gemm_output_f16=gemm_output_f16,
        output_f16=output_f16,
    )


def is_supported(device=None) -> bool:
    """True when the SM120/SM121 Trellis kernel stack is available."""
    return default_is_supported(device, requires=META.requires)


def clear_caches() -> None:
    """Clear unretained compiled W4A16 specializations."""
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        clear_w4a16_kernel_cache,
    )

    clear_w4a16_kernel_cache()


__all__ = list(META.entry_points)
