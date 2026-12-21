"""Storage contract for optional MXFP8 copies of MoE input rows."""

import torch


def validate_mxfp8_sidecars(
    a: torch.Tensor,
    values: torch.Tensor | None,
    scales: torch.Tensor | None,
    *,
    hidden_size: int | None = None,
    a_scales: torch.Tensor | None = None,
    scale_alignment: int = 4,
) -> bool:
    """Check the live prefix read through flat FC1 pointers, not row-sharded inputs."""
    if values is None and scales is None:
        return False
    if values is None or scales is None:
        raise ValueError(
            "MXFP8 prequant_a_values and prequant_a_scales must both be provided"
        )
    if a_scales is not None:
        raise ValueError("MXFP8 sidecars cannot be combined with a_scales")
    if a.ndim != 2 or a.shape[1] <= 0 or a.shape[1] % 32:
        raise ValueError("MXFP8 sidecars require [M, K] input with K divisible by 32")
    m, k = a.shape
    if hidden_size is not None and k != hidden_size:
        raise ValueError("MXFP8 sidecar input width differs from the launch width")
    for name, tensor, width, alignment in (
        ("prequant_a_values", values, k, 16),
        ("prequant_a_scales", scales, k // 32, scale_alignment),
    ):
        # Flat arenas and one-batch row views can have spare capacity, but
        # there is no stride argument for padding between adjacent rows.
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.uint8
            or tensor.device != a.device
            or not tensor.is_contiguous()
            or tensor.numel() < m * width
            or tensor.ndim not in (1, 2, 3)
            or (tensor.ndim == 3 and tensor.shape[0] != 1)
            or (tensor.ndim > 1 and tensor.shape[-1] != width)
        ):
            raise ValueError(
                f"MXFP8 {name} must be contiguous uint8 on {a.device} covering [{m}, {width}]"
            )
        # Tracing sees metadata only. The real custom op checks the actual
        # address (including any view offset) before capture or eager dispatch.
        if torch.compiler.is_compiling() or tensor.is_meta or hasattr(tensor, "fake_mode"):
            continue
        if tensor.storage_offset() + m * width > tensor.untyped_storage().nbytes():
            raise ValueError(f"MXFP8 {name} storage does not cover the live rows")
        if tensor.data_ptr() % alignment:
            raise ValueError(f"MXFP8 {name} must be {alignment}-byte aligned")
    return True
