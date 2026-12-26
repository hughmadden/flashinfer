"""Zero-copy storage contracts for pointer-based dense GEMM launches."""

import torch

from b12x._lib import gating
from b12x._lib.intrinsics.reference import as_grouped_scale_view_mx


def _span_bytes(tensor):
    # Positive-stride views can include row padding. Count through the last
    # addressed element, not just the number of logical elements.
    if not tensor.numel():
        return 0
    if tensor.is_contiguous():
        return tensor.nbytes
    return tensor.element_size() * (
        1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    )


def _require_backing(tensor):
    span = _span_bytes(tensor)
    if (
        tensor.storage_offset() * tensor.element_size() + span
        > tensor.untyped_storage().nbytes()
    ):
        raise ValueError("dense tensor exceeds its backing storage")
    return span


def _has_real_storage(tensor):
    return not (tensor.is_meta or hasattr(tensor, "fake_mode"))


def _require_dense_value(
    tensor, shape, dtype, device, name, *, allow_row_stride: bool = False
):
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(f"{name} differs from prepared dense shape, dtype, or device")
    # Pointer-based launchers use physical [L,M,K] / [L,M,N], ignoring strides
    # on singleton axes. Reject padded rows rather than silently misaddress them
    # unless the caller prepared the strictly scoped strided_a=True variant.
    if allow_row_stride:
        if shape[2] != 1:
            raise ValueError(f"{name} strided row layout requires L == 1")
        if shape[1] > 1 and tensor.stride(1) != 1:
            raise ValueError(f"{name} must be contiguous along the inner dimension")
        row_stride = int(tensor.stride(0))
        elem_bytes = tensor.element_size()
        if shape[0] > 1 and (
            row_stride < shape[1] or (row_stride * elem_bytes) % 16 != 0
        ):
            raise ValueError(
                f"{name} row stride must be >= {shape[1]} and 16-byte aligned, "
                f"got {row_stride}"
            )
    else:
        strides = (shape[1], 1, shape[0] * shape[1])
        if any(
            size > 1 and actual != expected
            for size, actual, expected in zip(shape, tensor.stride(), strides)
        ):
            raise ValueError(f"{name} must retain the prepared group-major layout")
    _require_backing(tensor)
    if tensor.numel() and _has_real_storage(tensor) and tensor.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def _overlap(a, b):
    if (
        not a.numel()
        or not b.numel()
        or not _has_real_storage(a)
        or not _has_real_storage(b)
        or a.device != b.device
    ):
        return False
    a_span, b_span = _require_backing(a), _require_backing(b)
    return a.data_ptr() < b.data_ptr() + b_span and b.data_ptr() < a.data_ptr() + a_span


def check_mxfp8_outputs(values, rows, mma):
    """Each enabled store needs disjoint, dense storage on the same device."""
    if mma.device != values.device or (
        rows is not None and rows.device != values.device
    ):
        raise ValueError("MXFP8 outputs must be on the same device")
    if _overlap(values, mma) or (
        rows is not None and (_overlap(rows, values) or _overlap(rows, mma))
    ):
        raise ValueError("MXFP8 destination values and scales must not overlap")


def mxfp8_scale_view(
    scale,
    rows,
    k,
    device,
    *,
    groups=1,
    physical=False,
    allow_flat=False,
    allow_linear=None,
):
    """Validate before interpreting bytes. Rank three always means linear UE8M0.

    Tiled bases have physical order [L, row tiles, K tiles, 32, 4, 4].
    Dense GEMM consumes the corresponding permuted view, never a repack.
    """
    _require_backing(scale)
    if (
        k <= 0
        or k % 32
        or scale.device != device
        or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or (scale.numel() and _has_real_storage(scale) and scale.data_ptr() % 16)
    ):
        raise ValueError("MXFP8 scales require aligned UE8M0 storage on the operand device")
    if scale.ndim == 3:
        if allow_linear is None:
            allow_linear = gating.is_sm89(device)
        if (
            not allow_linear
            or scale.shape != (groups, rows, k // 32)
            or not scale.is_contiguous()
        ):
            raise ValueError(
                "linear MXFP8 scales require SM89 and contiguous [L, rows, K/32] storage"
            )
        return scale.view(torch.float8_e8m0fnu)
    rt, kt = (rows + 127) // 128, (k + 127) // 128
    if allow_flat and scale.ndim in (1, 2):
        if not scale.is_contiguous() or scale.numel() != groups * rt * kt * 512:
            raise ValueError("incorrect F8_128x4 scale storage size or stride")
        return as_grouped_scale_view_mx(scale.view(groups, -1), rows, k)
    if physical:
        if scale.shape != (groups, rt, kt, 32, 4, 4) or not scale.is_contiguous():
            raise ValueError("MXFP8 scales require contiguous physical F8_128x4 storage")
        scale = scale.permute(3, 4, 1, 5, 2, 0)
    elif scale.shape != (32, 4, rt, 4, kt, groups) or not scale.permute(
        5, 2, 4, 0, 1, 3
    ).is_contiguous():
        raise ValueError("MXFP8 scales require the canonical logical F8_128x4 layout")
    return scale.view(torch.float8_e8m0fnu)


def validate_sm89_operands(a, b, sfa, sfb, m, n, k, groups, *, plain_fp8=False):
    """Ada addresses values as contiguous group-major matrices, without pitch arguments."""
    _require_dense_value(a, (m, k, groups), torch.float8_e4m3fn, a.device, "A")
    _require_dense_value(b, (n, k, groups), torch.float8_e4m3fn, a.device, "B")
    if not plain_fp8:
        for rows, scale in ((m, sfa), (n, sfb)):
            mxfp8_scale_view(scale, rows, k, a.device, groups=groups, allow_linear=True)


def validate_quantized_c(values, rows, mma, m, width, device, *, write_rows):
    """The MMA and optional linear stores have independent byte addresses."""
    if values is None or mma is None or (write_rows and rows is None):
        raise ValueError("quantized C output tensors are required")
    mxfp8_scale_view(mma, m, width, device, allow_linear=False)
    for tensor, cols, dtype in (
        (values, width, torch.float8_e4m3fn),
        (rows if write_rows else None, width // 32, torch.float8_e8m0fnu),
    ):
        if tensor is None:
            continue
        if (
            tensor.shape != (m, cols)
            or tensor.dtype != dtype
            or tensor.device != device
            or not tensor.is_contiguous()
            or (tensor.numel() and _has_real_storage(tensor) and tensor.data_ptr() % 16)
        ):
            raise ValueError("quantized C requires aligned contiguous MXFP8 output storage")
    check_mxfp8_outputs(values, rows if write_rows else None, mma)


def validate_sm89_call(
    a,
    b,
    sfa,
    sfb,
    out,
    *,
    c_dtype,
    plain_fp8,
    tiled_b,
    streamk,
    quantized_c,
    split,
    fused=False,
):
    """Apply the same pre-policy checks in direct and metadata lowering."""
    m, k, groups = a.shape
    n = b.shape[0]
    if streamk:
        raise ValueError("SM89 dense GEMM does not implement Stream-K")
    if tiled_b is not None:
        raise ValueError("SM89 dense GEMM requires compact group-major weights")
    validate_sm89_operands(a, b, sfa, sfb, m, n, k, groups, plain_fp8=plain_fp8)
    if out is not None:
        _require_dense_value(out, (m, n, groups), getattr(torch, c_dtype), a.device, "C")
    if quantized_c is not None:
        if fused:
            raise ValueError("SM89 quantized C cannot combine with residual or RoPE")
        validate_quantized_c(
            *quantized_c, m, n * groups, a.device, write_rows=quantized_c[1] is not None
        )
    if split is not None:
        validate_sm89_split(split, k, groups, epilogue=fused or quantized_c is not None)


def sm89_split_counts(k, groups, *, epilogue=False):
    """Each ungrouped FP32 partial plane needs at least one 128-wide K block."""
    if epilogue or groups != 1:
        return (1,)
    return tuple(s for s in (1, 2, 4) if s <= (k + 127) // 128)


def validate_sm89_split(slices, k, groups, *, epilogue=False):
    if type(slices) is not int or slices not in sm89_split_counts(
        k, groups, epilogue=epilogue
    ):
        raise ValueError(
            "SM89 split-K requires 1, 2 or 4 slices with a K block per slice; "
            "grouped and fused epilogues require one slice"
        )
