"""Native EXL3-compatible 128-point Walsh-Hadamard transform.

The transform follows ``exllamav3_ext.had_r_128`` exactly:

* optional ``pre_scale`` is multiplied elementwise in the input dtype;
* a normalized 128-point Sylvester Hadamard transform is evaluated in FP32
  (7 butterfly stages in stride order ``1, 2, 4, 8, 16, 32, 64``);
* the result is multiplied by ``scale / sqrt(128)`` and rounded to the output
  dtype;
* optional ``post_scale`` is multiplied elementwise in the output dtype.

Unlike ``exllamav3_ext.had_r_128`` (which requires matching IO dtypes), the
Triton kernel fuses input/output dtype conversion with the transform, so
BF16 -> FP16 and FP16 -> BF16 rotations run in one pass without intermediate
copy kernels.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# EXL3 uses ``float r_scale = scale * 0.088388347648f`` (float32 bits 0x3DB504B5),
# identical to float32(1 / sqrt(128)).
_INV_SQRT_128 = tl.constexpr(0.08838834764831845)


@triton.jit
def _hadamard_128_stage(v, CHUNKS: tl.constexpr, STRIDE: tl.constexpr):
    OUTER: tl.constexpr = 128 // (2 * STRIDE)
    if STRIDE == 1:
        r = tl.reshape(v, (CHUNKS, OUTER, 2))
        a, b = tl.split(r)
        v = tl.reshape(tl.join(a + b, a - b), (CHUNKS, 128))
    else:
        r = tl.reshape(v, (CHUNKS, OUTER, 2, STRIDE))
        r = tl.permute(r, (0, 1, 3, 2))
        a, b = tl.split(r)
        r2 = tl.reshape(tl.join(a + b, a - b), (CHUNKS, OUTER, STRIDE, 2))
        r2 = tl.permute(r2, (0, 1, 3, 2))
        v = tl.reshape(r2, (CHUNKS, 128))
    return v


@triton.jit
def _hadamard_128_transform(v, CHUNKS: tl.constexpr):
    v = _hadamard_128_stage(v, CHUNKS, 1)
    v = _hadamard_128_stage(v, CHUNKS, 2)
    v = _hadamard_128_stage(v, CHUNKS, 4)
    v = _hadamard_128_stage(v, CHUNKS, 8)
    v = _hadamard_128_stage(v, CHUNKS, 16)
    v = _hadamard_128_stage(v, CHUNKS, 32)
    v = _hadamard_128_stage(v, CHUNKS, 64)
    return v


@triton.jit(
    do_not_specialize=["n_chunks", "chunks_per_row"],
    do_not_specialize_on_alignment=["pre_ptr", "post_ptr"],
)
def _hadamard_128_kernel(
    x_ptr,
    y_ptr,
    pre_ptr,
    post_ptr,
    n_chunks,
    chunks_per_row,
    scale,
    CHUNKS: tl.constexpr,
    APPLY_PRE: tl.constexpr,
    APPLY_POST: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk_idx = pid * CHUNKS + tl.arange(0, CHUNKS)
    chunk_mask = chunk_idx < n_chunks
    cols = tl.arange(0, 128)
    offs = chunk_idx[:, None] * 128 + cols[None, :]
    mask = chunk_mask[:, None]
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if APPLY_PRE:
        col_idx = (chunk_idx % chunks_per_row)[:, None] * 128 + cols[None, :]
        ps = tl.load(pre_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
        # Match __hmul2: round the product in the input dtype before the FP32
        # butterfly, which keeps FP16 parity bit-exact with exllamav3_ext.
        v = (v * ps).to(x_ptr.dtype.element_ty).to(tl.float32)
    v = _hadamard_128_transform(v, CHUNKS)
    v = v * (scale * _INV_SQRT_128)
    v = v.to(y_ptr.dtype.element_ty).to(tl.float32)
    if APPLY_POST:
        col_idx = (chunk_idx % chunks_per_row)[:, None] * 128 + cols[None, :]
        ps = tl.load(post_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
        v = (v * ps).to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + offs, v.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=["n_chunks", "chunks_per_row"],
    do_not_specialize_on_alignment=["suh_stack_ptr"],
)
def _hadamard_128_multi_pre_kernel(
    x_ptr,
    y_ptr,
    suh_stack_ptr,
    n_chunks,
    chunks_per_row,
    scale,
    CHUNKS: tl.constexpr,
    NUM_SLICES: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk_idx = pid * CHUNKS + tl.arange(0, CHUNKS)
    chunk_mask = chunk_idx < n_chunks
    cols = tl.arange(0, 128)
    offs = chunk_idx[:, None].to(tl.int64) * 128 + cols[None, :]
    col_idx = (chunk_idx % chunks_per_row)[:, None].to(tl.int64) * 128 + cols[None, :]
    mask = chunk_mask[:, None]
    x_val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    row_stride = chunks_per_row.to(tl.int64) * 128
    out_slice_stride = n_chunks.to(tl.int64) * 128
    r_scale = scale * _INV_SQRT_128
    for s in tl.static_range(NUM_SLICES):
        ps = tl.load(
            suh_stack_ptr + s * row_stride + col_idx, mask=mask, other=0.0
        ).to(tl.float32)
        v = (x_val * ps).to(x_ptr.dtype.element_ty).to(tl.float32)
        v = _hadamard_128_transform(v, CHUNKS)
        v = v * r_scale
        tl.store(
            y_ptr + s * out_slice_stride + offs,
            v.to(y_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit(
    do_not_specialize=["n_chunks", "chunks_per_row", "c0", "c1", "c2"],
    do_not_specialize_on_alignment=["post_ptr"],
)
def _hadamard_128_post_split_kernel(
    x_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    post_ptr,
    n_chunks,
    chunks_per_row,
    c0,
    c1,
    c2,
    scale,
    CHUNKS: tl.constexpr,
    NUM_OUTPUTS: tl.constexpr,
    APPLY_POST: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk_idx = pid * CHUNKS + tl.arange(0, CHUNKS)
    chunk_mask = chunk_idx < n_chunks
    row = chunk_idx // chunks_per_row
    col_chunk = chunk_idx % chunks_per_row
    cols = tl.arange(0, 128)
    mask = chunk_mask[:, None]

    in_offs = chunk_idx[:, None].to(tl.int64) * 128 + cols[None, :]
    v = tl.load(x_ptr + in_offs, mask=mask, other=0.0).to(tl.float32)
    v = _hadamard_128_transform(v, CHUNKS)
    v = v * (scale * _INV_SQRT_128)
    v = v.to(out0_ptr.dtype.element_ty).to(tl.float32)
    if APPLY_POST:
        svh_offs = col_chunk[:, None].to(tl.int64) * 128 + cols[None, :]
        ps = tl.load(post_ptr + svh_offs, mask=mask, other=0.0).to(tl.float32)
        v = (v * ps).to(out0_ptr.dtype.element_ty).to(tl.float32)
    out_val = v.to(out0_ptr.dtype.element_ty)

    row_i64 = row.to(tl.int64)
    col_i64 = col_chunk.to(tl.int64)
    c0_i64 = c0.to(tl.int64)
    c1_i64 = c1.to(tl.int64)

    m0 = chunk_mask & (col_chunk < c0)
    idx0 = tl.where(m0, row_i64 * c0_i64 + col_i64, 0)
    offs0 = idx0[:, None] * 128 + cols[None, :]
    tl.store(out0_ptr + offs0, out_val, mask=m0[:, None])

    if NUM_OUTPUTS == 2:
        m1 = chunk_mask & (col_chunk >= c0)
        idx1 = tl.where(m1, row_i64 * c1_i64 + (col_i64 - c0_i64), 0)
        offs1 = idx1[:, None] * 128 + cols[None, :]
        tl.store(out1_ptr + offs1, out_val, mask=m1[:, None])
    else:
        c01 = c0 + c1
        c01_i64 = c01.to(tl.int64)
        c2_i64 = c2.to(tl.int64)

        m1 = chunk_mask & (col_chunk >= c0) & (col_chunk < c01)
        idx1 = tl.where(m1, row_i64 * c1_i64 + (col_i64 - c0_i64), 0)
        offs1 = idx1[:, None] * 128 + cols[None, :]
        tl.store(out1_ptr + offs1, out_val, mask=m1[:, None])

        m2 = chunk_mask & (col_chunk >= c01)
        idx2 = tl.where(m2, row_i64 * c2_i64 + (col_i64 - c01_i64), 0)
        offs2 = idx2[:, None] * 128 + cols[None, :]
        tl.store(out2_ptr + offs2, out_val, mask=m2[:, None])


@triton.jit(
    do_not_specialize=["n_chunks", "chunks_per_row"],
    do_not_specialize_on_alignment=["svh_gate_ptr", "svh_up_ptr", "suh_down_ptr"],
)
def _hadamard_128_swiglu_pre_kernel(
    gemm_gu_ptr,
    rot_down_ptr,
    svh_gate_ptr,
    svh_up_ptr,
    suh_down_ptr,
    n_chunks,
    chunks_per_row,
    scale,
    CHUNKS: tl.constexpr,
    ACT_IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk_idx = pid * CHUNKS + tl.arange(0, CHUNKS)
    chunk_mask = chunk_idx < n_chunks
    row = chunk_idx // chunks_per_row
    col_chunk = chunk_idx % chunks_per_row
    cols = tl.arange(0, 128)
    mask = chunk_mask[:, None]

    cpr_i64 = chunks_per_row.to(tl.int64)
    row_i64 = row.to(tl.int64)
    col_i64 = col_chunk.to(tl.int64)

    gate_offs = (row_i64 * (cpr_i64 * 2) + col_i64)[:, None] * 128 + cols[None, :]
    up_offs = gate_offs + cpr_i64 * 128
    col_idx = col_i64[:, None] * 128 + cols[None, :]
    out_offs = chunk_idx[:, None].to(tl.int64) * 128 + cols[None, :]
    r_scale = scale * _INV_SQRT_128

    # Gate backward Hadamard + svh_gate -> act_dtype
    g = tl.load(gemm_gu_ptr + gate_offs, mask=mask, other=0.0).to(tl.float32)
    g = _hadamard_128_transform(g, CHUNKS)
    g = g * r_scale
    if ACT_IS_FP16:
        g = g.to(tl.float16).to(tl.float32)
    else:
        g = g.to(tl.bfloat16).to(tl.float32)
    svh_g = tl.load(svh_gate_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
    if ACT_IS_FP16:
        g = (g * svh_g).to(tl.float16).to(tl.float32)
    else:
        g = (g * svh_g).to(tl.bfloat16).to(tl.float32)

    # Up backward Hadamard + svh_up -> act_dtype
    u = tl.load(gemm_gu_ptr + up_offs, mask=mask, other=0.0).to(tl.float32)
    u = _hadamard_128_transform(u, CHUNKS)
    u = u * r_scale
    if ACT_IS_FP16:
        u = u.to(tl.float16).to(tl.float32)
    else:
        u = u.to(tl.bfloat16).to(tl.float32)
    svh_u = tl.load(svh_up_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
    if ACT_IS_FP16:
        u = (u * svh_u).to(tl.float16).to(tl.float32)
    else:
        u = (u * svh_u).to(tl.bfloat16).to(tl.float32)

    # Non-fastmath FP32 SiLU -> act_dtype, then * u -> act_dtype (matches F.silu(g) * u)
    silu_g = tl.div_rn(g, 1.0 + tl.extra.cuda.libdevice.exp(-g))
    if ACT_IS_FP16:
        silu_g = silu_g.to(tl.float16).to(tl.float32)
        h = (silu_g * u).to(tl.float16).to(tl.float32)
    else:
        silu_g = silu_g.to(tl.bfloat16).to(tl.float32)
        h = (silu_g * u).to(tl.bfloat16).to(tl.float32)

    # Forward Hadamard + suh_down -> rot_down compute_dtype
    suh_d = tl.load(suh_down_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
    if ACT_IS_FP16:
        h = (h * suh_d).to(tl.float16).to(tl.float32)
    else:
        h = (h * suh_d).to(tl.bfloat16).to(tl.float32)
    h = _hadamard_128_transform(h, CHUNKS)
    h = h * r_scale
    tl.store(rot_down_ptr + out_offs, h.to(rot_down_ptr.dtype.element_ty), mask=mask)


def _kernel_config(n_chunks: int) -> tuple[int, int]:
    """Return (chunks_per_program, num_warps) for a launch size.

    Small shapes keep one 128-element chunk per single-warp CTA so the grid
    still fills the SMs; large shapes amortize launch/scheduling overhead with
    wider CTAs.  The same function is used by preparation warmup and runtime
    launch so the precompiled specialization always matches.
    """
    if n_chunks <= 1024:
        return 1, 1
    if n_chunks <= 8192:
        return 4, 4
    return 8, 8


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.bfloat16:
        return "bfloat16"
    raise TypeError(f"Hadamard I/O requires fp16 or bf16, got {dtype}")


def _validate_hadamard_128(
    x: torch.Tensor,
    y: torch.Tensor,
    pre_scale: torch.Tensor | None,
    post_scale: torch.Tensor | None,
    *,
    require_cuda: bool,
    require_contiguous: bool,
) -> tuple[int, int]:
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("hadamard_128 requires torch.Tensor inputs")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"hadamard_128 requires fp16 or bf16 input, got {x.dtype}")
    if y.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"hadamard_128 requires fp16 or bf16 output, got {y.dtype}")
    if x.device != y.device:
        raise ValueError("hadamard_128 input and output must share a device")
    if require_cuda and x.device.type != "cuda":
        raise ValueError("hadamard_128 requires CUDA tensors")
    if x.ndim < 1:
        raise ValueError("hadamard_128 requires a tensor with at least one dimension")
    if tuple(x.shape) != tuple(y.shape):
        raise ValueError(
            f"hadamard_128 output shape {tuple(y.shape)} differs from input "
            f"{tuple(x.shape)}"
        )
    width = int(x.shape[-1])
    if width <= 0 or width % 128 != 0:
        raise ValueError(
            "hadamard_128 requires a positive multiple of 128 in the last "
            f"dimension, got {width}"
        )
    if require_contiguous and (not x.is_contiguous() or not y.is_contiguous()):
        raise ValueError("hadamard_128 requires contiguous input and output tensors")
    for name, scale in (("pre_scale", pre_scale), ("post_scale", post_scale)):
        if scale is None:
            continue
        if not isinstance(scale, torch.Tensor):
            raise TypeError(f"hadamard_128 {name} must be a torch.Tensor or None")
        if scale.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(
                f"hadamard_128 {name} must be fp16, bf16, or fp32, got {scale.dtype}"
            )
        if scale.device != x.device:
            raise ValueError(f"hadamard_128 {name} must be on {x.device}")
        if tuple(scale.shape) != (width,):
            raise ValueError(
                f"hadamard_128 {name} must have shape {(width,)}, "
                f"got {tuple(scale.shape)}"
            )
        if require_contiguous and not scale.is_contiguous():
            raise ValueError(f"hadamard_128 {name} must be contiguous")
    return int(x.numel()), width


def _scale_pointer_args(x, pre_scale, post_scale):
    apply_pre = pre_scale is not None
    apply_post = post_scale is not None
    if apply_pre:
        pre_ptr = pre_scale
    elif apply_post:
        pre_ptr = post_scale
    else:
        pre_ptr = x
    if apply_post:
        post_ptr = post_scale
    else:
        post_ptr = pre_ptr
    return pre_ptr, post_ptr, apply_pre, apply_post


def hadamard_128(
    x: torch.Tensor,
    y: torch.Tensor,
    pre_scale: torch.Tensor | None = None,
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Apply the normalized 128-point Walsh-Hadamard transform ``y <- H(x)``.

    ``x`` and ``y`` may have different FP16/BF16 dtypes; the conversion is
    fused with the transform.  ``pre_scale``/``post_scale`` are optional
    length-``K`` vectors multiplied before/after the transform.
    """
    numel, width = _validate_hadamard_128(
        x,
        y,
        pre_scale,
        post_scale,
        require_cuda=True,
        require_contiguous=True,
    )
    if numel == 0:
        return None
    n_chunks = numel // 128
    chunks_per_row = width // 128
    chunks, num_warps = _kernel_config(n_chunks)
    pre_ptr, post_ptr, apply_pre, apply_post = _scale_pointer_args(
        x, pre_scale, post_scale
    )
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    _hadamard_128_kernel[grid](
        x,
        y,
        pre_ptr,
        post_ptr,
        n_chunks,
        chunks_per_row,
        float(scale),
        chunks,
        apply_pre,
        apply_post,
        num_warps=num_warps,
    )
    return None


def hadamard_128_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    pre_scale: torch.Tensor | None = None,
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Pure-PyTorch CPU/CUDA reference matching ``hadamard_128`` exactly.

    The butterfly stages use the same FP32 association order as the Triton
    kernel and ``exllamav3_ext.had_r_128``; pre/post scales and the output
    conversion round in the operand/output dtypes exactly like the kernel.
    """
    numel, width = _validate_hadamard_128(
        x,
        y,
        pre_scale,
        post_scale,
        require_cuda=False,
        require_contiguous=False,
    )
    if numel == 0:
        return None
    in_dtype = x.dtype
    out_dtype = y.dtype
    work = x.to(torch.float32)
    if pre_scale is not None:
        work = (work * pre_scale.to(torch.float32)).to(in_dtype).to(torch.float32)
    work = work.reshape(-1, 128)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        outer = 128 // (2 * stride)
        chunks = work.shape[0]
        reshaped = work.reshape(chunks, outer, 2, stride)
        even = reshaped[:, :, 0, :]
        odd = reshaped[:, :, 1, :]
        work = torch.stack((even + odd, even - odd), dim=2).reshape(chunks, 128)
    r_scale = torch.tensor(scale, dtype=torch.float32, device=x.device) * torch.tensor(
        0.088388347648, dtype=torch.float32, device=x.device
    )
    work = work * r_scale
    work = work.to(out_dtype).reshape(x.shape)
    if post_scale is not None:
        post = post_scale.to(torch.float32)
        work = (work.to(torch.float32) * post).to(out_dtype)
    y.copy_(work)
    return None


def resolve_hadamard_128(transform):
    """Resolve the transform used by a Trellis plan.

    ``None`` selects the native b12x kernel (no ``exllamav3_ext`` import).  An
    explicit callable or an object exposing ``had_r_128`` is preserved for
    compatibility.
    """
    if transform is None:
        return hadamard_128
    if not callable(transform):
        transform = getattr(transform, "had_r_128", None)
    if not callable(transform):
        raise TypeError("hadamard_128 must be callable or expose had_r_128")
    return transform


def _pointer_args_for_warmup(
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    n_chunks: int,
    chunks_per_row: int,
    apply_pre: bool,
    apply_post: bool,
):
    from triton.runtime.jit import MockTensor

    scale_pointer_dtype = scale_dtype if (apply_pre or apply_post) else in_dtype
    x = MockTensor(in_dtype, (n_chunks * 128,))
    y = MockTensor(out_dtype, (n_chunks * 128,))
    pre = MockTensor(scale_pointer_dtype, (chunks_per_row * 128,))
    post = MockTensor(scale_pointer_dtype, (chunks_per_row * 128,))
    return x, y, pre, post


def warmup_hadamard_128(
    *,
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    n_chunks: int,
    chunks_per_row: int,
    apply_pre: bool,
    apply_post: bool,
):
    """Plan or compile the exact Triton specialization used for these shapes.

    Called inside a b12x compile factory: under planning it returns a deferred
    carrier, under compilation it lowers, and during preparation it loads the
    already-compiled artifact without triggering a new compilation.
    """
    chunks, num_warps = _kernel_config(int(n_chunks))
    x, y, pre, post = _pointer_args_for_warmup(
        in_dtype,
        out_dtype,
        scale_dtype,
        int(n_chunks),
        int(chunks_per_row),
        bool(apply_pre),
        bool(apply_post),
    )
    grid = (triton.cdiv(int(n_chunks), chunks), 1, 1)
    return _hadamard_128_kernel.warmup(
        x,
        y,
        pre,
        post,
        int(n_chunks),
        int(chunks_per_row),
        1.0,
        chunks,
        bool(apply_pre),
        bool(apply_post),
        num_warps=num_warps,
        grid=grid,
    )


class _PreparedHadamard128MultiPre:
    """Prepared callable launching precompiled multi-slice pre-Hadamard kernels."""

    supports_mixed_dtype = True
    __b12x_native_hadamard__ = True

    def __init__(self, entries, carriers):
        self._entries = dict(entries)
        self._carriers = tuple(carriers)

    @property
    def program_carriers(self):
        return self._carriers

    @property
    def __b12x_dependencies__(self):
        return self._carriers

    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        suh_stack: torch.Tensor,
        scale: float = 1.0,
    ) -> None:
        if (
            not isinstance(x, torch.Tensor)
            or not isinstance(y, torch.Tensor)
            or not isinstance(suh_stack, torch.Tensor)
            or x.ndim != 2
            or suh_stack.ndim != 2
        ):
            return hadamard_128_multi_pre(x, y, suh_stack, scale)
        m, width = int(x.shape[0]), int(x.shape[1])
        num_slices = int(suh_stack.shape[0])
        if m == 0:
            return None
        if (
            width <= 0
            or width % 128 != 0
            or int(suh_stack.shape[1]) != width
            or num_slices not in (2, 3)
            or tuple(y.shape) not in ((num_slices * m, width), (num_slices, m, width))
        ):
            return hadamard_128_multi_pre(x, y, suh_stack, scale)
        chunks_per_row = width // 128
        n_chunks = m * chunks_per_row
        key = (
            x.dtype,
            y.dtype,
            suh_stack.dtype,
            n_chunks,
            chunks_per_row,
            num_slices,
        )
        entry = self._entries.get(key)
        if entry is None:
            return hadamard_128_multi_pre(x, y, suh_stack, scale)
        kernel, chunks = entry
        grid = (triton.cdiv(n_chunks, chunks), 1, 1)
        kernel[grid](
            x,
            y,
            suh_stack,
            n_chunks,
            chunks_per_row,
            float(scale),
            chunks,
            num_slices,
        )
        return None


class _PreparedHadamard128PostSplit:
    """Prepared callable launching precompiled post-Hadamard split kernels."""

    supports_mixed_dtype = True
    __b12x_native_hadamard__ = True

    def __init__(self, entries, carriers):
        self._entries = dict(entries)
        self._carriers = tuple(carriers)

    @property
    def program_carriers(self):
        return self._carriers

    @property
    def __b12x_dependencies__(self):
        return self._carriers

    def __call__(
        self,
        x: torch.Tensor,
        outputs: tuple[torch.Tensor, ...],
        post_scale: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or not isinstance(outputs, (tuple, list))
            or len(outputs) not in (2, 3)
        ):
            return hadamard_128_post_split(x, outputs, post_scale, scale)
        m, width = int(x.shape[0]), int(x.shape[1])
        if m == 0:
            return None
        num_outputs = len(outputs)
        out0 = outputs[0]
        out1 = outputs[1]
        out2 = outputs[2] if num_outputs == 3 else out1
        if (
            not isinstance(out0, torch.Tensor)
            or not isinstance(out1, torch.Tensor)
            or not isinstance(out2, torch.Tensor)
            or out0.ndim != 2
            or out1.ndim != 2
            or out2.ndim != 2
            or int(out0.shape[0]) != m
            or int(out1.shape[0]) != m
            or int(out2.shape[0]) != m
            or out0.dtype != out1.dtype
            or out0.dtype != out2.dtype
        ):
            return hadamard_128_post_split(x, outputs, post_scale, scale)
        n0 = int(out0.shape[1])
        n1 = int(out1.shape[1])
        n2 = int(out2.shape[1]) if num_outputs == 3 else 0
        if (
            n0 <= 0
            or n1 <= 0
            or (num_outputs == 3 and n2 <= 0)
            or n0 % 128 != 0
            or n1 % 128 != 0
            or n2 % 128 != 0
            or n0 + n1 + n2 != width
        ):
            return hadamard_128_post_split(x, outputs, post_scale, scale)
        c0 = n0 // 128
        c1 = n1 // 128
        c2 = n2 // 128
        chunks_per_row = c0 + c1 + c2
        n_chunks = m * chunks_per_row
        key = (
            x.dtype,
            out0.dtype,
            post_scale.dtype if post_scale is not None else None,
            n_chunks,
            chunks_per_row,
            num_outputs,
        )
        entry = self._entries.get(key)
        if entry is None:
            return hadamard_128_post_split(x, outputs, post_scale, scale)
        kernel, chunks, apply_post = entry
        post_ptr = post_scale if apply_post else x
        grid = (triton.cdiv(n_chunks, chunks), 1, 1)
        kernel[grid](
            x,
            out0,
            out1,
            out2,
            post_ptr,
            n_chunks,
            chunks_per_row,
            c0,
            c1,
            c2,
            float(scale),
            chunks,
            num_outputs,
            apply_post,
        )
        return None


class _PreparedHadamard128SwigluPre:
    """Prepared callable launching precompiled fused post-Hadamard/SwiGLU/pre-Hadamard kernels."""

    supports_mixed_dtype = True
    __b12x_native_hadamard__ = True

    def __init__(self, entries, carriers):
        self._entries = dict(entries)
        self._carriers = tuple(carriers)

    @property
    def program_carriers(self):
        return self._carriers

    @property
    def __b12x_dependencies__(self):
        return self._carriers

    def __call__(
        self,
        gemm_gu: torch.Tensor,
        rot_down: torch.Tensor,
        svh_gate: torch.Tensor,
        svh_up: torch.Tensor,
        suh_down: torch.Tensor,
        *,
        act_dtype: torch.dtype = torch.bfloat16,
        scale: float = 1.0,
    ) -> None:
        if (
            not isinstance(gemm_gu, torch.Tensor)
            or not isinstance(rot_down, torch.Tensor)
            or not isinstance(svh_gate, torch.Tensor)
            or not isinstance(svh_up, torch.Tensor)
            or not isinstance(suh_down, torch.Tensor)
            or gemm_gu.ndim != 2
            or rot_down.ndim != 2
        ):
            return hadamard_128_swiglu_pre(
                gemm_gu,
                rot_down,
                svh_gate,
                svh_up,
                suh_down,
                act_dtype=act_dtype,
                scale=scale,
            )
        m, width_gu = int(gemm_gu.shape[0]), int(gemm_gu.shape[1])
        if m == 0:
            return None
        if width_gu % 256 != 0:
            return hadamard_128_swiglu_pre(
                gemm_gu,
                rot_down,
                svh_gate,
                svh_up,
                suh_down,
                act_dtype=act_dtype,
                scale=scale,
            )
        intermediate = width_gu // 2
        if tuple(rot_down.shape) != (m, intermediate):
            return hadamard_128_swiglu_pre(
                gemm_gu,
                rot_down,
                svh_gate,
                svh_up,
                suh_down,
                act_dtype=act_dtype,
                scale=scale,
            )
        chunks_per_row = intermediate // 128
        n_chunks = m * chunks_per_row
        key = (
            gemm_gu.dtype,
            rot_down.dtype,
            act_dtype,
            svh_gate.dtype,
            svh_up.dtype,
            suh_down.dtype,
            n_chunks,
            chunks_per_row,
        )
        entry = self._entries.get(key)
        if entry is None:
            return hadamard_128_swiglu_pre(
                gemm_gu,
                rot_down,
                svh_gate,
                svh_up,
                suh_down,
                act_dtype=act_dtype,
                scale=scale,
            )
        kernel, chunks, act_is_fp16 = entry
        grid = (triton.cdiv(n_chunks, chunks), 1, 1)
        kernel[grid](
            gemm_gu,
            rot_down,
            svh_gate,
            svh_up,
            suh_down,
            n_chunks,
            chunks_per_row,
            float(scale),
            chunks,
            act_is_fp16,
        )
        return None


def _validate_hadamard_128_multi_pre(
    x: torch.Tensor,
    y: torch.Tensor,
    suh_stack: torch.Tensor,
    *,
    require_cuda: bool,
    require_contiguous: bool,
) -> tuple[int, int, int]:
    if (
        not isinstance(x, torch.Tensor)
        or not isinstance(y, torch.Tensor)
        or not isinstance(suh_stack, torch.Tensor)
    ):
        raise TypeError("hadamard_128_multi_pre requires torch.Tensor inputs")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"hadamard_128_multi_pre requires fp16 or bf16 input, got {x.dtype}"
        )
    if y.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"hadamard_128_multi_pre requires fp16 or bf16 output, got {y.dtype}"
        )
    if suh_stack.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(
            "hadamard_128_multi_pre suh_stack must be fp16, bf16, or fp32, "
            f"got {suh_stack.dtype}"
        )
    if x.device != y.device or suh_stack.device != x.device:
        raise ValueError("hadamard_128_multi_pre tensors must share a device")
    if require_cuda and x.device.type != "cuda":
        raise ValueError("hadamard_128_multi_pre requires CUDA tensors")
    if x.ndim != 2:
        raise ValueError(
            f"hadamard_128_multi_pre requires rank-2 x [M, K], got {tuple(x.shape)}"
        )
    m, width = int(x.shape[0]), int(x.shape[1])
    if width <= 0 or width % 128 != 0:
        raise ValueError(
            "hadamard_128_multi_pre requires K to be a positive multiple of 128, "
            f"got {width}"
        )
    if suh_stack.ndim != 2 or int(suh_stack.shape[0]) not in (2, 3) or int(suh_stack.shape[1]) != width:
        raise ValueError(
            f"hadamard_128_multi_pre suh_stack must have shape (S, {width}) with "
            f"S in (2, 3), got {tuple(suh_stack.shape)}"
        )
    num_slices = int(suh_stack.shape[0])
    if tuple(y.shape) not in ((num_slices * m, width), (num_slices, m, width)):
        raise ValueError(
            f"hadamard_128_multi_pre output must have shape {(num_slices * m, width)} "
            f"or {(num_slices, m, width)}, got {tuple(y.shape)}"
        )
    if require_contiguous and (
        not x.is_contiguous() or not y.is_contiguous() or not suh_stack.is_contiguous()
    ):
        raise ValueError(
            "hadamard_128_multi_pre requires contiguous x, y, and suh_stack"
        )
    return m, width, num_slices


def hadamard_128_multi_pre(
    x: torch.Tensor,
    y: torch.Tensor,
    suh_stack: torch.Tensor,
    scale: float = 1.0,
) -> None:
    """Read ``x [M, K]`` once and emit ``S in {2, 3}`` pre-scaled H128 outputs."""
    m, width, num_slices = _validate_hadamard_128_multi_pre(
        x, y, suh_stack, require_cuda=True, require_contiguous=True
    )
    if m == 0:
        return None
    chunks_per_row = width // 128
    n_chunks = m * chunks_per_row
    chunks, num_warps = _kernel_config(n_chunks)
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    _hadamard_128_multi_pre_kernel[grid](
        x,
        y,
        suh_stack,
        n_chunks,
        chunks_per_row,
        float(scale),
        chunks,
        num_slices,
        num_warps=num_warps,
    )
    return None


def hadamard_128_multi_pre_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    suh_stack: torch.Tensor,
    scale: float = 1.0,
) -> None:
    """Pure-PyTorch reference matching ``hadamard_128_multi_pre`` bit-exact."""
    m, width, num_slices = _validate_hadamard_128_multi_pre(
        x, y, suh_stack, require_cuda=False, require_contiguous=False
    )
    if m == 0:
        return None
    y_view = y.reshape(num_slices, m, width)
    for s in range(num_slices):
        hadamard_128_ref(x, y_view[s], suh_stack[s], None, scale)
    return None


def warmup_hadamard_128_multi_pre(
    *,
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    n_chunks: int,
    chunks_per_row: int,
    num_slices: int,
):
    """Plan or compile the exact Triton specialization for multi-slice pre-Hadamard."""
    from triton.runtime.jit import MockTensor

    num_slices = int(num_slices)
    if num_slices not in (2, 3):
        raise ValueError(
            f"warmup_hadamard_128_multi_pre requires num_slices in (2, 3), got {num_slices}"
        )
    n_chunks = int(n_chunks)
    chunks_per_row = int(chunks_per_row)
    chunks, num_warps = _kernel_config(n_chunks)
    x = MockTensor(in_dtype, (n_chunks * 128,))
    y = MockTensor(out_dtype, (num_slices * n_chunks * 128,))
    suh_stack = MockTensor(scale_dtype, (num_slices * chunks_per_row * 128,))
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    return _hadamard_128_multi_pre_kernel.warmup(
        x,
        y,
        suh_stack,
        n_chunks,
        chunks_per_row,
        1.0,
        chunks,
        num_slices,
        num_warps=num_warps,
        grid=grid,
    )


def make_prepared_hadamard_128_multi_pre(
    kernel,
    *,
    input_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    max_rows: int,
    in_features: int,
    num_slices: int,
) -> _PreparedHadamard128MultiPre:
    """Bind a compiled multi-pre specialization to a prepared callable."""
    rows = int(max_rows)
    in_features = int(in_features)
    num_slices = int(num_slices)
    chunks_per_row = in_features // 128
    n_chunks = rows * chunks_per_row
    chunks, _ = _kernel_config(n_chunks)
    entries = {
        (
            input_dtype,
            compute_dtype,
            scale_dtype,
            n_chunks,
            chunks_per_row,
            num_slices,
        ): (kernel, chunks),
    }
    return _PreparedHadamard128MultiPre(entries, (kernel,))


def _validate_hadamard_128_post_split(
    x: torch.Tensor,
    outputs: tuple[torch.Tensor, ...],
    post_scale: torch.Tensor | None,
    *,
    require_cuda: bool,
    require_contiguous: bool,
) -> tuple[int, tuple[int, ...]]:
    if not isinstance(x, torch.Tensor):
        raise TypeError("hadamard_128_post_split requires a torch.Tensor input")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"hadamard_128_post_split requires fp16 or bf16 input, got {x.dtype}"
        )
    if x.ndim != 2:
        raise ValueError(
            f"hadamard_128_post_split requires rank-2 x [M, N], got {tuple(x.shape)}"
        )
    if require_cuda and x.device.type != "cuda":
        raise ValueError("hadamard_128_post_split requires CUDA tensors")
    if require_contiguous and not x.is_contiguous():
        raise ValueError("hadamard_128_post_split requires contiguous x")
    if not isinstance(outputs, (tuple, list)) or len(outputs) not in (2, 3):
        raise ValueError("hadamard_128_post_split requires 2 or 3 output tensors")
    m, total_n = int(x.shape[0]), int(x.shape[1])
    out_dtype: torch.dtype | None = None
    widths: list[int] = []
    for idx, out in enumerate(outputs):
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"hadamard_128_post_split output[{idx}] must be a Tensor")
        if out.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError(
                f"hadamard_128_post_split output[{idx}] must be fp16 or bf16, "
                f"got {out.dtype}"
            )
        if out_dtype is None:
            out_dtype = out.dtype
        elif out.dtype != out_dtype:
            raise TypeError(
                "hadamard_128_post_split outputs must share a single dtype"
            )
        if out.device != x.device:
            raise ValueError(
                f"hadamard_128_post_split output[{idx}] must be on {x.device}"
            )
        if out.ndim != 2 or int(out.shape[0]) != m:
            raise ValueError(
                f"hadamard_128_post_split output[{idx}] must have shape ({m}, N_{idx}), "
                f"got {tuple(out.shape)}"
            )
        n_i = int(out.shape[1])
        if n_i <= 0 or n_i % 128 != 0:
            raise ValueError(
                f"hadamard_128_post_split output[{idx}] width must be a positive "
                f"multiple of 128, got {n_i}"
            )
        if require_contiguous and not out.is_contiguous():
            raise ValueError(
                f"hadamard_128_post_split output[{idx}] must be contiguous"
            )
        widths.append(n_i)
    if sum(widths) != total_n:
        raise ValueError(
            f"hadamard_128_post_split output widths {tuple(widths)} sum to "
            f"{sum(widths)}, expected {total_n}"
        )
    if post_scale is not None:
        if not isinstance(post_scale, torch.Tensor):
            raise TypeError("hadamard_128_post_split post_scale must be a Tensor or None")
        if post_scale.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(
                "hadamard_128_post_split post_scale must be fp16, bf16, or fp32, "
                f"got {post_scale.dtype}"
            )
        if post_scale.device != x.device:
            raise ValueError(
                f"hadamard_128_post_split post_scale must be on {x.device}"
            )
        if tuple(post_scale.shape) != (total_n,):
            raise ValueError(
                f"hadamard_128_post_split post_scale must have shape {(total_n,)}, "
                f"got {tuple(post_scale.shape)}"
            )
        if require_contiguous and not post_scale.is_contiguous():
            raise ValueError("hadamard_128_post_split post_scale must be contiguous")
    return m, tuple(widths)


def hadamard_128_post_split(
    x: torch.Tensor,
    outputs: tuple[torch.Tensor, ...],
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Apply backward H128 + optional post_scale and split into 2 or 3 contiguous outputs."""
    m, widths = _validate_hadamard_128_post_split(
        x, outputs, post_scale, require_cuda=True, require_contiguous=True
    )
    if m == 0:
        return None
    num_outputs = len(widths)
    c0 = widths[0] // 128
    c1 = widths[1] // 128
    c2 = widths[2] // 128 if num_outputs == 3 else 0
    chunks_per_row = c0 + c1 + c2
    n_chunks = m * chunks_per_row
    chunks, num_warps = _kernel_config(n_chunks)
    apply_post = post_scale is not None
    post_ptr = post_scale if apply_post else x
    out0 = outputs[0]
    out1 = outputs[1]
    out2 = outputs[2] if num_outputs == 3 else out1
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    _hadamard_128_post_split_kernel[grid](
        x,
        out0,
        out1,
        out2,
        post_ptr,
        n_chunks,
        chunks_per_row,
        c0,
        c1,
        c2,
        float(scale),
        chunks,
        num_outputs,
        apply_post,
        num_warps=num_warps,
    )
    return None


def hadamard_128_post_split_ref(
    x: torch.Tensor,
    outputs: tuple[torch.Tensor, ...],
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Pure-PyTorch reference matching ``hadamard_128_post_split`` bit-exact."""
    m, widths = _validate_hadamard_128_post_split(
        x, outputs, post_scale, require_cuda=False, require_contiguous=False
    )
    if m == 0:
        return None
    offset = 0
    for out, width in zip(outputs, widths):
        svh_slice = None if post_scale is None else post_scale[offset : offset + width]
        hadamard_128_ref(x[:, offset : offset + width], out, None, svh_slice, scale)
        offset += width
    return None


def warmup_hadamard_128_post_split(
    *,
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    max_rows: int,
    split_widths: tuple[int, ...],
    apply_post: bool = True,
):
    """Plan or compile the exact Triton specialization for post-Hadamard split."""
    from triton.runtime.jit import MockTensor

    split_widths = tuple(int(w) for w in split_widths)
    num_outputs = len(split_widths)
    if num_outputs not in (2, 3) or any(w <= 0 or w % 128 != 0 for w in split_widths):
        raise ValueError(
            "warmup_hadamard_128_post_split requires 2 or 3 positive 128-aligned "
            f"split widths, got {split_widths}"
        )
    rows = int(max_rows)
    c0 = split_widths[0] // 128
    c1 = split_widths[1] // 128
    c2 = split_widths[2] // 128 if num_outputs == 3 else 0
    chunks_per_row = c0 + c1 + c2
    n_chunks = rows * chunks_per_row
    chunks, num_warps = _kernel_config(n_chunks)
    x = MockTensor(in_dtype, (n_chunks * 128,))
    out0 = MockTensor(out_dtype, (rows * split_widths[0],))
    out1 = MockTensor(out_dtype, (rows * split_widths[1],))
    out2 = MockTensor(
        out_dtype,
        (rows * (split_widths[2] if num_outputs == 3 else split_widths[1]),),
    )
    post_ptr = MockTensor(
        scale_dtype if apply_post else in_dtype, (chunks_per_row * 128,)
    )
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    return _hadamard_128_post_split_kernel.warmup(
        x,
        out0,
        out1,
        out2,
        post_ptr,
        n_chunks,
        chunks_per_row,
        c0,
        c1,
        c2,
        1.0,
        chunks,
        num_outputs,
        bool(apply_post),
        num_warps=num_warps,
        grid=grid,
    )


def make_prepared_hadamard_128_post_split(
    kernel,
    *,
    compute_dtype: torch.dtype,
    output_dtype: torch.dtype,
    post_scale_dtype: torch.dtype | None,
    max_rows: int,
    split_widths: tuple[int, ...],
) -> _PreparedHadamard128PostSplit:
    """Bind a compiled post-split specialization to a prepared callable."""
    rows = int(max_rows)
    split_widths = tuple(int(w) for w in split_widths)
    num_outputs = len(split_widths)
    chunks_per_row = sum(split_widths) // 128
    n_chunks = rows * chunks_per_row
    chunks, _ = _kernel_config(n_chunks)
    apply_post = post_scale_dtype is not None
    entries = {
        (
            compute_dtype,
            output_dtype,
            post_scale_dtype,
            n_chunks,
            chunks_per_row,
            num_outputs,
        ): (kernel, chunks, apply_post),
    }
    return _PreparedHadamard128PostSplit(entries, (kernel,))


def _validate_hadamard_128_swiglu_pre(
    gemm_gu: torch.Tensor,
    rot_down: torch.Tensor,
    svh_gate: torch.Tensor,
    svh_up: torch.Tensor,
    suh_down: torch.Tensor,
    *,
    act_dtype: torch.dtype,
    require_cuda: bool,
    require_contiguous: bool,
) -> tuple[int, int]:
    if not all(
        isinstance(t, torch.Tensor)
        for t in (gemm_gu, rot_down, svh_gate, svh_up, suh_down)
    ):
        raise TypeError("hadamard_128_swiglu_pre requires torch.Tensor inputs")
    if gemm_gu.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"hadamard_128_swiglu_pre gemm_gu must be fp16 or bf16, got {gemm_gu.dtype}"
        )
    if rot_down.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"hadamard_128_swiglu_pre rot_down must be fp16 or bf16, got {rot_down.dtype}"
        )
    if act_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"hadamard_128_swiglu_pre act_dtype must be fp16 or bf16, got {act_dtype}"
        )
    if require_cuda and gemm_gu.device.type != "cuda":
        raise ValueError("hadamard_128_swiglu_pre requires CUDA tensors")
    if gemm_gu.ndim != 2:
        raise ValueError(
            f"hadamard_128_swiglu_pre gemm_gu must be rank-2 [M, 2*I], got {tuple(gemm_gu.shape)}"
        )
    m, width_gu = int(gemm_gu.shape[0]), int(gemm_gu.shape[1])
    if width_gu <= 0 or width_gu % 256 != 0:
        raise ValueError(
            "hadamard_128_swiglu_pre requires 2*I to be a positive multiple of 256, "
            f"got {width_gu}"
        )
    intermediate = width_gu // 2
    if rot_down.device != gemm_gu.device:
        raise ValueError(f"hadamard_128_swiglu_pre rot_down must be on {gemm_gu.device}")
    if tuple(rot_down.shape) != (m, intermediate):
        raise ValueError(
            f"hadamard_128_swiglu_pre rot_down must have shape {(m, intermediate)}, "
            f"got {tuple(rot_down.shape)}"
        )
    if require_contiguous and (not gemm_gu.is_contiguous() or not rot_down.is_contiguous()):
        raise ValueError("hadamard_128_swiglu_pre requires contiguous gemm_gu and rot_down")
    for name, vec in (
        ("svh_gate", svh_gate),
        ("svh_up", svh_up),
        ("suh_down", suh_down),
    ):
        if vec.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(
                f"hadamard_128_swiglu_pre {name} must be fp16, bf16, or fp32, "
                f"got {vec.dtype}"
            )
        if vec.device != gemm_gu.device:
            raise ValueError(
                f"hadamard_128_swiglu_pre {name} must be on {gemm_gu.device}"
            )
        if tuple(vec.shape) != (intermediate,):
            raise ValueError(
                f"hadamard_128_swiglu_pre {name} must have shape {(intermediate,)}, "
                f"got {tuple(vec.shape)}"
            )
        if require_contiguous and not vec.is_contiguous():
            raise ValueError(f"hadamard_128_swiglu_pre {name} must be contiguous")
    return m, intermediate


def hadamard_128_swiglu_pre(
    gemm_gu: torch.Tensor,
    rot_down: torch.Tensor,
    svh_gate: torch.Tensor,
    svh_up: torch.Tensor,
    suh_down: torch.Tensor,
    *,
    act_dtype: torch.dtype = torch.bfloat16,
    scale: float = 1.0,
) -> None:
    """Fused gate/up backward H128 + SwiGLU + down_proj forward H128 in registers."""
    m, intermediate = _validate_hadamard_128_swiglu_pre(
        gemm_gu,
        rot_down,
        svh_gate,
        svh_up,
        suh_down,
        act_dtype=act_dtype,
        require_cuda=True,
        require_contiguous=True,
    )
    if m == 0:
        return None
    chunks_per_row = intermediate // 128
    n_chunks = m * chunks_per_row
    chunks, num_warps = _kernel_config(n_chunks)
    act_is_fp16 = act_dtype == torch.float16
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    _hadamard_128_swiglu_pre_kernel[grid](
        gemm_gu,
        rot_down,
        svh_gate,
        svh_up,
        suh_down,
        n_chunks,
        chunks_per_row,
        float(scale),
        chunks,
        act_is_fp16,
        num_warps=num_warps,
    )
    return None


def hadamard_128_swiglu_pre_ref(
    gemm_gu: torch.Tensor,
    rot_down: torch.Tensor,
    svh_gate: torch.Tensor,
    svh_up: torch.Tensor,
    suh_down: torch.Tensor,
    *,
    act_dtype: torch.dtype = torch.bfloat16,
    scale: float = 1.0,
) -> None:
    """Pure-PyTorch reference matching ``hadamard_128_swiglu_pre`` exactly."""
    m, intermediate = _validate_hadamard_128_swiglu_pre(
        gemm_gu,
        rot_down,
        svh_gate,
        svh_up,
        suh_down,
        act_dtype=act_dtype,
        require_cuda=False,
        require_contiguous=False,
    )
    if m == 0:
        return None
    g = torch.empty((m, intermediate), dtype=act_dtype, device=gemm_gu.device)
    u = torch.empty((m, intermediate), dtype=act_dtype, device=gemm_gu.device)
    hadamard_128_ref(gemm_gu[:, :intermediate], g, None, svh_gate, scale)
    hadamard_128_ref(gemm_gu[:, intermediate:], u, None, svh_up, scale)
    act = torch.nn.functional.silu(g) * u
    hadamard_128_ref(act, rot_down, suh_down, None, scale)
    return None


def warmup_hadamard_128_swiglu_pre(
    *,
    in_dtype: torch.dtype,
    act_dtype: torch.dtype,
    out_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    n_chunks: int,
    chunks_per_row: int,
):
    """Plan or compile the exact Triton specialization for fused SwiGLU + down pre-Hadamard."""
    from triton.runtime.jit import MockTensor

    if act_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            f"warmup_hadamard_128_swiglu_pre act_dtype must be fp16 or bf16, got {act_dtype}"
        )
    n_chunks = int(n_chunks)
    chunks_per_row = int(chunks_per_row)
    chunks, num_warps = _kernel_config(n_chunks)
    act_is_fp16 = act_dtype == torch.float16
    gemm_gu = MockTensor(in_dtype, (2 * n_chunks * 128,))
    rot_down = MockTensor(out_dtype, (n_chunks * 128,))
    svh_gate = MockTensor(scale_dtype, (chunks_per_row * 128,))
    svh_up = MockTensor(scale_dtype, (chunks_per_row * 128,))
    suh_down = MockTensor(scale_dtype, (chunks_per_row * 128,))
    grid = (triton.cdiv(n_chunks, chunks), 1, 1)
    return _hadamard_128_swiglu_pre_kernel.warmup(
        gemm_gu,
        rot_down,
        svh_gate,
        svh_up,
        suh_down,
        n_chunks,
        chunks_per_row,
        1.0,
        chunks,
        act_is_fp16,
        num_warps=num_warps,
        grid=grid,
    )


def make_prepared_hadamard_128_swiglu_pre(
    kernel,
    *,
    compute_dtype: torch.dtype,
    act_dtype: torch.dtype,
    output_dtype: torch.dtype,
    svh_gate_dtype: torch.dtype,
    svh_up_dtype: torch.dtype,
    suh_down_dtype: torch.dtype,
    max_rows: int,
    intermediate_size: int,
) -> _PreparedHadamard128SwigluPre:
    """Bind a compiled SwiGLU-pre specialization to a prepared callable."""
    rows = int(max_rows)
    intermediate_size = int(intermediate_size)
    chunks_per_row = intermediate_size // 128
    n_chunks = rows * chunks_per_row
    chunks, _ = _kernel_config(n_chunks)
    act_is_fp16 = act_dtype == torch.float16
    entries = {
        (
            compute_dtype,
            output_dtype,
            act_dtype,
            svh_gate_dtype,
            svh_up_dtype,
            suh_down_dtype,
            n_chunks,
            chunks_per_row,
        ): (kernel, chunks, act_is_fp16),
    }
    return _PreparedHadamard128SwigluPre(entries, (kernel,))


class _PreparedHadamard128:
    """Prepared callable launching precompiled mixed-dtype Hadamard kernels."""

    supports_mixed_dtype = True
    __b12x_native_hadamard__ = True

    def __init__(
        self,
        entries,
        carriers,
        *,
        multi_pre: _PreparedHadamard128MultiPre | None = None,
        post_split: _PreparedHadamard128PostSplit | None = None,
        swiglu_pre: _PreparedHadamard128SwigluPre | None = None,
    ):
        self._entries = dict(entries)
        self._multi_pre = multi_pre
        self._post_split = post_split
        self._swiglu_pre = swiglu_pre
        all_carriers = []
        for candidate in carriers:
            if candidate is not None and all(
                candidate is not existing for existing in all_carriers
            ):
                all_carriers.append(candidate)
        for sub in (multi_pre, post_split, swiglu_pre):
            if sub is None:
                continue
            for candidate in sub.program_carriers:
                if candidate is not None and all(
                    candidate is not existing for existing in all_carriers
                ):
                    all_carriers.append(candidate)
        self._carriers = tuple(all_carriers)

    @property
    def program_carriers(self):
        return self._carriers

    @property
    def __b12x_dependencies__(self):
        return self._carriers

    def multi_pre(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        suh_stack: torch.Tensor,
        scale: float = 1.0,
    ) -> None:
        if self._multi_pre is not None:
            return self._multi_pre(x, y, suh_stack, scale)
        return hadamard_128_multi_pre(x, y, suh_stack, scale)

    def post_split(
        self,
        x: torch.Tensor,
        outputs: tuple[torch.Tensor, ...],
        post_scale: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        if self._post_split is not None:
            return self._post_split(x, outputs, post_scale, scale)
        return hadamard_128_post_split(x, outputs, post_scale, scale)

    def swiglu_pre(
        self,
        gemm_gu: torch.Tensor,
        rot_down: torch.Tensor,
        svh_gate: torch.Tensor,
        svh_up: torch.Tensor,
        suh_down: torch.Tensor,
        *,
        act_dtype: torch.dtype = torch.bfloat16,
        scale: float = 1.0,
    ) -> None:
        if self._swiglu_pre is not None:
            return self._swiglu_pre(
                gemm_gu,
                rot_down,
                svh_gate,
                svh_up,
                suh_down,
                act_dtype=act_dtype,
                scale=scale,
            )
        return hadamard_128_swiglu_pre(
            gemm_gu,
            rot_down,
            svh_gate,
            svh_up,
            suh_down,
            act_dtype=act_dtype,
            scale=scale,
        )

    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        pre_scale: torch.Tensor | None = None,
        post_scale: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> None:
        # Hot path: the Trellis execution already validates x/y and every
        # scratch buffer, so avoid repeating tensor checks on every linear.
        if (
            not isinstance(x, torch.Tensor)
            or not isinstance(y, torch.Tensor)
            or x.ndim < 1
            or tuple(x.shape) != tuple(y.shape)
        ):
            return hadamard_128(x, y, pre_scale, post_scale, scale)
        numel = int(x.numel())
        if numel == 0:
            return None
        width = int(x.shape[-1])
        if width <= 0 or width % 128 != 0 or numel % 128 != 0:
            return hadamard_128(x, y, pre_scale, post_scale, scale)
        n_chunks = numel // 128
        chunks_per_row = width // 128
        key = (
            x.dtype,
            y.dtype,
            pre_scale.dtype if pre_scale is not None else None,
            post_scale.dtype if post_scale is not None else None,
            n_chunks,
            chunks_per_row,
        )
        entry = self._entries.get(key)
        if entry is None:
            return hadamard_128(x, y, pre_scale, post_scale, scale)
        kernel, chunks, apply_pre, apply_post = entry
        pre_ptr, post_ptr, _, _ = _scale_pointer_args(x, pre_scale, post_scale)
        grid = (triton.cdiv(n_chunks, chunks), 1, 1)
        kernel[grid](
            x,
            y,
            pre_ptr,
            post_ptr,
            n_chunks,
            chunks_per_row,
            float(scale),
            chunks,
            apply_pre,
            apply_post,
        )
        return None


def make_prepared_hadamard_128(
    forward_kernel,
    backward_kernel,
    *,
    input_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    output_dtype: torch.dtype,
    max_rows: int,
    in_features: int,
    out_features: int,
    pre_scale_dtype: torch.dtype,
    post_scale_dtype: torch.dtype,
    multi_pre_kernel=None,
    post_split_kernel=None,
    swiglu_pre_kernel=None,
    down_scale_dtype: torch.dtype | None = None,
    multi_a_n_bounds: tuple[int, ...] = (),
):
    """Bind compiled Hadamard specializations to a prepared callable."""
    rows = int(max_rows)
    in_features = int(in_features)
    out_features = int(out_features)
    entries = {}
    carriers = []

    if forward_kernel is not None:
        n_forward_chunks = rows * (in_features // 128)
        forward_chunks_per_row = in_features // 128
        forward_chunks, _ = _kernel_config(n_forward_chunks)
        entries[
            (
                input_dtype,
                compute_dtype,
                pre_scale_dtype,
                None,
                n_forward_chunks,
                forward_chunks_per_row,
            )
        ] = (forward_kernel, forward_chunks, True, False)
        carriers.append(forward_kernel)

    if backward_kernel is not None:
        n_backward_chunks = rows * (out_features // 128)
        backward_chunks_per_row = out_features // 128
        backward_chunks, _ = _kernel_config(n_backward_chunks)
        entries[
            (
                compute_dtype,
                output_dtype,
                None,
                post_scale_dtype,
                n_backward_chunks,
                backward_chunks_per_row,
            )
        ] = (backward_kernel, backward_chunks, False, True)
        carriers.append(backward_kernel)

    prepared_multi_pre = None
    if multi_pre_kernel is not None:
        prepared_multi_pre = make_prepared_hadamard_128_multi_pre(
            multi_pre_kernel,
            input_dtype=input_dtype,
            compute_dtype=compute_dtype,
            scale_dtype=pre_scale_dtype,
            max_rows=rows,
            in_features=in_features,
            num_slices=len(multi_a_n_bounds) + 1,
        )

    prepared_post_split = None
    if post_split_kernel is not None:
        edges = (0, *(int(b) for b in multi_a_n_bounds), out_features)
        split_widths = tuple(edges[i + 1] - edges[i] for i in range(len(edges) - 1))
        prepared_post_split = make_prepared_hadamard_128_post_split(
            post_split_kernel,
            compute_dtype=compute_dtype,
            output_dtype=output_dtype,
            post_scale_dtype=post_scale_dtype,
            max_rows=rows,
            split_widths=split_widths,
        )

    prepared_swiglu_pre = None
    if swiglu_pre_kernel is not None:
        resolved_down_dtype = (
            post_scale_dtype if down_scale_dtype is None else down_scale_dtype
        )
        prepared_swiglu_pre = make_prepared_hadamard_128_swiglu_pre(
            swiglu_pre_kernel,
            compute_dtype=compute_dtype,
            act_dtype=input_dtype,
            output_dtype=output_dtype,
            svh_gate_dtype=post_scale_dtype,
            svh_up_dtype=post_scale_dtype,
            suh_down_dtype=resolved_down_dtype,
            max_rows=rows,
            intermediate_size=out_features // 2,
        )

    return _PreparedHadamard128(
        entries,
        carriers,
        multi_pre=prepared_multi_pre,
        post_split=prepared_post_split,
        swiglu_pre=prepared_swiglu_pre,
    )


hadamard_128.supports_mixed_dtype = True
hadamard_128.had_r_128 = hadamard_128
hadamard_128.__b12x_native_hadamard__ = True
hadamard_128.multi_pre = hadamard_128_multi_pre
hadamard_128.post_split = hadamard_128_post_split
hadamard_128.swiglu_pre = hadamard_128_swiglu_pre

hadamard_128_multi_pre.supports_mixed_dtype = True
hadamard_128_multi_pre.__b12x_native_hadamard__ = True
hadamard_128_post_split.supports_mixed_dtype = True
hadamard_128_post_split.__b12x_native_hadamard__ = True
hadamard_128_swiglu_pre.supports_mixed_dtype = True
hadamard_128_swiglu_pre.__b12x_native_hadamard__ = True

hadamard_128_ref.supports_mixed_dtype = True
hadamard_128_ref.multi_pre = hadamard_128_multi_pre_ref
hadamard_128_ref.post_split = hadamard_128_post_split_ref
hadamard_128_ref.swiglu_pre = hadamard_128_swiglu_pre_ref
hadamard_128_multi_pre_ref.supports_mixed_dtype = True
hadamard_128_post_split_ref.supports_mixed_dtype = True
hadamard_128_swiglu_pre_ref.supports_mixed_dtype = True


__all__ = [
    "hadamard_128",
    "hadamard_128_multi_pre",
    "hadamard_128_multi_pre_ref",
    "hadamard_128_post_split",
    "hadamard_128_post_split_ref",
    "hadamard_128_ref",
    "hadamard_128_swiglu_pre",
    "hadamard_128_swiglu_pre_ref",
    "make_prepared_hadamard_128",
    "make_prepared_hadamard_128_multi_pre",
    "make_prepared_hadamard_128_post_split",
    "make_prepared_hadamard_128_swiglu_pre",
    "resolve_hadamard_128",
    "warmup_hadamard_128",
    "warmup_hadamard_128_multi_pre",
    "warmup_hadamard_128_post_split",
    "warmup_hadamard_128_swiglu_pre",
]
