"""Bailing 3D interleaved multimodal RoPE (MRoPE) for Ling-3.3-flash.

Implements ``BailingMoeV3VLRotaryEmbedding`` + ``apply_rotary_pos_emb_interleave``
from ``modeling_bailing_moe_v3_3.py``:

- ``mrope_section = (t_sec, h_sec, w_sec)`` (default ``(8, 12, 12)`` for
  ``rotary_dim = 64``, i.e. 32 interleaved rotary pairs).
- ``apply_video_rope`` reverses ``[t_sec, h_sec + w_sec] * 2`` into
  ``[h_sec + w_sec, t_sec, h_sec + w_sec, t_sec]`` so within each rotary half
  of ``half_dim = rotary_dim // 2`` pairs:
  - pairs ``0 .. (h_sec + w_sec - 1)`` alternate H (axis 1, even pair index)
    and W (axis 2, odd pair index),
  - pairs ``(h_sec + w_sec) .. (half_dim - 1)`` use T (axis 0).
- Adjacent channels ``(2p, 2p + 1)`` form each rotary pair and are rotated in
  the operand dtype using FP32-computed ``cos`` / ``sin`` cast to ``x.dtype``,
  matching HuggingFace ``BailingMoeV3VLRotaryEmbedding`` +
  ``apply_rotary_pos_emb_interleave`` bit-for-bit in BF16 and to FP32 precision.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def bailing_mrope_axis_map(
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> tuple[int, ...]:
    """Return the 3D position axis (0=T, 1=H, 2=W) for each rotary pair."""
    if len(mrope_section) != 3:
        raise ValueError(
            f"mrope_section must be a 3-tuple (t, h, w), got {mrope_section!r}"
        )
    t_sec, h_sec, w_sec = (int(v) for v in mrope_section)
    if t_sec < 0 or h_sec < 0 or w_sec < 0:
        raise ValueError(
            f"mrope_section entries must be non-negative, got {mrope_section!r}"
        )
    hw_sec = h_sec + w_sec
    return tuple(1 if p % 2 == 0 else 2 for p in range(hw_sec)) + (0,) * t_sec


def _validate_mrope_inputs(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int],
) -> tuple[int, int, int, int, int]:
    if q_rot.ndim not in (2, 3):
        raise ValueError(
            f"q_rot must have shape [T, H, D] or [T, D], got {tuple(q_rot.shape)}"
        )
    if q_rot.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(
            f"q_rot dtype must be bfloat16, float16, or float32, got {q_rot.dtype}"
        )
    if q_rot.stride(-1) != 1:
        raise ValueError("q_rot must be contiguous in the last dimension")
    rotary_dim = int(q_rot.shape[-1])
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be positive and even, got {rotary_dim}")
    half_dim = rotary_dim // 2
    t_sec, h_sec, w_sec = (int(v) for v in mrope_section)
    if t_sec < 0 or h_sec < 0 or w_sec < 0 or t_sec + h_sec + w_sec != half_dim:
        raise ValueError(
            f"mrope_section {mrope_section!r} must sum to rotary_dim // 2 ({half_dim})"
        )
    num_tokens = int(q_rot.shape[0])
    num_q_heads = int(q_rot.shape[1]) if q_rot.ndim == 3 else 1

    if positions_3d.ndim != 2 or tuple(positions_3d.shape) != (3, num_tokens):
        raise ValueError(
            f"positions_3d must have shape (3, {num_tokens}), got {tuple(positions_3d.shape)}"
        )
    if positions_3d.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"positions_3d must be int32 or int64, got {positions_3d.dtype}"
        )
    if positions_3d.device != q_rot.device:
        raise ValueError("positions_3d must share q_rot's device")

    if inv_freq.ndim != 1 or int(inv_freq.shape[0]) != half_dim:
        raise ValueError(
            f"inv_freq must have shape ({half_dim},), got {tuple(inv_freq.shape)}"
        )
    if inv_freq.dtype != torch.float32:
        raise TypeError(f"inv_freq must be float32, got {inv_freq.dtype}")
    if inv_freq.device != q_rot.device or not inv_freq.is_contiguous():
        raise ValueError("inv_freq must be contiguous on q_rot's device")

    num_k_heads = 0
    if k_rot is not None:
        if k_rot.ndim not in (2, 3):
            raise ValueError(
                f"k_rot must have shape [T, H_k, D] or [T, D], got {tuple(k_rot.shape)}"
            )
        if int(k_rot.shape[0]) != num_tokens or int(k_rot.shape[-1]) != rotary_dim:
            raise ValueError(
                f"k_rot shape {tuple(k_rot.shape)} does not match "
                f"tokens={num_tokens}, rotary_dim={rotary_dim}"
            )
        if k_rot.dtype != q_rot.dtype or k_rot.device != q_rot.device:
            raise ValueError("k_rot must match q_rot's dtype and device")
        if k_rot.stride(-1) != 1:
            raise ValueError("k_rot must be contiguous in the last dimension")
        num_k_heads = int(k_rot.shape[1]) if k_rot.ndim == 3 else 1

    return num_tokens, num_q_heads, num_k_heads, rotary_dim, h_sec + w_sec


def bailing_mrope_cos_sin(
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-pair ``(cos, sin)`` tables of shape ``[T, D // 2]``."""
    if positions_3d.ndim != 2 or int(positions_3d.shape[0]) != 3:
        raise ValueError(
            f"positions_3d must have shape [3, T], got {tuple(positions_3d.shape)}"
        )
    if inv_freq.ndim != 1 or inv_freq.dtype != torch.float32:
        raise ValueError("inv_freq must be 1D float32")
    half_dim = int(inv_freq.shape[0])
    axis_map = bailing_mrope_axis_map(mrope_section)
    if len(axis_map) != half_dim:
        raise ValueError(
            f"mrope_section {mrope_section!r} must sum to inv_freq length {half_dim}"
        )
    axes = torch.tensor(axis_map, dtype=torch.long, device=positions_3d.device)
    # pos_sel: [T, half_dim] in FP32
    pos_sel = positions_3d.index_select(0, axes).transpose(0, 1).to(torch.float32)
    angles = pos_sel * inv_freq.unsqueeze(0)
    cos = torch.cos(angles) * float(attention_scaling)
    sin = torch.sin(angles) * float(attention_scaling)
    if dtype is not None:
        cos = cos.to(dtype)
        sin = sin.to(dtype)
    return cos, sin


def _rotate_interleave_torch(
    x: torch.Tensor,
    pair_cos: torch.Tensor,
    pair_sin: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    half_dim = x.shape[-1] // 2
    if x.ndim == 3:
        cos = pair_cos.unsqueeze(1)
        sin = pair_sin.unsqueeze(1)
    else:
        cos = pair_cos
        sin = pair_sin
    x_pairs = x.reshape(*x.shape[:-1], half_dim, 2)
    x_even, x_odd = x_pairs.unbind(dim=-1)
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_odd * cos + x_even * sin
    rotated = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    if out is not None:
        out.copy_(rotated)
        return out
    return rotated


def apply_bailing_mrope_interleave_reference(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    inplace: bool = False,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-PyTorch reference matching ``BailingMoeV3VLRotaryEmbedding`` +
    ``apply_rotary_pos_emb_interleave`` bit-for-bit."""
    num_tokens, _, _, _, _ = _validate_mrope_inputs(
        q_rot, k_rot, positions_3d, inv_freq, mrope_section
    )
    if inplace and (q_out is not None or k_out is not None):
        raise ValueError("pass either inplace=True or explicit q_out/k_out, not both")
    target_q = q_rot if inplace else q_out
    target_k = k_rot if (inplace and k_rot is not None) else k_out
    if target_q is not None and (
        target_q.shape != q_rot.shape
        or target_q.dtype != q_rot.dtype
        or target_q.device != q_rot.device
    ):
        raise ValueError("q_out must match q_rot's shape, dtype, and device")
    if target_q is not None and target_q.stride(-1) != 1:
        raise ValueError("q_out must be contiguous in the last dimension")
    if k_rot is not None and target_k is not None and (
        target_k.shape != k_rot.shape
        or target_k.dtype != k_rot.dtype
        or target_k.device != k_rot.device
    ):
        raise ValueError("k_out must match k_rot's shape, dtype, and device")
    if k_rot is not None and target_k is not None and target_k.stride(-1) != 1:
        raise ValueError("k_out must be contiguous in the last dimension")
    if num_tokens == 0:
        out_q = target_q if target_q is not None else torch.empty_like(q_rot)
        out_k = (
            None
            if k_rot is None
            else (target_k if target_k is not None else torch.empty_like(k_rot))
        )
        return out_q, out_k

    pair_cos, pair_sin = bailing_mrope_cos_sin(
        positions_3d,
        inv_freq,
        mrope_section=mrope_section,
        attention_scaling=attention_scaling,
        dtype=q_rot.dtype,
    )
    res_q = _rotate_interleave_torch(q_rot, pair_cos, pair_sin, out=target_q)
    res_k = (
        None
        if k_rot is None
        else _rotate_interleave_torch(k_rot, pair_cos, pair_sin, out=target_k)
    )
    return res_q, res_k


@triton.jit
def _bailing_mrope_interleave_kernel(
    q_ptr,
    q_out_ptr,
    k_ptr,
    k_out_ptr,
    positions_3d_ptr,
    inv_freq_ptr,
    q_stride_t,
    q_stride_h,
    q_out_stride_t,
    q_out_stride_h,
    k_stride_t,
    k_stride_h,
    k_out_stride_t,
    k_out_stride_h,
    pos_stride_0,
    pos_stride_1,
    num_q_heads,
    num_k_heads,
    attention_scaling,
    ROTARY_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HW_SECTION: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_K: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1)
    q_head_blocks = (num_q_heads + BLOCK_H - 1) // BLOCK_H

    p = tl.arange(0, BLOCK_HALF)
    p_mask = p < HALF_DIM
    d_even = 2 * p
    d_odd = d_even + 1

    pos_t = tl.load(positions_3d_ptr + tok * pos_stride_1).to(tl.float32)
    pos_h = tl.load(positions_3d_ptr + pos_stride_0 + tok * pos_stride_1).to(tl.float32)
    pos_w = tl.load(positions_3d_ptr + 2 * pos_stride_0 + tok * pos_stride_1).to(
        tl.float32
    )

    is_hw = p < HW_SECTION
    is_h = is_hw & ((p & 1) == 0)
    pos_p = tl.where(is_hw, tl.where(is_h, pos_h, pos_w), pos_t)
    freq = tl.load(inv_freq_ptr + p, mask=p_mask, other=0.0).to(tl.float32)
    angle = pos_p * freq

    out_dtype = q_ptr.dtype.element_ty
    c = (tl.cos(angle) * attention_scaling).to(out_dtype).to(tl.float32)
    s = (tl.sin(angle) * attention_scaling).to(out_dtype).to(tl.float32)

    if head_block < q_head_blocks:
        base_h = head_block * BLOCK_H
        for h_off in tl.static_range(0, BLOCK_H):
            h = base_h + h_off
            if h < num_q_heads:
                src_base = q_ptr + tok * q_stride_t + h.to(tl.int64) * q_stride_h
                dst_base = (
                    q_out_ptr
                    + tok * q_out_stride_t
                    + h.to(tl.int64) * q_out_stride_h
                )
                if BLOCK_HALF == HALF_DIM:
                    d = tl.arange(0, 2 * BLOCK_HALF)
                    vec = tl.load(src_base + d)
                    x_even, x_odd = tl.split(tl.reshape(vec, (BLOCK_HALF, 2)))
                    xe = x_even.to(tl.float32)
                    xo = x_odd.to(tl.float32)
                    t_ec = (xe * c).to(out_dtype).to(tl.float32)
                    t_os = (xo * s).to(out_dtype).to(tl.float32)
                    t_oc = (xo * c).to(out_dtype).to(tl.float32)
                    t_es = (xe * s).to(out_dtype).to(tl.float32)
                    o_even = (t_ec - t_os).to(out_dtype)
                    o_odd = (t_oc + t_es).to(out_dtype)
                    out_vec = tl.reshape(tl.join(o_even, o_odd), (2 * BLOCK_HALF,))
                    tl.store(dst_base + d, out_vec)
                else:
                    xe = tl.load(src_base + d_even, mask=p_mask, other=0.0).to(
                        tl.float32
                    )
                    xo = tl.load(src_base + d_odd, mask=p_mask, other=0.0).to(
                        tl.float32
                    )
                    t_ec = (xe * c).to(out_dtype).to(tl.float32)
                    t_os = (xo * s).to(out_dtype).to(tl.float32)
                    t_oc = (xo * c).to(out_dtype).to(tl.float32)
                    t_es = (xe * s).to(out_dtype).to(tl.float32)
                    o_even = (t_ec - t_os).to(out_dtype)
                    o_odd = (t_oc + t_es).to(out_dtype)
                    tl.store(dst_base + d_even, o_even, mask=p_mask)
                    tl.store(dst_base + d_odd, o_odd, mask=p_mask)
    elif HAS_K:
        k_base_h = (head_block - q_head_blocks) * BLOCK_H
        for h_off in tl.static_range(0, BLOCK_H):
            h = k_base_h + h_off
            if h < num_k_heads:
                src_base = k_ptr + tok * k_stride_t + h.to(tl.int64) * k_stride_h
                dst_base = (
                    k_out_ptr
                    + tok * k_out_stride_t
                    + h.to(tl.int64) * k_out_stride_h
                )
                if BLOCK_HALF == HALF_DIM:
                    d = tl.arange(0, 2 * BLOCK_HALF)
                    vec = tl.load(src_base + d)
                    x_even, x_odd = tl.split(tl.reshape(vec, (BLOCK_HALF, 2)))
                    xe = x_even.to(tl.float32)
                    xo = x_odd.to(tl.float32)
                    t_ec = (xe * c).to(out_dtype).to(tl.float32)
                    t_os = (xo * s).to(out_dtype).to(tl.float32)
                    t_oc = (xo * c).to(out_dtype).to(tl.float32)
                    t_es = (xe * s).to(out_dtype).to(tl.float32)
                    o_even = (t_ec - t_os).to(out_dtype)
                    o_odd = (t_oc + t_es).to(out_dtype)
                    out_vec = tl.reshape(tl.join(o_even, o_odd), (2 * BLOCK_HALF,))
                    tl.store(dst_base + d, out_vec)
                else:
                    xe = tl.load(src_base + d_even, mask=p_mask, other=0.0).to(
                        tl.float32
                    )
                    xo = tl.load(src_base + d_odd, mask=p_mask, other=0.0).to(
                        tl.float32
                    )
                    t_ec = (xe * c).to(out_dtype).to(tl.float32)
                    t_os = (xo * s).to(out_dtype).to(tl.float32)
                    t_oc = (xo * c).to(out_dtype).to(tl.float32)
                    t_es = (xe * s).to(out_dtype).to(tl.float32)
                    o_even = (t_ec - t_os).to(out_dtype)
                    o_odd = (t_oc + t_es).to(out_dtype)
                    tl.store(dst_base + d_even, o_even, mask=p_mask)
                    tl.store(dst_base + d_odd, o_odd, mask=p_mask)


def apply_bailing_mrope_interleave(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    attention_scaling: float = 1.0,
    inplace: bool = False,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply Bailing 3D interleaved MRoPE to ``q_rot`` (and optional ``k_rot``).

    Args:
        q_rot: ``[T, H_q, D]`` or ``[T, D]`` (typically ``D=64``) BF16/FP16/FP32.
        k_rot: Optional ``[T, H_k, D]`` or ``[T, D]`` (typically ``[T, 1, 64]``).
        positions_3d: ``[3, T]`` int32/int64 ``(T, H, W)`` coordinates.
        inv_freq: ``[D // 2]`` FP32 inverse frequencies (typically ``[32]``).
        mrope_section: ``(t_sec, h_sec, w_sec)`` summing to ``D // 2``.
        attention_scaling: Multiplicative RoPE scale (default ``1.0``).
        inplace: Mutate ``q_rot`` (and ``k_rot``) in place when True.
        q_out, k_out: Optional caller-owned output buffers.

    Returns:
        ``(q_rotated, k_rotated)`` where ``k_rotated`` is ``None`` if ``k_rot is None``.
    """
    if not q_rot.is_cuda:
        return apply_bailing_mrope_interleave_reference(
            q_rot,
            k_rot,
            positions_3d,
            inv_freq,
            mrope_section=mrope_section,
            attention_scaling=attention_scaling,
            inplace=inplace,
            q_out=q_out,
            k_out=k_out,
        )

    num_tokens, num_q_heads, num_k_heads, rotary_dim, hw_section = (
        _validate_mrope_inputs(q_rot, k_rot, positions_3d, inv_freq, mrope_section)
    )
    if inplace and (q_out is not None or k_out is not None):
        raise ValueError("pass either inplace=True or explicit q_out/k_out, not both")

    res_q = q_rot if inplace else (q_out if q_out is not None else torch.empty_like(q_rot))
    if res_q.shape != q_rot.shape or res_q.dtype != q_rot.dtype or res_q.device != q_rot.device:
        raise ValueError("q_out must match q_rot's shape, dtype, and device")
    if res_q.stride(-1) != 1:
        raise ValueError("q_out must be contiguous in the last dimension")

    if k_rot is None:
        res_k = None
    else:
        res_k = (
            k_rot
            if inplace
            else (k_out if k_out is not None else torch.empty_like(k_rot))
        )
        if res_k.shape != k_rot.shape or res_k.dtype != k_rot.dtype or res_k.device != k_rot.device:
            raise ValueError("k_out must match k_rot's shape, dtype, and device")
        if res_k.stride(-1) != 1:
            raise ValueError("k_out must be contiguous in the last dimension")

    if num_tokens == 0:
        return res_q, res_k

    half_dim = rotary_dim // 2
    block_half = triton.next_power_of_2(half_dim)
    block_h = 8 if num_q_heads >= 8 else max(1, triton.next_power_of_2(num_q_heads))
    q_blocks = triton.cdiv(num_q_heads, block_h)
    k_blocks = triton.cdiv(num_k_heads, block_h) if res_k is not None else 0

    k_in_arg = k_rot if k_rot is not None else q_rot
    k_out_arg = res_k if res_k is not None else res_q

    torch.library.wrap_triton(_bailing_mrope_interleave_kernel)[
        (num_tokens, q_blocks + k_blocks)
    ](
        q_rot,
        res_q,
        k_in_arg,
        k_out_arg,
        positions_3d,
        inv_freq,
        int(q_rot.stride(0)),
        int(q_rot.stride(1)) if q_rot.ndim == 3 else 0,
        int(res_q.stride(0)),
        int(res_q.stride(1)) if res_q.ndim == 3 else 0,
        int(k_in_arg.stride(0)),
        int(k_in_arg.stride(1)) if k_in_arg.ndim == 3 else 0,
        int(k_out_arg.stride(0)),
        int(k_out_arg.stride(1)) if k_out_arg.ndim == 3 else 0,
        int(positions_3d.stride(0)),
        int(positions_3d.stride(1)),
        num_q_heads,
        num_k_heads,
        float(attention_scaling),
        ROTARY_DIM=rotary_dim,
        HALF_DIM=half_dim,
        BLOCK_HALF=block_half,
        HW_SECTION=hw_section,
        BLOCK_H=block_h,
        HAS_K=res_k is not None,
        num_warps=2,
    )
    return res_q, res_k


__all__ = [
    "apply_bailing_mrope_interleave",
    "apply_bailing_mrope_interleave_reference",
    "bailing_mrope_axis_map",
    "bailing_mrope_cos_sin",
]
