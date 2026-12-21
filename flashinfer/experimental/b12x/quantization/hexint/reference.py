"""Pure-PyTorch FP32 reference implementations for HexInt8 (HX8) and HexInt6 (HX6).

Exact canonical semantics matching ``fp8-alt-quants/SPEC-AND-REPRODUCE.md``:
  - Deterministic RHT-128 sign generation (`make_rht_signs`) and bit-packing (`pack_rht_signs_u32`).
  - Normalized Sylvester Hadamard transform `H_128` (`1 / sqrt(128)`).
  - Exact 16x6-bit <-> 3xuint32 (`host_pack_16x6b`) packing/unpacking.
  - Exact MMA-aligned SoA packing reference for `HX8` and `HX6`.
  - Exact FP32 reference forward passes for `hx8_linear_reference` (both `w8a16`
    and `w8a8`) and `hx6_moe_reference` (`[up; gate]` SwiGLU, `router_ids == -1`,
    `num_valid_tokens`).
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

_HADAMARD_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def make_rht_signs(seed: int, full_k: int) -> torch.Tensor:
    """Generate canonical RHT-128 Rademacher signs in ``{-1, +1}`` as CPU ``int8``."""
    k = int(full_k)
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"full_k must be a positive multiple of 128, got {k}")
    mixed = (
        (int(seed) * 0x9E3779B97F4A7C15) ^ (k * 0xBF58476D1CE4E5B9)
    ) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(mixed)
    return torch.randint(0, 2, (k,), generator=gen, dtype=torch.int8) * 2 - 1


def pack_rht_signs_u32(
    seed: int,
    full_k: int,
    col_start: int = 0,
    col_end: int | None = None,
    *,
    device: torch.device | str | int | None = None,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Slice ``make_rht_signs(seed, full_k)[col_start:col_end]`` and pack to ``uint32``.

    Bit ``b`` (0..31) of word ``w`` is ``1`` iff ``sign[w * 32 + b] < 0``.
    """
    full_k_i = int(full_k)
    start = int(col_start)
    end = full_k_i if col_end is None else int(col_end)
    if start < 0 or end > full_k_i or start >= end:
        raise ValueError(
            f"invalid slice [{start}:{end}] for full_k={full_k_i}"
        )
    width = end - start
    if (width % 128) != 0:
        raise ValueError(
            f"(col_end - col_start) must be a positive multiple of 128, got {width}"
        )
    signs = make_rht_signs(seed, full_k_i)[start:end]
    neg_bits = (signs < 0).to(torch.int64).reshape(-1, 32)
    shifts = torch.arange(32, dtype=torch.int64)
    packed_cpu = (neg_bits << shifts).sum(dim=-1).to(torch.uint32).contiguous()

    if allocate is not None:
        target_dev = torch.device("cuda") if device is None else torch.device(device)
        out = allocate(packed_cpu.shape, dtype=torch.uint32, device=target_dev)
        out.copy_(packed_cpu)
        return out
    if device is not None:
        return packed_cpu.to(device=device, non_blocking=False).contiguous()
    return packed_cpu


def unpack_rht_signs_u32(sign_bits: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_rht_signs_u32`` returning ``float32`` ``{+1.0, -1.0}``."""
    words = sign_bits.to(torch.int64).reshape(-1, 1)
    shifts = torch.arange(32, device=sign_bits.device, dtype=torch.int64).reshape(1, 32)
    bits = (words >> shifts) & 1
    return torch.where(bits != 0, -1.0, 1.0).to(torch.float32).reshape(-1)


def _sylvester_hadamard(
    n: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    key = (int(n), device, dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    cur = 1
    while cur < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
        cur *= 2
    h = (h / math.sqrt(float(n))).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def apply_rht128_torch(
    x: torch.Tensor, sign_bits: torch.Tensor
) -> torch.Tensor:
    """Apply canonical block-128 RHT ``(x * signs) @ block_diag(H_128)`` in FP32."""
    orig_shape = x.shape
    k = int(orig_shape[-1])
    if (k % 128) != 0:
        raise ValueError(f"K must be divisible by 128, got {k}")
    signs = unpack_rht_signs_u32(sign_bits.to(x.device))
    if signs.numel() != k:
        raise ValueError(
            f"sign_bits unpacks to {signs.numel()} elements, expected {k}"
        )
    h128 = _sylvester_hadamard(128, x.device, torch.float32)
    xf = x.to(torch.float32).reshape(-1, k) * signs.unsqueeze(0)
    rot = xf.reshape(-1, k // 128, 128) @ h128
    return rot.reshape(orig_shape)


def pack_16x6b_torch(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack int8 tensor ``[..., K]`` (values in ``[-32, 31]``, ``K % 16 == 0``)
    into canonical ``host_pack_16x6b`` ``uint32 [..., (K // 16) * 3]``.
    """
    orig_shape = q_i8.shape
    k = int(orig_shape[-1])
    if (k % 16) != 0:
        raise ValueError(f"K must be divisible by 16, got {k}")
    c = (q_i8.to(torch.int64) + 32) & 0x3F
    c4 = c.reshape(*orig_shape[:-1], k // 16, 4, 4)
    g = (
        c4[..., 0]
        | (c4[..., 1] << 6)
        | (c4[..., 2] << 12)
        | (c4[..., 3] << 18)
    )
    g0, g1, g2, g3 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]
    p0 = (g0 | (g1 << 24)) & 0xFFFFFFFF
    p1 = ((g1 >> 8) | (g2 << 16)) & 0xFFFFFFFF
    p2 = ((g2 >> 16) | (g3 << 8)) & 0xFFFFFFFF
    out = torch.stack([p0, p1, p2], dim=-1).reshape(*orig_shape[:-1], (k // 16) * 3)
    return out.to(torch.uint32).contiguous()


def unpack_16x6b_torch(packed_u32: torch.Tensor) -> torch.Tensor:
    """Unpack canonical ``host_pack_16x6b`` ``uint32 [..., (K // 16) * 3]``
    back to signed ``int8 [..., K]`` in ``[-32, 31]``.
    """
    orig_shape = packed_u32.shape
    w3 = int(orig_shape[-1])
    if (w3 % 3) != 0:
        raise ValueError(f"packed last dim must be divisible by 3, got {w3}")
    n16 = w3 // 3
    p = packed_u32.to(torch.int64).reshape(*orig_shape[:-1], n16, 3) & 0xFFFFFFFF
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    g0 = p0 & 0xFFFFFF
    g1 = ((p0 >> 24) | (p1 << 8)) & 0xFFFFFF
    g2 = ((p1 >> 16) | (p2 << 16)) & 0xFFFFFF
    g3 = (p2 >> 8) & 0xFFFFFF
    gs = torch.stack([g0, g1, g2, g3], dim=-1)  # [..., n16, 4]
    c0 = gs & 0x3F
    c1 = (gs >> 6) & 0x3F
    c2 = (gs >> 12) & 0x3F
    c3 = (gs >> 18) & 0x3F
    c = torch.stack([c0, c1, c2, c3], dim=-1) - 32
    return c.reshape(*orig_shape[:-1], n16 * 16).to(torch.int8).contiguous()


def repack_hx8_reference(
    w_i8: torch.Tensor, scale_f16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference CPU/GPU PyTorch implementation of ``prepare_hx8_linear_weight``."""
    n, k = map(int, w_i8.shape)
    assert n % 16 == 0 and k % 128 == 0
    num_nt = n // 16
    num_kb = k // 128
    # [nt, 2(hi), 8(group), kb, 4(k_sub), 2(k16), 4(t), 4(byte)]
    v = w_i8.view(torch.uint8).reshape(num_nt, 2, 8, num_kb, 4, 2, 4, 4)
    # Target: [nt, kb, k_sub, word=(hi,k16), group, t, byte]
    p = v.permute(0, 3, 4, 1, 5, 2, 6, 7).contiguous()
    p_u32 = (
        p[..., 0].to(torch.int64)
        | (p[..., 1].to(torch.int64) << 8)
        | (p[..., 2].to(torch.int64) << 16)
        | (p[..., 3].to(torch.int64) << 24)
    ).to(torch.uint32)
    w_packed = p_u32.reshape(num_nt, num_kb, 4, 4, 32).contiguous()
    s_packed = (
        scale_f16.reshape(num_nt, 16, num_kb)
        .permute(0, 2, 1)
        .contiguous()
    )
    return w_packed, s_packed


def repack_hx6_reference(
    w_u32: torch.Tensor, scale_f16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch implementation of HX6 MMA-aligned SoA weight packing."""
    e, n, w3 = map(int, w_u32.shape)
    assert n % 16 == 0 and (w3 % 3) == 0
    k = (w3 // 3) * 16
    assert k % 128 == 0
    num_nt = n // 16
    num_kb = k // 128
    q_i8 = unpack_16x6b_torch(w_u32)  # [E, N, K]
    # [E, nt, 2(hi), 8(group), kb, 4(k_sub), 2(k16), 4(t), 4(elem)]
    v = q_i8.reshape(e, num_nt, 2, 8, num_kb, 4, 2, 4, 4)
    # Order per lane (group, t): [b_lo_k0, b_lo_k16, b_hi_k0, b_hi_k16] -> (hi, k16, elem)
    p = v.permute(0, 1, 4, 5, 3, 7, 2, 6, 8).contiguous()
    # [E, nt, kb, k_sub, 32(lane), 16(elems)]
    p16 = p.reshape(e, num_nt, num_kb, 4, 32, 16)
    packed_aos = pack_16x6b_torch(p16)  # [E, nt, kb, k_sub, 32, 3]
    # SoA across [word=0..2, lane=0..31]
    w_packed = packed_aos.permute(0, 1, 2, 3, 5, 4).contiguous()
    s_packed = (
        scale_f16.reshape(e, num_nt, 16, num_kb)
        .permute(0, 1, 3, 2)
        .contiguous()
    )
    return w_packed, s_packed


def quantize_int8_g128_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric block-128 dynamic INT8 quantization matching ``k_hx_prep_rht128_int8``."""
    orig_shape = x.shape
    k = int(orig_shape[-1])
    xb = x.to(torch.float32).reshape(-1, k // 128, 128)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-30, amax / 127.0, torch.zeros_like(amax))
    inv_scale = torch.where(amax > 1e-30, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(xb * inv_scale).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(orig_shape), scale.squeeze(-1).reshape(*orig_shape[:-1], k // 128)


def dequantize_hx8_weight_torch(
    w_i8: torch.Tensor, scale_f16: torch.Tensor
) -> torch.Tensor:
    """Dequantize ``w_i8 [N, K]`` with ``scale_f16 [N, K//128]`` to FP32 ``[N, K]``."""
    n, k = map(int, w_i8.shape)
    wb = w_i8.to(torch.float32).reshape(n, k // 128, 128)
    sb = scale_f16.to(torch.float32).unsqueeze(-1)
    return (wb * sb).reshape(n, k)


def dequantize_hx6_weight_torch(
    w_u32: torch.Tensor, scale_f16: torch.Tensor
) -> torch.Tensor:
    """Dequantize ``w_u32 [..., N, (K//16)*3]`` with ``scale_f16 [..., N, K//128]``."""
    q = unpack_16x6b_torch(w_u32).to(torch.float32)
    *lead, n, k = q.shape
    qb = q.reshape(*lead, n, k // 128, 128)
    sb = scale_f16.to(torch.float32).unsqueeze(-1)
    return (qb * sb).reshape(*lead, n, k)


def hx8_linear_reference(
    source: torch.Tensor,
    w_i8: torch.Tensor,
    scale_f16: torch.Tensor,
    sign_bits: torch.Tensor,
    *,
    quantize_activations: bool = False,
) -> torch.Tensor:
    """FP32 reference for ``hx8_linear_out`` (in rotated domain)."""
    x_rot = apply_rht128_torch(source, sign_bits)
    if quantize_activations:
        xq, xs = quantize_int8_g128_torch(x_rot)
        x_eff = (xq.to(torch.float32).reshape(*x_rot.shape[:-1], -1, 128) * xs.unsqueeze(-1)).reshape_as(x_rot)
    else:
        x_eff = x_rot.to(torch.bfloat16).to(torch.float32)
    w_eff = dequantize_hx8_weight_torch(w_i8, scale_f16)
    out = x_eff.reshape(-1, x_eff.shape[-1]) @ w_eff.T
    return out.reshape(*source.shape[:-1], w_i8.shape[0]).to(torch.bfloat16)


def hx6_moe_reference(
    source: torch.Tensor,
    w13_u32: torch.Tensor,
    s13_f16: torch.Tensor,
    w2_u32: torch.Tensor,
    s2_f16: torch.Tensor,
    sign_gu: torch.Tensor,
    sign_dn: torch.Tensor,
    router_ids: torch.Tensor,
    router_weights: torch.Tensor,
    num_valid_tokens: torch.Tensor | None = None,
    *,
    quantize_activations: bool = False,
) -> torch.Tensor:
    """Exact FP32 reference for ``hx6_moe_out`` (`[up; gate]` SwiGLU)."""
    t_total, h = map(int, source.shape)
    e = int(w13_u32.shape[0])
    i_size = int(w13_u32.shape[1]) // 2
    top_k = int(router_ids.shape[1])

    if num_valid_tokens is not None:
        n_valid = max(0, min(t_total, int(num_valid_tokens.reshape(-1)[0].item())))
    else:
        n_valid = t_total

    out = torch.zeros((t_total, h), dtype=torch.float32, device=source.device)
    if n_valid == 0:
        return out.to(torch.bfloat16)

    x_rot = apply_rht128_torch(source[:n_valid], sign_gu)
    if quantize_activations:
        xq, xs = quantize_int8_g128_torch(x_rot)
        x_eff = (xq.to(torch.float32).reshape(n_valid, h // 128, 128) * xs.unsqueeze(-1)).reshape(n_valid, h)
    else:
        x_eff = x_rot.to(torch.bfloat16).to(torch.float32)

    w13_eff = dequantize_hx6_weight_torch(w13_u32, s13_f16)  # [E, 2I, H]
    w2_eff = dequantize_hx6_weight_torch(w2_u32, s2_f16)    # [E, H, I]

    ids = router_ids[:n_valid].to(torch.int64)
    wts = router_weights[:n_valid].to(torch.float32)

    for tok in range(n_valid):
        acc = torch.zeros((h,), dtype=torch.float32, device=source.device)
        xt = x_eff[tok : tok + 1]  # [1, H]
        for k_idx in range(top_k):
            eid = int(ids[tok, k_idx].item())
            if eid < 0 or eid >= e:
                continue
            w_up = w13_eff[eid, :i_size]
            w_gate = w13_eff[eid, i_size:]
            up = xt @ w_up.T
            gate = xt @ w_gate.T
            mid = F.silu(gate) * up  # [1, I]
            mid_rot = apply_rht128_torch(mid, sign_dn)
            if quantize_activations:
                mq, ms = quantize_int8_g128_torch(mid_rot)
                mid_eff = (mq.to(torch.float32).reshape(1, i_size // 128, 128) * ms.unsqueeze(-1)).reshape(1, i_size)
            else:
                mid_eff = mid_rot.to(torch.bfloat16).to(torch.float32)
            down = (mid_eff @ w2_eff[eid].T).squeeze(0)
            acc = acc + wts[tok, k_idx] * down
        out[tok] = acc
    return out.to(torch.bfloat16)


def hx6_linear_reference(
    source: torch.Tensor,
    w_u32: torch.Tensor,
    scale_f16: torch.Tensor,
    sign_bits: torch.Tensor,
    *,
    quantize_activations: bool = False,
) -> torch.Tensor:
    """FP32 reference for hx6_linear_out (in rotated domain)."""
    x_rot = apply_rht128_torch(source, sign_bits)
    if quantize_activations:
        xq, xs = quantize_int8_g128_torch(x_rot)
        x_eff = (xq.to(torch.float32).reshape(*x_rot.shape[:-1], -1, 128) * xs.unsqueeze(-1)).reshape_as(x_rot)
    else:
        x_eff = x_rot.to(torch.bfloat16).to(torch.float32)
    w_eff = dequantize_hx6_weight_torch(w_u32, scale_f16)
    out = x_eff.reshape(-1, x_eff.shape[-1]) @ w_eff.T
    return out.reshape(*source.shape[:-1], w_u32.shape[0]).to(torch.bfloat16)
