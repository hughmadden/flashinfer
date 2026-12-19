"""T071 review remediation: safe DMA dequant ceilings and bounded WHT32.

Reproduces the two K1 Astra review blockers for DSF-B071 using CPU float32
arithmetic and source contracts:
1. A 1e38 scale ceiling lets saturated INT8/E4M3 codes overflow FP32 on
   dequantization; every codec now uses a codec-specific safe ceiling.
2. The unnormalised WHT32 overflows before quantization for constant 1e38
   inputs; the transform is now pre-scaled by 1/32 and inverted by 32x.
"""

from __future__ import annotations

import ast
import math
import struct
from pathlib import Path

import torch


def _f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def _legacy_wht32(x: torch.Tensor) -> torch.Tensor:
    """Old unnormalised WHT32 butterfly order from _dma_kernels.py."""
    lanes, width = x.shape
    a0, a1 = x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]
    a2, a3 = x[:, 2] + x[:, 3], x[:, 2] - x[:, 3]
    a4, a5 = x[:, 4] + x[:, 5], x[:, 4] - x[:, 5]
    a6, a7 = x[:, 6] + x[:, 7], x[:, 6] - x[:, 7]
    b0, b2 = a0 + a2, a0 - a2
    b1, b3 = a1 + a3, a1 - a3
    b4, b6 = a4 + a6, a4 - a6
    b5, b7 = a5 + a7, a5 - a7
    c0, c4 = b0 + b4, b0 - b4
    c1, c5 = b1 + b5, b1 - b5
    c2, c6 = b2 + b6, b2 - b6
    c3, c7 = b3 + b7, b3 - b7
    vals = torch.stack([c0, c1, c2, c3, c4, c5, c6, c7], dim=1)
    for offset, bit in ((1, 1), (2, 2)):
        out = torch.empty_like(vals)
        for lane in range(lanes):
            peer = lane ^ offset
            sign = -1.0 if (lane & bit) else 1.0
            out[lane] = vals[peer] + sign * vals[lane]
        vals = out
    return vals


def _bounded_wht32(x: torch.Tensor, fwd_scale: float, inv_scale: float, *, inverse: bool) -> torch.Tensor:
    y = _legacy_wht32(x * _f32(fwd_scale))
    if inverse:
        y = y * _f32(inv_scale)
    return y


def _function_source(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def test_t071_b071_scale_ceilings_keep_saturated_dequant_finite():
    from b12x.comm.pcie import _dma_kernels as dma

    bf16_max = _f32(dma._BF16_MAX)
    assert bf16_max > 3.38e38

    # Old 1e38 ceiling overflowed FP32/BF16 for saturated codes.
    for q_max in (dma._INT8_MAX, dma._FP8_MAX):
        old_product = _f32(_f32(1.0e38) * _f32(q_max))
        assert not math.isfinite(old_product), (
            f"Legacy 1e38 * {q_max} unexpectedly finite in FP32"
        )
        assert not math.isfinite(_f32(_f32(old_product)))

    bounds = (
        ("i8", dma._MAX_SAFE_SCALE, dma._INT8_MAX),
        ("e4m3", dma._MAX_SAFE_FP8_SCALE, dma._FP8_MAX),
        ("i6", dma._MAX_SAFE_BF16_SCALE, dma._INT6_MAX),
        ("i4", dma._MAX_SAFE_I4_BF16_SCALE, dma._INT4_MAX),
    )
    for name, bound, q_max in bounds:
        assert math.isfinite(bound) and bound > 0.0
        product = _f32(_f32(bound) * _f32(q_max))
        assert math.isfinite(product), f"{name}: saturated dequant overflowed"
        assert product <= bf16_max, (
            f"{name}: saturated dequant {product} exceeds BF16 max {bf16_max}"
        )
        # The encoded finite BF16 maximum must remain representable without
        # clipping its scale below amax/q_max.
        assert bound >= _f32(_f32(bf16_max) / _f32(q_max)) * 0.98, (
            f"{name}: safe ceiling {bound} cuts into the finite BF16 range"
        )

    # i6/i4 scale stored as BF16: BF16 rounding of the ceiling must stay safe.
    for name, bound, q_max in (
        ("i6", dma._MAX_SAFE_BF16_SCALE, dma._INT6_MAX),
        ("i4", dma._MAX_SAFE_I4_BF16_SCALE, dma._INT4_MAX),
    ):
        scale_bf16 = struct.unpack(
            "f", struct.pack("f", _f32(bound))
        )[0]
        # Round to nearest BF16 by clearing low 16 mantissa bits with rounding.
        bits = struct.unpack("I", struct.pack("f", scale_bf16))[0]
        bits_rounded = (bits + 0x8000) & 0xFFFF0000
        scale_rounded = struct.unpack("f", struct.pack("I", bits_rounded))[0]
        product = _f32(_f32(scale_rounded) * _f32(q_max))
        assert math.isfinite(product) and product <= bf16_max, (
            f"{name}: BF16-rounded scale * q_max overflows: {product}"
        )

    # Source contract: the i8/e4m3 branch selects the FP8-specific ceiling for
    # e4m3, and the i6/i4 branch selects the I4-specific ceiling for i4.
    path = Path(dma.__file__)
    q_src = _function_source(path, "_quantize_and_store_x8")
    assert "_MAX_SAFE_FP8_SCALE" in q_src
    assert "_MAX_SAFE_I4_BF16_SCALE" in q_src
    assert "max_safe_scale" in q_src


def test_t071_b071_wht32_prescaled_prevents_constant_1e38_overflow():
    from b12x.comm.pcie import _dma_kernels as dma

    c = torch.tensor(1.0e38, dtype=torch.float32)
    x = torch.full((4, 8), c.item(), dtype=torch.float32)

    # Legacy unnormalised transform overflows in float32 (8*1e38 > FLT_MAX).
    legacy = _legacy_wht32(x)
    assert not torch.isfinite(legacy).all(), "legacy WHT unexpectedly finite"

    fwd_scale = dma._WHT32_FWD_SCALE
    inv_scale = dma._WHT32_INV_SCALE
    assert fwd_scale == 1.0 / 32.0
    assert inv_scale == 32.0

    # Recompute the bounded path while recording intermediates: pre-scaling by
    # 1/32 keeps every intermediate at or below max|input| == 1e38.
    pre = x * _f32(fwd_scale)
    # Instrumented butterfly mirroring the production operation order.
    v = pre
    stages = []
    a0, a1 = v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]
    a2, a3 = v[:, 2] + v[:, 3], v[:, 2] - v[:, 3]
    a4, a5 = v[:, 4] + v[:, 5], v[:, 4] - v[:, 5]
    a6, a7 = v[:, 6] + v[:, 7], v[:, 6] - v[:, 7]
    stages.extend([a0, a1, a2, a3, a4, a5, a6, a7])
    b0, b2 = a0 + a2, a0 - a2
    b1, b3 = a1 + a3, a1 - a3
    b4, b6 = a4 + a6, a4 - a6
    b5, b7 = a5 + a7, a5 - a7
    stages.extend([b0, b1, b2, b3, b4, b5, b6, b7])
    c0, c4 = b0 + b4, b0 - b4
    c1, c5 = b1 + b5, b1 - b5
    c2, c6 = b2 + b6, b2 - b6
    c3, c7 = b3 + b7, b3 - b7
    stages.extend([c0, c1, c2, c3, c4, c5, c6, c7])
    vals = torch.stack([c0, c1, c2, c3, c4, c5, c6, c7], dim=1)
    for offset, bit in ((1, 1), (2, 2)):
        out = torch.empty_like(vals)
        for lane in range(4):
            peer = lane ^ offset
            sign = -1.0 if (lane & bit) else 1.0
            out[lane] = vals[peer] + sign * vals[lane]
        vals = out
        stages.extend(out[:, j] for j in range(8))
    max_intermediate = max(float(s.abs().max()) for s in stages)
    assert math.isfinite(max_intermediate)
    assert max_intermediate <= float(c) * 1.0001
    assert torch.isfinite(vals).all()
    assert float(vals.abs().max()) <= float(c) * 1.0001

    # Bounded forward + inverse round-trips a constant block and an arbitrary
    # block to finite values near the input.
    fwd_c = _bounded_wht32(x, fwd_scale, inv_scale, inverse=False)
    assert torch.isfinite(fwd_c).all()
    back_c = _bounded_wht32(fwd_c, fwd_scale, inv_scale, inverse=True)
    assert torch.isfinite(back_c).all()
    assert torch.allclose(back_c, x, rtol=1e-5, atol=0.0)

    gen = torch.Generator().manual_seed(71)
    y = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    fwd_y = _bounded_wht32(y, fwd_scale, inv_scale, inverse=False)
    back_y = _bounded_wht32(fwd_y, fwd_scale, inv_scale, inverse=True)
    assert torch.allclose(back_y, y, rtol=1e-5, atol=1e-5)

    # Source contract: forward pre-scales before the first butterfly, and the
    # inverse calls the bounded forward transform then scales by 32.
    path = Path(dma.__file__)
    fwd_src = _function_source(path, "_wht32_fwd_x8")
    assert "Float32(_WHT32_FWD_SCALE)" in fwd_src
    assert fwd_src.index("Float32(_WHT32_FWD_SCALE)") < fwd_src.index("v0 + v1")
    inv_src = _function_source(path, "_wht32_inv_x8")
    assert "_wht32_fwd_x8(" in inv_src
    assert "Float32(_WHT32_INV_SCALE)" in inv_src
    all_src = path.read_text(encoding="utf-8")
    assert "_wht32_unnorm_x8" not in all_src
