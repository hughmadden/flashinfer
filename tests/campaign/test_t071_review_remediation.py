"""T071 review remediation: safe DMA dequant ceilings and bounded WHT32.

Reproduces the K1 and K1r Astra review blockers for DSF-B071 using CPU float32
arithmetic and source contracts:
1. A 1e38 scale ceiling lets saturated INT8/E4M3 codes overflow FP32 on
   dequantization; every codec now uses a codec-specific safe ceiling.
2. The unnormalised WHT32 overflows before quantization for constant 1e38
   inputs; the transform is pre-scaled by 1/32 and inverted exactly by H.
3. K1r's 1/32 pre-scale pushed tiny sparse groups below the 2^-126 BF16 scale
   floor (single 2^-123 impulse -> 0 for i4/i6), and quantized inverse could
   overflow to Inf for extreme blocks (five BF16-max i6 / nine BF16-max i4).
   The quantized round-trip oracle below mirrors the kernel butterfly order
   (forward H/32 and inverse 32 * (H/32 x)) and applies BF16 saturation at the
   final storage boundary, not inside the inverse.  It checks both the K1r
   failure and the K1r-3 finite/subnormal-normalisation/cancellation fix.
"""

from __future__ import annotations

import ast
import math
import struct
import sys
from pathlib import Path

import pytest
import torch

_CAMPAIGN_DIR = str(Path(__file__).resolve().parent)
if _CAMPAIGN_DIR not in sys.path:
    sys.path.insert(0, _CAMPAIGN_DIR)

from _b071_contract import assert_saturate_bf16_nan_contract


def _f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def _bf16(value: float) -> float:
    return _f32(
        torch.tensor([_f32(value)], dtype=torch.float32)
        .to(torch.bfloat16)
        .to(torch.float32)
        .item()
    )


def _bf16_bits(value: float) -> int:
    return int(
        torch.tensor([_f32(value)], dtype=torch.float32)
        .to(torch.bfloat16)
        .view(torch.uint16)
        .item()
    )


def _wht32_group(x: torch.Tensor) -> torch.Tensor:
    """Kernel-order 32-point unnormalised WHT (H) over 4 lanes x 8 elements."""
    assert x.numel() == 32
    v = x.reshape(4, 8)
    a = torch.empty_like(v)
    a[:, 0] = v[:, 0] + v[:, 1]
    a[:, 1] = v[:, 0] - v[:, 1]
    a[:, 2] = v[:, 2] + v[:, 3]
    a[:, 3] = v[:, 2] - v[:, 3]
    a[:, 4] = v[:, 4] + v[:, 5]
    a[:, 5] = v[:, 4] - v[:, 5]
    a[:, 6] = v[:, 6] + v[:, 7]
    a[:, 7] = v[:, 6] - v[:, 7]
    b = torch.empty_like(a)
    b[:, 0] = a[:, 0] + a[:, 2]
    b[:, 2] = a[:, 0] - a[:, 2]
    b[:, 1] = a[:, 1] + a[:, 3]
    b[:, 3] = a[:, 1] - a[:, 3]
    b[:, 4] = a[:, 4] + a[:, 6]
    b[:, 6] = a[:, 4] - a[:, 6]
    b[:, 5] = a[:, 5] + a[:, 7]
    b[:, 7] = a[:, 5] - a[:, 7]
    c = torch.empty_like(b)
    c[:, 0] = b[:, 0] + b[:, 4]
    c[:, 4] = b[:, 0] - b[:, 4]
    c[:, 1] = b[:, 1] + b[:, 5]
    c[:, 5] = b[:, 1] - b[:, 5]
    c[:, 2] = b[:, 2] + b[:, 6]
    c[:, 6] = b[:, 2] - b[:, 6]
    c[:, 3] = b[:, 3] + b[:, 7]
    c[:, 7] = b[:, 3] - b[:, 7]

    def step(vals: torch.Tensor, offset: int, bit: int) -> torch.Tensor:
        out = torch.empty_like(vals)
        for lane in range(4):
            peer = lane ^ offset
            sign = -1.0 if (lane & bit) else 1.0
            out[lane] = (vals[peer] + sign * vals[lane]).to(torch.float32)
        return out

    return step(step(c, 1, 1), 2, 2).reshape(32)


def _wht32_fwd(x: torch.Tensor) -> torch.Tensor:
    return _wht32_group(x * _f32(1.0 / 32.0))


def _wht32_inv_kernel(x: torch.Tensor) -> torch.Tensor:
    """Kernel inverse order: 32 * (H/32 x), with no BF16 saturation."""
    return _wht32_group(x * _f32(1.0 / 32.0)) * _f32(32.0)


def _wht32_inv_direct_h(x: torch.Tensor) -> torch.Tensor:
    """Mathematically equal H x but different under intermediate overflow."""
    return _wht32_group(x)


def _bf16_store_saturated(x: torch.Tensor) -> torch.Tensor:
    """Final BF16 storage boundary: clamp to +/-BF16 max, then round to BF16.

    NaN must propagate through the clamp; only finite values are saturated.
    """
    bf16_max = _f32((2.0 - 2.0**-7) * (2.0**127))
    return x.clamp(-bf16_max, bf16_max).to(torch.bfloat16).to(torch.float32)


def _saturate_bf16_f32_ptx_minmax(x: torch.Tensor) -> torch.Tensor:
    """Model the pre-round-4 shared clamp (plain PTX max.f32/min.f32).

    PTX max/min select the non-NaN operand when exactly one operand is NaN, so
    ``fmin_f32(fmax_f32(v, -max), max)`` turns NaN into ``-BF16_MAX``.
    """
    bf16_max = _f32((2.0 - 2.0**-7) * (2.0**127))
    clamped = x.clamp(-bf16_max, bf16_max)
    neg_max = torch.full_like(x, -bf16_max)
    return torch.where(torch.isnan(x), neg_max, clamped)


def _rni(value: float) -> int:
    return int(torch.round(torch.tensor([value], dtype=torch.float32)).item())


def _kernel_raw_scale(amax: float, codec: str) -> float:
    """Kernel FP32 scale: amax * Float32(inv_max), not host amax / qmax."""
    from b12x.comm.pcie import _dma_kernels as dma

    inv_max = dma._INV_INT6_MAX if codec == "i6" else dma._INV_INT4_MAX
    return _f32(_f32(amax) * _f32(inv_max))


def _quantized_roundtrip_old(
    x: torch.Tensor, codec: str
) -> torch.Tensor:
    """K1r model: H/32 forward, 2^-126 floor, rcp overflow risk, H inverse."""
    qmax = 31 if codec == "i6" else 7
    v = _wht32_fwd(x)
    amax = float(v.abs().max())
    raw = _kernel_raw_scale(amax, codec)
    bf16_max = _f32((2.0 - 2.0**-7) * (2.0**127))
    raw = min(raw, _f32(bf16_max * 0.99 / qmax))
    raw = max(raw, _f32(2.0**-126))
    scale = _bf16(raw)
    inv = _f32(1.0 / scale)
    q = torch.tensor(
        [max(-qmax, min(qmax, _rni(_f32(float(vi) * inv)))) for vi in v],
        dtype=torch.float32,
    )
    y = (q * _f32(scale)).to(torch.float32)
    out = _wht32_inv_kernel(y)
    # K1r had no final BF16 finite saturation: overflow became +/-Inf.
    return out.to(torch.bfloat16).to(torch.float32)


def _quantized_roundtrip_kernel(x: torch.Tensor, codec: str) -> torch.Tensor:
    """CPU model matching K1r-3 _QuantLaunch/_DequantStore arithmetic.

    Models BF16 scale rounding, subnormal-scale boost, round-to-nearest-even
    packing, the kernel FP32 scale arithmetic (amax * Float32(inv_max)), the
    kernel butterfly order (inverse 32 * (H/32 x)), and BF16 saturation at the
    final storage boundary.  The production rcp.approx.f32 can differ from
    exact FP32 reciprocal by up to ~1 ULP; exact reciprocal is used here and is
    not claimed bit-exact to hardware rcp.
    """
    from b12x.comm.pcie import _dma_kernels as dma

    qmax = 31 if codec == "i6" else 7
    v = _wht32_fwd(x)
    amax = float(v.abs().max())
    raw = _kernel_raw_scale(amax, codec)
    max_safe = (
        dma._MAX_SAFE_BF16_SCALE if codec == "i6" else dma._MAX_SAFE_I4_BF16_SCALE
    )
    raw = min(raw, _f32(max_safe))
    raw = max(raw, _f32(dma._MIN_SAFE_BF16_SCALE))
    scale = _bf16(raw)
    boost = _f32(dma._BF16_SUBNORMAL_BOOST) if scale < _f32(
        dma._MIN_NORMAL_BF16_SCALE
    ) else _f32(1.0)
    inv = _f32(1.0 / _f32(scale * boost))
    q = torch.tensor(
        [
            max(-qmax, min(qmax, _rni(_f32(_f32(float(vi) * boost) * inv))))
            for vi in v
        ],
        dtype=torch.float32,
    )
    y = (q * _f32(scale)).to(torch.float32)
    out = _wht32_inv_kernel(y)
    return _bf16_store_saturated(out)


def _function_source(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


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


def _bounded_wht32(
    x: torch.Tensor, fwd_scale: float, inv_scale: float, *, inverse: bool
) -> torch.Tensor:
    y = _legacy_wht32(x * _f32(fwd_scale))
    if inverse:
        y = y * _f32(inv_scale)
    return y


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
        scale_bf16 = struct.unpack("f", struct.pack("f", _f32(bound)))[0]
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

    # Source contract: forward pre-scales before the first butterfly; the
    # inverse calls the bounded forward transform and scales by 32 without
    # clipping; saturation lives only at the final BF16 storage boundary.
    path = Path(dma.__file__)
    fwd_src = _function_source(path, "_wht32_fwd_x8")
    assert "Float32(_WHT32_FWD_SCALE)" in fwd_src
    assert fwd_src.index("Float32(_WHT32_FWD_SCALE)") < fwd_src.index("v0 + v1")
    inv_src = _function_source(path, "_wht32_inv_x8")
    assert "_wht32_fwd_x8(" in inv_src
    assert "Float32(_WHT32_INV_SCALE)" in inv_src
    assert "fmin_f32" not in inv_src and "fmax_f32" not in inv_src
    assert_saturate_bf16_nan_contract(
        path.read_text(encoding="utf-8"), source_name=str(path)
    )
    for store_name in ("_store_bf16x8", "_store_bf16x4"):
        store_src = _function_source(path, store_name)
        assert "_saturate_bf16_f32(" in store_src, store_name
    all_src = path.read_text(encoding="utf-8")
    assert "_wht32_unnorm_x8" not in all_src


@pytest.mark.parametrize(("codec", "qmax"), (("i4", 7), ("i6", 31)))
def test_t071_b071_quantized_roundtrip_tiny_sparse_survives(codec, qmax):
    from b12x.comm.pcie import _dma_kernels as dma

    assert dma._MIN_SAFE_BF16_SCALE == 2.0**-133
    assert dma._MIN_NORMAL_BF16_SCALE == 2.0**-126
    assert dma._BF16_SUBNORMAL_BOOST == 65536.0

    for exponent, relative_tol in ((-123, 0.25), (-126, 0.25), (-128, 0.25)):
        value = _f32(2.0**exponent)
        x = torch.zeros(32, dtype=torch.float32)
        x[0] = value
        old = _quantized_roundtrip_old(x, codec)
        assert float(old[0]) == 0.0, (
            f"K1r {codec} model unexpectedly preserved 2^{exponent}: {old[0]}"
        )
        new = _quantized_roundtrip_kernel(x, codec)
        assert torch.isfinite(new).all()
        assert float(new.abs().max()) > 0.0, (
            f"{codec}: quantized round-trip wiped 2^{exponent} to zero"
        )
        assert abs(float(new[0]) - value) <= abs(value) * relative_tol, (
            f"{codec}: 2^{exponent} round-trip {float(new[0])} outside tolerance"
        )
        # Only the impulse position is populated; no other element may dominate.
        assert float(new[1:].abs().max()) <= abs(value) * relative_tol

    # K1r even wiped a BF16-normal tiny block value (2^-126); K1r-2 preserves it.
    assert float(_quantized_roundtrip_old(
        torch.tensor([2.0**-126] + [0.0] * 31, dtype=torch.float32), codec
    )[0]) == 0.0


@pytest.mark.parametrize(
    ("codec", "qmax", "count", "old_overflows"),
    (
        ("i6", 31, 5, True),
        ("i4", 7, 9, True),
        ("i6", 31, 32, False),
        ("i4", 7, 32, False),
    ),
)
def test_t071_b071_quantized_roundtrip_extreme_inputs_finite(
    codec, qmax, count, old_overflows
):
    from b12x.comm.pcie import _dma_kernels as dma

    bf16_max = _f32(dma._BF16_MAX)
    x = torch.zeros(32, dtype=torch.float32)
    x[:count] = bf16_max

    old = _quantized_roundtrip_old(x, codec)
    if old_overflows:
        assert not torch.isfinite(old).all(), (
            f"K1r {codec} model unexpectedly finite for {count} BF16-max values"
        )

    new = _quantized_roundtrip_kernel(x, codec)
    assert torch.isfinite(new).all(), (
        f"{codec}: {count} BF16-max values produced non-finite inverse"
    )
    assert float(new.abs().max()) <= bf16_max
    # Quantized reconstruction must remain within the WHT/codec local-error
    # envelope relative to the BF16 max magnitude.
    rel_err = float((new - x).abs().max()) / bf16_max
    assert rel_err <= (0.65 if codec == "i6" else 0.95), (
        f"{codec}: extreme quantized round-trip relative error {rel_err}"
    )

    const = torch.full((32,), _f32(1.0e38), dtype=torch.float32)
    new_const = _quantized_roundtrip_kernel(const, codec)
    assert torch.isfinite(new_const).all(), (
        f"{codec}: constant 1e38 quantized round-trip produced non-finite"
    )
    rel_err_const = float((new_const - const).abs().max()) / _f32(1.0e38)
    assert rel_err_const < (0.05 if codec == "i6" else 0.20)

    # Source contract: both packed i4/i6 paths multiply by the shared boost
    # before the boosted reciprocal; the inverse is unclipped and saturation
    # happens at the final BF16 store boundary.
    path = Path(dma.__file__)
    q_src = _function_source(path, "_quantize_and_store_x8")
    assert q_src.count("v0 * boost * inv_scale") == 2  # i6 and i4 packers
    assert "scale_f32 < Float32(_MIN_NORMAL_BF16_SCALE)" in q_src
    assert "inv_scale = _rcp_approx_f32(scale_f32 * boost)" in q_src
    inv_src = _function_source(path, "_wht32_inv_x8")
    assert "fmin_f32" not in inv_src and "fmax_f32" not in inv_src
    for store_name in ("_store_bf16x8", "_store_bf16x4"):
        assert "_saturate_bf16_f32(" in _function_source(path, store_name)


def _quantize_wht_domain(x: torch.Tensor, codec: str) -> tuple[torch.Tensor, float]:
    """Return (q * scale) in the kernel's WHT domain for one 32-element group."""
    from b12x.comm.pcie import _dma_kernels as dma

    qmax = 31 if codec == "i6" else 7
    v = _wht32_fwd(x)
    amax = float(v.abs().max())
    raw = _kernel_raw_scale(amax, codec)
    max_safe = (
        dma._MAX_SAFE_BF16_SCALE if codec == "i6" else dma._MAX_SAFE_I4_BF16_SCALE
    )
    raw = min(raw, _f32(max_safe))
    raw = max(raw, _f32(dma._MIN_SAFE_BF16_SCALE))
    scale = _bf16(raw)
    boost = (
        _f32(dma._BF16_SUBNORMAL_BOOST)
        if scale < _f32(dma._MIN_NORMAL_BF16_SCALE)
        else _f32(1.0)
    )
    inv = _f32(1.0 / _f32(scale * boost))
    q = torch.tensor(
        [
            max(-qmax, min(qmax, _rni(_f32(_f32(float(vi) * boost) * inv))))
            for vi in v
        ],
        dtype=torch.float32,
    )
    return q * _f32(scale), scale


def test_t071_b071_oracle_uses_kernel_wht_inverse_order():
    """The round-trip oracle must use 32 * (H/32 x), not direct H x.

    Under intermediate overflow these differ; the previous direct-H oracle
    reported BF16 max (0x7F7F) where the kernel-order arithmetic gives finite
    0x7F76 for 18 BF16-max i4 values and 0x7F7E for 17 BF16-max i6 values.
    """
    from b12x.comm.pcie import _dma_kernels as dma

    bf16_max = _f32(dma._BF16_MAX)
    for codec, count, direct_bits, kernel_bits in (
        ("i4", 18, 0x7F7F, 0x7F76),
        ("i6", 17, 0x7F7F, 0x7F7E),
    ):
        x = torch.zeros(32, dtype=torch.float32)
        x[:count] = bf16_max
        y, _ = _quantize_wht_domain(x, codec)

        direct = _bf16_store_saturated(_wht32_inv_direct_h(y))
        kernel_order = _bf16_store_saturated(_wht32_inv_kernel(y))
        assert _bf16_bits(float(direct[0])) == direct_bits, codec
        assert _bf16_bits(float(kernel_order[0])) == kernel_bits, codec
        assert not torch.equal(direct, kernel_order), codec

        oracle = _quantized_roundtrip_kernel(x, codec)
        assert _bf16_bits(float(oracle[0])) == kernel_bits, codec
        assert torch.equal(oracle, kernel_order), codec


@pytest.mark.parametrize(
    ("codec", "subtotal_units", "residual_units"),
    (("i4", 255.5, 0.5), ("i6", 255.75, 0.75)),
)
def test_t071_b071_dequant_accum_cancellation_preserves_residual(
    codec, subtotal_units, residual_units
):
    """Two remote 2^127 impulses + local -BF16_MAX must keep the residual.

    All values are in units of 2^120.  The finite FP32 remote subtotal is
    255.5 (i4) / 255.75 (i6); adding local -255 must yield 0.5 / 0.75, not 0.
    """
    from b12x.comm.pcie import _dma_kernels as dma

    unit = 2.0**120
    bf16_max = _f32(dma._BF16_MAX)
    assert bf16_max == _f32(255.0 * unit)

    remote = torch.zeros(32, dtype=torch.float32)
    remote[0] = _f32(2.0**127)
    yd, _ = _quantize_wht_domain(remote, codec)

    # _DequantAccumLaunch accumulates the two identical remote groups in the
    # WHT domain, applies the kernel-order inverse, then adds local in FP32.
    accum_wht = yd + yd
    subtotal = _wht32_inv_kernel(accum_wht)
    assert torch.isfinite(subtotal).all()
    assert float(subtotal[0]) / unit == subtotal_units
    assert torch.all(subtotal[1:] == 0.0)

    local = torch.zeros(32, dtype=torch.float32)
    local[0] = -bf16_max
    pre_store = subtotal + local
    assert torch.isfinite(pre_store).all()
    assert float(pre_store[0]) / unit == residual_units

    # A premature BF16 saturate inside the inverse (K1r2) clips 255.5/255.75
    # to 255 before the local add, wiping the residual to zero.
    k1r2_subtotal = subtotal.clamp(-bf16_max, bf16_max)
    k1r2_out = (k1r2_subtotal + local).to(torch.bfloat16).to(torch.float32)
    assert float(k1r2_out[0]) == 0.0

    # The fixed path saturates only at the final BF16 storage boundary.
    stored = _bf16_store_saturated(pre_store)
    assert float(stored[0]) / unit == residual_units
    assert torch.isfinite(stored).all()
    assert float(stored.abs().max()) <= bf16_max

    path = Path(dma.__file__)
    inv_src = _function_source(path, "_wht32_inv_x8")
    assert "fmin_f32" not in inv_src and "fmax_f32" not in inv_src
    for store_name in ("_store_bf16x8", "_store_bf16x4"):
        assert "_saturate_bf16_f32(" in _function_source(path, store_name)


def test_t071_b071_wire_format_subnormal_scale_qualification():
    """Qualify format impact: layout unchanged; BF16 subnormal scales now emitted.

    K1r-2 keeps the K1r payload (128 elements, 4 independent BF16 scales per
    128-element block, WHT H/32 domain).  It additionally emits previously
    unused BF16 subnormal scale bit patterns (exponent field 0, mantissa 1..127)
    for tiny groups.  A K1r decoder already extracts those bits as subnormal
    FP32 scales, so the encoding is decode-compatible with K1r; K1 (pre-remediation
    unnormalised-H wire) remains incompatible because K1r changed scale meanings
    by 1/32.
    """
    from b12x.comm.pcie import _dma_kernels as dma

    assert dma._MIN_SAFE_BF16_SCALE == 2.0**-133
    # Bit layout of 5 * 2^-133 (the scale emitted for single 2^-123 i4 input).
    scale = _bf16(5.0 * 2.0**-133)
    bits = _bf16_bits(scale)
    assert (bits & 0x7F80) == 0 and (bits & 0x7F) == 5
    # Existing extractor bit-shifts BF16 into FP32: value matches exactly.
    decoded_bits = (bits & 0xFFFF) << 16
    decoded = struct.unpack("f", struct.pack("I", decoded_bits))[0]
    assert decoded == _f32(5.0 * 2.0**-133)
    # Quantisation ratio with the kernel's shared boost is bounded by qmax.
    boosted_scale = _f32(decoded * _f32(dma._BF16_SUBNORMAL_BOOST))
    assert math.isfinite(boosted_scale) and boosted_scale > 0.0
    assert math.isfinite(_f32(1.0 / boosted_scale))


def test_t071_b071_scale_oracle_uses_kernel_reciprocal_constant():
    """Oracle scale must be ``amax * Float32(inv_max)``, not host ``amax / qmax``.

    Astra's i4 counterexample group ``[336.0, 0.875, 0, ...]`` has WHT-domain
    amax 10.52734375: division gives raw 1.50390625 -> BF16 1.5 -> lane 0 336,
    while the kernel reciprocal-constant product gives 1.5039063692 -> BF16
    1.5078125 -> lane 0 338.
    """
    from b12x.comm.pcie import _dma_kernels as dma

    x = torch.zeros(32, dtype=torch.float32)
    x[0] = _f32(336.0)
    x[1] = _f32(0.875)
    v = _wht32_fwd(x)
    amax = float(v.abs().max())
    host_raw = _f32(amax / 7)
    kernel_raw = _kernel_raw_scale(amax, "i4")
    assert host_raw == _f32(1.50390625)
    assert kernel_raw == _f32(1.5039063692092896)
    assert kernel_raw != host_raw
    assert _bf16(host_raw) == _f32(1.5)
    assert _bf16(kernel_raw) == _f32(1.5078125)

    def reconstruct(raw):
        scale = _bf16(raw)
        inv = _f32(1.0 / scale)
        q = torch.tensor(
            [max(-7, min(7, _rni(_f32(float(vi) * inv)))) for vi in v],
            dtype=torch.float32,
        )
        y = (q * _f32(scale)).to(torch.float32)
        return float(_bf16_store_saturated(_wht32_inv_kernel(y))[0])

    assert reconstruct(host_raw) == 336.0
    assert reconstruct(kernel_raw) == 338.0

    _, scale = _quantize_wht_domain(x, "i4")
    assert scale == _f32(1.5078125)
    fixed = _quantized_roundtrip_kernel(x, "i4")
    assert float(fixed[0]) == 338.0

    q_src = _function_source(Path(dma.__file__), "_quantize_and_store_x8")
    assert "raw_scale = amax * Float32(inv_max)" in q_src


def test_t071_b071_saturate_bf16_preserves_nan_source_and_model():
    """Final saturation must propagate NaN instead of clipping it to -BF16_MAX."""
    from b12x.comm.pcie import _dma_kernels as dma

    bf16_max = _f32(dma._BF16_MAX)
    x = torch.tensor(
        [float("nan"), -float("nan"), 1.0, -1.0, -4.0e38, 4.0e38],
        dtype=torch.float32,
    )
    old_clamped = _saturate_bf16_f32_ptx_minmax(x)
    assert torch.all(old_clamped[:2] == -bf16_max)
    old_stored = old_clamped.to(torch.bfloat16).to(torch.float32)
    assert torch.all(old_stored[:2] == -bf16_max)

    new_stored = _bf16_store_saturated(x)
    assert torch.isnan(new_stored[:2]).all()
    assert torch.isfinite(new_stored[2:]).all()
    assert float(new_stored[2]) == 1.0
    assert float(new_stored[3]) == -1.0
    assert float(new_stored[4]) == -bf16_max
    assert float(new_stored[5]) == bf16_max

    path = Path(dma.__file__)
    sat_src = _function_source(path, "_saturate_bf16_f32")
    assert "fmin_f32(fmax_f32(" not in sat_src
    assert_saturate_bf16_nan_contract(
        path.read_text(encoding="utf-8"), source_name=str(path)
    )
    for store_name in ("_store_bf16x8", "_store_bf16x4"):
        assert "_saturate_bf16_f32(" in _function_source(path, store_name)


def test_t071_b071_saturate_bf16_contract_rejects_selp_mutant():
    """Negative controls: contract rejects PTX/operand/keyword/rebind/doc mutants."""
    from b12x.comm.pcie import _dma_kernels as dma

    path = Path(dma.__file__)
    source = path.read_text(encoding="utf-8")
    assert_saturate_bf16_nan_contract(source, source_name=str(path))

    selp_original = "selp.f32 $0, $1, clamped, is_nan;"
    assert selp_original in source
    mutant_selp = source.replace(
        selp_original, "selp.f32 $0, clamped, clamped, is_nan;"
    )
    assert mutant_selp != source
    with pytest.raises(AssertionError, match="selp.f32 must select original"):
        assert_saturate_bf16_nan_contract(mutant_selp, source_name="mutant-selp")

    mutant_swapped = source.replace(
        selp_original, "selp.f32 $0, clamped, $1, is_nan;"
    )
    assert mutant_swapped != source
    with pytest.raises(AssertionError, match="selp.f32 must select original"):
        assert_saturate_bf16_nan_contract(mutant_swapped, source_name="mutant-swapped")

    setp_original = "setp.nan.f32 is_nan, $1, $1;"
    assert setp_original in source
    mutant_setp = source.replace(setp_original, "setp.nan.f32 is_nan, $2, $2;")
    assert mutant_setp != source
    with pytest.raises(AssertionError, match="setp.nan.f32 must test original"):
        assert_saturate_bf16_nan_contract(mutant_setp, source_name="mutant-setp")

    # Reassigning v before the validated assembly discards NaN before it runs.
    return_anchor = (
        "    BF16 pack receives NaN instead of the negative maximum.\n"
        "    \"\"\"\n"
        "    return Float32(\n"
    )
    assert return_anchor in source
    mutant_rebind = source.replace(
        return_anchor,
        "    BF16 pack receives NaN instead of the negative maximum.\n"
        "    \"\"\"\n"
        "    v = fmax_f32(v, Float32(-_BF16_MAX))\n"
        "    return Float32(\n",
        1,
    )
    assert mutant_rebind != source
    with pytest.raises(AssertionError, match="single direct return"):
        assert_saturate_bf16_nan_contract(
            mutant_rebind, source_name="mutant-rebind-v"
        )

    # Swapped loc/ip keyword values (keyword names stay {loc, ip}).
    mutant_keywords = (
        source.replace(
            "Float32(v).ir_value(loc=loc, ip=ip)",
            "Float32(v).ir_value(loc=ip, ip=loc)",
        )
        .replace(
            "Float32(-_BF16_MAX).ir_value(loc=loc, ip=ip)",
            "Float32(-_BF16_MAX).ir_value(loc=ip, ip=loc)",
        )
        .replace(
            "Float32(_BF16_MAX).ir_value(loc=loc, ip=ip)",
            "Float32(_BF16_MAX).ir_value(loc=ip, ip=loc)",
        )
    )
    assert mutant_keywords != source
    with pytest.raises(AssertionError, match="keyword loc= must bind loc"):
        assert_saturate_bf16_nan_contract(
            mutant_keywords, source_name="mutant-swapped-keywords"
        )

    # Swapped +/-BF16_MAX inline_asm operands (would clamp to -BF16_MAX).
    negative_operand = "                Float32(-_BF16_MAX).ir_value(loc=loc, ip=ip),"
    positive_operand = "                Float32(_BF16_MAX).ir_value(loc=loc, ip=ip),"
    assert negative_operand in source and positive_operand in source
    swapped_operands = source.replace(
        negative_operand + "\n" + positive_operand,
        positive_operand + "\n" + negative_operand,
    )
    assert swapped_operands != source
    with pytest.raises(AssertionError, match="operands must be"):
        assert_saturate_bf16_nan_contract(
            swapped_operands, source_name="mutant-swapped-operands"
        )

    # Wrong constraint string.
    constraint_original = '"=f,f,f,f"'
    assert constraint_original in source
    mutant_constraint = source.replace(constraint_original, '"=f,f,f"')
    assert mutant_constraint != source
    with pytest.raises(AssertionError, match="constraints must be"):
        assert_saturate_bf16_nan_contract(
            mutant_constraint, source_name="mutant-constraints"
        )

    # Extra unrecognized PTX instruction before selp or after selp.
    selp_line = "                " + selp_original
    assert selp_line in source
    extra_before = source.replace(
        selp_line, "                not.pred is_nan, is_nan;\n" + selp_line
    )
    assert extra_before != source
    with pytest.raises(AssertionError, match="unrecognized PTX line"):
        assert_saturate_bf16_nan_contract(extra_before, source_name="mutant-extra-before")

    extra_after = source.replace(
        selp_line, selp_line + "\n                mov.f32 $0, clamped;"
    )
    assert extra_after != source
    with pytest.raises(AssertionError, match="unrecognized PTX line"):
        assert_saturate_bf16_nan_contract(extra_after, source_name="mutant-extra-after")

    # Docstring-only insertion: replace the real inline_asm PTX with a benign
    # stub and move the expected PTX contract text into the function docstring.
    tree = ast.parse(source)
    sat_function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_saturate_bf16_f32"
    )
    asm_call = next(
        node
        for node in ast.walk(sat_function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "inline_asm"
    )
    asm_node = asm_call.args[2]
    assert isinstance(asm_node, ast.Constant) and isinstance(asm_node.value, str)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    start = offsets[asm_node.lineno - 1] + asm_node.col_offset
    end = offsets[asm_node.end_lineno - 1] + asm_node.end_col_offset
    benign_asm = '"{ mov.f32 $0, $1; }"'
    docstring_injected = (
        source[:start]
        + benign_asm
        + source[end:]
    )
    docstring_injected = docstring_injected.replace(
        "    \"\"\"Clamp finite FP32 to +/-BF16 max while propagating NaN.",
        "    \"\"\"Clamp finite FP32 to +/-BF16 max while propagating NaN.\n"
        "    Injected docstring PTX: .reg .f32 clamped; selp.f32 $0, $1, clamped, is_nan;",
        1,
    )
    assert docstring_injected != source
    with pytest.raises(AssertionError, match="unexpected inline PTX text"):
        assert_saturate_bf16_nan_contract(
            docstring_injected, source_name="mutant-docstring-only"
        )


@pytest.mark.parametrize("codec", ("i4", "i6"))
def test_t071_b071_nan_propagates_through_wht_codec_store(codec):
    """Both WHT codecs must preserve a NaN decoded scale/result through storage."""
    from b12x.comm.pcie import _dma_kernels as dma

    bf16_max = _f32(dma._BF16_MAX)
    # Packed BF16 scale word with two NaN scales; low/high extraction yields NaN.
    nan_scale_word = 0x7FC07FC0
    low_bits = (nan_scale_word << 16) & 0xFFFFFFFF
    high_bits = nan_scale_word & 0xFFFF0000
    for bits in (low_bits, high_bits):
        scale = struct.unpack("f", struct.pack("I", bits))[0]
        assert math.isnan(scale)

    scale = struct.unpack("f", struct.pack("I", high_bits))[0]
    decoded = torch.ones(32, dtype=torch.float32) * scale
    assert torch.isnan(decoded).all()
    inverted = _wht32_inv_kernel(decoded)
    assert torch.isnan(inverted).all()
    old_stored = (
        _saturate_bf16_f32_ptx_minmax(inverted)
        .to(torch.bfloat16)
        .to(torch.float32)
    )
    assert torch.all(old_stored == -bf16_max)
    new_stored = _bf16_store_saturated(inverted)
    assert torch.isnan(new_stored).all()

    path = Path(dma.__file__)
    decode_src = _function_source(path, "_decode_payload_x8_raw")
    assert decode_src.count("_extract_bf16_scale(") == 2
    assert_saturate_bf16_nan_contract(
        path.read_text(encoding="utf-8"), source_name=str(path)
    )
    for store_name in ("_store_bf16x8", "_store_bf16x4"):
        assert "_saturate_bf16_f32(" in _function_source(path, store_name)


@pytest.mark.parametrize("codec", ("e4m3", "i8", "mx"))
def test_t071_b071_nan_propagates_through_non_wht_codec_store(codec):
    """Non-WHT codecs (e4m3/i8/mx) share the final store and must keep NaN."""
    from b12x.comm.pcie import _dma_kernels as dma

    bf16_max = _f32(dma._BF16_MAX)
    path = Path(dma.__file__)
    x8_decode = _function_source(path, "_decode_payload_x8_raw")
    x4_decode = _function_source(path, "_decode_payload")
    if codec == "mx":
        mx_src = _function_source(path, "_mx_scale")
        assert "setp.eq.u32 is_nan, $1, 255" in mx_src
        assert "@is_nan mov.u32 bits, 0x7fffffff" in mx_src
        assert "_mx_scale(" in x8_decode
        assert "_mx_scale(" in x4_decode
    else:
        assert "_ld_global_f32(" in x8_decode
        assert "_ld_global_f32(" in x4_decode

    # Both malformed FP32 scales and MX byte 255 decode to NaN; q * NaN is NaN
    # with no WHT inverse on the non-WHT path.
    scale = float("nan")
    values = torch.ones(128, dtype=torch.float32) * scale
    assert torch.isnan(values).all()
    old_stored = (
        _saturate_bf16_f32_ptx_minmax(values).to(torch.bfloat16).to(torch.float32)
    )
    assert torch.all(old_stored == -bf16_max)
    new_stored = _bf16_store_saturated(values)
    assert torch.isnan(new_stored).all()

    assert_saturate_bf16_nan_contract(
        path.read_text(encoding="utf-8"), source_name=str(path)
    )
    assert "_saturate_bf16_f32(" in _function_source(path, "_store_bf16x8")
    assert "_saturate_bf16_f32(" in _function_source(path, "_store_bf16x4")
    # The inverse is gated to the WHT codecs only; non-WHT path stores directly.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    store_kernel = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_DequantStoreLaunch":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    store_kernel = ast.unparse(item)
    assert store_kernel is not None
    guarded = [
        line
        for line in store_kernel.splitlines()
        if "cutlass.const_expr(self._codec in" in line
        and "'i6'" in line
        and "'i4'" in line
    ]
    assert guarded
    assert 0 <= store_kernel.index("self._codec in") < store_kernel.index(
        "_wht32_inv_x8("
    )
    assert "_store_bf16x4(out, elem0, v0, v1, v2, v3)" in store_kernel
