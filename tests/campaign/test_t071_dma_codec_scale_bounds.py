"""T071 / DSF-B071: SM89 PCIe DMA i8/e4m3 codec scale-bound defects.

Raw leads S20-01..S20-04.  The CPU contract below inspects the fork's
``_dma_kernels.py`` constants and ``_quantize_and_store_x8`` source, while the
SM89 GPU test exercises the actual quantize/dequantize kernels (gated by
FLARE_RUN_CUDA_TESTS=1 because the campaign baseline is CPU-only).
"""

from __future__ import annotations

import ast
import os
import re
import struct
import sys
from pathlib import Path

import pytest

_CAMPAIGN_DIR = str(Path(__file__).resolve().parent)
if _CAMPAIGN_DIR not in sys.path:
    sys.path.insert(0, _CAMPAIGN_DIR)

from _b071_contract import assert_saturate_bf16_nan_contract


def _function_source(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def test_t071_dma_codec_scale_boundary_contract():
    from b12x.comm.pcie import _dma_kernels as dma

    failures: list[str] = []
    flt_min = 2.0**-126  # FP32 FLT_MIN (1.17549435e-38)

    # S20-01: _MIN_SAFE_SCALE is below FP32 FLT_MIN, so subnormal non-zero
    # scales reach rcp.approx.f32 (which maps subnormal inputs to +/-Inf).
    if dma._MIN_SAFE_SCALE < flt_min:
        failures.append(
            f"S20-01: _MIN_SAFE_SCALE={dma._MIN_SAFE_SCALE!r} < FLT_MIN={flt_min!r}"
        )

    # S20-03: minimum floors are far above 2^-126 and reset small non-zero blocks
    # to scale 1.0 (wiping the whole block to zero).
    if dma._MIN_SAFE_BF16_SCALE > 1e-37:
        failures.append(
            f"S20-03: _MIN_SAFE_BF16_SCALE={dma._MIN_SAFE_BF16_SCALE!r} > 1e-37 "
            "(small non-zero i4/i6 blocks are reset to zero)"
        )
    if dma._MIN_SAFE_SCALE > 1e-37:
        failures.append(
            f"S20-03: _MIN_SAFE_SCALE={dma._MIN_SAFE_SCALE!r} > 1e-37 "
            "(small non-zero i8/e4m3 blocks are reset to zero)"
        )

    # S20-04: i4/i6 upper cap clips finite BF16 magnitudes above ~3.1e36.
    if dma._MAX_SAFE_BF16_SCALE < 1.0e37:
        failures.append(
            f"S20-04: _MAX_SAFE_BF16_SCALE={dma._MAX_SAFE_BF16_SCALE!r} < 1e37 "
            "(finite extreme magnitudes dequantize >~100x too small)"
        )

    src = _function_source(Path(dma.__file__), "_quantize_and_store_x8")
    anchor = src.find("scale_u32 = Uint32(0)")
    start = src.find("scale = amax * Float32(inv_max)", anchor)
    inv_pos = src.find("inv_scale", start) if start >= 0 else -1
    line_end = src.find("\n", inv_pos) if inv_pos >= 0 else -1
    if start < 0 or inv_pos < 0 or line_end < 0:
        failures.append("could not locate i8/e4m3 scale computation in _quantize_and_store_x8")
        branch = ""
    else:
        branch = src[start:line_end]

    # S20-01 contract: either the floor is raised to FLT_MIN, the non-zero
    # subnormal scale itself is clamped, or inversion uses exact division/rn.
    safe_inversion = bool(
        re.search(
            r"(div_rn_f32\([^)]*scale|rcp\.rn|_rcp_rn|Float32\(1\.0\)\s*/\s*scale)",
            branch,
        )
    )
    subnormal_guard = dma._MIN_SAFE_SCALE >= flt_min or safe_inversion or bool(
        re.search(
            r"(FLT_MIN|1\.175494|scale\s*<\s*Float32\(|fmax_f32\(scale|max\(scale)",
            branch,
        )
    )
    if not subnormal_guard:
        failures.append(
            "S20-01: i8/e4m3 branch passes subnormal non-zero scale directly to "
            "_rcp_approx_f32 without a FLT_MIN clamp"
        )

    # S20-02: i8/e4m3 branch lacks the symmetric upper clamp used by i4/i6.
    inf_guard = bool(
        re.search(
            r"(scale\s*>\s*Float32\(|_MAX_SAFE_SCALE|_MAX_SAFE_BF16_SCALE|"
            r"fmin_f32\(scale|min\(scale)",
            branch,
        )
    )
    if not inf_guard:
        failures.append(
            "S20-02: i8/e4m3 branch has no upper scale clamp for +/-Inf amax "
            "(Inf*inv_scale with inv_scale=0 produces NaN)"
        )

    # NaN must survive the shared final saturation: plain PTX min/max would
    # select the numeric binding and silently turn NaN into -BF16_MAX.
    sat_path = Path(dma.__file__)
    try:
        assert_saturate_bf16_nan_contract(
            sat_path.read_text(encoding="utf-8"), source_name=str(sat_path)
        )
    except AssertionError as exc:
        failures.append(
            "shared _saturate_bf16_f32 lacks NaN-propagating selection "
            f"(plain PTX min/max clips NaN to -BF16_MAX): {exc}"
        )

    assert not failures, "\n".join(failures)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU-only SM89 DMA codec test; set FLARE_RUN_CUDA_TESTS=1 on an SM89 host",
)
def test_t071_gpu_dma_codec_scale_bounds():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if tuple(torch.cuda.get_device_capability()) != (8, 9):
        pytest.skip(f"SM89 required, found {torch.cuda.get_device_capability()}")

    from b12x.comm.pcie._dma_kernels import DmaKernels, compile_launchers

    dev = torch.device("cuda", torch.cuda.current_device())
    installed: dict[str, DmaKernels] = {}

    def kernels_for(codec: str) -> DmaKernels:
        if codec not in installed:
            launchers = compile_launchers(world_size=8, wire_mode=f"{codec}_ring")
            kernels = DmaKernels(None)
            kernels.install(launchers)
            installed[codec] = kernels
        return installed[codec]

    def round_trip(codec: str, src: torch.Tensor) -> torch.Tensor:
        kernels = kernels_for(codec)
        elems = int(src.numel())
        blocks = elems // 128
        if codec in ("i4", "i6"):
            payload_bytes = blocks * (64 if codec == "i4" else 96)
        else:
            payload_bytes = blocks * 128
        scales_bytes = blocks * 8
        payload = torch.empty(payload_bytes, dtype=torch.uint8, device=dev)
        scales = torch.empty(scales_bytes, dtype=torch.uint8, device=dev)
        out = torch.empty_like(src)
        kernels._quant(codec, src.data_ptr(), payload.data_ptr(), scales.data_ptr(), elems)
        kernels._dequant_store(
            codec, out.data_ptr(), payload.data_ptr(), scales.data_ptr(), elems
        )
        torch.cuda.synchronize(dev)
        return out

    # S20-01: subnormal block scale with zero lanes must not turn zeros into NaN.
    for codec, amax in (("e4m3", 2.0e-36), ("i8", 8.0e-37)):
        src = torch.zeros(128, dtype=torch.bfloat16, device=dev)
        src[0] = amax
        src[1] = -amax
        out = round_trip(codec, src)
        assert not torch.isnan(out).any(), f"{codec}: subnormal scale produced NaN"
        assert torch.isfinite(out).all(), f"{codec}: subnormal scale produced non-finite"
        assert out[2:].float().abs().max().item() <= amax * 1e-2, (
            f"{codec}: zero lanes corrupted under subnormal scale: {out[:4]}"
        )

    # S20-02: +/-Inf inputs must not encode NaN payloads for e4m3/i8.
    for codec in ("e4m3", "i8"):
        src = torch.randn(4096, dtype=torch.bfloat16, device=dev)
        src[0] = float("inf")
        src[17] = float("-inf")
        src[256] = float("inf")
        src[257] = float("-inf")
        out = round_trip(codec, src)
        assert not torch.isnan(out).any(), f"{codec}: Inf input produced NaN"
        assert torch.isfinite(out).all(), f"{codec}: Inf input produced non-finite"

    # NaN wire scales (MX byte 255, or malformed FP32/BF16 scales) must
    # propagate as NaN through every codec's final store, never as -BF16_MAX.
    for codec, payload_bytes, scales_host in (
        ("mx", 128, bytes([0xFF, 0xFF, 0xFF, 0xFF]) + bytes(4)),
        ("i8", 128, struct.pack("<f", float("nan")) + bytes(4)),
        ("e4m3", 128, struct.pack("<f", float("nan")) + bytes(4)),
        ("i6", 96, b"\xC0\x7F" * 4),
        ("i4", 64, b"\xC0\x7F" * 4),
    ):
        kernels = kernels_for(codec)
        elems = 128
        payload = torch.zeros(payload_bytes, dtype=torch.uint8, device=dev)
        scales = torch.tensor(
            list(scales_host), dtype=torch.uint8, device=dev
        )
        out = torch.empty(elems, dtype=torch.bfloat16, device=dev)
        kernels._dequant_store(
            codec, out.data_ptr(), payload.data_ptr(), scales.data_ptr(), elems
        )
        torch.cuda.synchronize(dev)
        assert torch.isnan(out).all(), (
            f"{codec}: NaN scale did not propagate (got {out[:4]})"
        )

    # S20-03: small non-zero blocks must survive instead of being wiped to zero.
    for codec in ("i6", "i4"):
        src = torch.full((128,), 1.0e-34, dtype=torch.bfloat16, device=dev)
        src[64:] = 0
        out = round_trip(codec, src)
        assert out[:64].float().abs().min().item() > 1.0e-35, (
            f"{codec}: 1e-34 block was wiped: max={out.float().abs().max().item()}"
        )
    for codec in ("e4m3", "i8"):
        src = torch.full((128,), 1.0e-37, dtype=torch.bfloat16, device=dev)
        src[64:] = 0
        out = round_trip(codec, src)
        assert out[:64].float().abs().min().item() > 1.0e-38, (
            f"{codec}: 1e-37 block was wiped: max={out.float().abs().max().item()}"
        )

    # S20-04: finite extreme blocks must round-trip within codec error bound.
    for codec, bound in (("i6", 0.05), ("i4", 0.20)):
        src = torch.full((128,), 1.0e38, dtype=torch.bfloat16, device=dev)
        out = round_trip(codec, src)
        rel_err = (
            (out.float() - src.float()).abs().max() / src.float().abs().max()
        ).item()
        assert rel_err < bound, f"{codec}: 1e38 block relative error {rel_err:.3f}"
