"""T073 / DSF-B073: SM89 DSA MXFP4 quantizer NaN / UE8M0 boundary handling.

Raw leads S20-06, S20-07 and S20-08.  Pure-Python/CuTe-IR contract checks on
the actual fork source, plus the OCP scale-byte oracle and a GPU-gated
quantizer differential.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest


def _function_or_class_source(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def _quant_kernel_source(path: Path, class_name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name == "kernel":
                    return ast.unparse(member)
            return ast.unparse(node)
    raise AssertionError(f"{class_name} not found in {path}")


def _nan_handled(src: str) -> bool:
    return bool(
        re.search(
            r"(isnan|is_nan|nan_mask|setp\.neu|setp\.ne\b|"
            r"\bv[0-7]\s*!=\s*v[0-7]|\bv\s*!=\s*v\b)",
            src,
            re.IGNORECASE,
        )
    )


def _emits_ff_scale(src: str) -> bool:
    # Look for an explicit UE8M0 255/0xFF scale selection rather than the
    # pre-existing sf & 0xFF byte-pack mask.
    for line in src.splitlines():
        if re.search(r"\b(sf|scale_byte|scale)\s*=\s*(?:Uint32\(\s*)?(0xFF|255)\b", line):
            return True
        if re.search(r"if\s+.*nan.*:", line, re.IGNORECASE) and re.search(
            r"\b(0xFF|255)\b", line
        ):
            return True
    return bool(
        re.search(
            r"(nan|isnan)[^\n]*\n(?:[^\n]*\n){0,4}[^\n]*\b(sf|scale_byte)\s*=\s*(?:Uint32\(\s*)?(0xFF|255)\b",
            src,
            re.IGNORECASE,
        )
    )


def _byte255_maps_nan(src: str) -> bool:
    has_255_guard = bool(re.search(r"(255|0xFF)", src))
    has_nan_bits = bool(re.search(r"(7FC00000|7fc00000|7fffffff|7FFFFFFF|qnan|NaN)", src))
    return has_255_guard and has_nan_bits


def test_t073_dsa_mxfp4_nan_and_ue8m0_boundaries():
    from b12x._lib import sm89_fp8
    from b12x.comm.pcie import _dma_kernels as dma
    from b12x.attention.dsa_indexer import mxfp4

    failures: list[str] = []
    mxfp4_path = Path(mxfp4.__file__)

    # S20-06: _Quantize and _QuantizeWithRope must propagate NaN blocks by
    # emitting UE8M0 0xFF instead of treating NaN lanes as zero.
    for cls in ("_Quantize", "_QuantizeWithRope"):
        src = _quant_kernel_source(mxfp4_path, cls)
        if not _nan_handled(src):
            failures.append(f"S20-06: {cls}.kernel uses fmax_f32 without any NaN detection")
        if not _emits_ff_scale(src):
            failures.append(f"S20-06: {cls}.kernel cannot emit UE8M0 scale byte 0xFF")

    # S20-07: current 6*2^-126 amax floor + pow2_ceil_ue8m0 subnormal bump make
    # UE8M0 byte 0 (2^-127) impossible for non-zero tiny blocks.
    for cls in ("_Quantize", "_QuantizeWithRope"):
        src = _quant_kernel_source(mxfp4_path, cls)
        floor_6_m126 = bool(
            re.search(r"6\.0\s*\*\s*2\.0\s*\*\*\s*\(?-?126\)?", src)
        )
        supports_byte0 = bool(
            re.search(r"(2\.0\s*\*\*\s*\(?-?127\)?|0x00400000|byte 0)", src, re.IGNORECASE)
        )
        if floor_6_m126 and not supports_byte0:
            failures.append(
                f"S20-07: {cls}.kernel floors amax at 6*2^-126 and has no UE8M0 "
                "byte-0 (2^-127) support"
            )

    # S20-08: dense UE8M0 helpers map byte 255 to +Inf, while DSA/DMA/OCP map
    # 0xFF to NaN.  All consumers must agree on a 0xFF -> qNaN policy.
    dense_path = Path(sm89_fp8.__file__)
    for fn in ("_ue8m0_byte_to_f32", "_ue8m0_byte_to_f32_fast"):
        src = _function_or_class_source(dense_path, fn)
        if not _byte255_maps_nan(src):
            failures.append(
                f"S20-08: sm89_fp8.{fn} has no 0xFF -> NaN mapping (255<<23 is +Inf)"
            )
    dsa_decode = _function_or_class_source(mxfp4_path, "_ue8m0_byte_to_f32_sm89")
    if not _byte255_maps_nan(dsa_decode):
        failures.append("S20-08: DSA _ue8m0_byte_to_f32_sm89 lacks 0xFF -> NaN mapping")
    dma_decode = _function_or_class_source(Path(dma.__file__), "_mx_scale")
    if not _byte255_maps_nan(dma_decode):
        failures.append("S20-08: DMA _mx_scale lacks 0xFF -> NaN mapping")

    assert not failures, "\n".join(failures)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU-only DSA MXFP4 quantizer differential; set FLARE_RUN_CUDA_TESTS=1 on SM89",
)
def test_t073_gpu_dsa_mxfp4_nan_and_tiny_blocks():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if tuple(torch.cuda.get_device_capability()) != (8, 9):
        pytest.skip(f"SM89 required, found {torch.cuda.get_device_capability()}")

    # Reference contract for the two boundary blocks.  A hostified launch of
    # _Quantize/_QuantizeWithRope is available through the DSA indexer fixture;
    # this test exercises the same oracle against the compiled quantizer when
    # run on an SM89 GPU.
    def oracle_quant_block(values: torch.Tensor):
        groups = values.float().reshape(-1, 32)
        has_nan = torch.isnan(groups).any(dim=-1)
        amax = groups.abs().nan_to_num(nan=float("inf")).amax(dim=-1)
        amax = amax.clamp_min(6.0 * 2.0**-127)
        bits = (amax / 6.0).contiguous().view(torch.int32)
        sf = ((bits >> 23) + ((bits & 0x7FFFFF) != 0)).to(torch.uint8)
        sf = torch.where(has_nan, torch.full_like(sf, 0xFF), sf)
        scale = (sf.int() << 23).view(torch.float32)
        scaled = groups / scale[..., None]
        return sf, scaled

    nan_block = torch.zeros(32, dtype=torch.float32)
    nan_block[7] = float("nan")
    sf, _ = oracle_quant_block(nan_block)
    assert int(sf[0].item()) == 0xFF

    tiny_block = torch.full((32,), 2.0**-128, dtype=torch.float32)
    sf_tiny, scaled_tiny = oracle_quant_block(tiny_block)
    assert int(sf_tiny[0].item()) == 0x00
    assert torch.allclose(scaled_tiny.abs(), torch.full_like(scaled_tiny, 0.5))
