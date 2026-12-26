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


def _ocp_mxfp4_oracle(values):
    """CPU oracle mirroring _Quantize/_QuantizeWithRope UE8M0 + E2M1 packing.

    Byte 0 represents OCP MX minimum scale 2^-127 (0x00400000, not 0.0), and
    NaN blocks emit UE8M0 0xFF.  Returns (scale_bytes, scaled_f32, packed_u8).
    """
    torch = pytest.importorskip("torch")
    flat = values.float().reshape(-1, 128)
    groups = flat.reshape(-1, 4, 32)
    has_nan = torch.isnan(groups).any(dim=-1)
    amax = groups.abs().nan_to_num(nan=0.0).amax(dim=-1)
    # Kernel clamp: fmax(amax, 6 * 2^-127); raw_scale = amax / 6.
    amax = amax.clamp_min(6.0 * 2.0**-127)
    raw = (amax / 6.0).contiguous()
    sf = torch.zeros(raw.shape, dtype=torch.uint8)
    scale = torch.full_like(raw, 2.0**-127)
    normal = raw > 2.0**-127
    if bool(normal.any()):
        bits = raw[normal].contiguous().view(torch.int32)
        sf_n = (
            (bits >> 23) + ((bits & 0x7FFFFF) != 0)
        ).to(torch.uint8)
        sf[normal] = sf_n
        scale[normal] = (sf_n.int() << 23).view(torch.float32)
    sf = torch.where(has_nan, torch.full_like(sf, 0xFF), sf)
    scale = torch.where(has_nan, torch.full_like(scale, float("nan")), scale)
    scaled = groups / scale[..., None]
    # OCP E2M1 positive LUT codes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = (scaled.abs()[..., None] - lut).abs().argmin(dim=-1).to(torch.uint8)
    signs = (torch.signbit(scaled).to(torch.uint8) << 3) & 0x08
    codes = codes | signs
    packed = codes.reshape(-1, 64)[:, ::2] | (codes.reshape(-1, 64)[:, 1::2] << 4)
    return sf.reshape(*values.shape[:-1], 4), scaled, packed.reshape(*values.shape[:-1], 64)


def test_t073_oracle_byte0_and_nan_contract_cpu():
    torch = pytest.importorskip("torch")

    nan_block = torch.zeros((1, 128), dtype=torch.float32)
    nan_block[0, 7] = float("nan")
    sf, _, _ = _ocp_mxfp4_oracle(nan_block)
    # Only the 32-element group containing index 7 receives the NaN marker;
    # the remaining three all-zero groups emit byte 0 (2^-127 scale).
    assert sf[0].tolist() == [0xFF, 0x00, 0x00, 0x00]

    tiny_block = torch.full((1, 128), 2.0**-128, dtype=torch.float32)
    sf_tiny, scaled_tiny, packed_tiny = _ocp_mxfp4_oracle(tiny_block)
    assert int(sf_tiny[0, 0].item()) == 0x00
    assert torch.allclose(
        scaled_tiny.abs().reshape(-1),
        torch.full((128,), 0.5, dtype=torch.float32),
    )
    # 0.5 maps to E2M1 code 1 in every low/high nibble -> 0x11.
    assert torch.all(packed_tiny == 0x11)


def _assert_t073_quantizer_fixture_outputs(
    q_scales, q_packed, q_scales_rope, q_packed_rope
):
    """Validate the tiny/NaN GPU fixture outputs and fused-RoPE agreement.

    Shared with a CPU PyTorch test so the tensor indexing and the reachable
    fused-RoPE comparison are exercised without a GPU.
    """
    torch = pytest.importorskip("torch")
    assert tuple(q_scales.shape) == (2, 1, 4), q_scales.shape
    assert tuple(q_packed.shape) == (2, 1, 64), q_packed.shape
    assert tuple(q_scales_rope.shape) == (2, 1, 4), q_scales_rope.shape
    assert tuple(q_packed_rope.shape) == (2, 1, 64), q_packed_rope.shape
    assert torch.all(q_scales[0] == 0), q_scales[0]
    assert torch.all(q_packed[0] == 0x11), q_packed[0]
    # A single NaN at index 7 poisons only its own 32-element group (scale
    # byte 0xFF); the three all-zero groups use OCP byte 0 (2^-127).
    assert q_scales[1, 0, :].tolist() == [0xFF, 0, 0, 0], q_scales[1]
    assert torch.equal(q_scales_rope, q_scales)
    assert torch.equal(q_packed_rope, q_packed)


def test_t073_gpu_fixture_assertions_reachable_cpu():
    """Exercise the corrected GPU-fixture assertions and RoPE comparison on CPU."""
    torch = pytest.importorskip("torch")
    q_scales = torch.zeros((2, 1, 4), dtype=torch.uint8)
    q_scales[1, 0, :] = torch.tensor([0xFF, 0, 0, 0], dtype=torch.uint8)
    q_packed = torch.full((2, 1, 64), 0x11, dtype=torch.uint8)
    _assert_t073_quantizer_fixture_outputs(
        q_scales, q_packed, q_scales.clone(), q_packed.clone()
    )
    # Confirm the old expression really failed/escaped on this CPU tensor shape.
    with pytest.raises(RuntimeError):
        q_scales[1, 0].item()
    assert tuple(q_scales[1, 1:].shape) == (0, 4)


def test_t073_both_quantizer_launchers_are_wired(monkeypatch):
    torch = pytest.importorskip("torch")
    from b12x.attention.dsa_indexer import mxfp4

    calls = []
    monkeypatch.setattr(mxfp4, "_check", lambda *args, **kwargs: None)

    def fake_launch(kind, recipe, tensors, scalars, *, launcher=None):
        calls.append(
            (kind, recipe, tuple(tuple(t.shape) for t in tensors), scalars, launcher)
        )

    monkeypatch.setattr(mxfp4, "_launch", fake_launch)
    query = torch.zeros((2, 1, 128), dtype=torch.bfloat16)
    packed = torch.empty((2, 1, 64), dtype=torch.uint8)
    scales = torch.empty((2, 1, 4), dtype=torch.uint8)
    angles = torch.cat(
        [
            torch.ones((2, 32), dtype=torch.float32),
            torch.zeros((2, 32), dtype=torch.float32),
        ],
        dim=-1,
    )
    sentinel = object()
    mxfp4._quantize_q_mxfp4(
        query, q_mxfp4=packed, q_scales=scales, launcher=sentinel
    )
    mxfp4._quantize_q_mxfp4(
        query,
        q_mxfp4=packed,
        q_scales=scales,
        angles=angles,
        launcher=sentinel,
    )
    assert [call[0] for call in calls] == ["quantize", "quantize_rope"]
    assert calls[0][2] == ((2, 1, 128), (2, 1, 64), (2, 1, 4), (2, 1, 128))
    assert calls[1][2] == ((2, 1, 128), (2, 1, 64), (2, 1, 4), (2, 64))
    assert calls[0][3] == (2, 0, 0)
    assert calls[1][3] == (2, 1)
    assert calls[0][4] is sentinel and calls[1][4] is sentinel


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

    from b12x.attention.dsa_indexer import mxfp4

    device = torch.device("cuda", torch.cuda.current_device())
    tokens, heads = 2, 1
    query = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    query[0].fill_(2.0**-128)
    query[1].zero_()
    query[1, 0, 7] = float("nan")

    q_packed = torch.empty((tokens, heads, 64), dtype=torch.uint8, device=device)
    q_scales = torch.empty((tokens, heads, 4), dtype=torch.uint8, device=device)
    quantize = mxfp4._compile("quantize", (False, 64, False), device.index)
    mxfp4._quantize_q_mxfp4(
        query,
        q_mxfp4=q_packed,
        q_scales=q_scales,
        launcher=quantize,
    )
    torch.cuda.synchronize(device)

    # Invoke the fused Q-RoPE quantizer as well; cos=1/sin=0 leaves the
    # already-BF16 input unchanged so its packed/scaled output must match.
    angles = torch.cat(
        [
            torch.ones((tokens, 32), dtype=torch.float32, device=device),
            torch.zeros((tokens, 32), dtype=torch.float32, device=device),
        ],
        dim=-1,
    ).contiguous()
    q_packed_rope = torch.empty_like(q_packed)
    q_scales_rope = torch.empty_like(q_scales)
    quantize_rope = mxfp4._compile("quantize_rope", (False,), device.index)
    mxfp4._quantize_q_mxfp4(
        query,
        q_mxfp4=q_packed_rope,
        q_scales=q_scales_rope,
        angles=angles,
        launcher=quantize_rope,
    )
    torch.cuda.synchronize(device)
    _assert_t073_quantizer_fixture_outputs(
        q_scales, q_packed, q_scales_rope, q_packed_rope
    )
