"""T072 / DSF-B072: SM89 W4A8 UE8M0 byte-0 decode and FC1 zero-block scale.

Raw leads S20-05 and S20-11.  The three W4A8 byte-decode helpers are plain
Python bit arithmetic over a CuTe ``u32_as_f32`` intrinsic; replacing that
intrinsic with an integer identity lets this CPU test execute the real helper
logic and compare its bit table against OCP MX (byte 0 == 2^-127 == 0x00400000).
The FC1 epilogue zero-block scale is checked from the fork source.  The GPU
FC1/FC2 differential is a GPU_REQUIRED marker test (not implemented/executed in
this CPU-only remediation round).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

_FC1_ZERO_SCALE_BYTE = 127  # canonical UE8M0 neutral scale for an all-zero block


def _fc1_zero_scale_emits_127(path: Path, name: str) -> tuple[bool, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            src = ast.unparse(node)
            # Require an actual neutral-127 initializer on the scalar byte path
            # and an amax>0 guarded overwrite; a bare "127" anywhere is too weak.
            init_ok = any(
                isinstance(sub, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "byte" for t in sub.targets)
                and "Uint32(127)" in ast.unparse(sub.value)
                for sub in ast.walk(node)
            )
            guarded_overwrite = any(
                isinstance(sub, ast.If)
                and "amax > Float32(0.0)" in ast.unparse(sub.test)
                and "pow2_ceil_ue8m0" in ast.unparse(sub)
                for sub in ast.walk(node)
            )
            if init_ok and guarded_overwrite:
                return True, "initialises byte = Uint32(127), overwrites only when amax > 0"
            if "amax == 0" in src or "amax <= 0" in src:
                return True, "contains explicit zero-amax branch"
            return False, (
                "missing byte = Uint32(127) neutral initializer or amax>0 guarded "
                "pow2_ceil_ue8m0 overwrite"
            )
    raise AssertionError(f"{name} not found in {path}")


def test_t072_w4a8_ue8m0_byte0_and_fc1_zero_scale(monkeypatch):
    from cutlass import Int32, Uint32

    from b12x.moe._shared.kernels import w4a8_sm89 as w4a8

    failures: list[str] = []

    # Evaluate the production helpers by making u32_as_f32 return the raw bits.
    def _bits(expr):
        return int(expr)

    monkeypatch.setattr(w4a8, "u32_as_f32", _bits)

    def expected_bits(byte: int) -> int:
        if byte == 0:
            return 0x00400000  # OCP byte 0 == 2^-127 (not +0.0)
        if byte == 255:
            return 0x7FC00000  # qNaN marker
        return byte << 23

    # Complete 256-byte x 4-packed-position decode matrix.  Fill the other
    # three bytes with distinct sentinels to catch shift/mask bleed.
    fillers = (0xA5, 0x5A, 0xC3, 0x3C)
    for byte in range(256):
        value = int(w4a8._ue8m0_u8_to_f32(Uint32(byte)))
        if value != expected_bits(byte):
            failures.append(
                f"byte {byte:#04x}: _ue8m0_u8_to_f32 decoded to bits "
                f"{value:#010x}, expected {expected_bits(byte):#010x}"
            )
        for byte_idx in range(4):
            word = 0
            for slot in range(4):
                put = byte if slot == byte_idx else fillers[slot]
                word |= put << (8 * slot)
            value = int(w4a8._ue8m0_byte_value(Uint32(word), byte_idx))
            if value != expected_bits(byte):
                failures.append(
                    f"byte {byte:#04x} position {byte_idx}: "
                    f"_ue8m0_byte_value returned {value:#010x}, expected "
                    f"{expected_bits(byte):#010x}"
                )
            value = int(w4a8._ue8m0_dyn_byte_value(Uint32(word), Int32(byte_idx)))
            if value != expected_bits(byte):
                failures.append(
                    f"byte {byte:#04x} position {byte_idx}: "
                    f"_ue8m0_dyn_byte_value returned {value:#010x}, expected "
                    f"{expected_bits(byte):#010x}"
                )

    # S20-11: both FC1 epilogues must write neutral UE8M0 byte 127 for an
    # all-zero 32-element intermediate block instead of byte 0 (2^-127).
    path = Path(w4a8.__file__)
    for fn in ("_fc1_epilogue_1n", "_fc1_epilogue"):
        ok, reason = _fc1_zero_scale_emits_127(path, fn)
        if not ok:
            failures.append(
                f"{fn}: all-zero intermediate block writes UE8M0 byte 0, not 127 ({reason})"
            )

    assert not failures, "\n".join(failures[:24]) + (
        f"\n... ({len(failures) - 24} more mismatches)" if len(failures) > 24 else ""
    )


@pytest.mark.skip(
    reason=(
        "GPU_REQUIRED: no FC1/FC2 GPU differential is implemented or executed; "
        "a real differential must compile the SM89 W4A8 kernels and verify "
        "FC1 all-zero block scale bytes plus FC2 byte-0 decoding against a host "
        "oracle on booked SM89 hardware. CPU coverage above is limited to the "
        "256-byte x 4-position helper matrix, bit-table checks, and FC1 source "
        "contracts; existing generic W4A8 suites are "
        "tests/experimental/b12x/moe/test_w4a8_dynamic_kernel.py::"
        "test_w4a8_dynamic_matches_oracle and "
        "tests/experimental/b12x/moe/test_w4a8_mx_tp_moe.py::"
        "test_w4a8_mx_dynamic_matches_oracle."
    )
)
def test_t072_gpu_w4a8_fc1_fc2_differential_gpu_required():
    """GPU_REQUIRED placeholder marker only; intentionally fails if unskipped."""
    raise AssertionError("GPU_REQUIRED: FC1/FC2 W4A8 differential not implemented")


def test_w2a_p1_03_w8a8_sm89_neutral_127_and_qnan_ue8m0_import():
    """W2A-P1-03: w8a8_sm89 uses neutral UE8M0 127 in both FC1 epilogues and imports qNaN-safe decode."""
    from b12x._lib import sm89_fp8
    from b12x.moe._shared.kernels import w8a8_sm89

    # w8a8_sm89 must reuse sm89_fp8._ue8m0_byte_to_f32_fast (0xFF -> qNaN, 0x00 -> 2^-127)
    # rather than defining a local duplicate lacking 0xFF -> qNaN mapping.
    assert w8a8_sm89._ue8m0_byte_to_f32_fast is sm89_fp8._ue8m0_byte_to_f32_fast

    w8a8_path = Path(w8a8_sm89.__file__)
    w8a8_tree = ast.parse(w8a8_path.read_text(encoding="utf-8"))
    local_defs = [
        node.name
        for node in ast.walk(w8a8_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_ue8m0_byte_to_f32_fast"
    ]
    assert local_defs == [], f"unexpected duplicate _ue8m0_byte_to_f32_fast in {w8a8_path}"

    # Verify the imported sm89_fp8 implementation maps 0xFF -> qNaN (0x7fc00000) and 0 -> 0x00400000.
    sm89_fp8_tree = ast.parse(Path(sm89_fp8.__file__).read_text(encoding="utf-8"))
    decode_src = next(
        ast.unparse(node)
        for node in ast.walk(sm89_fp8_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_ue8m0_byte_to_f32_fast"
    )
    assert "0x00400000" in decode_src
    assert "0x7f800000" in decode_src
    assert "0x7fc00000" in decode_src

    # Verify EVERY FC1 epilogue in w8a8_sm89 (decode + prefill) initializes byte = Uint32(127)
    # and overwrites only under amax > Float32(0.0).
    epilogue_hits = 0
    for node in ast.walk(w8a8_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            src = ast.unparse(node)
            if "pow2_ceil_ue8m0" not in src:
                continue
            epilogue_hits += 1
            init_127 = any(
                isinstance(sub, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "byte" for t in sub.targets)
                and "Uint32(127)" in ast.unparse(sub.value)
                for sub in ast.walk(node)
            )
            init_0 = any(
                isinstance(sub, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "byte" for t in sub.targets)
                and "Uint32(0)" in ast.unparse(sub.value)
                for sub in ast.walk(node)
            )
            assert init_127 and not init_0, (
                f"{node.name} must initialize byte = Uint32(127) (not 0) for zero-amax blocks"
            )
    assert epilogue_hits == 2, f"expected 2 FC1 epilogues in w8a8_sm89, found {epilogue_hits}"
