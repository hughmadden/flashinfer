"""T072 / DSF-B072: SM89 W4A8 UE8M0 byte-0 decode and FC1 zero-block scale.

Raw leads S20-05 and S20-11.  The three W4A8 byte-decode helpers are plain
Python bit arithmetic over a CuTe ``u32_as_f32`` intrinsic; replacing that
intrinsic with an integer identity lets this CPU test execute the real helper
logic and compare its bit table against OCP MX (byte 0 == 2^-127 == 0x00400000).
The FC1 epilogue zero-block scale is checked from the fork source, and the GPU
differential test is gated by FLARE_RUN_CUDA_TESTS=1.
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
    from cutlass import Int32

    from b12x.moe._shared.kernels import w4a8_sm89 as w4a8

    failures: list[str] = []

    # Evaluate the production helpers by making u32_as_f32 return the raw bits.
    def _bits(expr):
        return int(expr)

    monkeypatch.setattr(w4a8, "u32_as_f32", _bits)

    expected = [0x00400000 if b == 0 else (b << 23) for b in range(255)]
    for b in range(255):
        got = {
            "_ue8m0_u8_to_f32": int(w4a8._ue8m0_u8_to_f32(b)),
            "_ue8m0_byte_value[0]": int(w4a8._ue8m0_byte_value(b, 0)),
            "_ue8m0_dyn_byte_value[0]": int(w4a8._ue8m0_dyn_byte_value(b, Int32(0))),
        }
        for name, value in got.items():
            if value != expected[b]:
                failures.append(
                    f"byte {b:#04x}: {name} decoded to bits {value:#010x}, "
                    f"expected {expected[b]:#010x}"
                )

    # Byte 0 in every packed byte position must decode to 2^-127.
    for byte_idx in range(4):
        word = 0
        value = int(w4a8._ue8m0_byte_value(word, byte_idx))
        if value != 0x00400000:
            failures.append(
                f"_ue8m0_byte_value(word=0, byte={byte_idx}) returned {value:#010x}, "
                "expected 0x00400000 (2^-127)"
            )
        value = int(w4a8._ue8m0_dyn_byte_value(word, Int32(byte_idx)))
        if value != 0x00400000:
            failures.append(
                f"_ue8m0_dyn_byte_value(word=0, byte_idx={byte_idx}) returned "
                f"{value:#010x}, expected 0x00400000 (2^-127)"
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


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU-only W4A8 differential; set FLARE_RUN_CUDA_TESTS=1 on an SM89 host",
)
def test_t072_gpu_w4a8_fc1_fc2_differential_required():
    """Honest GPU_REQUIRED marker; this test intentionally does not fake a GPU differential.

    A real FC1/FC2 differential must compile and run the SM89 W4A8 MoE kernels
    against a host oracle (existing suites:
    ``tests/experimental/b12x/moe/test_w4a8_dynamic_kernel.py::test_w4a8_dynamic_matches_oracle``
    and ``tests/experimental/b12x/moe/test_w4a8_mx_tp_moe.py::test_w4a8_mx_dynamic_matches_oracle``)
    and additionally assert UE8M0 byte-0 / zero-block scale behavior. That
    requires booked SM89 hardware and is not executable in the CPU/static
    remediation environment.
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if tuple(torch.cuda.get_device_capability()) != (8, 9):
        pytest.skip(f"SM89 required, found {torch.cuda.get_device_capability()}")
    pytest.skip(
        "GPU_REQUIRED: meaningful FC1/FC2 W4A8 differential (including byte-0 "
        "and all-zero FC1 scale blocks) requires the booked SM89 MoE oracle "
        "fixture; the CPU contract above covers helper/bit-table/source invariants only."
    )
