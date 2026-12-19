"""T079 / DSF-B079: MXFP8 row quantizer M-tail/K-tail scale_mma fill contract.

Raw lead S10-01 (upstream PR #526 / commit dd96633d).  CPU contract checks the
exported capability, compile-key versions, and source-level tail fill; the
0xAA poison GPU test is gated by FLARE_RUN_CUDA_TESTS=1.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest


def _parse_compile_keys(path: Path) -> dict[str, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    versions: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "from_key":
            continue
        if len(node.args) < 2:
            continue
        key, version = node.args[0], node.args[1]
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            if isinstance(version, ast.Constant) and isinstance(version.value, int):
                versions[key.value] = version.value
    return versions


def test_t079_mxfp8_quant_mtail_ktail_contract():
    from b12x._lib.quant import mxfp8_rows
    from b12x.gemm import blockscaled

    failures: list[str] = []
    for module_name, module in (
        ("b12x._lib.quant.mxfp8_rows", mxfp8_rows),
        ("b12x.gemm.blockscaled", blockscaled),
    ):
        cap = getattr(module, "SUPPORTS_SWIGLU_QUANT_MTAIL_127", None)
        if cap is not True:
            failures.append(
                f"{module_name}.SUPPORTS_SWIGLU_QUANT_MTAIL_127 is {cap!r}, expected True"
            )

    path = Path(mxfp8_rows.__file__)
    versions = _parse_compile_keys(path)
    expected = {
        "gemm.mxfp8_quant_cute": 6,
        "gemm.swiglu_mxfp8_quant_cute": 5,
    }
    for key, want in expected.items():
        got = versions.get(key)
        if got != want:
            failures.append(f"{key} compile-spec version is {got}, expected {want}")

    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    func_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not any("mtail" in name.lower() or "fill_scale_mma" in name.lower() for name in func_names):
        failures.append(
            "mxfp8_rows.py has no padded M-tail/K-tail scale_mma 127 fill helper "
            "(e.g. _fill_scale_mma_mtail_127)"
        )
    # The first row quantizer class must cover partial K-tail groups_k % 4.
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_MXFP8RowsQuantLaunch":
            class_src = ast.unparse(node)
            if "127" not in class_src and "0x7F" not in class_src and "0x7f" not in class_src:
                failures.append(
                    "_MXFP8RowsQuantLaunch has no UE8M0 127 fill for padded M/K tail "
                    "scale_mma bytes"
                )
            break

    assert not failures, "\n".join(failures)


def _reference_mxfp8_rows_and_mma(source, *, zero_scale_byte: int = 127):
    import torch

    rows, k = source.shape
    groups_k = k // 32
    blocks = source.float().view(rows, groups_k, 32)
    max_abs = blocks.abs().amax(-1)
    ratio = max_abs * (1.0 / 448.0)
    bits = ratio.view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exponent = torch.where(
        max_abs == 0.0, torch.full_like(exponent, zero_scale_byte), exponent
    )
    scale = (exponent << 23).view(torch.float32)
    values = (
        (blocks / scale[..., None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(rows, k)
    )
    values = torch.where(
        (max_abs == 0.0).repeat_interleave(32, dim=1),
        torch.zeros_like(values),
        values,
    )
    scale_rows = exponent.to(torch.uint8)
    m_tiles = (rows + 127) // 128
    k_tiles = (groups_k + 3) // 4
    padded = torch.full(
        (m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8, device=source.device
    )
    padded[:rows, :groups_k].copy_(scale_rows)
    scale_mma = (
        padded.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    return values, scale_rows, scale_mma


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU-only MXFP8 scale_mma poison test; set FLARE_RUN_CUDA_TESTS=1 on SM89/SM12x",
)
@pytest.mark.parametrize("m", (1, 33, 128, 129, 513))
def test_t079_gpu_mxfp8_rows_mtail_and_ktail_127_poison(m: int):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if torch.cuda.get_device_capability() not in ((8, 9), (12, 0), (12, 1)):
        pytest.skip(f"SM89/SM12x required, found {torch.cuda.get_device_capability()}")

    from b12x._lib.quant.mxfp8_rows import _get_compiled_mxfp8_rows_quant

    device = torch.device("cuda", torch.cuda.current_device())
    k = 576  # groups_k = 18 -> groups_k % 4 == 2 (partial K-tail)
    groups_k = k // 32
    m_tiles = (m + 127) // 128
    k_tiles = (groups_k + 3) // 4
    mma_bytes = m_tiles * k_tiles * 512
    torch.manual_seed(20261214 + m)
    source = (torch.randn((m, k), device=device, dtype=torch.bfloat16) / 4.0).contiguous()
    source[0, :32] = 0
    # Linear row quantizer (quantize_block_fp8_mx) uses UE8M0 byte 0 for an all-zero
    # block; byte 127 is only the padded-tail / SwiGLU convention.
    ref_values, ref_scale_rows, ref_scale_mma = _reference_mxfp8_rows_and_mma(
        source, zero_scale_byte=0
    )
    values = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.full((m, groups_k), 0xAA, dtype=torch.uint8, device=device)
    scale_mma = torch.full((mma_bytes,), 0xAA, dtype=torch.uint8, device=device)
    launcher = _get_compiled_mxfp8_rows_quant(
        k,
        torch.bfloat16,
        0,
        256,
        "linear",
        write_scale_rows=True,
        device_ordinal=device.index,
    )
    launcher(source, values, scale_rows, scale_mma)
    torch.cuda.synchronize()
    assert int((scale_mma == 0xAA).sum().item()) == 0
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scale_rows, ref_scale_rows)
    assert torch.equal(scale_mma, ref_scale_mma)
