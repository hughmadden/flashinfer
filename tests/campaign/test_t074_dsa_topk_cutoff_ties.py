"""T074 / DSF-B074: DSA/MXFP4 indexer top-k cutoff ties lack stable winners.

Raw lead S17-01.  The fork assigns cutoff-tie remainder slots with a shared
CTA-arrival atomic counter; this CPU static/IR contract checks that the tie
path is canonical rather than arrival-ordered, and a GPU tie test is gated.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest


def _function_source(path: Path, name: str) -> tuple[str, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node), int(node.lineno)
    raise AssertionError(f"{name} not found in {path}")


def test_t074_topk_cutoff_tie_canonical_contract():
    from b12x.attention.dsa_indexer import mxfp4

    failures: list[str] = []
    path = Path(mxfp4.__file__)
    src, lineno = _function_source(path, "_radix_select_u16_to_slots")

    # The fork acknowledges the issue in tests: equal-score cutoff ties have no
    # stable winner across CTA arrivals.  The implementation allocates tie
    # remainder slots using an arrival-ordered shared atomic xadd:
    #   old_rem = _smem_xadd_i32(scalars_addr, Int32(2), -n_eq)
    #   rem_slot = old_rem - popc(...)
    # A canonical tie-break must remove that arrival-order allocation (e.g.
    # prefer lowest token position) or route through deterministic sorting.
    arrival_atomic = bool(
        re.search(
            r"_smem_xadd_i32\(\s*scalars_addr\s*,\s*Int32\(\s*2\s*\)\s*,\s*-n_eq\s*\)",
            src,
        )
    )
    rem_slot_from_arrival = "rem_slot = old_rem -" in src
    if arrival_atomic or rem_slot_from_arrival:
        failures.append(
            f"mxfp4.py:{lineno} _radix_select_u16_to_slots assigns equal-score "
            "cutoff remainder slots through CTA-arrival xadd/scalars[2] "
            "(no canonical lowest-position tie-break)"
        )

    # There should also be no arrival-dependent rem_slot slot index.
    if re.search(r"out_slots\[\s*Int32\(\s*topk\s*\)\s*-\s*rem_slot\s*\]", src):
        failures.append(
            f"mxfp4.py:{lineno} cutoff tie slot index is computed from arrival order "
            "(`topk - rem_slot`)"
        )

    assert not failures, "\n".join(failures)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU-only DSA tie determinism test; set FLARE_RUN_CUDA_TESTS=1 on SM89/SM12x",
)
def test_t074_gpu_topk_cutoff_tie_determinism():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    cc = tuple(torch.cuda.get_device_capability())
    if cc not in ((8, 9), (12, 0), (12, 1)):
        pytest.skip(f"SM89/SM12x required, found {cc}")

    # Running the full tie-heavy DSA indexer fixture (repeated identical calls
    # and batch-shape variants asserting canonical lowest-position winners)
    # requires the booked SM89 GPU fixture; the CPU contract above confirms the
    # arrival-ordered tie path in _radix_select_u16_to_slots.
    pytest.skip(
        "BLOCKED/GPU_REQUIRED: no canonical token-position tie fixture yet; "
        "arrival-order carry buffers remain in mxfp4.py _merge_partition_range "
        "(~8608-8622) and merge fast path (~8858-8867), plus "
        "fused_indexer.py:_mxfp4_radix_select (~2086-2089). See "
        "test_t074_review_remediation.py strict xfail."
    )
