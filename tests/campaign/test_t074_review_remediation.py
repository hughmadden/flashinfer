"""T074 review remediation: fixed helper contract vs remaining blockers.

The local-array-position canonical tie sweep in ``_radix_select_u16_to_slots``
is deterministic and remains covered.  Full canonical lowest-token-position
selection is still blocked because three call paths build candidate orders via
CTA/warp arrival order before (or instead of) that helper.  The strict xfail
below is an executable blocker record; it starts passing only when all three
arrival-order paths are replaced and GPU-verified.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _function_source(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def test_t074_fixed_helper_contract_still_deterministic():
    from b12x.attention.dsa_indexer import mxfp4

    path = Path(mxfp4.__file__)
    helper_src = _function_source(path, "_radix_select_u16_to_slots")
    assert "ascending index order" in helper_src or "ascending" in helper_src
    assert "_smem_xadd_i32(scalars_addr, Int32(2), -n_eq)" not in helper_src
    assert "out_slots[Int32(topk) - rem_slot]" not in helper_src


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BLOCKED/GPU_REQUIRED: canonical lowest-token-position tie determinism "
        "needs GPU-verified rewrite of arrival-ordered carry buffers "
        "(mxfp4.py _merge_partition_range ~8608-8622), fast-merge cutoff ties "
        "(~8858-8867) and fused_indexer.py ~2086-2089; CPU cannot validate the "
        "kernel rewrite."
    ),
)
def test_t074_remaining_arrival_order_paths_are_blocked():
    from b12x.attention.dsa_indexer import fused_indexer, mxfp4

    mxfp4_path = Path(mxfp4.__file__)
    mxfp4_src = _source(mxfp4_path)
    fused_path = Path(fused_indexer.__file__)
    fused_src = _source(fused_path)

    failures = []

    merge_ranges = _function_source(mxfp4_path, "_merge_partition_range")
    # Non-prefilter carry append still allocates slots via arrival-order xadd.
    if re.search(
        r"_smem_xadd_i32\(\s*scalars_addr\s*,\s*Int32\(\s*4\s*\)\s*,\s*wn\s*\)",
        merge_ranges,
    ) or "wbase = _smem_xadd_i32(scalars_addr, Int32(4), wn)" in merge_ranges:
        failures.append(
            "mxfp4.py _merge_partition_range builds carry_val/carry_idx in "
            "warp-arrival order via _smem_xadd_i32(scalars_addr, 4, wn) "
            "(~8608-8622)"
        )

    merge_kernel = _function_source(mxfp4_path, "merge_kernel")
    if (
        "old_rem = _smem_xadd_i32(scalars_addr, Int32(2), -wne)" in merge_kernel
        or "_smem_xadd_i32(scalars_addr, Int32(2), -wne)" in mxfp4_src
        and "out_slots[Int32(512) - rs]" in mxfp4_src
    ):
        failures.append(
            "mxfp4.py merge fast path allocates cutoff ties via atomic "
            "subtraction old_rem = xadd(scalars[2], -wne) (~8858-8867)"
        )

    radix_fn = _function_source(fused_path, "_mxfp4_radix_select")
    if "old_rem = _smem_xadd(lr, Int32(0), Int32(-1))" in radix_fn:
        failures.append(
            "fused_indexer.py _mxfp4_radix_select (~2086-2089) allocates cutoff "
            "ties via arrival-order _smem_xadd(lr, 0, -1)"
        )

    assert not failures, "\n".join(failures)
