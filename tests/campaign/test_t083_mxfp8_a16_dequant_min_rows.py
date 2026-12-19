"""T083 / DSF-B083: SM89 MXFP8 A16 dequant expansion lacks the minimum-row gate.

Raw lead S20-09.  SM120 requires ``num_tokens >= MXFP8_A16_DEQUANT_MIN_ROWS``
(128) before expanding the MXFP8 weight into caller scratch, but
``mxfp8_sm89_a16_dequant`` omits that predicate and the runtime dequant branch
unconditionally accepts capability ``(8, 9)``.  At M=1 decode this expands the
whole weight (e.g. 16160 x 7168 x 2 = 231 MB) into workspace and runs torch.mm
instead of the small-M TC-GEMV/SIMT path.
"""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace


def test_t083_mxfp8_sm89_a16_dequant_min_row_gate():
    from b12x.gemm.blockscaled import _preparation
    from b12x.gemm.blockscaled import _tuning as tuning

    failures: list[str] = []

    if tuning.MXFP8_A16_DEQUANT_MIN_ROWS != 128:
        failures.append(
            f"MXFP8_A16_DEQUANT_MIN_ROWS={tuning.MXFP8_A16_DEQUANT_MIN_ROWS}, expected 128"
        )

    config = tuning.BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=64,
        tile_k=64,
        split_k=1,
        mma_warps=4,
        a16_backend="auto",
    )
    query = tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=1,
        in_features=7168,
        padded_in_features=7168,
        out_features=16160,  # TP8 vocab shard: 231.7 MB fits the 256 MiB cap
        activation_mode="a16",
        workspace_form="provided",
        workspace_nbytes=300_000_000,
    )
    sm89 = SimpleNamespace(compute_capability=(8, 9))

    for rows in (1, 16, 64, 127):
        q = replace(query, num_tokens=rows)
        if tuning.mxfp8_sm89_a16_dequant(q, config, sm89) is not False:
            failures.append(
                f"mxfp8_sm89_a16_dequant(num_tokens={rows}, SM89) returned True; "
                f"expected False below MXFP8_A16_DEQUANT_MIN_ROWS="
                f"{tuning.MXFP8_A16_DEQUANT_MIN_ROWS} so M=1 decode keeps the "
                "TC-GEMV/SIMT path instead of expanding the full weight"
            )

    # Sanity: the SM120 gate itself still admits the 128-row query.
    if tuning.mxfp8_a16_dequant(replace(query, num_tokens=128), config) is not True:
        failures.append("mxfp8_a16_dequant(128 rows) unexpectedly False")

    # The runtime dequant execution branch must not unconditionally bypass the
    # min-row gate for SM89.
    prep_path = Path(_preparation.__file__)
    prep_src = prep_path.read_text(encoding="utf-8")
    if re.search(
        r"MXFP8_A16_DEQUANT_MIN_ROWS\s*\n?\s*or\s+self\.device_capability\s*==\s*\(8,\s*9\)",
        prep_src,
    ):
        failures.append(
            f"{prep_path}: runtime dequant branch still has unconditional "
            "`m >= MXFP8_A16_DEQUANT_MIN_ROWS or self.device_capability == (8, 9)`, "
            "so SM89 expands weights for M < 128"
        )
    else:
        # Also catch a differently formatted unconditional SM89 disjunct.
        tree = ast.parse(prep_src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.BoolOp) or not isinstance(node.op, ast.Or):
                continue
            text = ast.unparse(node)
            if (
                "MXFP8_A16_DEQUANT_MIN_ROWS" in text
                and "device_capability" in text
                and "(8, 9)" in text
                and re.search(r"or\s+self\.device_capability\s*==\s*\(8,\s*9\)", text)
            ):
                failures.append(
                    f"{prep_path}:{getattr(node, 'lineno', '?')}: unconditional SM89 "
                    f"OR disjunct in dequant gate: {text}"
                )
                break

    assert not failures, "\n".join(failures)
