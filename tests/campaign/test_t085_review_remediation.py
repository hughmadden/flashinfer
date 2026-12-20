"""T085 scope-disclosure checks: runtime threshold vs hierarchical/const-evict.

This is a documentation/scope-disclosure check, not a functional regression
test: on K1 the only failing assertion would be the presence of the new
"Known limitation (DSF-B085 follow-up)" explanatory comment.  It records the
runtime threshold constants/branch and the explicitly disclosed legacy paths;
it makes no GPU performance claim.
"""

from __future__ import annotations

import ast
from pathlib import Path


def test_t085_scope_disclosure_documentation_only():
    """Documentation-only scope check; fails on K1 solely for the missing comment."""
    from b12x.attention.dsa_indexer import hierarchical_fused, mxfp4

    assert mxfp4.DSA_K_POOL_L2_EVICT_THRESHOLD_SM89_BYTES == 54 << 20
    assert mxfp4.DSA_K_POOL_L2_EVICT_THRESHOLD_SM120_BYTES == 96 << 20

    path = Path(mxfp4.__file__)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Locate the runtime evict_k assignment and verify the architecture switch
    # selects both named thresholds under target_is_pre_hopper().
    evict_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "evict_k" for t in node.targets)
        and (
            "DSA_K_POOL_L2_EVICT_THRESHOLD_SM89_BYTES"
            in ast.unparse(node.value)
        )
    ]
    assert len(evict_nodes) == 1, [n.lineno for n in evict_nodes]
    evict_text = ast.unparse(evict_nodes[0].value)
    assert "DSA_K_POOL_L2_EVICT_THRESHOLD_SM89_BYTES" in evict_text
    assert "DSA_K_POOL_L2_EVICT_THRESHOLD_SM120_BYTES" in evict_text
    assert "target_is_pre_hopper" in evict_text

    # Compile-time eviction suppression still guards the runtime threshold:
    # this remediation does not claim a change there.
    const_evict_branch = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            body = "\n".join(ast.unparse(stmt) for stmt in node.body)
            if "const_evict_false" in test and "evict_k = False" in body:
                const_evict_branch = True
                break
    assert const_evict_branch, (
        "compile-time const_evict_false suppression is expected to remain "
        "and is outside the runtime threshold scope"
    )

    # The separate hierarchical path is explicitly disclosed as retaining the
    # legacy 96 MiB threshold rather than being silently claimed as fixed.
    # This assertion is the documentation-only part and is not a functional
    # regression test of kernel behavior.
    hier_src = Path(hierarchical_fused.__file__).read_text(encoding="utf-8")
    assert "96 * 1024 * 1024" in hier_src
    assert "Known limitation (DSF-B085 follow-up)" in hier_src
