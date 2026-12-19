"""T084 / DSF-B084: SM89 DSV4.1 sparse MLA IO lacks positive OOB index bounds.

Raw lead S17-02.  ``_io_issue_gather_dsv41_sm89`` (decode) and
``_gather_dsv41_mg`` (prefill_mg) promise to skip invalid/out-of-range rows,
but only reject negative indices.  With no mapping page table, a positive index
>= cache capacity is converted directly into a KV-cache byte offset and read
via cp.async, producing an out-of-bounds global read.  This CPU contract checks
that both producers carry an explicit positive upper bound on candidate indices
(or a capacity parameter used to form one).  The compute-sanitizer memcheck and
numerical GPU edge test needs an SM89 device and is not runnable on the CPU
baseline.
"""

from __future__ import annotations

import ast
from pathlib import Path


def _function_node(tree: ast.AST, name: str) -> tuple[ast.FunctionDef, int] | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node, int(node.lineno)
    return None


def _const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("Int32", "Int64")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _const_int(node.args[0])
    return None


def _index_upper_bound(fn: ast.FunctionDef) -> tuple[bool, list[str]]:
    """Find an upper-bound comparison (``idx < capacity`` etc.) on candidate indices."""
    idx_tokens = ("idx_copy", "idx_raw", "tag_idx_raw", "metadata_idx", "logical")
    found: list[str] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Compare):
            continue
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Lt, ast.LtE)):
            continue
        left_text = ast.unparse(node.left)
        if not any(tok in left_text for tok in idx_tokens):
            continue
        rhs = node.comparators[0]
        rhs_val = _const_int(rhs)
        if rhs_val is not None and rhs_val <= 0:
            continue  # lower-bound guard such as `metadata_idx < 0`
        if rhs_val == 2147483647:
            continue  # generic int32 overflow clamp, not cache slot capacity
        found.append(f"line {node.lineno}: {ast.unparse(node)}")
    return bool(found), found


def test_t084_sparse_mla_positive_oob_index_bounds_contract():
    from b12x.attention._shared.mla import _prefill_mg_sm89, kernel

    failures: list[str] = []

    kernel_path = Path(kernel.__file__)
    prefill_path = Path(_prefill_mg_sm89.__file__)

    for path, fn_name in (
        (kernel_path, "_io_issue_gather_dsv41_sm89"),
        (prefill_path, "_gather_dsv41_mg"),
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        entry = _function_node(tree, fn_name)
        if entry is None:
            failures.append(f"{path}: missing function {fn_name}")
            continue
        fn, lineno = entry
        has_bound, hits = _index_upper_bound(fn)
        if not has_bound:
            failures.append(
                f"{path}:{lineno} {fn_name} has no positive upper-bound check on "
                "candidate KV indices (only `>= 0` lower-bound guards); positive "
                "idx >= cache capacity indexes past kv_cache via cp.async"
            )

    assert not failures, "\n".join(failures)
