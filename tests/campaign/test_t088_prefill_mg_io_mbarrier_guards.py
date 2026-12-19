"""T088 / DSF-B088: prefill_mg idle-IO-warp empty-mbarrier waits unfixed.

Raw leads S10-06 and S13-11 (upstream PR #540 / commit 4d616af20).  In
``UnifiedPrefillMGKernel``, IO warps that never arrive on a pipeline's full
mbarrier still wait on the paired empty mbarrier; with ``use_swa32_pipe``
(single producer warp) or ``blk320=False`` idle IO warps can poll a parity that
has already wrapped 0 -> 1 -> 0 and wedge forever in SYNCS.PHASECHK.  This file
ports the upstream stdlib AST lint standalone and also requires the compile
spec version to be bumped for the guarded kernels.

Attribution: the guarded kernel is ``UnifiedPrefillMGKernel``, which targets
SM120/SM121.  On Ada/SM89 ``run_unified_prefill_mg`` selects the separate
``Sm89PrefillMGKernel`` (``prefill_mg.py`` ada dispatch); the shared compile
version bump only invalidates cached kernels and is not an SM89
synchronization fix.  The multi-wave GPU phase-wrap stress test is not runnable
on the CPU-only baseline.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PREFILL_MG_REL = Path(
    "flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py"
)


def _call_attr_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _const_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _is_io_branch_test(test: ast.AST) -> bool:
    return isinstance(test, ast.Name) and test.id == "is_io"


def _unwrap_const_expr(test: ast.AST) -> ast.AST:
    if (
        isinstance(test, ast.Call)
        and _call_attr_name(test) == "const_expr"
        and len(test.args) == 1
        and not test.keywords
    ):
        return test.args[0]
    return test


def _is_const_expr_name(test: ast.AST, name: str) -> bool:
    inner = _unwrap_const_expr(test)
    return isinstance(inner, ast.Name) and inner.id == name


def _has_positive_const_expr_flag(test: ast.AST, name: str) -> bool:
    inner = _unwrap_const_expr(test)
    if isinstance(inner, ast.Name) and inner.id == name:
        return True
    if isinstance(inner, ast.BoolOp) and isinstance(inner.op, ast.And):
        return any(isinstance(v, ast.Name) and v.id == name for v in inner.values)
    return False


def _unwrap_int32(node: ast.AST) -> ast.AST:
    if (
        isinstance(node, ast.Call)
        and _call_attr_name(node) == "Int32"
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return node


def _extract_int_bound(node: ast.AST) -> int | None:
    return _const_int(_unwrap_int32(node))


def _extract_name_bound(node: ast.AST) -> str | None:
    inner = _unwrap_int32(node)
    if isinstance(inner, ast.Name):
        return inner.id
    return None


def _io_lane_lt_bounds(test: ast.AST) -> list[tuple[str, int | None, str | None]]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out: list[tuple[str, int | None, str | None]] = []
        for v in test.values:
            out.extend(_io_lane_lt_bounds(v))
        return out
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Lt)
        and isinstance(test.left, ast.Name)
        and test.left.id == "io_lane"
    ):
        rhs = test.comparators[0]
        return [(ast.unparse(rhs), _extract_int_bound(rhs), _extract_name_bound(rhs))]
    return []


def _test_references_lane_filter(test: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Name) and n.id in {"io_lane", "io_active"}
        for n in ast.walk(test)
    )


def _is_dsv41_active_barrier_id_1_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _call_attr_name(node) != "barrier":
        return False
    has_bar_1 = False
    num_threads_node: ast.AST | None = None
    for kw in node.keywords:
        if kw.arg == "barrier_id" and _const_int(kw.value) == 1:
            has_bar_1 = True
        elif kw.arg == "number_of_threads":
            num_threads_node = kw.value
    if not has_bar_1 and node.args and _const_int(node.args[0]) == 1:
        has_bar_1 = True
    if not has_bar_1 or num_threads_node is None:
        return False
    return _extract_name_bound(num_threads_node) == "dsv41_active_lanes"


def _stmt_has_unguarded_dsv41_barrier_id_1(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.If):
        if _test_references_lane_filter(stmt.test):
            return False
        return any(_stmt_has_unguarded_dsv41_barrier_id_1(s) for s in stmt.body) or any(
            _stmt_has_unguarded_dsv41_barrier_id_1(s) for s in stmt.orelse
        )
    if isinstance(stmt, ast.With):
        return any(_stmt_has_unguarded_dsv41_barrier_id_1(s) for s in stmt.body)
    if isinstance(stmt, (ast.For, ast.While)):
        return False
    return any(_is_dsv41_active_barrier_id_1_call(sub) for sub in ast.walk(stmt))


def _is_num_extra_gt_1(test: ast.AST) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_num_extra_gt_1(v) for v in test.values)
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Gt)
        and isinstance(test.left, ast.Name)
        and test.left.id == "num_extra_tiles"
    ):
        return _extract_int_bound(test.comparators[0]) == 1
    return False


def scan_prefill_mg_io_mbarrier_guards(
    source: str, filename: str = "<string>"
) -> tuple[list[str], int]:
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    target_cls: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedPrefillMGKernel":
            target_cls = node
            break
    if target_cls is None:
        return [f"{filename}: missing class UnifiedPrefillMGKernel"], 0

    body_fn: ast.FunctionDef | None = None
    for node in target_cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_body":
            body_fn = node
            break
    if body_fn is None:
        return [f"{filename}: missing UnifiedPrefillMGKernel._body"], 0

    io_if: ast.If | None = None
    for stmt in body_fn.body:
        if isinstance(stmt, ast.If) and _is_io_branch_test(stmt.test):
            io_if = stmt
            break
    if io_if is None:
        return [f"{filename}: missing `if is_io:` branch in _body"], 0

    wait_count = 0
    saw_swa32_has_extra_handoff = False

    def _walk_stmts(
        stmts: list[ast.stmt],
        *,
        lane_guards: tuple[tuple[str, int | None, str | None], ...],
        in_glm_next_fp8: bool,
        in_dsv41: bool,
        in_swa32: bool,
        in_has_extra: bool,
    ) -> None:
        nonlocal wait_count, saw_swa32_has_extra_handoff
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                extra_guards = tuple(_io_lane_lt_bounds(stmt.test))
                child_guards = lane_guards + extra_guards
                child_glm = in_glm_next_fp8 or _is_const_expr_name(
                    stmt.test, "is_glm_next_fp8"
                )
                child_dsv41 = in_dsv41 or _has_positive_const_expr_flag(
                    stmt.test, "is_dsv41"
                )
                child_swa32 = in_swa32 or _is_const_expr_name(
                    stmt.test, "use_swa32_pipe"
                )
                child_has_extra = in_has_extra or _is_const_expr_name(
                    stmt.test, "has_extra"
                )

                if child_swa32 and child_has_extra and _is_num_extra_gt_1(stmt.test):
                    saw_swa32_has_extra_handoff = True
                    last_wait_stmt_idx: int | None = None
                    bar1_stmt_idx: int | None = None
                    for idx, sub_stmt in enumerate(stmt.body):
                        if any(
                            isinstance(sub, ast.Call)
                            and _call_attr_name(sub) == "mbarrier_wait"
                            for sub in ast.walk(sub_stmt)
                        ):
                            last_wait_stmt_idx = idx
                        if (
                            _stmt_has_unguarded_dsv41_barrier_id_1(sub_stmt)
                            and bar1_stmt_idx is None
                        ):
                            bar1_stmt_idx = idx
                    if last_wait_stmt_idx is not None and (
                        bar1_stmt_idx is None
                        or not (last_wait_stmt_idx < bar1_stmt_idx)
                    ):
                        violations.append(
                            f"{filename}:{stmt.lineno}: use_swa32_pipe has_extra "
                            "num_extra_tiles > 1 handoff must follow its io_lane < 32 "
                            "swa_empty_bar wait with an unguarded "
                            "cute.arch.barrier(barrier_id=1, number_of_threads=dsv41_active_lanes)"
                        )

                _walk_stmts(
                    stmt.body,
                    lane_guards=child_guards,
                    in_glm_next_fp8=child_glm,
                    in_dsv41=child_dsv41,
                    in_swa32=child_swa32,
                    in_has_extra=child_has_extra,
                )
                _walk_stmts(
                    stmt.orelse,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            elif isinstance(stmt, (ast.For, ast.While)):
                _walk_stmts(
                    stmt.body,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
                _walk_stmts(
                    stmt.orelse,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            elif isinstance(stmt, ast.With):
                _walk_stmts(
                    stmt.body,
                    lane_guards=lane_guards,
                    in_glm_next_fp8=in_glm_next_fp8,
                    in_dsv41=in_dsv41,
                    in_swa32=in_swa32,
                    in_has_extra=in_has_extra,
                )
            else:
                for sub in ast.walk(stmt):
                    if (
                        isinstance(sub, ast.Call)
                        and _call_attr_name(sub) == "mbarrier_wait"
                    ):
                        wait_count += 1
                        if not lane_guards:
                            violations.append(
                                f"{filename}:{sub.lineno}: IO mbarrier_wait is not "
                                "nested inside an explicit `io_lane < ...` active-warp guard"
                            )
                            continue

                        guards_str = ", ".join(
                            f"io_lane < {rhs}" for rhs, _, _ in lane_guards
                        )
                        if in_swa32:
                            has_warp0_guard = any(
                                bound == 32 for _, bound, _ in lane_guards
                            )
                            all_allowed = all(
                                bound == 32 or name == "dsv41_active_lanes"
                                for _, bound, name in lane_guards
                            )
                            if not (has_warp0_guard and all_allowed):
                                violations.append(
                                    f"{filename}:{sub.lineno}: use_swa32_pipe IO "
                                    "mbarrier_wait must be guarded by `io_lane < Int32(32)` "
                                    f"(found: {guards_str})"
                                )
                        elif in_glm_next_fp8:
                            all_exact_glm = all(
                                name == "glm_active_lanes" for _, _, name in lane_guards
                            )
                            if not all_exact_glm:
                                violations.append(
                                    f"{filename}:{sub.lineno}: is_glm_next_fp8 IO "
                                    "mbarrier_wait must be guarded strictly by "
                                    "`io_lane < Int32(glm_active_lanes)` "
                                    f"(found: {guards_str})"
                                )
                        elif in_dsv41:
                            all_exact_dsv41 = all(
                                name == "dsv41_active_lanes"
                                for _, _, name in lane_guards
                            )
                            if not all_exact_dsv41:
                                violations.append(
                                    f"{filename}:{sub.lineno}: DSV4.1 64-row IO "
                                    "mbarrier_wait must be guarded strictly by "
                                    "`io_lane < Int32(dsv41_active_lanes)` "
                                    f"(found: {guards_str})"
                                )
                        else:
                            violations.append(
                                f"{filename}:{sub.lineno}: IO mbarrier_wait in "
                                "unrecognized pipeline branch (add explicit producer-warp "
                                f"allowlist entry; found: {guards_str})"
                            )

    _walk_stmts(
        io_if.body,
        lane_guards=(),
        in_glm_next_fp8=False,
        in_dsv41=False,
        in_swa32=False,
        in_has_extra=False,
    )
    if wait_count == 0:
        violations.append(f"{filename}: found 0 mbarrier_wait calls inside `if is_io:`")
    if not saw_swa32_has_extra_handoff:
        violations.append(
            f"{filename}: missing expected use_swa32_pipe + has_extra handoff block"
        )
    return violations, wait_count


def _prefill_mg_compile_spec_version(source: str) -> int | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_fields"
        ):
            continue
        if len(node.args) < 2:
            continue
        key = node.args[0]
        key_text = ast.unparse(key)
        if "attention.mla.sm89.prefill_mg" not in key_text and (
            "attention.mla.sm120.prefill_mg" not in key_text
        ):
            continue
        version = _const_int(node.args[1])
        if version is not None:
            return version
    return None


def test_t088_prefill_mg_io_mbarrier_guards_and_spec_version():
    path = REPO / PREFILL_MG_REL
    source = path.read_text(encoding="utf-8")
    violations, wait_count = scan_prefill_mg_io_mbarrier_guards(
        source, filename=PREFILL_MG_REL.as_posix()
    )
    failures: list[str] = []
    if violations:
        failures.extend(violations)
    if wait_count < 7:
        failures.append(
            f"expected >= 7 IO mbarrier_wait sites in UnifiedPrefillMGKernel, found {wait_count}"
        )

    version = _prefill_mg_compile_spec_version(source)
    if version is None:
        failures.append("could not locate prefill_mg KernelCompileSpec version")
    elif version <= 22:
        failures.append(
            f"prefill_mg compile spec version is {version}; guarding IO waits must bump "
            "the version to invalidate cached unguarded kernels"
        )
    if (
        "from ._prefill_mg_sm89 import Sm89PrefillMGKernel" not in source
        or "kernel_cls = Sm89PrefillMGKernel" not in source
    ):
        failures.append(
            "Ada/SM89 must still dispatch to the separate Sm89PrefillMGKernel; "
            "UnifiedPrefillMGKernel guards target SM120/SM121 only"
        )

    assert not failures, (
        "UnifiedPrefillMGKernel IO empty-mbarrier waits must be restricted to "
        "active producer warps to prevent phase-wrap deadlocks:\n  "
        + "\n  ".join(failures)
    )
