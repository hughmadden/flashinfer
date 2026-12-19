"""SM120-BFIX-06: PDL release guards for mHC post-Y norm, WoA TC-GEMV, and router.

Upstream local-inference-lab/flashinfer PR #582.  CPU AST/static guard-scope
checks.  The disabled-PDL mHC release guard is an independently established
correctness defect.  For TC-GEMV/router, trailing releases outside the last-CTA
branches are guard/ordering-contract issues, not by themselves a proven
correctness failure (CUDA permits producer blocks to exit without explicitly
triggering dependent launch); GPU parity and scheduling/performance effects
remain unverified.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace


def test_cluster_post_y_norm_pdl_launch_dependents_guard_cpu() -> None:
    """ClusterMhcPostYNorm must never emit griddepcontrol_launch_dependents when use_pdl=False."""
    from b12x.norm.mhc import _split_lagged as sl

    tree = ast.parse(textwrap.dedent(inspect.getsource(sl.ClusterMhcPostYNorm.kernel)))
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    guarded_exprs: list[ast.expr] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.If) and any(
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "griddepcontrol_launch_dependents"
            for child in ast.walk(node)
        ):
            if any(
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "griddepcontrol_launch_dependents"
                for stmt in node.body
            ):
                assert (
                    isinstance(node.test, ast.Call)
                    and isinstance(node.test.func, ast.Name)
                    and node.test.func.id == "const_expr"
                    and len(node.test.args) == 1
                )
                guarded_exprs.append(node.test.args[0])

    total_launches = sum(
        1
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_launch_dependents"
    )
    assert total_launches == 2
    assert len(guarded_exprs) == 2

    for use_pdl in (False, True):
        for early_pdl in (False, True):
            for emit_mxfp8_dense in (False, True):
                env = {
                    "self": SimpleNamespace(
                        use_pdl=use_pdl,
                        early_pdl=early_pdl,
                        emit_mxfp8_dense=emit_mxfp8_dense,
                    )
                }
                fired = [
                    bool(eval(compile(ast.Expression(expr), "<ast>", "eval"), {}, env))
                    for expr in guarded_exprs
                ]
                if not use_pdl:
                    assert fired == [False, False]
                else:
                    assert sum(fired) == 1, (
                        f"use_pdl=True must fire launch_dependents once for "
                        f"early_pdl={early_pdl}, emit_mxfp8_dense={emit_mxfp8_dense}, got {fired}"
                    )

    compile_src = inspect.getsource(sl._compile_cluster_post_y_norm)
    assert '"norm.mhc.cluster_post_y_norm", 8,' in compile_src


def test_fused_sigmoid_router_pdl_release_scoped_to_last_cta_cpu() -> None:
    """FusedTensorCoreSigmoidRouterKernel must scope PDL release to the last-arriving CTA."""
    from b12x.moe import _fused_sigmoid_router as fsr

    tree = ast.parse(
        textwrap.dedent(
            inspect.getsource(fsr.FusedTensorCoreSigmoidRouterKernel.kernel)
        )
    )
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    launch_calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_launch_dependents"
    ]
    assert len(launch_calls) == 1

    for stmt in fn.body:
        if isinstance(stmt, ast.If) and "self.use_pdl" in ast.unparse(stmt.test):
            assert not any(n is launch_calls[0] for n in ast.walk(stmt)), (
                "PDL release must sit inside the last-arriving CTA branch"
            )

    last_cta_ifs = [
        stmt
        for stmt in fn.body
        if isinstance(stmt, ast.If) and "last_flag[Int32(1)]" in ast.unparse(stmt.test)
    ]
    assert len(last_cta_ifs) == 1
    pdl_ifs = [
        stmt
        for stmt in last_cta_ifs[0].body
        if isinstance(stmt, ast.If)
        and "self.use_pdl" in ast.unparse(stmt.test)
        and any(n is launch_calls[0] for n in ast.walk(stmt))
    ]
    assert len(pdl_ifs) == 1
    assert any("sync_threads" in ast.unparse(s) for s in pdl_ifs[0].body)

    reset_lines = [
        n.lineno
        for n in ast.walk(last_cta_ifs[0])
        if isinstance(n, ast.Name) and n.id == "_st_global_release_u32"
    ]
    assert reset_lines and pdl_ifs[0].lineno > max(reset_lines)

    compile_src = inspect.getsource(fsr.compile_fused_sigmoid_router)
    assert '"moe.fused_tc_sigmoid_router",\n        6,' in compile_src


def test_grouped_woa_tc_gemv_splitk_pdl_release_scoped_to_last_cta_cpu() -> None:
    """GroupedWoaTCGemvKernel must scope split-K PDL release to the last-arriving CTA."""
    from b12x.gemm.wo_projection import _tc_gemv

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(_tc_gemv.GroupedWoaTCGemvKernel.kernel))
    )
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    def _find_launch_ifs(stmts: list[ast.stmt]) -> list[ast.If]:
        hits: list[ast.If] = []
        for stmt in stmts:
            if isinstance(stmt, ast.If) and any(
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Call)
                and isinstance(s.value.func, ast.Attribute)
                and s.value.func.attr == "griddepcontrol_launch_dependents"
                for s in stmt.body
            ):
                hits.append(stmt)
        return hits

    assert not _find_launch_ifs(fn.body), (
        "GroupedWoaTCGemvKernel must not emit launch_dependents unconditionally outside the epilogue branches"
    )

    split_dispatch = next(
        (
            stmt
            for stmt in fn.body
            if isinstance(stmt, ast.If)
            and "self.split_k == 1" in ast.unparse(stmt.test)
        ),
        None,
    )
    assert split_dispatch is not None
    assert len(split_dispatch.orelse) == 1 and isinstance(
        split_dispatch.orelse[0], ast.If
    )
    dsmem_if = split_dispatch.orelse[0]
    assert "self.use_dsmem" in ast.unparse(dsmem_if.test)
    splitk_else = dsmem_if.orelse

    sk1_launches = _find_launch_ifs(split_dispatch.body)
    assert len(sk1_launches) == 1
    assert "self.use_pdl" in ast.unparse(sk1_launches[0].test)
    assert any("sync_threads" in ast.unparse(s) for s in sk1_launches[0].body)

    dsmem_launches = _find_launch_ifs(dsmem_if.body)
    assert len(dsmem_launches) == 1
    assert "self.use_pdl" in ast.unparse(dsmem_launches[0].test)
    cluster_wait_lines = [
        n.lineno
        for n in ast.walk(dsmem_if)
        if isinstance(n, ast.Attribute) and n.attr == "cluster_wait"
    ]
    assert cluster_wait_lines and dsmem_launches[0].lineno > max(cluster_wait_lines)

    assert not _find_launch_ifs(splitk_else)
    last_cta_ifs = [
        stmt
        for stmt in splitk_else
        if isinstance(stmt, ast.If)
        and (
            "last_flag" in ast.unparse(stmt.test)
            or "partials[Int32(0)]" in ast.unparse(stmt.test)
        )
    ]
    assert len(last_cta_ifs) == 1
    last_launches = _find_launch_ifs(last_cta_ifs[0].body)
    assert len(last_launches) == 1
    assert "self.use_pdl" in ast.unparse(last_launches[0].test)
    flag_reset_lines = [
        n.lineno
        for n in ast.walk(last_cta_ifs[0])
        if isinstance(n, ast.Name) and n.id == "_st_global_release_u32"
    ]
    assert flag_reset_lines and last_launches[0].lineno > max(flag_reset_lines)

    total_launches = sum(
        1
        for n in ast.walk(fn)
        if isinstance(n, ast.Attribute) and n.attr == "griddepcontrol_launch_dependents"
    )
    assert total_launches == 3

    compile_src = inspect.getsource(_tc_gemv._compile_grouped_woa_tc_gemv_cached)
    assert '"gemm.wo_projection.grouped_woa_tc_gemv", 12,' in compile_src
