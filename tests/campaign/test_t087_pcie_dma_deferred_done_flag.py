"""T087 / DSF-B087: PCIe DMA trailing done-flag wait is not deferred (PR #496).

Raw leads S10-07 and S14-02.  Upstream open PR #496 moves the trailing peer
done-flag wait to the start of the next ring/4x4 collective via
``dma_wait_prev_flag`` / ``_wait_prev_flag_sys`` and begin hooks
(``_begin_done_barrier`` / ``_begin_4x4_handshake``), while never deferring on
use_memop/1hop/all_to_all paths.  This CPU source/AST contract checks the fork
has the deferred-wait plumbing and begin hooks before ``input_ready.record``;
the multi-GPU scratch-reuse race/deadlock stress is not runnable on the CPU
baseline.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path


def _function_source(text: str, name: str) -> str | None:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node)
    return None


def _class_source(text: str, name: str) -> str | None:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return ast.unparse(node)
    return None


def test_t087_pcie_dma_deferred_done_flag_contract():
    from b12x.comm.pcie import _dma_kernels, pcie_dma

    failures: list[str] = []
    dk_path = Path(_dma_kernels.__file__)
    dma_path = Path(pcie_dma.__file__)
    dk_src = dk_path.read_text(encoding="utf-8")
    dma_src = dma_path.read_text(encoding="utf-8")

    # 1. DmaLaunchers field and dependency list include wait_prev_flag.
    params = list(inspect.signature(_dma_kernels.DmaLaunchers).parameters)
    if "wait_prev_flag" not in params:
        failures.append(
            f"DmaLaunchers fields {params} lack wait_prev_flag "
            "(PR #496 appends wait_prev_flag preserving positional indices)"
        )
    deps_src = _function_source(dk_src, "__b12x_dependencies__") or ""
    # __b12x_dependencies__ is a property; locate by scanning class source.
    deps_cls = _class_source(dk_src, "DmaLaunchers") or ""
    if "wait_prev_flag" not in deps_cls:
        failures.append(
            "DmaLaunchers.__b12x_dependencies__/class does not include wait_prev_flag"
        )

    # 2. _FlagLaunch/_wait_prev_flag_sys and compile_launchers wait_prev mode.
    if "def _wait_prev_flag_sys" not in dk_src:
        failures.append("_dma_kernels.py lacks _wait_prev_flag_sys (deferred epoll flag wait)")
    flag_cls = _class_source(dk_src, "_FlagLaunch") or ""
    if "wait_prev" not in flag_cls:
        failures.append("_FlagLaunch was not extended with wait_prev mode")
    compile_src = _function_source(dk_src, "compile_launchers") or ""
    if "wait_prev" not in compile_src:
        failures.append("compile_launchers does not resolve wait_prev flag mode")

    # 3. DmaKernels.dma_wait_prev_flag exists and is guarded by require_min_compute_sms(1).
    ctx = _class_source(dk_src, "DmaKernels") or ""
    if "def dma_wait_prev_flag" not in ctx:
        failures.append("DmaKernels lacks dma_wait_prev_flag")
    else:
        method_src = _function_source(dk_src, "dma_wait_prev_flag") or ""
        if "require_min_compute_sms" not in method_src:
            failures.append(
                "DmaKernels.dma_wait_prev_flag lacks require_min_compute_sms(1) guard"
            )

    # 4. pcie_dma has begin hooks and uses them before input_ready.record.
    begin_done = _function_source(dma_src, "_begin_done_barrier")
    begin_4x4 = _function_source(dma_src, "_begin_4x4_handshake")
    if begin_done is None:
        failures.append("pcie_dma.py lacks _begin_done_barrier hook")
    if begin_4x4 is None:
        failures.append("pcie_dma.py lacks _begin_4x4_handshake hook")

    tree = ast.parse(dma_src)
    methods: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods[node.name] = ast.unparse(node)

    ring_hook_before_ready = False
    four_by_four_hook_before_ready = False
    for name, src in methods.items():
        if "_input_ready.record" not in src:
            continue
        ready_pos = src.find("_input_ready.record")
        if "_begin_done_barrier" in src and src.find("_begin_done_barrier") < ready_pos:
            ring_hook_before_ready = True
        if "_begin_4x4_handshake" in src and src.find("_begin_4x4_handshake") < ready_pos:
            four_by_four_hook_before_ready = True

    if not ring_hook_before_ready:
        failures.append(
            "no ring run path calls _begin_done_barrier before _input_ready.record"
        )
    if not four_by_four_hook_before_ready:
        failures.append(
            "no 4x4 run path calls _begin_4x4_handshake before _input_ready.record"
        )

    # 5. Deferral must not be used on use_memop/1hop/all_to_all paths
    # (structural sanity: at least the hooks mention a skip predicate).
    for hook_name, hook_src in (
        ("_begin_done_barrier", begin_done),
        ("_begin_4x4_handshake", begin_4x4),
    ):
        if hook_src is not None and not any(
            token in hook_src
            for token in ("use_memop", "1hop", "_use_ag_1hop", "_use_rs_1hop", "all_to_all")
        ):
            failures.append(
                f"{hook_name} has no use_memop/1hop/all_to_all skip predicate"
            )

    assert not failures, "\n".join(failures)
