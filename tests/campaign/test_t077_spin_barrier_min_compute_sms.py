"""T077 / DSF-B077: spin-barrier DSA/Stream-K/MoE kernels lack SM guards.

Raw leads S03-01 and S13-02 (upstream PR #576).  This file ports the stdlib
AST contract from upstream tests/experimental/b12x/lint/test_spin_barrier_min_compute_sms.py
and adds the CPU helper/capture-floor contract for require_min_compute_sms.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SPIN_WAIT_PREFIXES = ("spin_wait_global_", "_spin_wait_global_")
MIN_SMS_CALL_NAME = "require_min_compute_sms"


def _call_attr_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_spin_wait_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_attr_name(node)
    return bool(name is not None and name.startswith(SPIN_WAIT_PREFIXES))


def _is_cute_kernel_def(node: ast.AST) -> bool:
    if not isinstance(node, ast.FunctionDef):
        return False
    return any("cute.kernel" in ast.unparse(dec) for dec in node.decorator_list)


def _has_kernel_or_launch(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if _is_cute_kernel_def(node):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch"
        ):
            return True
    return False


def _is_launcher_entry_name(name: str) -> bool:
    return (
        name == "__call__"
        or name == "launch"
        or name.startswith("launch_")
        or name.startswith("_launch_")
        or name.startswith("run_")
    )


def _top_level_and_class_functions(
    tree: ast.Module,
) -> list[tuple[str, ast.FunctionDef]]:
    funcs: list[tuple[str, ast.FunctionDef]] = []
    for item in tree.body:
        if isinstance(item, ast.FunctionDef):
            funcs.append((item.name, item))
        elif isinstance(item, ast.ClassDef):
            for member in item.body:
                if isinstance(member, ast.FunctionDef):
                    funcs.append((member.name, member))
    return funcs


def _called_names_in_node(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            cname = _call_attr_name(sub)
            if cname is not None:
                names.add(cname)
    return names


def _imported_symbols(tree: ast.Module) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                mapping[alias.asname or alias.name] = alias.name
    return mapping


def _resolve_called_originals(node: ast.AST, import_map: dict[str, str]) -> set[str]:
    raw = _called_names_in_node(node)
    resolved = set(raw)
    for name in raw:
        orig = import_map.get(name)
        if orig is not None:
            resolved.add(orig)
    return resolved


def _scan_sources_for_spin_barrier_violations(
    sources: dict[str, str],
) -> tuple[list[str], list[tuple[str, str]]]:
    parsed = {filename: ast.parse(source, filename=filename) for filename, source in sources.items()}
    import_maps = {filename: _imported_symbols(tree) for filename, tree in parsed.items()}

    spin_wait_funcs: dict[str, set[str]] = {}
    helper_spin_exports: set[str] = set()
    kernel_modules: set[str] = set()

    for filename, tree in parsed.items():
        if _has_kernel_or_launch(tree):
            kernel_modules.add(filename)
        direct_fns = {
            fname
            for fname, fnode in _top_level_and_class_functions(tree)
            if any(_is_spin_wait_call(sub) for sub in ast.walk(fnode))
        }
        if direct_fns:
            spin_wait_funcs[filename] = direct_fns
            if filename not in kernel_modules:
                helper_spin_exports.update(direct_fns)

    changed = True
    while changed:
        changed = False
        for filename, tree in parsed.items():
            imap = import_maps[filename]
            file_fns = spin_wait_funcs.setdefault(filename, set())
            for fname, fnode in _top_level_and_class_functions(tree):
                if fname in file_fns:
                    continue
                called = _resolve_called_originals(fnode, imap)
                if called & helper_spin_exports:
                    file_fns.add(fname)
                    changed = True
                    if filename not in kernel_modules:
                        helper_spin_exports.add(fname)

    top_level_names = {
        filename: {
            item.name for item in tree.body if isinstance(item, ast.FunctionDef)
        }
        for filename, tree in parsed.items()
    }
    min_sms_funcs_by_file: dict[str, set[str]] = {}
    min_sms_exported_names: set[str] = {MIN_SMS_CALL_NAME}
    changed = True
    while changed:
        changed = False
        for filename, tree in parsed.items():
            imap = import_maps[filename]
            file_guards = min_sms_funcs_by_file.setdefault(filename, set())
            for fname, fnode in _top_level_and_class_functions(tree):
                if fname in file_guards or fname == MIN_SMS_CALL_NAME:
                    continue
                called = _resolve_called_originals(fnode, imap)
                if called & min_sms_exported_names:
                    file_guards.add(fname)
                    # Only top-level functions are importable/callable from other
                    # modules; leaking common method names (launch/run/capture)
                    # would make every .launch call look like an SM guard.
                    if fname in top_level_names[filename]:
                        min_sms_exported_names.add(fname)
                    changed = True

    all_calls_by_file: dict[str, set[str]] = {
        filename: _resolve_called_originals(tree, import_maps[filename])
        for filename, tree in parsed.items()
    }

    def module_enforces(filename: str) -> bool:
        guards = min_sms_funcs_by_file.get(filename, set())
        if not guards:
            return False
        for gname in guards:
            if _is_launcher_entry_name(gname):
                return True
            if any(gname in calls for calls in all_calls_by_file.values()):
                return True
        return False

    checked: list[str] = []
    violations: list[tuple[str, str]] = []
    for filename in sorted(parsed):
        spin_fns = spin_wait_funcs.get(filename, set())
        if not spin_fns:
            continue
        if filename not in kernel_modules:
            used_by_kernel = any(
                bool(spin_fns & all_calls_by_file[other])
                for other in kernel_modules
                if other != filename
            )
            if not used_by_kernel and not module_enforces(filename):
                violations.append(
                    (
                        filename,
                        f"{filename}: calls spin_wait_global_* in {sorted(spin_fns)} "
                        "without any kernel caller or require_min_compute_sms() guard",
                    )
                )
            continue
        checked.append(filename)
        if not module_enforces(filename):
            violations.append(
                (
                    filename,
                    f"{filename}: calls spin_wait_global_* in {sorted(spin_fns)} "
                    "without enforcing require_min_compute_sms()",
                )
            )
    return checked, violations


def _mock_active_sms(monkeypatch: pytest.MonkeyPatch, initial: int = 188) -> dict[str, int]:
    from b12x._lib.utils import device as device_utils

    state = {"sms": initial}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else state["sms"]
        ),
    )
    return state


def test_t077_spin_barrier_min_compute_sms_contract(monkeypatch):
    from b12x._lib.compile_plan import compile_only_launches
    from b12x._lib.utils import device as device_utils

    failures: list[str] = []
    b12x_root = Path(device_utils.__file__).resolve().parents[2]
    # The assigned spin-barrier kernel families; scanning just these keeps the
    # AST contract fast while covering every launch site named by DSF-B077.
    target_suffixes = (
        "attention/dsa_indexer/fused_indexer.py",
        "attention/dsa_indexer/mxfp4.py",
        "attention/dsa_indexer/_mxfp4_preparation.py",
        "_lib/dense_gemm/compile.py",
        "_lib/dense_gemm/_prefill_128x256.py",
        "moe/fused_moe/_impl.py",
        "moe/_shared/kernels/dynamic/kernel.py",
        "moe/_shared/kernels/micro/kernel.py",
        "moe/_shared/p8/p8_native_kernel.py",
    )
    sources = {
        rel: (b12x_root / rel).read_text(encoding="utf-8")
        for rel in target_suffixes
        if (b12x_root / rel).is_file()
    }
    checked, violations = _scan_sources_for_spin_barrier_violations(sources)

    expected_spin = {
        "attention/dsa_indexer/fused_indexer.py",
        "_lib/dense_gemm/_prefill_128x256.py",
        "moe/_shared/kernels/dynamic/kernel.py",
        "moe/_shared/kernels/micro/kernel.py",
    }
    missing = expected_spin - set(checked)
    if missing:
        failures.append(f"expected spin-wait modules not detected: {sorted(missing)}")

    target_violations = list(violations)
    if target_violations:
        failures.append(
            "spin-barrier require_min_compute_sms() violations:\n  "
            + "\n  ".join(msg for _, msg in target_violations)
        )

    # Guard helper contract: active SM check + capture-floor recording.
    device_utils = pytest.importorskip("b12x._lib.utils.device")
    state = _mock_active_sms(monkeypatch, initial=114)
    with device_utils.track_capture_min_compute_sms() as tracker:
        device_utils.require_min_compute_sms(
            64, device=torch.device("cuda", 0), owner="T077"
        )
    if tracker["min_compute_sms"] != 64:
        failures.append(
            f"capture tracker recorded {tracker['min_compute_sms']} for required=64, expected 64"
        )

    state["sms"] = 48
    try:
        device_utils.require_min_compute_sms(
            64, device=torch.device("cuda", 0), owner="T077"
        )
    except ValueError as exc:
        if "64" not in str(exc) or "48" not in str(exc):
            failures.append(f"ValueError does not name required/active SMs: {exc}")
    else:
        failures.append("require_min_compute_sms(64) did not raise on a 48-SM partition")

    # compile_only_launches() must skip live-SM probing and capture recording
    # while still rejecting non-positive CTA counts.
    state["sms"] = 110
    try:
        with compile_only_launches():
            with device_utils.track_capture_min_compute_sms() as tracker:
                device_utils.require_min_compute_sms(
                    188, device=torch.device("cuda", 0), owner="compile-only"
                )
    except Exception as exc:
        failures.append(
            f"require_min_compute_sms probed live SMs during compile_only_launches(): "
            f"{type(exc).__name__}: {exc}"
        )
    else:
        if tracker["min_compute_sms"] != 0:
            failures.append(
                f"compile_only_launches polluted capture tracker: {tracker['min_compute_sms']}"
            )
        try:
            with compile_only_launches():
                device_utils.require_min_compute_sms(
                    0, device=torch.device("cuda", 0), owner="compile-only"
                )
        except ValueError:
            pass
        else:
            failures.append("compile_only_launches accepted non-positive CTA count")

    assert not failures, "\n".join(failures)
