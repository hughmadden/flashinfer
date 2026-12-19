"""T085 / DSF-B085: DSA .cs K-pool streaming threshold hardcoded to 96 MiB.

Raw lead S14-03.  ``mxfp4.py`` enables streaming ``.cs`` K loads only when
``k_pool_groups * max_extent * 68 > 96 MiB``, a threshold copied from SM120's
128 MiB L2.  AD102 SM89 exposes 72 MiB L2 (65,536 KiB usable), so C=8/C=16
128k-300k runs can exceed real L2 capacity while still treating the K pool as
resident.  This CPU contract requires the threshold to be architecture-aware
(<=72 MiB on SM89/AD102 or derived from device L2 size), and the GPU A/B
throughput test is not runnable on the CPU baseline.
"""

from __future__ import annotations

import ast
from pathlib import Path


_MIB = 1 << 20


def _eval_int(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_int(node.operand, env)
        return -v if v is not None else None
    if isinstance(node, ast.BinOp):
        a, b = _eval_int(node.left, env), _eval_int(node.right, env)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.LShift):
            return a << b
        if isinstance(node.op, ast.RShift):
            return a >> b
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.FloorDiv) and b:
            return a // b
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("Int32", "Int64", "cutlass.const_expr")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _eval_int(node.args[0], env)
    return None


def _module_int_constants(tree: ast.Module) -> dict[str, int]:
    env: dict[str, int] = {}
    for _ in range(3):
        changed = False
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                value = _eval_int(node.value, env)
                if value is not None and env.get(name) != value:
                    env[name] = value
                    changed = True
        if not changed:
            break
    return env


def test_t085_dsa_cs_l2_threshold_is_architecture_aware():
    from b12x.attention.dsa_indexer import mxfp4

    path = Path(mxfp4.__file__)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    constants = _module_int_constants(tree)

    evict_exprs: list[tuple[int, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "evict_k" for t in node.targets
        ):
            # Ignore constant assignments such as `evict_k = False`.
            if not isinstance(node.value, ast.Constant):
                evict_exprs.append((int(node.lineno), node.value))

    failures: list[str] = []
    if not evict_exprs:
        failures.append(f"{path}: could not locate runtime evict_k threshold expression")
    else:
        arch_aware = False
        reasons: list[str] = []
        for lineno, expr in evict_exprs:
            names: set[str] = set()
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
                elif isinstance(sub, ast.Attribute):
                    names.add(sub.attr)
            # 1. Derive from device L2 size (e.g. l2_cache_size / l2_bytes / L2 helper).
            if any("l2" in name.lower() for name in names):
                arch_aware = True
                reasons.append(f"line {lineno}: references L2 property {sorted(names)}")
            # 2. Architecture-specific named threshold constant.
            for name in names:
                low = name.lower()
                if not any(tok in low for tok in ("evict", "thresh", "l2", "sm89", "ad102")):
                    continue
                value = constants.get(name)
                if value is not None and 32 * _MIB <= value <= 72 * _MIB:
                    arch_aware = True
                    reasons.append(
                        f"line {lineno}: references {name}={value} bytes "
                        f"({value / _MIB:.1f} MiB <= 72 MiB)"
                    )
            # 3. Inline numeric threshold constant <= 72 MiB (and >= some realistic floor).
            for sub in ast.walk(expr):
                if sub is expr:
                    continue
                value = _eval_int(sub, constants)
                if value is not None and 32 * _MIB <= value <= 72 * _MIB:
                    arch_aware = True
                    reasons.append(
                        f"line {lineno}: inline threshold {ast.unparse(sub)}="
                        f"{value} bytes ({value / _MIB:.1f} MiB)"
                    )
                    break
            if arch_aware:
                break

        if not arch_aware:
            expr_desc = "; ".join(
                f"line {lineno}: {ast.unparse(expr)[:240]}" for lineno, expr in evict_exprs
            )
            failures.append(
                f"{path}: DSA .cs K-pool streaming threshold is not architecture-aware: "
                f"{expr_desc}. AD102/SM89 L2 is 72 MiB (65,536 KiB usable) while the "
                "hardcoded 96 MiB threshold was copied from SM120's 128 MiB L2."
            )
        else:
            # Make sure the baseline 96 MiB constant isn't the only path left
            # for a smaller device; record the arch-aware rationale on failure-only.
            del reasons

    assert not failures, "\n".join(failures)
