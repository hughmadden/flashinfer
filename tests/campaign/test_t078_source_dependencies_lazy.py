"""T078 / DSF-B078: SourceDependencies resolves lazy exports via sys.modules.

Raw lead S03-02 (upstream PR #490 / commit 3bff0392).  CPU-only test adapted
from upstream tests/experimental/b12x/_lib/test_source_dependencies.py: cold
preparation without materialized lazy modules must produce the same closure
and fingerprint as a warm process, and static lazy mapping exports must be
traced without importing.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch


def _write(root: Path, path: str, text: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def _load_into(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def test_t078_source_dependencies_lazy_exports_static():
    from b12x._lib import source_dependencies as dependencies

    failures: list[str] = []
    dependencies.source_dependencies.cache_clear()

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _write(root, "__init__.py", "")
        _write(
            root,
            "meta.py",
            (
                "__b12x_source_dependencies__ = ()\n"
                "from importlib import import_module\n"
                "class OpMeta:\n"
                " def __init__(self, *, entry_points): self.entry_points = entry_points\n"
                "def install_lazy_api(ns, meta):\n"
                " def __getattr__(name):\n"
                "  if name in meta.entry_points:\n"
                "   val = getattr(import_module('.api', ns['__name__']), name)\n"
                "   ns[name] = val\n"
                "   return val\n"
                "  raise AttributeError(name)\n"
                " ns['__getattr__'] = __getattr__\n"
            ),
        )
        _write(root, "op/api.py", "def helper(): return 1\n")
        _write(
            root,
            "op/__init__.py",
            (
                "from typing import TYPE_CHECKING\n"
                "from ..meta import OpMeta, install_lazy_api\n"
                "META = OpMeta(entry_points=('helper',))\n"
                "if TYPE_CHECKING:\n"
                " from .api import helper\n"
                "install_lazy_api(globals(), META)\n"
            ),
        )
        _write(root, "kernel.py", "def run():\n from .op import helper\n return helper()\n")

        roots = (("b12x.kernel", root / "kernel.py"),)
        resolver = dependencies.SourceDependencies(root)
        cold_closure = dict(resolver.closure(*roots[0]))
        cold_key = resolver.fingerprint(roots)
        if "b12x.op.api" not in cold_closure:
            failures.append(
                "cold closure missing lazy export target b12x.op.api: "
                f"{sorted(cold_closure)}"
            )

        import b12x  # already imported from the fork package

        with patch.dict(sys.modules, {}, clear=False):
            try:
                _load_into("b12x.meta", root / "meta.py")
                _load_into("b12x.op.api", root / "op" / "api.py")
                op_mod = _load_into("b12x.op", root / "op" / "__init__.py")
                if op_mod.helper() != 1:
                    failures.append("materialized lazy helper returned wrong value")
                if "helper" not in vars(op_mod):
                    failures.append("lazy helper was not materialized into b12x.op")

                warm = dependencies.SourceDependencies(root)
                warm_closure = dict(warm.closure(*roots[0]))
                warm_key = warm.fingerprint(roots)
                if cold_key != warm_key:
                    failures.append(
                        "cold vs warm SourceDependencies fingerprint diverges after "
                        "lazy export materialization: "
                        f"cold={cold_key} missing={sorted(set(warm_closure) - set(cold_closure))}"
                    )
                if cold_closure != warm_closure:
                    failures.append(
                        "cold vs warm closure differs: "
                        f"warm-only={sorted(set(warm_closure) - set(cold_closure))}"
                    )

                _write(root, "op/api.py", "def helper(): return 2\n")
                edited = dependencies.SourceDependencies(root)
                if edited.fingerprint(roots) == cold_key:
                    failures.append(
                        "cold fingerprint does not include b12x.op.api edits"
                    )
            finally:
                for name in ("b12x.meta", "b12x.op.api", "b12x.op"):
                    sys.modules.pop(name, None)
                dependencies.source_dependencies.cache_clear()

    # Chained literal lazy mapping (`_LAZY_EXPORTS` / `__getattr__`) must be
    # resolved statically without importing pkg.impl.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _write(root, "__init__.py", "")
        _write(root, "pkg/impl.py", "VALUE = 1\n")
        _write(
            root,
            "pkg/__init__.py",
            (
                "from importlib import import_module\n"
                "_LAZY_EXPORTS: dict[str, tuple[str, str]] = {'VALUE': ('.impl', 'VALUE')}\n"
                "_EAGER = 0\n"
                "def __getattr__(name):\n"
                " mod, attr = _LAZY_EXPORTS[name]\n"
                " return getattr(import_module(mod, __name__), attr)\n"
            ),
        )
        _write(
            root,
            "root_pkg/__init__.py",
            (
                "from importlib import import_module\n"
                "_EXPORTS = {'ALIAS': ('..pkg', 'VALUE')}\n"
                "def __getattr__(name):\n"
                " mod, attr = _EXPORTS[name]\n"
                " return getattr(import_module(mod, __name__), attr)\n"
            ),
        )
        _write(
            root,
            "kernel.py",
            "def run():\n from .root_pkg import ALIAS\n return ALIAS\n",
        )
        _write(root, "eager.py", "from .pkg import _EAGER\n")

        dependencies.source_dependencies.cache_clear()
        resolver = dependencies.SourceDependencies(root)
        roots = (("b12x.kernel", root / "kernel.py"),)
        closure = dict(resolver.closure(*roots[0]))
        if "b12x.pkg.impl" not in closure:
            failures.append(
                "chained lazy mapping closure missing b12x.pkg.impl: "
                f"{sorted(closure)}"
            )
        eager_closure = dict(
            resolver.closure("b12x.eager", root / "eager.py")
        )
        if "b12x.pkg.impl" in eager_closure:
            failures.append("eager import closure over-includes lazy b12x.pkg.impl")
        before = resolver.fingerprint(roots)
        _write(root, "pkg/impl.py", "VALUE = 2\n")
        if dependencies.SourceDependencies(root).fingerprint(roots) == before:
            failures.append("chained lazy mapping fingerprint ignores b12x.pkg.impl edit")
        dependencies.source_dependencies.cache_clear()

    assert not failures, "\n".join(failures)
