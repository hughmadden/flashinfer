"""Forbid global @lru_cache/@cache and unregistered module-global dict CUDA-tensor caches in b12x."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
B12X_ROOT = REPO_ROOT / "flashinfer/experimental/b12x"

_CACHE_DECORATORS = frozenset({"lru_cache", "cache"})
_LIKE_TENSOR_FACTORIES = frozenset(
    {
        "empty_like",
        "full_like",
        "ones_like",
        "zeros_like",
    }
)

_TENSOR_FACTORIES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "empty_strided",
        "eye",
        "from_numpy",
        "full",
        "linspace",
        "ones",
        "rand",
        "randint",
        "randn",
        "scalar_tensor",
        "tensor",
        "zeros",
    }
)

# Tight allowlist for module-level dicts that are NOT immutable device-constant caches:
# - moe/fused_moe/_impl.py:_W13_NORMALIZED_STORAGES tracks caller-owned weight tensors
#   already normalized in-place from w31 to w13 (cleared by clear_tp_moe_caches()).
# - quantization/mxfp6/fp6_dense_weights.py:{_QUANT_SCRATCH,_CAPTURE_ASSIGNED} hold
#   mutable stream-local decode workspaces claimed per capture stream.
# - testing/vllm_routing_trace.py:_owners holds opt-in vLLM routing trace buffers.
_ALLOWED_NON_CONSTANT_TENSOR_DICTS = frozenset(
    {
        ("moe/fused_moe/_impl.py", "_W13_NORMALIZED_STORAGES"),
        ("quantization/mxfp6/fp6_dense_weights.py", "_QUANT_SCRATCH"),
        ("quantization/mxfp6/fp6_dense_weights.py", "_CAPTURE_ASSIGNED"),
        ("testing/vllm_routing_trace.py", "_owners"),
    }
)


def _is_cache_decorator(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id in _CACHE_DECORATORS
    if isinstance(target, ast.Attribute):
        return target.attr in _CACHE_DECORATORS
    return False


def _is_literal_host_or_meta(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and expr.value in ("cpu", "meta"):
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "device"
        and len(expr.args) == 1
        and isinstance(expr.args[0], ast.Constant)
        and expr.args[0].value in ("cpu", "meta")
    ):
        return True
    return False


def _call_allocates_non_cpu_tensor(
    sub: ast.Call, *, flag_like_factories: bool = False
) -> str | None:
    if not isinstance(sub.func, ast.Attribute):
        return None
    attr = sub.func.attr
    if attr == "cuda":
        return ".cuda()"
    if attr in _LIKE_TENSOR_FACTORIES:
        for kw in sub.keywords:
            if kw.arg == "device":
                return None if _is_literal_host_or_meta(kw.value) else ast.unparse(sub)
        if (
            flag_like_factories
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "torch"
        ):
            return ast.unparse(sub)
        return None
    if attr in _TENSOR_FACTORIES:
        for kw in sub.keywords:
            if kw.arg == "device" and not _is_literal_host_or_meta(kw.value):
                return ast.unparse(sub)
        return None
    if attr == "to":
        for kw in sub.keywords:
            if kw.arg == "device" and not _is_literal_host_or_meta(kw.value):
                return ast.unparse(sub)
        if sub.args and isinstance(sub.args[0], ast.Constant):
            if isinstance(sub.args[0].value, str) and sub.args[0].value.startswith(
                "cuda"
            ):
                return ast.unparse(sub)
    return None


def _find_cached_device_tensor_allocations(tree: ast.AST, label: str) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_cache_decorator(dec) for dec in node.decorator_list):
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            detail = _call_allocates_non_cpu_tensor(sub)
            if detail is not None:
                violations.append(f"{label}:{sub.lineno} ({node.name}): {detail}")
    return violations


def _is_empty_dict_expr(expr: ast.expr | None) -> bool:
    if isinstance(expr, ast.Dict):
        return True
    if isinstance(expr, ast.Call):
        callee = expr.func
        if isinstance(callee, ast.Name) and callee.id in {"dict", "defaultdict"}:
            return True
        if isinstance(callee, ast.Attribute) and callee.attr == "defaultdict":
            return True
    return False


def _root_subscript_name(target: ast.AST) -> str | None:
    node = target
    seen_subscript = False
    while isinstance(node, ast.Subscript):
        seen_subscript = True
        node = node.value
    if seen_subscript and isinstance(node, ast.Name):
        return node.id
    return None


def _annotation_mentions_tensor(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    return "Tensor" in ast.unparse(annotation)


def _find_unregistered_global_cuda_tensor_dicts(
    tree: ast.Module, label: str
) -> list[str]:
    program_caches: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = node.func
            is_register = (
                isinstance(callee, ast.Name) and callee.id == "register_program_cache"
            ) or (
                isinstance(callee, ast.Attribute)
                and callee.attr == "register_program_cache"
            )
            if is_register and node.args and isinstance(node.args[0], ast.Name):
                program_caches.add(node.args[0].id)

    module_dicts: dict[str, tuple[int, bool]] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if _is_empty_dict_expr(node.value):
                module_dicts[node.target.id] = (
                    node.lineno,
                    _annotation_mentions_tensor(node.annotation),
                )
        elif isinstance(node, ast.Assign):
            if _is_empty_dict_expr(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        module_dicts[target.id] = (node.lineno, False)

    violations: list[str] = []
    reported: set[str] = set()

    for name, (lineno, annotated_tensor) in module_dicts.items():
        if (
            name in program_caches
            or (label, name) in _ALLOWED_NON_CONSTANT_TENSOR_DICTS
        ):
            continue
        if annotated_tensor:
            reported.add(name)
            violations.append(
                f"{label}:{lineno} ({name}): unregistered module-global Tensor dict; "
                "use b12x._lib.device_constants"
            )

    # Collect module-level helper functions whose body allocates a non-CPU tensor.
    tensor_helpers: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and _call_allocates_non_cpu_tensor(sub) is not None
                ):
                    tensor_helpers.add(node.name)
                    break

    _SCALAR_CONVERTERS = frozenset({"bool", "int", "float", "str", "len"})

    def _expr_taint(expr: ast.AST, tainted_names: set[str]) -> str | None:
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name) and expr.func.id in _SCALAR_CONVERTERS:
                return None
            detail = _call_allocates_non_cpu_tensor(expr)
            if detail is not None:
                return detail
            if isinstance(expr.func, ast.Name) and expr.func.id in tensor_helpers:
                return f"{expr.func.id}(...)"
        elif isinstance(expr, ast.Name) and expr.id in tainted_names:
            return expr.id
        for child in ast.iter_child_nodes(expr):
            reason = _expr_taint(child, tainted_names)
            if reason is not None:
                return reason
        return None

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        tainted: dict[str, str] = {}
        # Propagate local variable taint across statements in the function.
        changed = True
        while changed:
            changed = False
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Assign):
                    reason = _expr_taint(sub.value, set(tainted))
                    if reason is not None:
                        for tgt in sub.targets:
                            for name_node in ast.walk(tgt):
                                if (
                                    isinstance(name_node, ast.Name)
                                    and isinstance(name_node.ctx, ast.Store)
                                    and name_node.id not in tainted
                                ):
                                    tainted[name_node.id] = reason
                                    changed = True
                elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                    reason = _expr_taint(sub.value, set(tainted))
                    if (
                        reason is not None
                        and isinstance(sub.target, ast.Name)
                        and sub.target.id not in tainted
                    ):
                        tainted[sub.target.id] = reason
                        changed = True

        for sub in ast.walk(fn):
            writes: list[tuple[str, ast.AST]] = []
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    root_name = _root_subscript_name(tgt)
                    if root_name is not None and root_name in module_dicts:
                        writes.append((root_name, sub.value))
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.BitOr):
                if isinstance(sub.target, ast.Name) and sub.target.id in module_dicts:
                    writes.append((sub.target.id, sub.value))
                else:
                    root_name = _root_subscript_name(sub.target)
                    if root_name is not None and root_name in module_dicts:
                        writes.append((root_name, sub.value))
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in module_dicts
            ):
                if sub.func.attr == "setdefault" and len(sub.args) >= 2:
                    writes.append((sub.func.value.id, sub.args[1]))
                elif sub.func.attr == "update":
                    for arg in sub.args:
                        writes.append((sub.func.value.id, arg))
                    for kw in sub.keywords:
                        writes.append((sub.func.value.id, kw.value))
            for name, rhs in writes:
                if (
                    name in reported
                    or name in program_caches
                    or (label, name) in _ALLOWED_NON_CONSTANT_TENSOR_DICTS
                ):
                    continue
                reason = _expr_taint(rhs, set(tainted))
                if reason is None:
                    continue
                lineno = module_dicts[name][0]
                reported.add(name)
                violations.append(
                    f"{label}:{lineno} ({name} via {fn.name}): unregistered "
                    f"module-global CUDA tensor dict ({reason}); use "
                    "b12x._lib.device_constants"
                )

    return violations


def test_b12x_forbids_global_lru_cache_cuda_tensor_allocators():
    violations: list[str] = []
    checked = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            _find_cached_device_tensor_allocations(
                tree, str(path.relative_to(B12X_ROOT))
            )
        )
    assert checked > 100
    assert violations == [], (
        "Global @lru_cache/@cache CUDA-tensor allocators leak transient pool "
        "addresses across capture and replay:\n" + "\n".join(violations)
    )


def test_b12x_forbids_unregistered_global_cuda_tensor_dicts():
    violations: list[str] = []
    checked = 0
    for path in sorted(B12X_ROOT.rglob("*.py")):
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(
            _find_unregistered_global_cuda_tensor_dicts(
                tree, str(path.relative_to(B12X_ROOT))
            )
        )
    assert checked > 100
    assert violations == [], (
        "Unregistered module-global CUDA-tensor dicts bypass the persistent-constant "
        "allocator hook and pin or dangle across CoreStorage.transient():\n"
        + "\n".join(violations)
    )


def test_detector_rejects_cached_cuda_allocators_and_allows_cpu_tables():
    bad = ast.parse(
        "from functools import lru_cache\n"
        "import torch\n"
        "@lru_cache(maxsize=16)\n"
        "def bad_zero(idx):\n"
        "    return torch.zeros((1,), dtype=torch.int64, device=torch.device('cuda', idx))\n"
        "@lru_cache(maxsize=16)\n"
        "def bad_to(dev):\n"
        "    return torch.arange(4).to(device=dev)\n"
    )
    assert len(_find_cached_device_tensor_allocations(bad, "synthetic.py")) == 2

    good = ast.parse(
        "from functools import lru_cache\n"
        "import torch\n"
        "@lru_cache(maxsize=4)\n"
        "def cpu_lut():\n"
        "    return torch.arange(16, dtype=torch.int32, device='cpu')\n"
    )
    assert _find_cached_device_tensor_allocations(good, "synthetic.py") == []


def test_detector_rejects_unregistered_global_cuda_tensor_dicts():
    bad_annotated = ast.parse(
        "import torch\n"
        "_TBL: dict[int, torch.Tensor] = {}\n"
        "def get(idx):\n"
        "    if idx not in _TBL:\n"
        "        _TBL[idx] = torch.zeros((1,), device=torch.device('cuda', idx))\n"
        "    return _TBL[idx]\n"
    )
    assert (
        len(_find_unregistered_global_cuda_tensor_dicts(bad_annotated, "synthetic.py"))
        == 1
    )

    bad_unannotated = ast.parse(
        "import torch\n"
        "_ALPHA = {}\n"
        "def alpha(dev):\n"
        "    if dev not in _ALPHA:\n"
        "        _ALPHA[dev] = torch.ones((1,), dtype=torch.float32, device=dev)\n"
        "    return _ALPHA[dev]\n"
    )
    assert (
        len(
            _find_unregistered_global_cuda_tensor_dicts(bad_unannotated, "synthetic.py")
        )
        == 1
    )

    good_program_cache = ast.parse(
        "import torch\n"
        "from b12x._lib.program_cache import register_program_cache\n"
        "_PROGS = {}\n"
        "register_program_cache(_PROGS)\n"
        "def compile_it(dev):\n"
        "    _ = torch.empty((1,), device=dev)\n"
        "    _PROGS[dev] = object()\n"
    )
    assert (
        _find_unregistered_global_cuda_tensor_dicts(good_program_cache, "synthetic.py")
        == []
    )

    good_cpu_dict = ast.parse(
        "import torch\n"
        "_CPU = {}\n"
        "def get_cpu():\n"
        "    _CPU[0] = torch.ones((4,), device='cpu')\n"
        "    return _CPU[0]\n"
    )
    assert (
        _find_unregistered_global_cuda_tensor_dicts(good_cpu_dict, "synthetic.py") == []
    )

    bad_defaultdict_nested = ast.parse(
        "from collections import defaultdict\n"
        "import torch\n"
        "_NESTED = defaultdict(dict)\n"
        "def store(dev, key):\n"
        "    _NESTED[dev][key] = torch.ones((1,), device=dev)\n"
    )
    assert (
        len(
            _find_unregistered_global_cuda_tensor_dicts(
                bad_defaultdict_nested, "synthetic.py"
            )
        )
        == 1
    )

    bad_update = ast.parse(
        "import torch\n"
        "_UPD = {}\n"
        "def store(dev):\n"
        "    _UPD.update({dev: torch.zeros((1,), device=dev)})\n"
    )
    assert (
        len(_find_unregistered_global_cuda_tensor_dicts(bad_update, "synthetic.py"))
        == 1
    )

    bad_bitor = ast.parse(
        "import torch\n"
        "_OR = {}\n"
        "def store(dev):\n"
        "    _OR |= {dev: torch.zeros((1,), device=dev)}\n"
    )
    assert (
        len(_find_unregistered_global_cuda_tensor_dicts(bad_bitor, "synthetic.py")) == 1
    )


def test_b12x_device_constants_without_flashinfer_init():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from b12x._lib.dense_gemm import buffers
from b12x._lib.device_constants import persistent_constant_allocator

with persistent_constant_allocator(None):
    unit = buffers._cached_alpha_one("cpu")
    assert unit.item() == 1.0
    assert buffers.alpha_one_resident("cpu") is unit
assert "flashinfer" not in sys.modules
""",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_b12x_allocator_owns_core_gemm_unit_scale():
    from b12x._lib import device_constants
    from flashinfer import _device_constants as core
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _prepare_alpha_for_launch

    allocated = []

    def allocate(shape, *, dtype, device):
        tensor = torch.empty(shape, dtype=dtype, device=device)
        allocated.append(tensor)
        return tensor

    with device_constants.persistent_constant_allocator(allocate) as scope:
        assert core.active_scope() is scope
        unit = _prepare_alpha_for_launch(None, "cpu")
        assert _prepare_alpha_for_launch(None, "cpu") is unit
        assert len(allocated) == 1 and allocated[0] is unit
        torch.testing.assert_close(unit, torch.ones(1, dtype=torch.float32))
    assert core.active_scope() is not scope


def test_device_constants_allocator_calling_convention():
    from b12x._lib import device_constants
    from b12x._lib.quant import lut_e4m3
    from b12x.moe.fused_moe import trellis_layout

    kw_calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    pos_kw_calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []

    def kw_only_alloc(
        shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        kw_calls.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device=device)

    def pos_or_kw_alloc(
        shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        pos_kw_calls.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device=device)

    extent = trellis_layout.TrellisExtent(
        global_intermediate_size=128,
        first_slot=0,
        slot_count=4,
    )

    # Every allocator matching ConstantAllocator works via both allocate= and scoped hook.
    for alloc_fn, log in (
        (kw_only_alloc, kw_calls),
        (pos_or_kw_alloc, pos_kw_calls),
        (torch.empty, None),
    ):
        before = 0 if log is None else len(log)
        t1 = device_constants.allocate_constant(
            (4,), dtype=torch.float32, device="cpu", allocate=alloc_fn
        )
        t2 = device_constants.copy_to_device_constant(
            torch.arange(4, dtype=torch.int32), "cpu", allocate=alloc_fn
        )
        with device_constants.persistent_constant_allocator(None):
            t3 = lut_e4m3.lut_e4m3_direct_table("cpu", allocate=alloc_fn)
        t4 = trellis_layout.intermediate_hadamard_sign_table(
            extent=extent, device="cpu", allocate=alloc_fn
        )
        assert t1.shape == (4,) and t2.tolist() == [0, 1, 2, 3]
        assert t3.shape == (3 * (1 << 16),) and t4.shape == (8, 3 * 128)
        if log is not None:
            assert len(log) - before == 4

        before_scoped = 0 if log is None else len(log)
        with device_constants.persistent_constant_allocator(alloc_fn):
            s1 = device_constants.allocate_constant(
                (2,), dtype=torch.float16, device="cpu"
            )
            s2 = lut_e4m3.lut_e4m3_direct_table("cpu")
            s3 = trellis_layout.intermediate_hadamard_sign_table(
                extent=extent, device="cpu"
            )
        assert s1.shape == (2,) and s2.shape == (3 * (1 << 16),)
        assert s3.shape == (8, 3 * 128)
        if log is not None:
            assert len(log) - before_scoped == 3


def test_migrated_caches_use_central_device_constants_registry():
    from b12x._lib import device_constants
    from b12x._lib.dense_gemm import buffers as dense_buffers
    from b12x._lib.quant import iq2_xs, lut_e4m3, lut_fp16
    from b12x.attention._shared.contiguous import api as contig_api
    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm.blockscaled import _linear as blockscaled_linear
    from b12x.moe._shared.kernels.w4a16.kernel import buffers as w4a16_buffers
    from b12x.moe.fused_moe import trellis_layout
    from b12x.quantization.mxfp6 import fp6_checkpoint

    assert not hasattr(dense_buffers, "_ALPHA_ONE_CACHE")
    assert not hasattr(wo_mxfp8, "_ALPHA_ONE_CACHE")
    assert wo_mxfp8._cached_alpha_one is dense_buffers._cached_alpha_one
    assert not hasattr(blockscaled_linear, "_UNIT_SCALE_MMA_CACHE")
    assert not hasattr(blockscaled_linear, "_UNIT_BLOCK_SCALE_CACHE")
    assert not hasattr(contig_api, "_ATTENTION_SINK_PLACEHOLDERS")
    assert not hasattr(iq2_xs, "_DEVICE_TABLES")
    assert not hasattr(lut_e4m3, "_LUT_E4M3_VALUE_TABLE_DEVICE")
    assert not hasattr(lut_e4m3, "_LUT_E4M3_DIRECT_TABLE_DEVICE")
    assert not hasattr(lut_fp16, "_LUT_FP16_SEGMENT_TABLE_DEVICE")
    assert not hasattr(w4a16_buffers, "_ROT_SCALES_DUMMY")
    assert not hasattr(trellis_layout, "_INTERMEDIATE_SIGN_TABLE_CACHE")
    assert not hasattr(fp6_checkpoint, "_FP6_ROUND_CACHE")

    # Persistent allocator hook intercepts CPU/device allocations and isolates scopes.
    allocations: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []

    def tracking_allocator(shape, dtype, device):
        allocations.append((tuple(shape), dtype, torch.device(device)))
        return torch.empty(shape, dtype=dtype, device=device)

    with device_constants.persistent_constant_allocator(tracking_allocator) as scope:
        alpha = dense_buffers._cached_alpha_one("cpu")
        assert dense_buffers.alpha_one_resident("cpu") is alpha
        assert wo_mxfp8._cached_alpha_one("cpu") is alpha
        lut_val = lut_e4m3.lut_e4m3_value_table("cpu")
        assert lut_e4m3.lut_e4m3_value_table_resident("cpu") is lut_val
        lut_dir = lut_e4m3.lut_e4m3_direct_table("cpu")
        assert lut_e4m3.lut_e4m3_direct_table_resident("cpu") is lut_dir
        lut_seg = lut_fp16.lut_fp16_segment_table("cpu")
        assert lut_fp16.lut_fp16_segment_table_resident("cpu") is lut_seg
        iq2 = iq2_xs.iq2_xs_execution_lut("cpu", prepare=True)
        assert iq2_xs.iq2_xs_execution_lut_resident("cpu") is iq2
        rot = w4a16_buffers._rot_scales_dummy(torch.device("cpu"))
        assert rot.shape == (1,) and rot.dtype == torch.float16
        fp6 = fp6_checkpoint._fp6_round_tables("e2m3", torch.device("cpu"))
        assert len(fp6) == 3
        assert len(scope) == 7
        assert len(allocations) == 9  # 6 single-tensor constants + 3 tensors for fp6

    # Exiting the persistent scope isolates its entries from the process default scope.
    assert dense_buffers.alpha_one_resident("cpu") is not alpha


def test_removed_dsa_and_paged_lru_tensor_singletons_and_active_width():
    from b12x.attention.dsa_indexer import _impl, contiguous_kernel, kernel
    from b12x.attention.paged import _forward

    assert not hasattr(_impl, "_cached_width_cap_tensor")
    assert not hasattr(contiguous_kernel, "_dummy_contiguous_k_tma_desc_ptrs")
    assert not hasattr(kernel, "_dummy_paged_index_k_tma_desc_ptrs")
    assert not hasattr(kernel, "_cached_int32_scalar")
    assert not hasattr(_forward, "_dummy_plane_tma_desc_ptrs")

    seqlens = torch.tensor([128, 1024, 512], dtype=torch.int32)
    first = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
    second = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
    assert first.tolist() == [512]
    assert second.tolist() == [512]
    assert first.data_ptr() != second.data_ptr()

    unclamped = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
    assert unclamped.tolist() == [1024]


def test_device_constants_allocator_hook_keeps_transient_mempool_clean():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from b12x._lib import device_constants
    from b12x._lib.dense_gemm import buffers as dense_buffers
    from b12x._lib.quant import lut_e4m3
    from b12x.attention._shared.contiguous import api as contig_api
    from b12x.moe._shared.kernels.w4a16.kernel import buffers as w4a16_buffers

    device = torch.device("cuda", 0)
    persistent_backing: list[torch.Tensor] = []
    persistent_pool = torch.cuda.MemPool()
    transient_pool = torch.cuda.MemPool()

    def persistent_alloc(shape, *, dtype, device):
        # Allocate into a distinct persistent pool outside the active transient pool.
        with torch.cuda.use_mem_pool(persistent_pool, device=device):
            t = torch.empty(shape, dtype=dtype, device=device)
        persistent_backing.append(t)
        return t

    with device_constants.persistent_constant_allocator(persistent_alloc) as scope:
        with torch.cuda.use_mem_pool(transient_pool, device=device):
            alpha = dense_buffers._cached_alpha_one(device)
            sink = contig_api._attention_sink_placeholder(0)
            lut = lut_e4m3.lut_e4m3_direct_table(device)
            rot = w4a16_buffers._rot_scales_dummy(device)

        torch.cuda.synchronize(device)
        # Transient pool must contain zero pinned active blocks.
        active_transient = [
            blk
            for seg in torch.cuda.memory_snapshot(include_traces=False)
            if seg["device"] == device.index
            and tuple(seg["segment_pool_id"]) == tuple(transient_pool.id)
            for blk in seg["blocks"]
            if blk["state"] != "inactive"
        ]
        assert active_transient == []

        # Cached constants live in persistent_pool and survive transient_pool release.
        del transient_pool
        torch.cuda.empty_cache()
        assert float(alpha.item()) == 1.0
        assert float(sink.item()) == 0.0
        assert lut.shape == (3 * (1 << 16),)
        assert float(rot.item()) == 0.0
        assert len(scope) == 4
        scope.clear()


def test_active_width_and_scalar_fill_respect_cuda_mempool_and_graph_capture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from b12x.attention.dsa_indexer import _impl

    device = torch.device("cuda")
    seqlens = torch.tensor([64, 4096], dtype=torch.int32, device=device)

    pool_a = torch.cuda.MemPool()
    pool_b = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool_a):
        width_a = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
        scalar_a = torch.full((1,), 1, dtype=torch.int32, device=device)
    with torch.cuda.use_mem_pool(pool_b):
        width_b = _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=2048)
        scalar_b = torch.full((1,), 1, dtype=torch.int32, device=device)
    assert width_a.data_ptr() != width_b.data_ptr()
    assert scalar_a.data_ptr() != scalar_b.data_ptr()
    assert int(width_a.item()) == 2048
    assert int(width_b.item()) == 2048

    # Verify fresh device-side fill and active-width clamping capture cleanly.
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _impl._make_active_width_tensor(seqlens_per_query=seqlens, width=512)
        torch.full((1,), 1, dtype=torch.int32, device=device)
        torch.zeros((1,), dtype=torch.int64, device=device)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        captured_width = _impl._make_active_width_tensor(
            seqlens_per_query=seqlens, width=512
        )
        captured_scalar = torch.full((1,), 1, dtype=torch.int32, device=device)
        captured_dummy = torch.zeros((1,), dtype=torch.int64, device=device)
    graph.replay()
    torch.cuda.synchronize(device)
    assert int(captured_width.item()) == 512
    assert int(captured_scalar.item()) == 1
    assert int(captured_dummy.item()) == 0


def test_csf_decoder_prepare_routes_active_table_through_persistent_allocator(
    monkeypatch,
):
    """CSF decoders route their retained per-decoder active table through allocate_constant."""
    from types import SimpleNamespace

    from b12x._lib import device_constants
    from b12x._lib.quant import csf_routing, mxfp4_csf, nvfp4_csf

    monkeypatch.setattr(csf_routing, "compile_csf_active_experts", lambda *a, **k: "r")
    monkeypatch.setattr(nvfp4_csf, "compile_nvfp4_csf_pair", lambda *a, **k: "p")
    monkeypatch.setattr(mxfp4_csf, "compile_mxfp4_csf_pair", lambda *a, **k: "m")
    monkeypatch.setattr(nvfp4_csf, "_matches_scale_output", lambda plane, out: True)

    allocations: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    allocated_tensors: list[torch.Tensor] = []

    def tracking_allocator(shape, dtype, device):
        allocations.append((tuple(shape), dtype, torch.device(device)))
        t = torch.empty(shape, dtype=dtype, device=device)
        allocated_tensors.append(t)
        return t

    dev = torch.device("cpu")
    nv_plane = SimpleNamespace(
        num_experts=16,
        fixed=torch.empty(1, dtype=torch.uint8, device=dev),
        geometry=(16, 128, 128, 4, 1, 1, 16),
        validate=lambda: None,
    )
    out13 = torch.empty(16 * 128 * 128, dtype=torch.uint8, device=dev)
    out2 = torch.empty(16 * 128 * 128, dtype=torch.uint8, device=dev)

    mx_plane = SimpleNamespace(
        num_experts=12,
        rows=128,
        columns=64,
        bases=torch.empty(1, dtype=torch.uint8, device=dev),
        geometry=(12, 128, 64),
    )
    mx_out13 = torch.empty(12 * 128 * 64, dtype=torch.uint8, device=dev)
    mx_out2 = torch.empty(12 * 128 * 64, dtype=torch.uint8, device=dev)

    with device_constants.persistent_constant_allocator(tracking_allocator):
        nv_dec = nvfp4_csf.Nvfp4CsfDecoder.prepare(nv_plane, nv_plane, out13, out2)
        mx_dec = mxfp4_csf.Mxfp4CsfDecoder.prepare(
            mx_plane, mx_plane, mx_out13, mx_out2
        )

    assert allocations == [
        ((16,), torch.int32, dev),
        ((12,), torch.int32, dev),
    ]
    assert nv_dec.active is allocated_tensors[0]
    assert mx_dec.active is allocated_tensors[1]

    # Outside a persistent scope, allocate_constant falls back to torch.empty.
    fallback_nv = nvfp4_csf.Nvfp4CsfDecoder.prepare(nv_plane, nv_plane, out13, out2)
    fallback_mx = mxfp4_csf.Mxfp4CsfDecoder.prepare(
        mx_plane, mx_plane, mx_out13, mx_out2
    )
    assert fallback_nv.active.shape == (16,) and fallback_nv.active.dtype == torch.int32
    assert fallback_mx.active.shape == (12,) and fallback_mx.active.dtype == torch.int32


# Plan._materialize functions allowed to allocate mutable owned workspaces (not immutable constants).
_ALLOWED_MATERIALIZE_MUTABLE_SCRATCH = frozenset(
    {
        ("gemm/_preparation.py", "plan.materialize"),
        ("gemm/blockscaled/_preparation.py", "_plan_bf16.materialize"),
        ("gemm/trellis_linear/_preparation.py", "plan.materialize"),
        ("quantization/mxfp6/_preparation.py", "plan.materialize"),
    }
)

# Non-escaping warmup/validation helpers reachable from Plan._materialize whose temporary
# CUDA buffers are freed before returning and never retained on the materialized state.
_ALLOWED_MATERIALIZE_EPHEMERAL_HELPERS = frozenset(
    {
        (
            "moe/_shared/kernels/nvfp4_decode_tc.py",
            "validate_nvfp4_decode_tc_csf_storage",
        ),
        (
            "moe/_shared/kernels/w4a16/mixed_trellis.py",
            "warmup_mixed_trellis_route_pack",
        ),
        (
            "moe/fused_moe/_impl.py",
            "_plan_projection_mixed_trellis_launches",
        ),
    }
)


def _is_program_cache_decorated(node: ast.AST) -> bool:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Name) and target.id == "program_cache") or (
            isinstance(target, ast.Attribute) and target.attr == "program_cache"
        ):
            return True
    return False


def _is_fake_tensor_mode_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Call) and _callee_name(expr.func) == "FakeTensorMode":
        return True
    if isinstance(expr, ast.IfExp):
        return _is_fake_tensor_mode_expr(expr.body) or _is_fake_tensor_mode_expr(
            expr.orelse
        )
    return False


def _collect_fake_tensor_mode_vars(node: ast.AST) -> set[str]:
    """Collect local variable names bound to FakeTensorMode() directly inside ``node``."""
    names: set[str] = set()

    def _walk(cur: ast.AST) -> None:
        if isinstance(cur, ast.Assign):
            if _is_fake_tensor_mode_expr(cur.value):
                for target in cur.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
        elif isinstance(cur, ast.AnnAssign):
            if (
                cur.value is not None
                and isinstance(cur.target, ast.Name)
                and _is_fake_tensor_mode_expr(cur.value)
            ):
                names.add(cur.target.id)
        for child in ast.iter_child_nodes(cur):
            if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                continue
            _walk(child)

    _walk(node)
    return names


def _is_fake_tensor_mode_with(node: ast.AST, fake_mode_vars: set[str]) -> bool:
    if not isinstance(node, ast.With):
        return False
    for item in node.items:
        ctx = item.context_expr
        if _is_fake_tensor_mode_expr(ctx):
            return True
        if isinstance(ctx, ast.Name) and ctx.id in fake_mode_vars:
            return True
    return False


def _iter_direct_calls(node: ast.AST, fake_mode_vars: set[str] | None = None):
    """Yield ast.Call nodes directly inside ``node``, skipping nested defs/classes/lambdas and FakeTensorMode blocks."""
    if fake_mode_vars is None:
        fake_mode_vars = _collect_fake_tensor_mode_vars(node)
    if _is_fake_tensor_mode_with(node, fake_mode_vars):
        return
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        yield from _iter_direct_calls(child, fake_mode_vars)


def _callee_name(callee: ast.expr) -> str | None:
    if isinstance(callee, ast.Name):
        return callee.id
    if isinstance(callee, ast.Attribute):
        return callee.attr
    return None


def _dotted_expr_name(expr: ast.expr) -> str | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _build_b12x_module_index(
    sources: dict[str, tuple[str, ast.Module]],
) -> dict[str, dict[str, object]]:
    """Index intra-b12x modules, scoped/top-level defs, class methods, and imports for callee resolution."""
    known = set(sources)

    def _normalize_b12x_mod(name: str) -> str | None:
        if name.startswith("flashinfer.experimental.b12x"):
            return "b12x" + name[len("flashinfer.experimental.b12x") :]
        if name == "b12x" or name.startswith("b12x."):
            return name
        return None

    def _resolve_mod(
        cur_mod: str, is_pkg: bool, node_module: str | None, level: int
    ) -> str | None:
        if level > 0:
            parts = cur_mod.split(".")
            base = parts if is_pkg else parts[:-1]
            if level - 1 > len(base):
                return None
            prefix = base[: len(base) - (level - 1)]
            target = (
                ".".join([*prefix, *node_module.split(".")])
                if node_module
                else ".".join(prefix)
            )
        else:
            if not node_module:
                return None
            target = _normalize_b12x_mod(node_module)
            if target is None:
                return None
        return target if target in known else None

    index: dict[str, dict[str, object]] = {}
    for modname, (label, tree) in sources.items():
        is_pkg = label.endswith("__init__.py")
        imports: dict[str, tuple[str, str]] = {}
        dotted_imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target_mod = _resolve_mod(modname, is_pkg, node.module, node.level)
                for alias in node.names:
                    local = alias.asname or alias.name
                    if target_mod is not None:
                        sub_mod = f"{target_mod}.{alias.name}"
                        if sub_mod in known:
                            imports[local] = ("__mod__", sub_mod)
                        else:
                            imports[local] = (target_mod, alias.name)
                    elif node.level > 0 and node.module is None:
                        sub_mod = _resolve_mod(modname, is_pkg, alias.name, node.level)
                        if sub_mod is not None:
                            imports[local] = ("__mod__", sub_mod)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    norm = _normalize_b12x_mod(alias.name)
                    if norm is not None and norm in known:
                        if alias.asname:
                            imports[alias.asname] = ("__mod__", norm)
                        else:
                            dotted_imports.add(norm)

        top_fns: dict[str, ast.AST] = {}
        methods: dict[str, list[tuple[str, tuple[str, ...], ast.AST]]] = {}
        by_scope: dict[
            tuple[tuple[str, ...], str], tuple[str, tuple[str, ...], ast.AST]
        ] = {}

        def _collect_defs(cur: ast.AST, scope: tuple[str, ...]) -> None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = ".".join((*scope, cur.name))
                body_scope = (*scope, cur.name)
                by_scope[(scope, cur.name)] = (qual, body_scope, cur)
                if not scope:
                    top_fns[cur.name] = cur
                for child in ast.iter_child_nodes(cur):
                    _collect_defs(child, body_scope)
                return
            if isinstance(cur, ast.ClassDef):
                class_scope = (*scope, cur.name)
                for child in ast.iter_child_nodes(cur):
                    _collect_defs(child, class_scope)
                return
            for child in ast.iter_child_nodes(cur):
                _collect_defs(child, scope)

        _collect_defs(tree, ())
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods.setdefault(item.name, []).append(
                            (f"{node.name}.{item.name}", (node.name, item.name), item)
                        )
        index[modname] = {
            "label": label,
            "tree": tree,
            "imports": imports,
            "dotted_imports": dotted_imports,
            "top_fns": top_fns,
            "methods": methods,
            "by_scope": by_scope,
        }
    return index


def _find_raw_device_allocations_in_plan_materialize(
    tree: ast.AST,
    label: str,
    *,
    module_name: str | None = None,
    module_index: dict[str, dict[str, object]] | None = None,
) -> list[str]:
    """Find raw non-CPU tensor allocations inside Plan._materialize callbacks and reachable intra-b12x helpers."""
    by_scope: dict[
        tuple[tuple[str, ...], str], tuple[str, tuple[str, ...], ast.AST]
    ] = {}
    by_name: dict[str, list[tuple[str, tuple[str, ...], ast.AST]]] = {}
    enclosing_params: dict[tuple[str, ...], set[str]] = {}
    registrations: list[tuple[tuple[str, ...], ast.Call, str, ast.expr]] = []

    def _collect(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = ".".join((*scope, node.name))
            next_scope = (*scope, node.name)
            by_scope[(scope, node.name)] = (qualname, next_scope, node)
            by_name.setdefault(node.name, []).append((qualname, next_scope, node))
            params = {
                arg.arg
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            }
            if node.args.vararg is not None:
                params.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                params.add(node.args.kwarg.arg)
            enclosing_params[next_scope] = enclosing_params.get(scope, set()) | params
            for child in ast.iter_child_nodes(node):
                _collect(child, next_scope)
            return
        if isinstance(node, ast.ClassDef):
            next_scope = (*scope, node.name)
            for child in ast.iter_child_nodes(node):
                _collect(child, next_scope)
            return
        if isinstance(node, ast.Call):
            cname = _callee_name(node.func)
            kw_arg = (
                "_materialize"
                if cname in ("Plan", "PreparationPlan")
                else ("materialize" if cname == "custom_plan" else None)
            )
            if kw_arg is not None:
                for kw in node.keywords:
                    if kw.arg == kw_arg:
                        registrations.append((scope, node, kw_arg, kw.value))
        for child in ast.iter_child_nodes(node):
            _collect(child, scope)

    _collect(tree, ())

    def _resolve_fn(
        scope: tuple[str, ...], name: str
    ) -> list[tuple[str, tuple[str, ...], ast.AST]]:
        cur = scope
        while True:
            hit = by_scope.get((cur, name))
            if hit is not None:
                return [hit]
            if not cur:
                break
            cur = cur[:-1]
        return by_name.get(name, [])

    fn_targets: dict[int, tuple[str, tuple[str, ...], ast.AST]] = {}
    lambda_targets: list[tuple[str, tuple[str, ...], ast.Lambda]] = []
    violations: list[str] = []

    for fn_entry in by_name.get("make_dummy_part", []):
        fn_targets[id(fn_entry[2])] = fn_entry
    if label == "sequence/ple_hash/geometry.py":
        for fn_entry in by_name.get("materialize", []):
            fn_targets[id(fn_entry[2])] = fn_entry
    if label == "attention/paged/_forward.py":
        for fn_entry in by_name.get("materialize_paged_resources", []):
            fn_targets[id(fn_entry[2])] = fn_entry

    for scope, call_node, kw_arg, expr in registrations:
        unwrapped = expr
        if (
            isinstance(unwrapped, ast.Call)
            and _callee_name(unwrapped.func) == "partial"
        ):
            if unwrapped.args:
                unwrapped = unwrapped.args[0]
            else:
                violations.append(
                    f"{label}:{call_node.lineno}: unrecognized {kw_arg} callback "
                    f"{ast.unparse(expr)}"
                )
                continue

        if isinstance(unwrapped, ast.Name):
            resolved = _resolve_fn(scope, unwrapped.id)
            if resolved:
                for entry in resolved:
                    fn_targets[id(entry[2])] = entry
            elif unwrapped.id not in enclosing_params.get(scope, set()):
                violations.append(
                    f"{label}:{call_node.lineno}: unresolved {kw_arg} callback "
                    f"{ast.unparse(expr)}"
                )
        elif isinstance(unwrapped, ast.Lambda):
            prefix = f"{'.'.join(scope)}." if scope else ""
            lambda_targets.append(
                (f"{prefix}<lambda>@{unwrapped.lineno}", scope, unwrapped)
            )
            for sub in _iter_direct_calls(unwrapped.body):
                if isinstance(sub.func, ast.Name):
                    for entry in _resolve_fn(scope, sub.func.id):
                        fn_targets[id(entry[2])] = entry
        else:
            violations.append(
                f"{label}:{call_node.lineno}: unrecognized {kw_arg} callback "
                f"{ast.unparse(expr)}"
            )

    # Walk direct and transitively reachable intra-b12x helper callees.
    queue: list[tuple[str | None, str, str, tuple[str, ...], ast.AST]] = []
    for qualname, body_scope, fn_node in fn_targets.values():
        if (label, qualname) in _ALLOWED_MATERIALIZE_MUTABLE_SCRATCH:
            continue
        queue.append((module_name, label, qualname, body_scope, fn_node))
    for lambda_label, lambda_scope, lambda_node in lambda_targets:
        queue.append((module_name, label, lambda_label, lambda_scope, lambda_node))

    visited: set[tuple[str | None, int]] = set()
    visited_mods: set[str] = set()
    pending_method_names: set[str] = set()
    if module_name is not None:
        visited_mods.add(module_name)

    def _enqueue_methods_for_module(mod_key: str) -> None:
        if module_index is None:
            return
        ventry = module_index.get(mod_key)
        if ventry is None:
            return
        vmethods: dict[str, list[tuple[str, tuple[str, ...], ast.AST]]] = ventry[
            "methods"
        ]  # type: ignore[assignment]
        for method_name in pending_method_names:
            for mq, mscope, mnode in vmethods.get(method_name, ()):
                queue.append((mod_key, str(ventry["label"]), mq, mscope, mnode))

    def _resolve_exported_fn(
        tmod: str, tname: str
    ) -> tuple[str, str, str, tuple[str, ...], ast.AST] | None:
        if module_index is None:
            return None
        seen: set[tuple[str, str]] = set()
        cur_m, cur_n = tmod, tname
        while (cur_m, cur_n) not in seen:
            seen.add((cur_m, cur_n))
            tentry = module_index.get(cur_m)
            if tentry is None:
                return None
            t_top: dict[str, ast.AST] = tentry["top_fns"]  # type: ignore[assignment]
            if cur_n in t_top:
                return (cur_m, str(tentry["label"]), cur_n, (cur_n,), t_top[cur_n])
            t_imports: dict[str, tuple[str, str]] = tentry["imports"]  # type: ignore[assignment]
            if cur_n in t_imports:
                next_m, next_n = t_imports[cur_n]
                if next_m != "__mod__":
                    cur_m, cur_n = next_m, next_n
                    continue
            return None
        return None

    def _resolve_scoped_fn(
        entry: dict[str, object], scope: tuple[str, ...], cname: str
    ) -> tuple[str, tuple[str, ...], ast.AST] | None:
        mod_by_scope: dict[
            tuple[tuple[str, ...], str], tuple[str, tuple[str, ...], ast.AST]
        ] = entry["by_scope"]  # type: ignore[assignment]
        cur = scope
        while True:
            hit = mod_by_scope.get((cur, cname))
            if hit is not None:
                return hit
            if not cur:
                break
            cur = cur[:-1]
        return None

    while queue:
        cur_mod, cur_label, cur_qual, cur_scope, cur_node = queue.pop(0)
        if _is_program_cache_decorated(cur_node):
            continue
        if (cur_label, cur_qual) in _ALLOWED_MATERIALIZE_MUTABLE_SCRATCH or (
            cur_label,
            cur_qual,
        ) in _ALLOWED_MATERIALIZE_EPHEMERAL_HELPERS:
            continue
        visit_key = (cur_mod, id(cur_node))
        if visit_key in visited:
            continue
        visited.add(visit_key)
        if cur_mod is not None and cur_mod not in visited_mods:
            visited_mods.add(cur_mod)
            _enqueue_methods_for_module(cur_mod)

        body_node = cur_node.body if isinstance(cur_node, ast.Lambda) else cur_node
        mod_entry = (
            module_index.get(cur_mod)
            if (module_index is not None and cur_mod is not None)
            else None
        )
        for sub in _iter_direct_calls(body_node):
            detail = _call_allocates_non_cpu_tensor(sub, flag_like_factories=True)
            if detail is not None:
                violations.append(f"{cur_label}:{sub.lineno} ({cur_qual}): {detail}")
            if mod_entry is None:
                # Single-file mode: follow same-file scoped and top-level helpers.
                if isinstance(sub.func, ast.Name):
                    for q, fscope, fn in _resolve_fn(cur_scope, sub.func.id):
                        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            queue.append((cur_mod, cur_label, q, fscope, fn))
                continue

            imports: dict[str, tuple[str, str]] = mod_entry["imports"]  # type: ignore[assignment]
            dotted_imports: set[str] = mod_entry["dotted_imports"]  # type: ignore[assignment]
            methods: dict[str, list[tuple[str, tuple[str, ...], ast.AST]]] = mod_entry[
                "methods"
            ]  # type: ignore[assignment]

            if isinstance(sub.func, ast.Name):
                cname = sub.func.id
                local_hit = _resolve_scoped_fn(mod_entry, cur_scope, cname)
                if local_hit is not None:
                    lq, lscope, lnode = local_hit
                    queue.append((cur_mod, cur_label, lq, lscope, lnode))
                elif cname in imports:
                    tmod, tname = imports[cname]
                    if tmod != "__mod__":
                        resolved = _resolve_exported_fn(tmod, tname)
                        if resolved is not None:
                            rmod, rlabel, rqual, rscope, rnode = resolved
                            queue.append((rmod, rlabel, rqual, rscope, rnode))
                            if rmod not in visited_mods:
                                visited_mods.add(rmod)
                                _enqueue_methods_for_module(rmod)
            elif isinstance(sub.func, ast.Attribute):
                aname = sub.func.attr
                matched_mod_call = False
                if isinstance(sub.func.value, ast.Name):
                    vname = sub.func.value.id
                    if vname in imports:
                        tmod, tname = imports[vname]
                        if tmod == "__mod__":
                            resolved = _resolve_exported_fn(tname, aname)
                            if resolved is not None:
                                rmod, rlabel, rqual, rscope, rnode = resolved
                                queue.append((rmod, rlabel, rqual, rscope, rnode))
                                if rmod not in visited_mods:
                                    visited_mods.add(rmod)
                                    _enqueue_methods_for_module(rmod)
                                matched_mod_call = True
                    elif vname == "self" and aname in methods:
                        for mq, mscope, mnode in methods[aname]:
                            queue.append((cur_mod, cur_label, mq, mscope, mnode))
                        matched_mod_call = True
                if not matched_mod_call and dotted_imports:
                    dotted = _dotted_expr_name(sub.func.value)
                    if dotted is not None:
                        if dotted.startswith("flashinfer.experimental.b12x"):
                            dotted = (
                                "b12x" + dotted[len("flashinfer.experimental.b12x") :]
                            )
                        if dotted in dotted_imports:
                            resolved = _resolve_exported_fn(dotted, aname)
                            if resolved is not None:
                                rmod, rlabel, rqual, rscope, rnode = resolved
                                queue.append((rmod, rlabel, rqual, rscope, rnode))
                                if rmod not in visited_mods:
                                    visited_mods.add(rmod)
                                    _enqueue_methods_for_module(rmod)
                                matched_mod_call = True
                if not matched_mod_call and aname.startswith(
                    ("prepare_", "materialize_", "_install_")
                ):
                    pending_method_names.add(aname)
                    for vm in tuple(visited_mods):
                        ventry = module_index.get(vm)
                        if ventry is None:
                            continue
                        vmethods = ventry["methods"]  # type: ignore[assignment]
                        for mq, mscope, mnode in vmethods.get(aname, ()):
                            queue.append((vm, str(ventry["label"]), mq, mscope, mnode))

    return violations


def test_detector_rejects_raw_cuda_allocations_in_plan_materialize():
    """AST guard covers Plan, PreparationPlan, custom_plan, partial, lambda, and *_like."""
    bad = ast.parse(
        "from functools import partial\n"
        "import torch\n"
        "def make_plan_named(dev):\n"
        "    def materialize(sel, d):\n"
        "        return torch.zeros((1,), device=dev)\n"
        "    return Plan(_materialize=materialize)\n"
        "def make_custom(dev):\n"
        "    def materialize(sel, d):\n"
        "        return torch.ones((1,), device=dev)\n"
        "    return custom_plan(materialize=materialize)\n"
        "def _partial_mat(caps, sel, dev):\n"
        "    return torch.empty((1,), device=dev)\n"
        "def make_partial(caps):\n"
        "    return Plan(_materialize=partial(_partial_mat, caps))\n"
        "def _lambda_helper(dev):\n"
        "    return torch.zeros_like(dev)\n"
        "def make_lambdas(x):\n"
        "    p1 = PreparationPlan(_materialize=lambda s, d: torch.zeros((1,), device=d))\n"
        "    p2 = Plan(_materialize=lambda s, d: _lambda_helper(x))\n"
        "    p3 = Plan(_materialize=callbacks[0])\n"
        "    return p1, p2, p3\n"
    )
    violations = _find_raw_device_allocations_in_plan_materialize(bad, "synthetic.py")
    assert len(violations) == 6
    assert any("make_plan_named.materialize" in v for v in violations)
    assert any("make_custom.materialize" in v for v in violations)
    assert any("_partial_mat" in v for v in violations)
    assert any("<lambda>" in v for v in violations)
    assert any("_lambda_helper" in v for v in violations)
    assert any(
        "unrecognized _materialize callback callbacks[0]" in v for v in violations
    )

    good = ast.parse(
        "import torch\n"
        "def make_good(dev):\n"
        "    def materialize(sel, d):\n"
        "        cpu_tbl = (2 + torch.arange(4, dtype=torch.int32)).to(torch.int32)\n"
        "        const = copy_to_device_constant(cpu_tbl, dev)\n"
        "        with FakeTensorMode():\n"
        "            _ = torch.empty((1,), device=d)\n"
        "        mode = FakeTensorMode()\n"
        "        with mode:\n"
        "            _ = torch.zeros((1,), device=d)\n"
        "        def runner(x):\n"
        "            return torch.empty((1,), device=x.device)\n"
        "        return const, runner\n"
        "    return Plan(_materialize=materialize)\n"
    )
    assert _find_raw_device_allocations_in_plan_materialize(good, "synthetic.py") == []

    # compile_only_launches() alone does not install FakeTensorMode, so raw CUDA
    # allocations inside it must still be flagged.
    compile_only_bad = ast.parse(
        "import torch\n"
        "def make_bad(dev):\n"
        "    def materialize(sel, d):\n"
        "        with compile_only_launches():\n"
        "            return torch.empty((1,), device=d)\n"
        "    return Plan(_materialize=materialize)\n"
    )
    compile_only_violations = _find_raw_device_allocations_in_plan_materialize(
        compile_only_bad, "synthetic.py"
    )
    assert len(compile_only_violations) == 1
    assert "make_bad.materialize" in compile_only_violations[0]

    # Cross-module intra-b12x helper, nested same-file helper, package re-export,
    # unaliased module import, and multi-level attribute method resolution.
    prep_tree = ast.parse(
        "import torch\n"
        "import b12x.pkg._dotted\n"
        "from b12x.pkg import build_owner\n"
        "def make_plan(dev):\n"
        "    def nested_alloc(d):\n"
        "        return torch.ones((1,), dtype=torch.int32, device=d)\n"
        "    def materialize(sel, d):\n"
        "        _ = nested_alloc(d)\n"
        "        _ = b12x.pkg._dotted.dotted_alloc(d)\n"
        "        owner = build_owner(d)\n"
        "        sel.owner.prepare_state(d)\n"
        "        return owner\n"
        "    return Plan(_materialize=materialize)\n"
    )
    pkg_init_tree = ast.parse("from ._helper import build_owner\n")
    helper_tree = ast.parse(
        "import torch\n"
        "class Owner:\n"
        "    def prepare_state(self, dev):\n"
        "        return torch.full((1,), 1, dtype=torch.int32, device=dev)\n"
        "def build_owner(dev):\n"
        "    _ = torch.empty((1,), dtype=torch.int32, device=dev)\n"
        "    return Owner()\n"
    )
    dotted_tree = ast.parse(
        "import torch\n"
        "def dotted_alloc(dev):\n"
        "    return torch.zeros((1,), dtype=torch.int32, device=dev)\n"
    )
    mod_index = _build_b12x_module_index(
        {
            "b12x.pkg": ("pkg/__init__.py", pkg_init_tree),
            "b12x.pkg._prep": ("pkg/_prep.py", prep_tree),
            "b12x.pkg._helper": ("pkg/_helper.py", helper_tree),
            "b12x.pkg._dotted": ("pkg/_dotted.py", dotted_tree),
        }
    )
    cross_violations = _find_raw_device_allocations_in_plan_materialize(
        prep_tree,
        "pkg/_prep.py",
        module_name="b12x.pkg._prep",
        module_index=mod_index,
    )
    assert any(
        "pkg/_prep.py" in v and "make_plan.nested_alloc" in v for v in cross_violations
    )
    assert any("pkg/_dotted.py" in v and "dotted_alloc" in v for v in cross_violations)
    assert any("pkg/_helper.py" in v and "build_owner" in v for v in cross_violations)
    assert any(
        "pkg/_helper.py" in v and "Owner.prepare_state" in v for v in cross_violations
    )


def test_b12x_plan_materialize_has_no_raw_device_constant_allocations():
    """Plan._materialize callbacks and intra-b12x helpers must route constants through b12x._lib.device_constants."""
    sources: dict[str, tuple[str, ast.Module]] = {}
    for path in sorted(B12X_ROOT.rglob("*.py")):
        rel = path.relative_to(B12X_ROOT)
        parts = list(rel.parts)
        if parts[-1] == "__init__.py":
            modname = ".".join(["b12x", *parts[:-1]])
        else:
            modname = ".".join(["b12x", *parts[:-1], parts[-1][:-3]])
        sources[modname] = (
            str(rel),
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path)),
        )
    assert len(sources) > 100
    module_index = _build_b12x_module_index(sources)
    violations: list[str] = []
    for modname, (label, tree) in sources.items():
        violations.extend(
            _find_raw_device_allocations_in_plan_materialize(
                tree,
                label,
                module_name=modname,
                module_index=module_index,
            )
        )
    assert violations == [], (
        "Plan._materialize() raw CUDA allocations bypass persistent_constant_allocator "
        "and pin transient MemPool segments:\n" + "\n".join(violations)
    )


def test_b12x_plan_materialize_routes_constants_through_persistent_allocator(
    monkeypatch,
):
    """Materializing plans routes constant tensors through persistent_constant_allocator."""
    from types import SimpleNamespace

    from b12x._lib import device_constants
    from b12x.attention._shared import _relative_prep
    from b12x.attention.paged_decode import _preparation as paged_decode_prep
    from b12x.attention.paged_kv_write import _preparation as paged_kv_write_prep
    from b12x.attention.paged_nvfp4 import _preparation as paged_nvfp4_prep
    from b12x.attention.relative_decode import _preparation as relative_decode_prep
    from b12x.comm.pcie import _gather_preparation as pcie_gather_prep
    from b12x.moe.situ_moe import _preparation as situ_moe_prep
    from b12x.preparation import FrozenMapping
    from b12x.preparation.types import Selection, _plan_scope, _Prepared
    from b12x.sequence.engram import _preparation as engram_prep
    from b12x.sequence.kda_prefill import _impl as kda_impl, _segment as kda_segment
    from b12x.sequence.ple_hash import geometry as ple_geometry

    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    detected = SimpleNamespace(
        ordinal=0 if device.type == "cuda" else 0,
        identity=SimpleNamespace(sm_count=128, compute_capability=(12, 0)),
    )

    if device.type == "cuda":
        persistent_pool = torch.cuda.MemPool()
        transient_pool = torch.cuda.MemPool()
    else:
        persistent_pool = None
        transient_pool = None

    allocated_ptrs: set[int] = set()
    allocated_tensors: list[torch.Tensor] = []

    def persistent_alloc(shape, *, dtype, device):
        if persistent_pool is not None and torch.device(device).type == "cuda":
            with torch.cuda.use_mem_pool(persistent_pool, device=device):
                t = torch.empty(shape, dtype=dtype, device=device)
        else:
            t = torch.empty(shape, dtype=dtype, device=device)
        allocated_ptrs.add(t.data_ptr())
        allocated_tensors.append(t)
        return t

    # Stub kernel compilation/loading so materialize() runs without compiling CUDA kernels.
    from b12x.comm.pcie import _runtime_gather_cute

    monkeypatch.setattr(
        _runtime_gather_cute, "compile_selected_gather", lambda *a, **k: "p"
    )
    monkeypatch.setattr(pcie_gather_prep, "load_programs", lambda p: p)
    monkeypatch.setattr(kda_segment, "compile_segment", lambda *a, **k: ("p",))
    monkeypatch.setattr(engram_prep, "compile_engram", lambda *a, **k: "p")
    monkeypatch.setattr(paged_decode_prep, "compile_paged_decode", lambda *a, **k: {})
    monkeypatch.setattr(paged_decode_prep, "load_programs", lambda p: p)
    monkeypatch.setattr(paged_kv_write_prep, "compile_writer", lambda *a, **k: "p")
    monkeypatch.setattr(paged_kv_write_prep, "load_programs", lambda p: p)
    monkeypatch.setattr(paged_nvfp4_prep, "compile_paged_nvfp4", lambda *a, **k: {})
    monkeypatch.setattr(paged_nvfp4_prep, "load_programs", lambda p: p)
    monkeypatch.setattr(
        relative_decode_prep, "compile_relative_decode", lambda *a, **k: {}
    )
    monkeypatch.setattr(relative_decode_prep, "load_programs", lambda p: p)
    monkeypatch.setattr(situ_moe_prep, "compile_situ_moe", lambda *a, **k: {})
    monkeypatch.setattr(situ_moe_prep, "load_programs", lambda p: p)
    monkeypatch.setattr(
        paged_decode_prep, "attach_programs", lambda state, *a, **k: state
    )
    monkeypatch.setattr(
        paged_kv_write_prep, "attach_programs", lambda state, *a, **k: state
    )
    monkeypatch.setattr(
        paged_nvfp4_prep, "attach_programs", lambda state, *a, **k: state
    )
    monkeypatch.setattr(
        relative_decode_prep, "attach_programs", lambda state, *a, **k: state
    )
    monkeypatch.setattr(situ_moe_prep, "attach_programs", lambda state, *a, **k: state)

    def _install_prepared(plan, state, config):
        plan._install(
            _Prepared(
                state=state,
                selection=Selection(
                    component_id=plan.component_id,
                    query=FrozenMapping(),
                    config=config,
                    source="default",
                ),
                programs=frozenset(),
                retained=(),
                owners=(),
                closers=(),
                device=detected,
                scratch=(),
            )
        )

    from contextlib import nullcontext

    transient_cm = (
        torch.cuda.use_mem_pool(transient_pool, device=device)
        if transient_pool is not None
        else nullcontext()
    )

    with device_constants.persistent_constant_allocator(persistent_alloc):
        with transient_cm:
            # 1. PCIe selected gather.
            from b12x.comm.pcie import _preparation as pcie_prep

            from .test_static_gather import native_query as gather_query

            base_query, runtime = gather_query()
            runtime.device = device
            selected_query = pcie_prep._selected_gather_query(
                base_query, "selected_ring", (128,)
            )
            gather_plan = pcie_gather_prep.plan(
                selected_query,
                runtime=runtime,
                invocation=FrozenMapping(),
                override=None,
            )
            gather_cfg = gather_plan.contract.default_config(
                selected_query, detected.identity
            )
            with _plan_scope(gather_plan):
                gather_mem_before = gather_plan._memory_requirements(
                    gather_cfg, detected
                )
            sel_entry = next(
                e
                for e in gather_mem_before.persistent
                if e.key[0] == "pcie-gather-selector"
            )
            assert sel_entry.required_nbytes == 4 and sel_entry.resident_nbytes == 0
            with _plan_scope(gather_plan):
                gather_state = gather_plan._materialize(
                    SimpleNamespace(config=gather_cfg), detected
                )
            assert gather_state.selector.data_ptr() in allocated_ptrs
            _install_prepared(gather_plan, gather_state, gather_cfg)
            try:
                with _plan_scope(gather_plan):
                    gather_mem_after = gather_plan._memory_requirements(
                        gather_cfg, detected
                    )
            finally:
                gather_plan._clear()
            sel_entry_after = next(
                e
                for e in gather_mem_after.persistent
                if e.key[0] == "pcie-gather-selector"
            )
            assert (
                sel_entry_after.required_nbytes == 4
                and sel_entry_after.resident_nbytes == 4
            )

            # 2. Relative prep helper (shared by relative_decode and relative_prefill).
            o_part, lse_part = _relative_prep.make_dummy_part(4, 64, device)
            assert o_part.data_ptr() in allocated_ptrs
            assert lse_part.data_ptr() in allocated_ptrs

            # 3. PLE geometry materialization.
            geom = ple_geometry.Geometry(
                prime_sizes=(7, 11),
                table_offsets=(0, 7),
                multipliers=(3, 5),
                table_vocab_size=256,
                padded_vocab_size=256,
            )
            owner = object.__new__(ple_geometry._GeometryInputs)
            owner.caps = SimpleNamespace()
            owner.geometry = geom
            owner.sources = (None, None, None)
            owner.key = ("ple-test",)
            owner._storage = None
            owner._validated = True
            ple_tensors = owner.materialize(device)
            for tensor in (
                ple_tensors.prime_sizes,
                ple_tensors.table_offsets,
                ple_tensors.multipliers,
            ):
                assert tensor.data_ptr() in allocated_ptrs

            # 4. CUDA-only Plan._materialize checks.
            if device.type == "cuda":
                from b12x.attention.paged_decode import Caps as PagedDecodeCaps
                from b12x.attention.paged_kv_write import Caps as PagedKVWriteCaps
                from b12x.attention.paged_nvfp4 import Caps as PagedNVFP4Caps
                from b12x.attention.relative_decode import Caps as RelDecodeCaps
                from b12x.moe.situ_moe import Caps as SituCaps

                # KDA segment prefill.
                kda_caps = kda_impl.Caps(
                    device=device,
                    max_tokens=128,
                    max_seqs=4,
                    max_state_slots=32,
                    heads=4,
                    head_dim=128,
                    null_state_index=0,
                )
                kda_plan = kda_segment.segment_plan(kda_caps, invocation={})
                kda_cfg = kda_plan.contract.default_config(
                    kda_plan.query, detected.identity
                )
                with _plan_scope(kda_plan):
                    kda_mem_before = kda_plan._memory_requirements(kda_cfg, detected)
                assert len(kda_mem_before.persistent) == 1
                assert kda_mem_before.persistent[0].required_nbytes > 0
                assert kda_mem_before.persistent[0].resident_nbytes == 0
                with _plan_scope(kda_plan):
                    kda_state = kda_plan._materialize(
                        SimpleNamespace(config=kda_cfg), detected
                    )
                for tensor in (
                    kda_state.zero_indices,
                    kda_state.identity_indices,
                    kda_state.transfer_indices,
                    kda_state.local_indices,
                    kda_state.output_indices,
                    kda_state.no_checkpoint_indices,
                    kda_state.no_checkpoint_offsets,
                ):
                    assert tensor.data_ptr() in allocated_ptrs
                assert kda_state.zero_indices.tolist() == [0, 0, 0, 0]
                assert kda_state.identity_indices.tolist() == [1, 1, 1, 1]
                assert kda_state.transfer_indices.tolist() == [2, 3, 4, 5]
                assert kda_state.local_indices.tolist() == [6, 7, 8, 9]
                assert kda_state.output_indices.tolist() == [10, 11, 12, 13]
                _install_prepared(kda_plan, kda_state, kda_cfg)
                try:
                    with _plan_scope(kda_plan):
                        kda_mem_after = kda_plan._memory_requirements(kda_cfg, detected)
                finally:
                    kda_plan._clear()
                assert len(kda_mem_after.persistent) == 1
                assert (
                    kda_mem_after.persistent[0].required_nbytes
                    == kda_mem_before.persistent[0].required_nbytes
                )
                assert (
                    kda_mem_after.persistent[0].resident_nbytes
                    == kda_mem_before.persistent[0].required_nbytes
                )

                # Engram hash geometry materialization.
                engram_geom = engram_prep.build_geometry(
                    layer_ids=(1,), base_table_size=101, compressed_vocab_size=8
                )
                engram_caps = engram_prep.Caps(
                    max_tokens=16,
                    max_seqs=4,
                    max_requests=4,
                    vocab_size=8,
                    layer_id=1,
                    tp_size=1,
                    tp_rank=0,
                    device=device,
                )
                engram_plan = engram_prep.make_plan(
                    engram_caps,
                    token_map=tuple(range(8)),
                    geometry=engram_geom,
                    invocation=FrozenMapping({"operation": "hash"}),
                )
                engram_cfg = engram_plan.contract.default_config(
                    engram_plan.query, detected.identity
                )
                with _plan_scope(engram_plan):
                    engram_state = engram_plan._materialize(
                        SimpleNamespace(config=engram_cfg), detected
                    )
                for tensor in (
                    engram_state.token_map,
                    engram_state.multipliers,
                    engram_state.primes,
                    engram_state.offsets,
                ):
                    assert tensor.data_ptr() in allocated_ptrs

                pd_plan = paged_decode_prep.make_plan(
                    PagedDecodeCaps(
                        device=device,
                        num_q_heads=4,
                        num_kv_heads=2,
                        head_dim_qk=128,
                        head_dim_vo=128,
                        page_size=64,
                        max_batch=4,
                        kv_dtype=torch.bfloat16,
                    )
                )
                pd_cfg = pd_plan.contract.default_config(
                    pd_plan.query, detected.identity
                )
                with _plan_scope(pd_plan):
                    pd_state = pd_plan._materialize(
                        SimpleNamespace(config=pd_cfg), detected
                    )
                for tensor in (
                    *pd_state.dummy_part,
                    pd_state.dummy_sinks,
                    pd_state.dummy_descale,
                ):
                    assert tensor.data_ptr() in allocated_ptrs

                pkw_plan = paged_kv_write_prep.make_plan(
                    PagedKVWriteCaps(
                        device=device,
                        num_kv_heads=2,
                        head_dim_k=128,
                        head_dim_v=128,
                        page_size=64,
                        kv_dtype=torch.bfloat16,
                    )
                )
                pkw_cfg = pkw_plan.contract.default_config(
                    pkw_plan.query, detected.identity
                )
                with _plan_scope(pkw_plan):
                    pkw_state = pkw_plan._materialize(
                        SimpleNamespace(config=pkw_cfg), detected
                    )
                assert pkw_state.dummy_scale.data_ptr() in allocated_ptrs

                pn_plan = paged_nvfp4_prep.make_plan(
                    PagedNVFP4Caps(
                        device=device,
                        num_q_heads=4,
                        num_kv_heads=2,
                        head_dim_qk=128,
                        head_dim_vo=128,
                        page_size=128,
                        max_batch=4,
                    )
                )
                pn_cfg = pn_plan.contract.default_config(
                    pn_plan.query, detected.identity
                )
                with _plan_scope(pn_plan):
                    pn_state = pn_plan._materialize(
                        SimpleNamespace(config=pn_cfg), detected
                    )
                assert pn_state.dummy_sinks.data_ptr() in allocated_ptrs
                assert pn_state.dummy_rel_proj.data_ptr() in allocated_ptrs

                rd_plan = relative_decode_prep.make_plan(
                    RelDecodeCaps(
                        device=device,
                        num_q_heads=4,
                        num_kv_heads=2,
                        head_dim=128,
                        is_window=False,
                        commit_ring=False,
                        page_or_window=64,
                        window_left=-1,
                        rel_extent=64,
                        max_batch=4,
                    )
                )
                rd_cfg = rd_plan.contract.default_config(
                    rd_plan.query, detected.identity
                )
                with _plan_scope(rd_plan):
                    rd_state = rd_plan._materialize(
                        SimpleNamespace(config=rd_cfg), detected
                    )
                for tensor in (
                    *rd_state.dummy_part,
                    rd_state.dummy_staged,
                    rd_state.dummy_page_table,
                    rd_state.dummy_state_rows,
                ):
                    assert tensor.data_ptr() in allocated_ptrs

                sm_plan = situ_moe_prep.make_plan(
                    SituCaps(
                        device=device,
                        weight_format="mxfp8",
                        hidden=128,
                        intermediate=128,
                        num_experts=8,
                        top_k=2,
                        max_tokens=16,
                    )
                )
                sm_cfg = sm_plan.contract.default_config(
                    sm_plan.query, detected.identity
                )
                with _plan_scope(sm_plan):
                    sm_state = sm_plan._materialize(
                        SimpleNamespace(config=sm_cfg), detected
                    )
                assert sm_state.dummy_u32.data_ptr() in allocated_ptrs
                assert sm_state.dummy_i32.data_ptr() in allocated_ptrs

        if transient_pool is not None:
            torch.cuda.synchronize(device)
            active_transient = [
                blk
                for seg in torch.cuda.memory_snapshot(include_traces=False)
                if seg["device"] == device.index
                and tuple(seg["segment_pool_id"]) == tuple(transient_pool.id)
                for blk in seg["blocks"]
                if blk["state"] != "inactive"
            ]
            assert active_transient == []
            del transient_pool
            torch.cuda.empty_cache()


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_p8_native_tp_moe_routes_immutable_constants_through_persistent_allocator(
    device_type: str,
):
    """P8NativeTPMoE routes immutable tables through persistent_constant_allocator across all 3 modes."""
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from contextlib import nullcontext

    from b12x._lib import device_constants
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource
    from b12x.moe._shared.p8.rates import RATE_CODE, RATE_TILE_U32

    from ..moe.test_trellismx_p8_dsv41_csf_e2m1 import (
        _synthetic_uniform_coupled_csf_sidecar,
    )
    from ..moe.test_trellismx_p8_external_pool import (
        _min_external_pool_bytes,
        _synthetic_per_expert_v2_sidecar,
    )

    device = torch.device("cuda", 0) if device_type == "cuda" else torch.device("cpu")
    persistent_pool = torch.cuda.MemPool() if device.type == "cuda" else None
    transient_pool = torch.cuda.MemPool() if device.type == "cuda" else None

    allocated_ptrs: set[int] = set()
    allocated_tensors: list[torch.Tensor] = []

    def persistent_alloc(shape, *, dtype, device):
        if persistent_pool is not None and torch.device(device).type == "cuda":
            with torch.cuda.use_mem_pool(persistent_pool, device=device):
                t = torch.empty(shape, dtype=dtype, device=device)
        else:
            t = torch.empty(shape, dtype=dtype, device=device)
        allocated_ptrs.add(t.data_ptr())
        allocated_tensors.append(t)
        return t

    experts, hidden, intermediate = 4, 512, 128
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    per_expert_tensors, per_expert_meta = _synthetic_per_expert_v2_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate, world_size=1
    )
    uniform_tensors, uniform_meta = _synthetic_uniform_coupled_csf_sidecar(
        bits=4,
        experts=experts,
        hidden=hidden,
        intermediate=256,
        world_size=2,
        rank=0,
    )
    min_bytes = _min_external_pool_bytes(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    ext_pool = torch.zeros(min_bytes, dtype=torch.uint8, device=device)

    transient_cm = (
        torch.cuda.use_mem_pool(transient_pool, device=device)
        if transient_pool is not None
        else nullcontext()
    )

    immutable_constants: list[torch.Tensor] = []
    with device_constants.persistent_constant_allocator(persistent_alloc):
        with transient_cm:
            # 1. Uniform-rate coupled branch.
            uniform_rt = P8NativeTPMoE(
                P8TensorSource(uniform_tensors, uniform_meta),
                layer=0,
                tp_rank=0,
                world_size=2,
                device=device,
                topk=2,
                hidden=hidden,
                intermediate=256,
                options=opts,
                expected_transform_sha256="c" * 64,
            )
            uniform_constants = (
                uniform_rt.expert_rate,
                uniform_rt.w13_expert_base,
                uniform_rt.w13_expert_base_upload,
                uniform_rt.w2_expert_base,
                uniform_rt.sentinel,
                uniform_rt.zero_lut,
                uniform_rt.zero_rotation,
                uniform_rt.scale_component_packed,
                uniform_rt.ones,
            )
            for tensor in uniform_constants:
                assert tensor.data_ptr() in allocated_ptrs
                assert tensor.device == device
            immutable_constants.extend(uniform_constants)

            assert uniform_rt.expert_rate.tolist() == [RATE_CODE["k4"]] * experts
            w13_half_expert = (hidden // 16) * (256 // 16) * RATE_TILE_U32["k4"]
            expected_w13_base = torch.stack(
                [
                    torch.arange(experts, dtype=torch.int64) * w13_half_expert,
                    torch.arange(experts, dtype=torch.int64) * w13_half_expert
                    + experts * w13_half_expert,
                ]
            )
            assert torch.equal(uniform_rt.w13_expert_base.cpu(), expected_w13_base)
            assert torch.equal(
                uniform_rt.w13_expert_base_upload.cpu(),
                expected_w13_base.transpose(0, 1).reshape(-1),
            )
            assert torch.equal(
                uniform_rt.w2_expert_base.cpu(),
                torch.arange(experts, dtype=torch.int64) * w13_half_expert,
            )
            assert uniform_rt.ones.cpu().tolist() == [1.0] * experts

            # 2. Per-expert resident branch.
            per_expert_rt = P8NativeTPMoE(
                P8TensorSource(per_expert_tensors, per_expert_meta),
                layer=0,
                tp_rank=0,
                world_size=1,
                device=device,
                topk=2,
                hidden=hidden,
                intermediate=intermediate,
                options=opts,
            )
            per_expert_constants = (
                per_expert_rt.expert_rate,
                per_expert_rt.w13_expert_base,
                per_expert_rt.w13_expert_base_upload,
                per_expert_rt.w2_expert_base,
                per_expert_rt.sentinel,
                per_expert_rt.zero_lut,
                per_expert_rt.zero_rotation,
                per_expert_rt.scale_component_packed,
                per_expert_rt.ones,
            )
            for tensor in per_expert_constants:
                assert tensor.data_ptr() in allocated_ptrs
                assert tensor.device == device
            immutable_constants.extend(per_expert_constants)
            assert torch.equal(
                per_expert_rt.w13_expert_base_upload.cpu(),
                per_expert_rt.w13_expert_base.cpu().transpose(0, 1).reshape(-1),
            )

            # 3. External stream pool branch: immutable tables route through the
            # persistent allocator; mutable offset tables stay caller-owned and aliased.
            ext_rt = P8NativeTPMoE(
                P8TensorSource(per_expert_tensors, per_expert_meta),
                layer=0,
                tp_rank=0,
                world_size=1,
                device=device,
                topk=2,
                hidden=hidden,
                intermediate=intermediate,
                options=opts,
                external_stream_pool=ext_pool,
            )
            ext_constants = (
                ext_rt.expert_rate,
                ext_rt.sentinel,
                ext_rt.zero_lut,
                ext_rt.zero_rotation,
                ext_rt.scale_component_packed,
                ext_rt.ones,
            )
            for tensor in ext_constants:
                assert tensor.data_ptr() in allocated_ptrs
                assert tensor.device == device
            immutable_constants.extend(ext_constants)
            assert ext_rt.w13_expert_base_upload.data_ptr() not in allocated_ptrs
            assert ext_rt.w2_expert_base.data_ptr() not in allocated_ptrs
            assert (
                ext_rt.w13_expert_base.untyped_storage().data_ptr()
                == ext_rt.w13_expert_base_upload.untyped_storage().data_ptr()
            )

    if transient_pool is not None and persistent_pool is not None:
        torch.cuda.synchronize(device)
        snapshot = torch.cuda.memory_snapshot(include_traces=False)
        transient_ranges = [
            (seg["address"], seg["address"] + seg["total_size"])
            for seg in snapshot
            if seg["device"] == device.index
            and tuple(seg["segment_pool_id"]) == tuple(transient_pool.id)
        ]
        persistent_ranges = [
            (seg["address"], seg["address"] + seg["total_size"])
            for seg in snapshot
            if seg["device"] == device.index
            and tuple(seg["segment_pool_id"]) == tuple(persistent_pool.id)
        ]
        for tensor in immutable_constants:
            ptr = tensor.data_ptr()
            assert any(lo <= ptr < hi for lo, hi in persistent_ranges)
            assert not any(lo <= ptr < hi for lo, hi in transient_ranges)
        del uniform_rt, per_expert_rt, ext_rt, ext_pool, transient_pool
        torch.cuda.empty_cache()


def test_b12x_paged_attention_materialize_and_resources_exit_transient_pool_cleanly(
    monkeypatch,
):
    """b12x/attention/paged Plan._materialize() and materialize_paged_resources() leave zero active transient blocks."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from dataclasses import fields
    from types import SimpleNamespace

    from b12x._lib import device_constants
    from b12x.attention.paged import _forward as paged_forward
    from b12x.attention.paged import _preparation as paged_prep
    from b12x.attention.paged._scratch import B12XPagedAttentionScratchCaps
    from b12x.attention.varlen import _preparation as varlen_prep
    from b12x.preparation import detect_device
    from b12x.preparation.types import _plan_scope

    device = torch.device("cuda", 0)
    detected = detect_device(device)

    persistent_pool = torch.cuda.MemPool()
    transient_pool = torch.cuda.MemPool()
    allocated_ptrs: set[int] = set()
    allocated_tensors: list[torch.Tensor] = []

    def persistent_alloc(shape, *, dtype, device, _pool=persistent_pool):
        with torch.cuda.use_mem_pool(_pool, device=device):
            t = torch.empty(shape, dtype=dtype, device=device)
        allocated_ptrs.add(t.data_ptr())
        allocated_tensors.append(t)
        return t

    monkeypatch.setattr(paged_prep, "compile_paged", lambda *a, **k: {})
    monkeypatch.setattr(paged_prep, "load_programs", lambda p: p)

    if torch.cuda.get_device_capability(device)[0] < 9:
        # Pre-Hopper GPUs have no TMA encoder. Supply only the opaque host
        # words. Keep the descriptor, pointer and pool allocations real.
        monkeypatch.setattr(
            paged_forward.cuda,
            "cuTensorMapEncodeTiled",
            lambda *_: (
                paged_forward.cuda.CUresult.CUDA_SUCCESS,
                SimpleNamespace(opaque=range(16)),
            ),
        )

    # Caller-owned operands live outside the transient pool.
    num_pages, page_size, q_heads, kv_heads, head_dim = 8, 64, 16, 1, 128
    max_batch, max_pages = 2, 4
    k_cache = torch.zeros(
        (num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    v_cache = torch.zeros(
        (num_pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    sink_bf16 = torch.zeros((q_heads,), dtype=torch.bfloat16, device=device)

    retained_tensors: list[torch.Tensor] = []
    states: list[object] = []
    resources_list: list[object] = []

    with device_constants.persistent_constant_allocator(persistent_alloc):
        with torch.cuda.use_mem_pool(transient_pool, device=device):
            for mode, max_total_q, msa_block_sparse in (
                ("decode", max_batch, False),
                ("decode", max_batch, True),
                ("extend", 8, False),
                ("verify", 4, False),
            ):
                q = torch.empty(
                    (max_total_q, q_heads, head_dim),
                    dtype=torch.bfloat16,
                    device="cpu",
                )
                out = torch.empty_like(q)
                pt = torch.empty(
                    (max_batch, max_pages), dtype=torch.int32, device="cpu"
                )
                cl = torch.empty((max_batch,), dtype=torch.int32, device="cpu")
                cu = torch.empty((max_batch + 1,), dtype=torch.int32, device="cpu")
                caps = B12XPagedAttentionScratchCaps(
                    device=device,
                    mode=mode,
                    dtype=torch.bfloat16,
                    kv_dtype=torch.bfloat16,
                    num_q_heads=q_heads,
                    num_kv_heads=kv_heads,
                    head_dim_qk=head_dim,
                    head_dim_vo=head_dim,
                    page_size=page_size,
                    max_total_q=max_total_q,
                    max_batch=max_batch,
                    max_page_table_width=max_pages,
                    max_work_items=64,
                    max_partial_rows=64,
                    num_cache_pages=num_pages,
                    use_cuda_graph=True,
                    msa_block_sparse=msa_block_sparse,
                )
                inv = paged_prep.invocation_from_tensors(
                    caps,
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    output=out,
                    page_table=pt,
                    cache_seqlens=cl,
                    cu_seqlens_q=cu,
                )
                p = paged_prep.plan(caps, invocation=inv)
                cfg = p.contract.default_config(p.query, detected.identity)
                with _plan_scope(p):
                    state = p._materialize(SimpleNamespace(config=cfg), detected)
                states.append(state)
                owner = state.scratch_plan
                if mode == "decode":
                    assert owner._decode_graph_chunk_pages_lut is not None
                for t in (
                    owner._plan_q,
                    owner._plan_output,
                    owner._plan_k_cache,
                    owner._plan_v_cache,
                    owner._decode_graph_chunk_pages_lut,
                ):
                    if t is not None:
                        assert t.data_ptr() in allocated_ptrs
                        retained_tensors.append(t)
                assert owner._plan_metadata_cache is not None
                for f in fields(owner._plan_metadata_cache):
                    val = getattr(owner._plan_metadata_cache, f.name)
                    if isinstance(val, torch.Tensor):
                        assert val.data_ptr() in allocated_ptrs
                        retained_tensors.append(val)

            # Varlen attention sink conversion storage also routes via device_constants.
            varlen_sink = varlen_prep._sink_storage(
                {
                    "has_attention_sink_bias": True,
                    "sink_requires_copy": True,
                    "q_shape": (max_batch, q_heads, head_dim),
                },
                detected,
            )
            assert varlen_sink is not None
            assert varlen_sink.data_ptr() in allocated_ptrs
            retained_tensors.append(varlen_sink)

            # Materialize durable resources (dummy ptrs, sink conversion, and raw TMA descriptors).
            sample_plan = states[0].scratch_plan._plan
            res_dummy = paged_forward.materialize_paged_resources(
                k_cache=k_cache,
                v_cache=v_cache,
                plan=sample_plan,
                launchers=paged_forward._PagedLaunchers(controls={}),
                attention_sink_bias=None,
            )
            res_sink = paged_forward.materialize_paged_resources(
                k_cache=k_cache,
                v_cache=v_cache,
                plan=sample_plan,
                launchers=paged_forward._PagedLaunchers(controls={}),
                attention_sink_bias=sink_bf16,
            )
            res_tma = paged_forward.materialize_paged_resources(
                k_cache=k_cache,
                v_cache=v_cache,
                plan=sample_plan,
                launchers=paged_forward._PagedLaunchers(
                    controls={},
                    forward_kernel=SimpleNamespace(
                        use_paged_kv_tma_raw_desc_issue=True,
                        use_paged_kv_tma_fp8_raw_issue=False,
                        kv_tma_plane_head_dim=64,
                        stage_tile_rows=64,
                    )
                ),
            )
            for res in (res_dummy, res_sink, res_tma):
                resources_list.append(res)
                for t in res["plane_tma_descs"]:
                    if t is not None:
                        assert t.data_ptr() in allocated_ptrs
                        retained_tensors.append(t)
                for t in res["optional_buffers"].values():
                    if t.numel() > 0:
                        assert t.data_ptr() in allocated_ptrs
                    retained_tensors.append(t)

    torch.cuda.synchronize(device)
    snapshot = torch.cuda.memory_snapshot(include_traces=False)
    active_transient = [
        blk
        for seg in snapshot
        if seg["device"] == device.index
        and tuple(seg["segment_pool_id"]) == tuple(transient_pool.id)
        for blk in seg["blocks"]
        if blk["state"] != "inactive"
    ]
    assert active_transient == [], (
        f"b12x/attention/paged pinned transient MemPool blocks: {active_transient}"
    )
    persistent_ranges = [
        (seg["address"], seg["address"] + seg["total_size"])
        for seg in snapshot
        if seg["device"] == device.index
        and tuple(seg["segment_pool_id"]) == tuple(persistent_pool.id)
    ]
    for t in retained_tensors:
        if t.numel() > 0:
            ptr = t.data_ptr()
            assert any(lo <= ptr < hi for lo, hi in persistent_ranges)
    del states, resources_list, retained_tensors, transient_pool
    torch.cuda.empty_cache()
