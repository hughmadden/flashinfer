"""CPU-only contract, hardening, AST-lint, and live DSL tests for Pico Wave 2.

Covers:
1. Item 3 Path B: grouped MXFP4 ``wo_a`` TC-GEMV, WO projection MXFP4 contracts,
   strict ``((12, 0), (12, 1))`` gating, hardened runner/stream validation, and
   prepared WO A16 forwarding/scratch layout.
2. Item 5b: optional fused RMSNorm prologue on MXFP4 A16 TC-GEMV, strict
   ``((12, 0), (12, 1))`` gating, hardened runner/stream validation, custom-op
   schemas/fake execution, and blockscaled prep/linear validation.
3. Static AST invariants (zero dynamic early exits, PDL/DSMEM lint scans) and
   live CUTLASS DSL 4.8.1 ``sm_121a`` ``cute.compile`` coverage (no GPU needed).
"""

from __future__ import annotations

import ast
import contextlib
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture(autouse=True)
def _isolate_wave2_caches():
    def clear():
        from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
        from b12x.gemm.blockscaled import _preparation as bs_prep
        from b12x.gemm.wo_projection import _preparation as wo_prep
        from b12x.gemm.wo_projection import _tc_gemv as wo_tc

        wo_tc.compile_grouped_woa_tc_gemv.cache_clear()
        wo_tc._compile_grouped_woa_tc_gemv_cached.cache_clear()
        wo_tc._compile_grouped_woa_mxfp4_tc_gemv_cached.cache_clear()
        nv_tc.compile_nvfp4_tc_gemv.cache_clear()
        nv_tc._compile_nvfp4_tc_gemv_cached.cache_clear()
        nv_tc._compile_mxfp4_tc_gemv_rmsnorm_cached.cache_clear()
        wo_prep.compile_a16_wo_a.cache_clear()
        wo_prep.compile_a16_wo_b.cache_clear()
        bs_prep.compile_packed.cache_clear()

    clear()
    yield
    clear()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _scan_source_lints(source: str, filename: str):
    from tests.experimental.b12x.lint.test_cluster_dsmem_sync import (
        scan_source_for_cluster_dsmem_sync_violations,
    )
    from tests.experimental.b12x.lint.test_pdl_wait import (
        scan_source_for_pdl_wait_violations,
    )

    pdl_checked, pdl_errs = scan_source_for_pdl_wait_violations(
        source, filename=filename
    )
    clustered, dsmem, cluster_errs = scan_source_for_cluster_dsmem_sync_violations(
        source, filename=filename
    )
    return pdl_checked, pdl_errs, clustered, dsmem, cluster_errs


def _record_compile(monkeypatch, module):
    records: list = []

    def fake_compile(fn, *args, compile_spec=None, **kwargs):
        records.append((fn, args, compile_spec, kwargs))
        return "fake-prog"

    monkeypatch.setattr(module, "b12x_compile", fake_compile)
    if hasattr(module, "current_cuda_stream"):
        monkeypatch.setattr(module, "current_cuda_stream", lambda: 0)
    if hasattr(module, "cuda_stream_from_int_or_current"):
        monkeypatch.setattr(
            module, "cuda_stream_from_int_or_current", lambda stream: stream
        )
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
    return records


def _build_fake_cuda_tensor_classes():
    class _FakeCudaTensor(torch.Tensor):
        _reported_device = torch.device("cuda", 0)

        @property
        def device(self) -> torch.device:
            return type(self)._reported_device

        @property
        def is_cuda(self) -> bool:
            return True

    class _Cuda0Tensor(_FakeCudaTensor):
        _reported_device = torch.device("cuda", 0)

    class _Cuda1Tensor(_FakeCudaTensor):
        _reported_device = torch.device("cuda", 1)

    return _Cuda0Tensor, _Cuda1Tensor


_FAKE_CUDA0_TENSOR, _FAKE_CUDA1_TENSOR = _build_fake_cuda_tensor_classes()


def _as_cuda_tensor(tensor: torch.Tensor, device_index: int = 0) -> torch.Tensor:
    cls = _FAKE_CUDA0_TENSOR if device_index == 0 else _FAKE_CUDA1_TENSOR
    return torch.Tensor._make_subclass(cls, tensor)


def _build_misaligned_fake_cuda_classes():
    class _MisalignedFakeCudaTensor(torch.Tensor):
        _reported_device = torch.device("cuda", 0)

        @property
        def device(self) -> torch.device:
            return type(self)._reported_device

        @property
        def is_cuda(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return super().data_ptr() + 1

    class _MisalignedCuda0Tensor(_MisalignedFakeCudaTensor):
        _reported_device = torch.device("cuda", 0)

    class _MisalignedCuda1Tensor(_MisalignedFakeCudaTensor):
        _reported_device = torch.device("cuda", 1)

    return _MisalignedCuda0Tensor, _MisalignedCuda1Tensor


_MISALIGNED_CUDA0_TENSOR, _MISALIGNED_CUDA1_TENSOR = (
    _build_misaligned_fake_cuda_classes()
)


def _as_misaligned_cuda_tensor(
    tensor: torch.Tensor, device_index: int = 0
) -> torch.Tensor:
    cls = _MISALIGNED_CUDA0_TENSOR if device_index == 0 else _MISALIGNED_CUDA1_TENSOR
    return torch.Tensor._make_subclass(cls, tensor)


def _align_up(value: int, alignment: int = 256) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _dtype_nbytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    return math.prod(shape) * torch.empty((), dtype=dtype).element_size()


def _make_overlap_views(*specs):
    """Build CPU-backed fake-CUDA views that all start at byte offset 0."""
    specs = list(specs)
    total = max(_dtype_nbytes(shape, dtype) for shape, dtype in specs)
    buffer = torch.zeros(total, dtype=torch.uint8)
    views = []
    for shape, dtype in specs:
        nbytes = _dtype_nbytes(shape, dtype)
        view = buffer[:nbytes].view(dtype).view(shape)
        views.append(_as_cuda_tensor(view))
    return buffer, views


def _install_runner_spies(monkeypatch, module):
    spies = {
        "make_ptr": [],
        "run": [],
        "zero": [],
        "converted": [],
        "device_contexts": [],
        "require": [],
    }
    original_make_ptr = module.make_ptr

    def spy_make_ptr(*args, **kwargs):
        spies["make_ptr"].append((args, kwargs))
        return original_make_ptr(*args, **kwargs)

    monkeypatch.setattr(module, "make_ptr", spy_make_ptr)
    monkeypatch.setattr(
        module,
        "run_compiled",
        lambda prog, args: spies["run"].append((prog, args)),
    )
    monkeypatch.setattr(
        module,
        "zero_u32_async",
        lambda *args, **kwargs: spies["zero"].append((args, kwargs)),
    )

    def spy_convert(stream_int):
        spies["converted"].append(stream_int)
        return stream_int if stream_int is not None else 0

    monkeypatch.setattr(module, "cuda_stream_from_int_or_current", spy_convert)

    @contextlib.contextmanager
    def fake_cuda_device(ordinal):
        spies["device_contexts"].append(int(ordinal))
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(
        module,
        "require_min_compute_sms",
        lambda *args, **kwargs: spies["require"].append((args, kwargs)),
    )
    return spies


def _clear_runner_spies(spies) -> None:
    for value in spies.values():
        if isinstance(value, list):
            value.clear()


def _exercise_stream_locality_matrix(*, mod, monkeypatch, invoke, spies) -> None:
    import cuda.bindings.driver as cu

    cuda_initialized = [True]
    monkeypatch.setattr(
        torch.cuda, "is_initialized", lambda: cuda_initialized[0]
    )
    query_calls: list[int] = []

    def set_query(result):
        def fake_query(handle):
            query_calls.append(int(handle))
            return result

        monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", fake_query)

    success_0 = (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(0))
    foreign_1 = (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(1))
    error_result = (cu.CUresult.CUDA_ERROR_INVALID_HANDLE, cu.CUdevice(0))

    def clear_spies():
        _clear_runner_spies(spies)
        query_calls.clear()

    def assert_rejected(stream, match):
        clear_spies()
        with pytest.raises(ValueError, match=match):
            invoke(stream)
        assert spies["make_ptr"] == []
        assert spies["zero"] == []
        assert spies["run"] == []
        assert spies["converted"] == []
        assert spies["device_contexts"] == []
        assert spies["require"] == []
        return list(query_calls)

    def assert_accepted(stream, *, expected_stream_int):
        clear_spies()
        invoke(stream)
        assert spies["make_ptr"], "accepted stream must reach pointer setup"
        assert len(spies["run"]) == 1
        assert spies["zero"] == []
        assert spies["converted"] == [expected_stream_int]
        assert spies["device_contexts"] == [0]
        assert spies["require"] == []
        return list(query_calls)

    valid_stream = MagicMock(spec=torch.cuda.Stream)
    valid_stream.device = torch.device("cuda", 0)
    valid_stream.cuda_stream = 0x1000

    zero_handle_stream = MagicMock(spec=torch.cuda.Stream)
    zero_handle_stream.device = torch.device("cuda", 0)
    zero_handle_stream.cuda_stream = 0

    foreign_stream = MagicMock(spec=torch.cuda.Stream)
    foreign_stream.device = torch.device("cuda", 1)
    foreign_stream.cuda_stream = 0x1000

    foreign_zero_stream = MagicMock(spec=torch.cuda.Stream)
    foreign_zero_stream.device = torch.device("cuda", 1)
    foreign_zero_stream.cuda_stream = 0

    missing_device_stream = MagicMock(spec=torch.cuda.Stream)
    missing_device_stream.device = None
    missing_device_stream.cuda_stream = 0x1000

    spoofed_external = MagicMock(spec=torch.cuda.ExternalStream)
    spoofed_external.device = torch.device("cuda", 0)
    spoofed_external.cuda_stream = 0x1000

    stream_only_wrapper = SimpleNamespace(cuda_stream=0x1234)
    spoofed_wrapper = SimpleNamespace(
        device=torch.device("cuda", 0), cuda_stream=0x1234
    )
    wrong_device_wrapper = SimpleNamespace(
        device=torch.device("cuda", 1), cuda_stream=0x1234
    )

    # None and zero accepted without initialization or driver queries.
    cuda_initialized[0] = False
    set_query(success_0)
    assert assert_accepted(None, expected_stream_int=None) == []
    assert assert_accepted(0, expected_stream_int=0) == []
    assert assert_accepted(cu.CUstream(0), expected_stream_int=0) == []
    assert assert_accepted(zero_handle_stream, expected_stream_int=0) == []

    # Valid Stream/raw/wrapper handles require CUDA init + driver confirmation.
    assert assert_rejected(valid_stream, "CUDA is not initialized") == []
    assert assert_rejected(stream_only_wrapper, "CUDA is not initialized") == []
    assert assert_rejected(0x2000, "CUDA is not initialized") == []
    assert assert_rejected(cu.CUstream(0x2000), "CUDA is not initialized") == []

    cuda_initialized[0] = True
    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
    assert (
        assert_rejected(valid_stream, "cuStreamGetDevice is unavailable") == []
    )
    assert (
        assert_rejected(stream_only_wrapper, "cuStreamGetDevice is unavailable")
        == []
    )
    assert assert_rejected(0x2000, "cuStreamGetDevice is unavailable") == []

    set_query(error_result)
    assert (
        assert_rejected(
            valid_stream, "cuStreamGetDevice returned"
        )
        == [0x1000]
    )
    assert (
        assert_rejected(stream_only_wrapper, "cuStreamGetDevice returned")
        == [0x1234]
    )
    assert (
        assert_rejected(0x2000, "cuStreamGetDevice returned") == [0x2000]
    )
    assert (
        assert_rejected(cu.CUstream(0x2000), "cuStreamGetDevice returned")
        == [0x2000]
    )

    set_query(foreign_1)
    assert (
        assert_rejected(
            valid_stream, "stream must reside on cuda:0, got cuda:1"
        )
        == [0x1000]
    )
    assert (
        assert_rejected(
            spoofed_external, "stream must reside on cuda:0, got cuda:1"
        )
        == [0x1000]
    )
    assert (
        assert_rejected(
            stream_only_wrapper, "stream must reside on cuda:0, got cuda:1"
        )
        == [0x1234]
    )
    assert (
        assert_rejected(
            spoofed_wrapper, "stream must reside on cuda:0, got cuda:1"
        )
        == [0x1234]
    )
    assert (
        assert_rejected(
            wrong_device_wrapper, "stream must reside on cuda:0, got cuda:1"
        )
        == []
    )
    assert (
        assert_rejected(0x2000, "stream must reside on cuda:0, got cuda:1")
        == [0x2000]
    )
    assert (
        assert_rejected(
            cu.CUstream(0x2000), "stream must reside on cuda:0, got cuda:1"
        )
        == [0x2000]
    )

    # Wrong-device Stream metadata fails before any driver query.
    assert (
        assert_rejected(
            foreign_stream, "stream must reside on cuda:0, got cuda:1"
        )
        == []
    )
    assert (
        assert_rejected(
            foreign_zero_stream, "stream must reside on cuda:0, got cuda:1"
        )
        == []
    )
    assert (
        assert_rejected(
            missing_device_stream,
            "stream must expose a CUDA device matching cuda:0",
        )
        == []
    )
    assert (
        assert_rejected(
            SimpleNamespace(device=object(), cuda_stream=0x5678),
            "stream has invalid device metadata",
        )
        == []
    )

    # Accepted non-zero handles; driver confirms locality.
    set_query(success_0)
    assert assert_accepted(valid_stream, expected_stream_int=0x1000) == [0x1000]
    assert assert_accepted(spoofed_external, expected_stream_int=0x1000) == [
        0x1000
    ]
    assert assert_accepted(stream_only_wrapper, expected_stream_int=0x1234) == [
        0x1234
    ]
    assert assert_accepted(spoofed_wrapper, expected_stream_int=0x1234) == [
        0x1234
    ]
    assert assert_accepted(0x2000, expected_stream_int=0x2000) == [0x2000]
    assert assert_accepted(cu.CUstream(0x2000), expected_stream_int=0x2000) == [
        0x2000
    ]

    # Invalid handles and arbitrary objects fail closed.
    cuda_initialized[0] = True
    set_query(success_0)
    assert assert_rejected(-1, "invalid CUDA stream handle -1") == []
    for bool_stream in (True, False):
        assert (
            assert_rejected(
                bool_stream,
                "stream must be None, a torch.cuda.Stream, CUstream, or non-negative int",
            )
            == []
        )
    assert assert_rejected("cuda:0", "unsupported stream object") == []
    assert assert_rejected(object(), "unsupported stream object") == []
    assert (
        assert_rejected(
            SimpleNamespace(device=torch.device("cuda", 0)),
            "unsupported stream object",
        )
        == []
    )
    assert (
        assert_rejected(
            SimpleNamespace(cuda_stream=True),
            "invalid cuda_stream=True",
        )
        == []
    )
    assert (
        assert_rejected(
            SimpleNamespace(cuda_stream=-1),
            "invalid CUDA stream handle -1",
        )
        == []
    )
    assert (
        assert_rejected(
            SimpleNamespace(cuda_stream=object()),
            "invalid cuda_stream=",
        )
        == []
    )


def _mxfp4_scale_total(groups: int, rank: int, k: int) -> int:
    k_blocks4 = ((int(k) // 32) + 3) // 4
    rt = (int(rank) + 127) // 128
    return int(groups) * rt * k_blocks4 * 512


def _mxfp4_scales(groups: int, rank: int, k: int, *, layout: str = "flat"):
    total = _mxfp4_scale_total(groups, rank, k)
    if layout == "flat":
        return torch.zeros(total, dtype=torch.uint8)
    k_blocks4 = ((int(k) // 32) + 3) // 4
    rt = (int(rank) + 127) // 128
    base = torch.zeros(
        (groups, rt, k_blocks4, 32, 4, 4), dtype=torch.uint8
    )
    return base.permute(3, 4, 1, 5, 2, 0)


def _mxfp4_w_values(groups: int, rank: int, group_width: int, *, layout: str):
    packed_k = int(group_width) // 2
    base = torch.zeros((groups, rank, packed_k), dtype=torch.uint8)
    if layout == "grouped":
        return base
    if layout == "dense":
        return base.permute(1, 2, 0)
    raise AssertionError(layout)


def _wo_mxfp4_runner(
    monkeypatch,
    *,
    fuse_inv_rope: bool,
    split_k: int = 1,
    use_dsmem: bool = False,
    groups: int = 2,
    rank: int = 64,
    group_width: int = 512,
    max_rows: int = 8,
    warps: int = 4,
    head_dim: int = 64,
    nope_dim: int = 48,
    rope_dim: int = 16,
    positions_dtype: str = "int64",
    use_pdl: bool = False,
):
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    records = _record_compile(monkeypatch, wo_tc)
    monkeypatch.setattr(wo_tc, "_device_supports_wo_mxfp4", lambda _ord: True)
    monkeypatch.setattr(
        wo_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_k: True
    )
    monkeypatch.setattr(
        wo_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_k: True
    )
    runner = wo_tc.compile_grouped_woa_tc_gemv(
        0,
        groups,
        rank,
        group_width,
        max_rows,
        split_k,
        warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
        recipe="mxfp4",
    )
    assert len(records) == 1
    return runner, records[0]


def _mxfp4_rmsnorm_runner(
    monkeypatch,
    *,
    n: int = 512,
    in_features: int = 512,
    padded_k: int = 512,
    max_rows: int = 8,
    split_k: int = 1,
    warps: int = 4,
    n_per_cta: int = 16,
    use_pdl: bool = False,
    use_dsmem: bool = False,
    rmsnorm_weight_dtype: str = "bfloat16",
):
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    records = _record_compile(monkeypatch, nv_tc)
    monkeypatch.setattr(
        nv_tc, "_device_supports_mxfp4_rmsnorm", lambda _ord: True
    )
    monkeypatch.setattr(
        nv_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_k: True
    )
    monkeypatch.setattr(
        nv_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_k: True
    )
    runner = nv_tc.compile_nvfp4_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
        recipe="mxfp4",
        rmsnorm_weight_dtype=rmsnorm_weight_dtype,
    )
    assert len(records) == 1
    return runner, records[0]


def _make_mxfp4_linear_weight(
    *, in_features: int = 1280, out_features: int = 3072, padded_in_features=None
):
    from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight

    padded = (
        int(padded_in_features)
        if padded_in_features is not None
        else int(in_features)
    )
    return MXFP4LinearWeight(
        values=torch.zeros(
            (out_features, padded // 2), dtype=torch.uint8
        ),
        scale_mma=torch.zeros((1,), dtype=torch.uint8),
        in_features=int(in_features),
        out_features=int(out_features),
    )


# ---------------------------------------------------------------------------
# Part 1 — Item 3 Path B: Grouped MXFP4 WO-A & WO projection MXFP4 contracts
# ---------------------------------------------------------------------------


def test_wo_mxfp4_compile_key_abi_isolation_and_exports(monkeypatch) -> None:
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    from b12x._lib.compiler import KernelCompileSpec
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    records = _record_compile(monkeypatch, wo_tc)
    monkeypatch.setattr(wo_tc, "target_is_pre_hopper", lambda: False)
    monkeypatch.setattr(wo_tc, "_device_supports_wo_mxfp4", lambda _ord: True)

    src = Path(wo_tc.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    kernel_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "GroupedWoaTCGemvKernel"
    )
    methods = {
        node.name: node
        for node in kernel_cls.body
        if isinstance(node, ast.FunctionDef)
    }
    call_args = [arg.arg for arg in methods["__call__"].args.args[1:]]
    assert len(call_args) == 13
    assert call_args == [
        "x",
        "positions",
        "cos_sin",
        "w_u8",
        "s_u8",
        "out",
        "scratch",
        "flags",
        "rows",
        "x_row_bytes",
        "x_group_bytes",
        "cos_sin_stride",
        "stream",
    ]

    groups, rank, group_width, max_rows = 2, 1024, 4096, 8
    split_k, warps, head_dim, nope_dim, rope_dim = 1, 8, 512, 448, 64

    launcher_mxfp8 = wo_tc.compile_grouped_woa_tc_gemv(
        0,
        groups,
        rank,
        group_width,
        max_rows,
        split_k,
        warps,
        fuse_inv_rope=True,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype="int64",
        use_pdl=False,
        use_dsmem=False,
        recipe="mxfp8",
    )
    assert callable(launcher_mxfp8)
    assert len(records) == 1
    fn, args, spec, _ = records[0]
    assert type(fn) is wo_tc.GroupedWoaTCGemvKernel
    assert fn.recipe == "mxfp8"
    assert fn.is_mxfp4 is False
    assert fn.use_pdl is False and fn.use_dsmem is False
    assert len(args) == 13
    assert args[0].dtype is BFloat16
    assert args[1].dtype is Int64 and args[1]._assumed_align == 8
    assert args[2].dtype is Float32 and args[2]._assumed_align == 16
    # MXFP8 pipelined 256-bit pair loads use 32-byte weight alignment.
    assert args[3].dtype is Uint8 and args[3]._assumed_align == 32
    assert args[4].dtype is Uint8 and args[4]._assumed_align == 16
    assert args[5].dtype is BFloat16 and args[5]._assumed_align == 16
    assert args[6].dtype is Float32 and args[6]._assumed_align == 16
    assert args[7].dtype is Uint32 and args[7]._assumed_align == 4
    assert isinstance(args[8], Int32) and int(args[8]) == 1
    assert isinstance(args[9], Int64)
    assert isinstance(args[10], Int64)
    assert isinstance(args[11], Int64)
    max_m_tiles = (max_rows + 7) // 8
    eff_warps = wo_tc.effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    assert eff_warps == 8
    mxfp8_key = (
        groups,
        rank,
        group_width,
        max_m_tiles,
        split_k,
        eff_warps,
        True,
        head_dim,
        nope_dim,
        rope_dim,
        "int64",
        False,
        False,
    )
    assert len(mxfp8_key) == 13
    assert spec == KernelCompileSpec.from_key(
        "gemm.wo_projection.grouped_woa_tc_gemv", 16, mxfp8_key
    )
    assert spec.kernel_id == "gemm.wo_projection.grouped_woa_tc_gemv"
    assert spec.version == 16

    records.clear()
    wo_tc._compile_grouped_woa_tc_gemv_cached.cache_clear()
    wo_tc._compile_grouped_woa_mxfp4_tc_gemv_cached.cache_clear()
    launcher_mxfp4 = wo_tc.compile_grouped_woa_tc_gemv(
        0,
        groups,
        rank,
        group_width,
        max_rows,
        split_k,
        warps,
        fuse_inv_rope=True,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype="int64",
        use_pdl=False,
        use_dsmem=False,
        recipe="mxfp4",
    )
    assert callable(launcher_mxfp4)
    assert launcher_mxfp4 is not launcher_mxfp8
    assert len(records) == 1
    fn4, args4, spec4, _ = records[0]
    assert type(fn4) is wo_tc.GroupedWoaTCGemvKernel
    assert fn4.recipe == "mxfp4"
    assert fn4.is_mxfp4 is True
    assert len(args4) == 13
    assert spec4 == KernelCompileSpec.from_key(
        "gemm.wo_projection.grouped_woa_mxfp4_tc_gemv", 1, mxfp8_key
    )
    assert spec4.kernel_id == "gemm.wo_projection.grouped_woa_mxfp4_tc_gemv"
    assert spec4.version == 1
    assert spec4 != spec
    assert args4[3].dtype is Uint8 and args4[3]._assumed_align == 16

    # Invalid recipe is rejected before compilation.
    records.clear()
    with pytest.raises(ValueError, match="recipe"):
        wo_tc.compile_grouped_woa_tc_gemv(
            0, groups, rank, group_width, max_rows, 1, warps, recipe="mxfp8x"
        )
    assert records == []

    import b12x.gemm.wo_projection as wo_projection

    assert wo_projection.WO_PROJECTION_SUPPORTS_MXFP4 is True
    assert wo_projection.WO_MXFP4_SUPPORTED_CAPABILITIES == ((12, 0), (12, 1))
    assert callable(wo_projection.is_mxfp4_supported)
    assert callable(wo_projection.compile_grouped_woa_tc_gemv)
    assert "WO_PROJECTION_SUPPORTS_MXFP4" in wo_projection.__all__
    assert "WO_MXFP4_SUPPORTED_CAPABILITIES" in wo_projection.__all__
    assert "is_mxfp4_supported" in wo_projection.__all__
    assert "compile_grouped_woa_tc_gemv" in wo_projection.__all__


def test_wo_mxfp4_support_gate_capabilities(monkeypatch) -> None:
    from b12x._lib import sm80_pipeline
    from b12x.gemm.wo_projection import api as wo_api

    supported = [(12, 0), (12, 1)]
    rejected = [(8, 9), (9, 0), (10, 0), (12, 2), (13, 0)]
    current = {"cap": (12, 1), "default": True, "arch": (12, 1)}

    monkeypatch.setattr(
        sm80_pipeline, "target_arch_major_minor", lambda: current["arch"]
    )
    monkeypatch.setattr(
        wo_api,
        "default_is_supported",
        lambda device, *, requires=(), allow_sm89=False: current["default"]
        and getattr(device, "type", None) == "cuda",
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _device=None: current["cap"],
    )

    for cap in supported:
        current["cap"] = cap
        current["arch"] = cap
        current["default"] = True
        assert wo_api.is_mxfp4_supported(0) is True
        assert wo_api.is_mxfp4_supported("cuda:0") is True
        assert wo_api.is_mxfp4_supported(torch.device("cuda", 0)) is True

    for cap in rejected:
        # Explicit device capability fails closed even on a supported target arch.
        current["arch"] = (12, 1)
        current["cap"] = cap
        assert wo_api.is_mxfp4_supported(0) is False
        assert wo_api.is_mxfp4_supported(torch.device("cuda", 0)) is False
        # Device-less target architecture check also fails closed.
        current["arch"] = cap
        current["cap"] = (12, 1)
        assert wo_api.is_mxfp4_supported(0) is False
        assert wo_api.is_mxfp4_supported(torch.device("cuda", 0)) is False

    current["cap"] = (12, 1)
    current["arch"] = (12, 1)
    assert wo_api.is_mxfp4_supported("cpu") is False
    assert wo_api.is_mxfp4_supported(torch.device("cpu")) is False

    current["default"] = False
    assert wo_api.is_mxfp4_supported(0) is False
    current["default"] = True

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _device=None: (_ for _ in ()).throw(RuntimeError("no device")),
    )
    assert wo_api.is_mxfp4_supported(0) is False


def _wo_dspark_query(max_tokens: int = 8, **overrides):
    from b12x.gemm.wo_projection._tuning import WoProjectionQuery

    kwargs = dict(
        dtype="bfloat16",
        recipe="mxfp4",
        max_tokens=max_tokens,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        cos_sin_dtype="float32",
    )
    kwargs.update(overrides)
    return WoProjectionQuery(**kwargs)


def test_wo_mxfp4_tuning_accepts_dspark_and_device_wrapper() -> None:
    from b12x.gemm.wo_projection import _tuning as wo_tuning
    from b12x.preparation import DeviceIdentity

    assert wo_tuning.TUNING.query_schema_version == 24
    assert "recipe" in wo_tuning.TUNING.query_fields

    valid_config = wo_tuning.WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
        wo_a_tile_n=16,
    )

    for cap in ((12, 0), (12, 1)):
        ident = DeviceIdentity(
            "nvidia", cap, 188 if cap == (12, 0) else 48, "Synthetic SM12x"
        )
        wrapper = SimpleNamespace(identity=ident)
        assert not hasattr(wrapper, "compute_capability")
        assert wo_tuning._device_compute_capability(wrapper) == cap
        assert wo_tuning._device_compute_capability(ident) == cap

        for m in range(1, 33):
            query = _wo_dspark_query(m)
            wo_tuning.TUNING.validate_query(query, ident)
            wo_tuning.TUNING.validate_query(query, wrapper)
            default = wo_tuning.TUNING.default_config(query, ident)
            wrapper_default = wo_tuning.TUNING.default_config(query, wrapper)
            assert default == wrapper_default
            assert default.backend == "a16_tc_gemv"
            assert default.decode_tile_n in (16, 32)
            assert default.wo_a_split_k in (1, 2, 4)
            assert default.wo_b_split_k in (1, 2)
            assert default.wo_a_tile_n == 16
            assert default.wo_a_warps in (4, 8)
            assert default.wo_b_warps in (4, 8)
            wo_tuning.TUNING.validate_config(query, default, ident)
            space = wo_tuning.TUNING.parameters(query, ident)
            assert space is not None
            space_wrapper = wo_tuning.TUNING.parameters(query, wrapper)
            assert space_wrapper is not None
            choices = tuple(wo_tuning.TUNING.choices(query, ident))
            assert choices
            assert default in {cfg for _, cfg in choices}
            for _, cfg in choices:
                assert cfg.backend == "a16_tc_gemv"
                assert cfg.decode_tile_n in (16, 32)
                assert cfg.wo_a_tile_n == 16
                assert cfg.wo_a_split_k in (1, 2, 4)
                assert cfg.wo_b_split_k in (1, 2)
                assert cfg.wo_a_warps in (4, 8)
                assert cfg.wo_b_warps in (4, 8)
                assert cfg.wo_a_mxfp8_tile == ""
                assert cfg.wo_b_mxfp8_tile == ""
                assert cfg.wo_a_mma_tiler_mn is None
                assert cfg.wo_b_mma_tiler_mn is None
                assert cfg.wo_a_tile_k is None
                assert cfg.wo_b_tile_k is None
                assert cfg.wo_a_dsmem in (None, False, True)
                assert cfg.wo_b_dsmem in (None, False, True)
                wo_tuning.TUNING.validate_config(query, cfg, ident)
                space.validate(wo_tuning.TUNING.config_payload(cfg))

        # A representative non-default config must also validate on both caps.
        q = _wo_dspark_query(8)
        wo_tuning.TUNING.validate_config(q, valid_config, ident)
        assert valid_config in {
            cfg for _, cfg in wo_tuning.TUNING.choices(q, ident)
        }

        # Parameter-space predicates reject the wrapper's invalid-cap peers.
        bad_ident = DeviceIdentity(
            "nvidia", (8, 9), 128, "Synthetic SM89"
        )
        bad_wrapper = SimpleNamespace(identity=bad_ident)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_query(q, bad_wrapper)


def test_wo_mxfp4_tuning_rejects_invalid_devices_queries_and_configs(
    monkeypatch,
) -> None:
    from b12x.gemm.wo_projection import _tuning as wo_tuning
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    valid_config = wo_tuning.WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
        wo_a_tile_n=16,
    )
    base = _wo_dspark_query(8)
    wo_tuning.TUNING.validate_config(base, valid_config, sm121)

    for cap in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
        bad_dev = DeviceIdentity("nvidia", cap, 128, "Synthetic Device")
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_query(base, bad_dev)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.default_config(base, bad_dev)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.parameters(base, bad_dev)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_config(base, valid_config, bad_dev)

    current_arch = {"arch": (12, 1)}
    monkeypatch.setattr(
        wo_tuning, "target_arch_major_minor", lambda: current_arch["arch"]
    )
    for bad_arch in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
        current_arch["arch"] = bad_arch
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_query(base, None)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.default_config(base, None)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.parameters(base, None)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_config(base, valid_config, None)
    for good_arch in ((12, 0), (12, 1)):
        current_arch["arch"] = good_arch
        wo_tuning.TUNING.validate_query(base, None)
        wo_tuning.TUNING.default_config(base, None)
        wo_tuning.TUNING.validate_config(base, valid_config, None)

    def assert_query_rejected(query):
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_query(query, sm121)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.default_config(query, sm121)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.parameters(query, sm121)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_config(query, valid_config, sm121)

    def plain(**kw):
        defaults = dict(
            operation="plain",
            heads_per_group=None,
            nope_dim=None,
            rope_dim=None,
            cos_sin_dtype="bfloat16",
        )
        defaults.update(kw)
        max_tokens = defaults.pop("max_tokens", 8)
        return _wo_dspark_query(max_tokens, **defaults)

    assert_query_rejected(plain(max_tokens=33))
    assert_query_rejected(plain(group_width=4128))
    assert_query_rejected(plain(groups=8, rank=1032))
    assert_query_rejected(plain(hidden=5124))
    assert_query_rejected(_wo_dspark_query(8, cos_sin_dtype="bfloat16"))
    assert_query_rejected(
        plain(groups=4, rank=1024, group_width=4096, wo_a_tiled=True)
    )
    assert_query_rejected(
        plain(groups=4, rank=1024, group_width=4096, hidden=4096, wo_b_tiled=True)
    )
    assert_query_rejected(plain(sfb_k_replicated=True))

    # Configuration-level fail-closed checks for MXFP4.
    def reject_config(**overrides):
        fields = dict(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_b_split_k=2,
            wo_a_warps=8,
            wo_b_warps=8,
            wo_a_tile_n=16,
        )
        fields.update(overrides)
        config = wo_tuning.WoProjectionConfig(**fields)
        with pytest.raises(ValueError):
            wo_tuning.TUNING.validate_config(base, config, sm121)

    reject_config(backend="mxfp8")
    reject_config(wo_a_split_k=0)
    reject_config(wo_a_split_k=-1)
    reject_config(wo_b_split_k=0)
    reject_config(wo_b_split_k=-1)
    reject_config(wo_a_tile_n=8)
    reject_config(wo_a_tile_n=32)
    for tile_n in (0, 8, 64, 128):
        reject_config(decode_tile_n=tile_n)


def test_wo_mxfp4_compile_rejects_invalid_devices_and_arguments(
    monkeypatch,
) -> None:
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    records = _record_compile(monkeypatch, wo_tc)
    current = {"sm": 121, "arch": (12, 1)}
    monkeypatch.setattr(wo_tc, "get_sm_version", lambda _ord: current["sm"])
    monkeypatch.setattr(
        wo_tc, "target_arch_major_minor", lambda: current["arch"]
    )
    monkeypatch.setattr(
        wo_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_k: True
    )
    monkeypatch.setattr(
        wo_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_k: True
    )

    base = dict(
        ordinal=0,
        groups=2,
        rank=64,
        group_width=512,
        max_rows=8,
        split_k=1,
        warps=4,
        fuse_inv_rope=False,
        head_dim=64,
        nope_dim=48,
        rope_dim=16,
        positions_dtype="int64",
        use_pdl=False,
        use_dsmem=False,
        recipe="mxfp4",
    )

    def reject(**overrides):
        kwargs = dict(base)
        kwargs.update(overrides)
        records.clear()
        with pytest.raises(ValueError):
            wo_tc.compile_grouped_woa_tc_gemv(**kwargs)
        assert records == []

    for bad_arch in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
        current["sm"] = 121
        current["arch"] = bad_arch
        reject()
    current["arch"] = (12, 1)
    for sm in (89, 90, 100, 122, 130):
        current["sm"] = sm
        reject()
    current["sm"] = 121
    current["arch"] = (12, 1)

    reject(split_k=0)
    reject(split_k=-1)
    reject(n_per_cta=32)
    reject(n_per_cta=8)
    reject(group_width=512 + 32)
    reject(group_width=512, split_k=3)
    reject(positions_dtype="int16")
    reject(positions_dtype="")
    for bad_rope in (
        dict(fuse_inv_rope=True, head_dim=64, nope_dim=40, rope_dim=24),
        dict(fuse_inv_rope=True, head_dim=64, nope_dim=48, rope_dim=0),
        dict(fuse_inv_rope=True, head_dim=64, nope_dim=48, rope_dim=8),
        dict(fuse_inv_rope=True, head_dim=96, nope_dim=64, rope_dim=32),
        dict(fuse_inv_rope=True, head_dim=0, nope_dim=0, rope_dim=0),
    ):
        reject(**bad_rope)


# ---------------------------------------------------------------------------
# WO MXFP4 runner hardening
# ---------------------------------------------------------------------------


def test_wo_mxfp4_runner_valid_layouts_and_strides(monkeypatch) -> None:
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    groups, rank, group_width = 2, 64, 512
    tokens = 4
    head_dim, nope_dim, rope_dim = 64, 48, 16
    plain_runner, _ = _wo_mxfp4_runner(
        monkeypatch,
        fuse_inv_rope=False,
        split_k=1,
        use_dsmem=False,
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_rows=8,
        warps=4,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    rope_runner, _ = _wo_mxfp4_runner(
        monkeypatch,
        fuse_inv_rope=True,
        split_k=1,
        use_dsmem=False,
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_rows=8,
        warps=4,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    spies = _install_runner_spies(monkeypatch, wo_tc)

    tmp_out_cpu = torch.zeros(
        (tokens, groups * rank), dtype=torch.bfloat16
    )
    positions_cpu = torch.arange(tokens, dtype=torch.int64)
    cos_sin_cpu = torch.zeros((4, 64), dtype=torch.float32)

    def check_valid(
        runner,
        *,
        source_cpu,
        w_values_cpu,
        w_scale_cpu,
        positions_cpu,
        cos_sin_cpu,
        expected_cs_stride,
    ):
        _clear_runner_spies(spies)
        source = _as_cuda_tensor(source_cpu)
        w_values = _as_cuda_tensor(w_values_cpu)
        w_scale = _as_cuda_tensor(w_scale_cpu)
        tmp_out = _as_cuda_tensor(tmp_out_cpu)
        positions = (
            _as_cuda_tensor(positions_cpu)
            if positions_cpu is not None
            else None
        )
        cos_sin = (
            _as_cuda_tensor(cos_sin_cpu) if cos_sin_cpu is not None else None
        )
        runner(
            source,
            positions,
            cos_sin,
            w_values,
            w_scale,
            tmp_out,
            None,
            None,
            0,
        )
        assert len(spies["run"]) == 1
        assert spies["zero"] == []
        assert spies["converted"] == [0]
        assert spies["device_contexts"] == [0]
        args = spies["run"][0][1]
        assert len(args) == 13
        assert args[0].dtype is BFloat16 and args[0]._assumed_align == 16
        assert args[1].dtype is Int64 and args[1]._assumed_align == 8
        expected_cs_align = 16 if cos_sin_cpu is not None else 4
        assert args[2].dtype is Float32
        assert args[2]._assumed_align == expected_cs_align
        assert args[3].dtype is Uint8 and args[3]._assumed_align == 16
        assert args[4].dtype is Uint8 and args[4]._assumed_align == 16
        assert args[5].dtype is BFloat16 and args[5]._assumed_align == 16
        assert args[6].dtype is Float32 and args[6]._assumed_align == 4
        assert args[7].dtype is Uint32 and args[7]._assumed_align == 4
        assert isinstance(args[8], Int32) and int(args[8]) == tokens
        assert isinstance(args[9], Int64)
        assert int(args[9]) == int(source.stride(0)) * 2
        if source.shape[1] == groups and source.shape[2] == group_width:
            expected_group_bytes = int(source.stride(1)) * 2
        else:
            expected_group_bytes = group_width * 2
        assert isinstance(args[10], Int64)
        assert int(args[10]) == expected_group_bytes
        assert isinstance(args[11], Int64)
        assert int(args[11]) == expected_cs_stride
        assert args[12] == 0

    # Plain kernel: grouped source, both weight layouts, both scale layouts.
    classic_source = torch.zeros(
        (tokens, groups, group_width), dtype=torch.bfloat16
    )
    for w_layout in ("grouped", "dense"):
        for scale_layout in ("flat", "swizzled"):
            check_valid(
                plain_runner,
                source_cpu=classic_source,
                w_values_cpu=_mxfp4_w_values(
                    groups, rank, group_width, layout=w_layout
                ),
                w_scale_cpu=_mxfp4_scales(
                    groups, rank, group_width, layout=scale_layout
                ),
                positions_cpu=None,
                cos_sin_cpu=None,
                expected_cs_stride=rope_dim,
            )

    # Inverse-RoPE kernel: grouped and [tokens, heads, head_dim] source shapes.
    heads = groups * (group_width // head_dim)
    head_source = torch.zeros(
        (tokens, heads, head_dim), dtype=torch.bfloat16
    )
    for source_cpu in (classic_source, head_source):
        for w_layout in ("grouped", "dense"):
            for scale_layout in ("flat", "swizzled"):
                check_valid(
                    rope_runner,
                    source_cpu=source_cpu,
                    w_values_cpu=_mxfp4_w_values(
                        groups, rank, group_width, layout=w_layout
                    ),
                    w_scale_cpu=_mxfp4_scales(
                        groups, rank, group_width, layout=scale_layout
                    ),
                    positions_cpu=positions_cpu,
                    cos_sin_cpu=cos_sin_cpu,
                    expected_cs_stride=64,
                )


def _wo_plain_params(groups=2, rank=64, group_width=512, tokens=4):
    return dict(
        source=_as_cuda_tensor(
            torch.zeros((tokens, groups, group_width), dtype=torch.bfloat16)
        ),
        positions=None,
        cos_sin=None,
        w_values=_as_cuda_tensor(
            _mxfp4_w_values(groups, rank, group_width, layout="grouped")
        ),
        w_scale_mma=_as_cuda_tensor(
            _mxfp4_scales(groups, rank, group_width, layout="flat")
        ),
        tmp_out=_as_cuda_tensor(
            torch.zeros((tokens, groups * rank), dtype=torch.bfloat16)
        ),
        scratch=None,
        flags=None,
        stream=0,
        linear_scales=False,
    )


def _wo_rope_params(
    groups=2,
    rank=64,
    group_width=512,
    tokens=4,
    head_dim=64,
    nope_dim=48,
    rope_dim=16,
):
    heads = groups * (group_width // head_dim)
    return dict(
        source=_as_cuda_tensor(
            torch.zeros((tokens, heads, head_dim), dtype=torch.bfloat16)
        ),
        positions=_as_cuda_tensor(
            torch.arange(tokens, dtype=torch.int64)
        ),
        cos_sin=_as_cuda_tensor(
            torch.zeros((4, 64), dtype=torch.float32)
        ),
        w_values=_as_cuda_tensor(
            _mxfp4_w_values(groups, rank, group_width, layout="grouped")
        ),
        w_scale_mma=_as_cuda_tensor(
            _mxfp4_scales(groups, rank, group_width, layout="flat")
        ),
        tmp_out=_as_cuda_tensor(
            torch.zeros((tokens, groups * rank), dtype=torch.bfloat16)
        ),
        scratch=None,
        flags=None,
        stream=0,
        linear_scales=False,
    )


def test_wo_mxfp4_runner_rejects_invalid_operands_and_overlaps(
    monkeypatch,
) -> None:
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    groups, rank, group_width = 2, 64, 512
    tokens = 4
    rope_dim = 16
    plain_runner, _ = _wo_mxfp4_runner(
        monkeypatch, fuse_inv_rope=False, split_k=1, use_dsmem=False
    )
    rope_runner, _ = _wo_mxfp4_runner(
        monkeypatch, fuse_inv_rope=True, split_k=1, use_dsmem=False
    )
    split2_runner, _ = _wo_mxfp4_runner(
        monkeypatch, fuse_inv_rope=True, split_k=2, use_dsmem=False
    )
    spies = _install_runner_spies(monkeypatch, wo_tc)

    def invoke(runner, params):
        return runner(
            params["source"],
            params["positions"],
            params["cos_sin"],
            params["w_values"],
            params["w_scale_mma"],
            params["tmp_out"],
            params["scratch"],
            params["flags"],
            params["stream"],
            linear_scales=params["linear_scales"],
        )

    def reject(runner, base, **overrides):
        params = dict(base)
        params.update(overrides)
        _clear_runner_spies(spies)
        with pytest.raises(ValueError):
            invoke(runner, params)
        assert spies["make_ptr"] == []
        assert spies["zero"] == []
        assert spies["run"] == []
        assert spies["converted"] == []
        assert spies["device_contexts"] == []

    plain = _wo_plain_params()
    reject(plain_runner, plain, linear_scales=True)

    # Device / dtype / alignment failures.
    cpu_source = torch.zeros(
        (tokens, groups, group_width), dtype=torch.bfloat16
    )
    reject(plain_runner, plain, source=cpu_source)
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(cpu_source, 1),
    )
    reject(
        plain_runner,
        plain,
        w_values=_mxfp4_w_values(
            groups, rank, group_width, layout="grouped"
        ),
    )
    reject(
        plain_runner,
        plain,
        w_values=_as_cuda_tensor(
            _mxfp4_w_values(groups, rank, group_width, layout="grouped"), 1
        ),
    )
    reject(
        plain_runner,
        plain,
        w_scale_mma=_mxfp4_scales(
            groups, rank, group_width, layout="flat"
        ),
    )
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(
            _mxfp4_scales(groups, rank, group_width, layout="flat"), 1
        ),
    )
    reject(
        plain_runner,
        plain,
        tmp_out=torch.zeros(
            (tokens, groups * rank), dtype=torch.bfloat16
        ),
    )
    reject(
        plain_runner,
        plain,
        tmp_out=_as_cuda_tensor(
            torch.zeros((tokens, groups * rank), dtype=torch.bfloat16), 1
        ),
    )
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(
            torch.zeros((tokens, groups, group_width), dtype=torch.float16)
        ),
    )
    reject(
        plain_runner,
        plain,
        w_values=_as_cuda_tensor(
            torch.zeros(
                (groups, rank, group_width // 2), dtype=torch.int16
            )
        ),
    )
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(
            torch.zeros(_mxfp4_scale_total(groups, rank, group_width), dtype=torch.int8)
        ),
    )
    reject(
        plain_runner,
        plain,
        tmp_out=_as_cuda_tensor(
            torch.zeros((tokens, groups * rank), dtype=torch.float32)
        ),
    )
    reject(
        plain_runner,
        plain,
        source=_as_misaligned_cuda_tensor(
            torch.zeros((tokens, groups, group_width), dtype=torch.bfloat16)
        ),
    )
    reject(
        plain_runner,
        plain,
        tmp_out=_as_misaligned_cuda_tensor(
            torch.zeros((tokens, groups * rank), dtype=torch.bfloat16)
        ),
    )
    wv_unaliased = torch.zeros(
        groups * rank * (group_width // 2) + 4, dtype=torch.uint8
    )
    reject(
        plain_runner,
        plain,
        w_values=_as_cuda_tensor(
            wv_unaliased[1 : 1 + groups * rank * (group_width // 2)].view(
                groups, rank, group_width // 2
            )
        ),
    )
    ws_total = _mxfp4_scale_total(groups, rank, group_width)
    ws_unaliased = torch.zeros(ws_total + 4, dtype=torch.uint8)
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(ws_unaliased[1 : 1 + ws_total]),
    )

    # Source shape/stride validation.
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(
            torch.zeros((tokens, groups * group_width), dtype=torch.bfloat16)
        ),
    )
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(
            torch.zeros((tokens, groups, group_width + 16), dtype=torch.bfloat16)
        ),
    )
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(
            torch.zeros((9, groups, group_width), dtype=torch.bfloat16)
        ),
    )
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(
            torch.zeros((0, groups, group_width), dtype=torch.bfloat16)
        ),
    )
    bad_stride2 = torch.zeros(
        (tokens, groups, group_width, 2), dtype=torch.bfloat16
    )[..., 0]
    reject(plain_runner, plain, source=_as_cuda_tensor(bad_stride2))
    padded_row = torch.zeros(
        (tokens, groups, group_width + 2), dtype=torch.bfloat16
    )[..., :group_width]
    reject(plain_runner, plain, source=_as_cuda_tensor(padded_row))
    padded_group = torch.zeros(
        (1, groups, group_width + 2), dtype=torch.bfloat16
    )[..., :group_width]
    reject(plain_runner, plain, source=_as_cuda_tensor(padded_group))

    # Weight values/scale layout validation.
    reject(
        plain_runner,
        plain,
        w_values=_as_cuda_tensor(
            torch.zeros((rank, group_width // 2), dtype=torch.uint8)
        ),
    )
    reject(
        plain_runner,
        plain,
        w_values=_as_cuda_tensor(
            torch.zeros((rank, group_width // 2, groups), dtype=torch.uint8)
        ),
    )
    reject(
        plain_runner,
        plain,
        w_values=_as_cuda_tensor(
            _mxfp4_w_values(groups, rank, group_width, layout="grouped").transpose(
                1, 2
            )
        ),
    )
    wrong_dense = torch.zeros(
        (rank, group_width // 2, groups * 2), dtype=torch.uint8
    )[..., ::2]
    reject(plain_runner, plain, w_values=_as_cuda_tensor(wrong_dense))
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(
            torch.zeros(ws_total - 1, dtype=torch.uint8)
        ),
    )
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(
            torch.zeros(ws_total * 2, dtype=torch.uint8)[::2]
        ),
    )
    bad_6d_noncontig = torch.zeros(
        (
            64,
            4,
            (rank + 127) // 128,
            4,
            ((group_width // 32) + 3) // 4,
            groups,
        ),
        dtype=torch.uint8,
    )[::2]
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(bad_6d_noncontig),
    )
    reject(
        plain_runner,
        plain,
        w_scale_mma=_as_cuda_tensor(
            torch.zeros(
                (
                    32,
                    4,
                    (rank + 127) // 128,
                    4,
                    ((group_width // 32) + 3) // 4,
                    groups + 1,
                ),
                dtype=torch.uint8,
            )
        ),
    )

    # Output shape/stride validation.
    reject(
        plain_runner,
        plain,
        tmp_out=_as_cuda_tensor(
            torch.zeros((tokens, groups * rank + 1), dtype=torch.bfloat16)
        ),
    )
    reject(
        plain_runner,
        plain,
        tmp_out=_as_cuda_tensor(
            torch.zeros((tokens, groups * rank * 2), dtype=torch.bfloat16)[:, ::2]
        ),
    )
    reject(plain_runner, plain, scratch="not-a-tensor")
    reject(plain_runner, plain, flags="not-a-tensor")

    # Split-K buffer presence/shape/dtype/alignment errors.
    max_rows = 8
    splitk_bytes = wo_tc.wo_a16_tc_gemv_splitk_bytes(
        max_rows, groups, rank, 2, n_per_cta=16
    )
    flags_bytes = wo_tc.wo_a16_tc_gemv_flags_bytes(groups, rank, 2, n_per_cta=16)
    required_workspace = splitk_bytes + _align_up(flags_bytes)
    rope = _wo_rope_params()
    valid_scratch = _as_cuda_tensor(
        torch.zeros(splitk_bytes, dtype=torch.uint8)
    )
    valid_flags = _as_cuda_tensor(
        torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32)
    )

    reject(split2_runner, rope, scratch=None, flags=None)
    reject(split2_runner, rope, scratch=None, flags=valid_flags)
    reject(
        split2_runner,
        rope,
        scratch=_as_cuda_tensor(
            torch.zeros(required_workspace - 1, dtype=torch.uint8)
        ),
        flags=None,
    )
    reject(
        split2_runner,
        rope,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros(max(1, flags_bytes // 4 - 1), dtype=torch.uint32)
        ),
    )
    reject(
        split2_runner,
        rope,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros((flags_bytes + 3) // 4, dtype=torch.int32)
        ),
    )
    reject(
        split2_runner,
        rope,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros(2 * ((flags_bytes + 3) // 4), dtype=torch.uint32)[::2]
        ),
    )
    reject(
        split2_runner,
        rope,
        scratch=valid_scratch,
        flags=_as_misaligned_cuda_tensor(
            torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32)
        ),
    )
    reject(
        split2_runner,
        rope,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32), 1
        ),
    )
    reject(
        split2_runner,
        rope,
        scratch=torch.zeros(splitk_bytes, dtype=torch.uint8),
        flags=valid_flags,
    )
    reject(
        split2_runner,
        rope,
        scratch=_as_cuda_tensor(
            torch.zeros(splitk_bytes, dtype=torch.uint8), 1
        ),
        flags=valid_flags,
    )
    reject(
        split2_runner,
        rope,
        scratch=valid_scratch,
        flags=torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32),
    )
    reject(
        split2_runner,
        rope,
        scratch=_as_cuda_tensor(
            torch.zeros(max(1, splitk_bytes - 1), dtype=torch.uint8)
        ),
        flags=valid_flags,
    )
    reject(
        split2_runner,
        rope,
        scratch=_as_cuda_tensor(
            torch.zeros(splitk_bytes * 2, dtype=torch.uint8)[::2]
        ),
        flags=None,
    )
    unaligned_scratch_backing = torch.zeros(
        required_workspace + 4, dtype=torch.uint8
    )
    reject(
        split2_runner,
        rope,
        scratch=_as_cuda_tensor(
            unaligned_scratch_backing[1 : 1 + required_workspace]
        ),
        flags=valid_flags,
    )

    # RoPE positions / cos_sin validation.
    for override in (
        dict(positions=None),
        dict(positions=_as_cuda_tensor(torch.zeros(tokens, dtype=torch.int32))),
        dict(positions=_as_cuda_tensor(torch.zeros((2, tokens), dtype=torch.int64))),
        dict(positions=_as_cuda_tensor(torch.zeros(tokens - 1, dtype=torch.int64))),
        dict(
            positions=_as_cuda_tensor(
                torch.zeros(2 * tokens, dtype=torch.int64)[::2]
            )
        ),
        dict(
            positions=_as_misaligned_cuda_tensor(
                torch.zeros(tokens, dtype=torch.int64)
            )
        ),
        dict(
            positions=_as_cuda_tensor(
                torch.zeros(tokens, dtype=torch.int64), 1
            )
        ),
        dict(cos_sin=None),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((4, 64), dtype=torch.bfloat16)
            )
        ),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((4 * 64,), dtype=torch.float32)
            )
        ),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((1, 4, 64), dtype=torch.float32)
            )
        ),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((4, rope_dim - 1), dtype=torch.float32)
            )
        ),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((0, 64), dtype=torch.float32)
            )
        ),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((4, 128), dtype=torch.float32)[:, ::2]
            )
        ),
        dict(
            cos_sin=_as_misaligned_cuda_tensor(
                torch.zeros((4, 64), dtype=torch.float32)
            )
        ),
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((4, 64), dtype=torch.float32), 1
            )
        ),
        # shape[0] > 1 with non-16-byte-aligned row stride.
        dict(
            cos_sin=_as_cuda_tensor(
                torch.zeros((2, rope_dim + 2), dtype=torch.float32)
            )
        ),
    ):
        reject(rope_runner, rope, **override)

    reject(
        rope_runner,
        rope,
        source=_as_cuda_tensor(
            torch.zeros((tokens, groups + 1, group_width), dtype=torch.bfloat16)
        ),
    )
    bad_head_stride = torch.zeros(
        (tokens, groups * (group_width // 64), 64 + 4),
        dtype=torch.bfloat16,
    )[..., :64]
    reject(
        rope_runner,
        rope,
        source=_as_cuda_tensor(bad_head_stride),
    )
    reject(
        plain_runner,
        plain,
        source=_as_cuda_tensor(
            torch.zeros(
                (tokens, groups * (group_width // 64), 64),
                dtype=torch.bfloat16,
            )
        ),
    )

    # Pairwise byte overlaps: tmp_out vs every read-only operand.
    base_sizes = {
        "source": ((tokens, groups, group_width), torch.bfloat16),
        "positions": ((tokens,), torch.int64),
        "cos_sin": ((4, 64), torch.float32),
        "w_values": ((groups, rank, group_width // 2), torch.uint8),
        "w_scale_mma": ((_mxfp4_scale_total(groups, rank, group_width),), torch.uint8),
    }
    tmp_spec = ((tokens, groups * rank), torch.bfloat16)
    for operand_name, operand_spec in base_sizes.items():
        _, (tmp_overlap, operand_overlap) = _make_overlap_views(
            tmp_spec, operand_spec
        )
        reject(
            rope_runner,
            rope,
            tmp_out=tmp_overlap,
            **{operand_name: operand_overlap},
        )

    # Split-K overlaps: tmp_out/scratch/flags against each other and operands.
    _, (tmp_ov, scratch_ov) = _make_overlap_views(
        tmp_spec, ((splitk_bytes,), torch.uint8)
    )
    reject(
        split2_runner,
        rope,
        tmp_out=tmp_ov,
        scratch=scratch_ov,
        flags=valid_flags,
    )
    _, (tmp_ov, flags_ov) = _make_overlap_views(
        tmp_spec, ((flags_bytes // 4,), torch.uint32)
    )
    reject(
        split2_runner,
        rope,
        tmp_out=tmp_ov,
        scratch=valid_scratch,
        flags=flags_ov,
    )
    _, (scratch_ov, flags_ov) = _make_overlap_views(
        ((splitk_bytes,), torch.uint8), ((flags_bytes // 4,), torch.uint32)
    )
    reject(
        split2_runner,
        rope,
        scratch=scratch_ov,
        flags=flags_ov,
    )
    for operand_name in ("source", "w_values", "w_scale_mma", "positions", "cos_sin"):
        operand_spec = base_sizes[operand_name]
        _, (scratch_ov, operand_ov) = _make_overlap_views(
            ((splitk_bytes,), torch.uint8), operand_spec
        )
        reject(
            split2_runner,
            rope,
            scratch=scratch_ov,
            flags=valid_flags,
            **{operand_name: operand_ov},
        )
        _, (flags_ov, operand_ov) = _make_overlap_views(
            ((flags_bytes // 4,), torch.uint32), operand_spec
        )
        reject(
            split2_runner,
            rope,
            scratch=valid_scratch,
            flags=flags_ov,
            **{operand_name: operand_ov},
        )
        # Combined workspace path (flags=None) rejects too.
        _, (combined_ov, operand_ov) = _make_overlap_views(
            ((required_workspace,), torch.uint8), operand_spec
        )
        reject(
            split2_runner,
            rope,
            scratch=combined_ov,
            flags=None,
            **{operand_name: operand_ov},
        )
    _, (combined_ov, tmp_ov) = _make_overlap_views(
        ((required_workspace,), torch.uint8), tmp_spec
    )
    reject(
        split2_runner,
        rope,
        tmp_out=tmp_ov,
        scratch=combined_ov,
        flags=None,
    )


def test_wo_mxfp4_runner_splitk_valid_and_stream_locality_fails_closed(
    monkeypatch,
) -> None:
    from cutlass import Float32, Uint32

    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    groups, rank, group_width, tokens = 2, 64, 512, 4
    runner, _ = _wo_mxfp4_runner(
        monkeypatch, fuse_inv_rope=True, split_k=2, use_dsmem=False
    )
    stream_runner, _ = _wo_mxfp4_runner(
        monkeypatch, fuse_inv_rope=False, split_k=1, use_dsmem=False
    )
    spies = _install_runner_spies(monkeypatch, wo_tc)
    splitk_bytes = wo_tc.wo_a16_tc_gemv_splitk_bytes(
        8, groups, rank, 2, n_per_cta=16
    )
    flags_bytes = wo_tc.wo_a16_tc_gemv_flags_bytes(groups, rank, 2, n_per_cta=16)
    required_workspace = splitk_bytes + _align_up(flags_bytes)
    base = _wo_rope_params()
    scratch = _as_cuda_tensor(torch.zeros(splitk_bytes, dtype=torch.uint8))
    flags = _as_cuda_tensor(
        torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32)
    )

    def invoke_stream(stream):
        runner(
            base["source"],
            base["positions"],
            base["cos_sin"],
            base["w_values"],
            base["w_scale_mma"],
            base["tmp_out"],
            scratch,
            flags,
            stream,
        )

    _clear_runner_spies(spies)
    invoke_stream(0)
    assert len(spies["run"]) == 1
    assert spies["zero"] == []
    args = spies["run"][0][1]
    assert len(args) == 13
    assert args[6].dtype is Float32 and args[6]._assumed_align == 16
    assert args[7].dtype is Uint32 and args[7]._assumed_align == 4

    # Combined workspace zeroes its embedded flags before launching.
    combined = _as_cuda_tensor(
        torch.zeros(required_workspace, dtype=torch.uint8)
    )
    _clear_runner_spies(spies)
    runner(
        base["source"],
        base["positions"],
        base["cos_sin"],
        base["w_values"],
        base["w_scale_mma"],
        base["tmp_out"],
        combined,
        None,
        0,
    )
    assert len(spies["run"]) == 1
    assert len(spies["zero"]) == 1
    zero_args = spies["zero"][0][0]
    zeroed, zero_stream = zero_args[0], zero_args[1]
    assert zeroed.dtype is torch.uint32
    assert zeroed.numel() == (flags_bytes + 3) // 4
    assert int(zeroed.data_ptr()) == int(combined.data_ptr()) + splitk_bytes
    assert zero_stream == 0

    # Full W1.3 stream locality matrix on a single-split runner.
    stream_base = _wo_plain_params()

    def invoke(stream):
        stream_runner(
            stream_base["source"],
            stream_base["positions"],
            stream_base["cos_sin"],
            stream_base["w_values"],
            stream_base["w_scale_mma"],
            stream_base["tmp_out"],
            None,
            None,
            stream,
        )

    _exercise_stream_locality_matrix(
        mod=wo_tc, monkeypatch=monkeypatch, invoke=invoke, spies=spies
    )


def test_wo_mxfp4_runner_dsmem_requires_min_compute_sms(monkeypatch) -> None:
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    runner, _ = _wo_mxfp4_runner(
        monkeypatch, fuse_inv_rope=True, split_k=2, use_dsmem=True
    )
    spies = _install_runner_spies(monkeypatch, wo_tc)
    base = _wo_rope_params()

    def invoke(stream=0):
        runner(
            base["source"],
            base["positions"],
            base["cos_sin"],
            base["w_values"],
            base["w_scale_mma"],
            base["tmp_out"],
            None,
            None,
            stream,
        )

    _clear_runner_spies(spies)
    invoke(0)
    assert len(spies["run"]) == 1
    assert spies["require"] == [
        (
            (2,),
            {
                "device": torch.device("cuda", 0),
                "stream": 0,
                "owner": "GroupedWoaTCGemv(mxfp4,dsmem)",
            },
        )
    ]

    magic_stream = MagicMock(spec=torch.cuda.Stream)
    magic_stream.device = torch.device("cuda", 0)
    magic_stream.cuda_stream = 0x1000
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    import cuda.bindings.driver as cu

    monkeypatch.setattr(
        wo_tc.cuda,
        "cuStreamGetDevice",
        lambda _h: (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(0)),
    )
    _clear_runner_spies(spies)
    invoke(magic_stream)
    assert len(spies["run"]) == 1
    assert spies["require"][0][1]["stream"] is magic_stream

    def raise_require(*args, **kwargs):
        spies["require"].append((args, kwargs))
        raise ValueError("not enough compute SMs")

    monkeypatch.setattr(wo_tc, "require_min_compute_sms", raise_require)
    _clear_runner_spies(spies)
    with pytest.raises(ValueError, match="not enough compute SMs"):
        invoke(0)
    assert len(spies["require"]) == 1
    assert spies["run"] == []
    assert spies["make_ptr"] == []
    assert spies["zero"] == []


def test_wo_prepared_state_mxfp4_stream_validation_and_scratch_layout(
    monkeypatch,
) -> None:
    from b12x._lib.utils import device as device_mod
    from b12x.gemm._shared.wo_mxfp8 import (
        MXFP8Rows,
        WOProjectionMXFP8Weights,
        WOProjectionScratchCaps,
    )
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.gemm.wo_projection._tuning import (
        WoProjectionConfig,
        WoProjectionQuery,
    )

    groups, rank, group_width, hidden, max_tokens = 2, 64, 512, 128, 4
    query = WoProjectionQuery(
        dtype="bfloat16",
        recipe="mxfp4",
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    config = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
        wo_a_tile_n=16,
    )
    caps = WOProjectionScratchCaps(
        device="cuda:0",
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    scratch_state = wo_prep._A16WOScratchState(
        caps,
        config,
        use_dsmem=False,
        wob_use_dsmem=False,
        sm_count=114,
        recipe="mxfp4",
    )
    layout = wo_prep._a16_wo_scratch_layout(
        caps,
        config,
        woa_use_dsmem=False,
        wob_use_dsmem=False,
        sm_count=114,
        recipe="mxfp4",
    )
    k_b = groups * rank
    assert layout.wob_partials_bytes == nv_tc.nvfp4_tc_gemv_partials_bytes(
        max_tokens, hidden, 2, 16
    )
    assert layout.wob_flags_bytes == nv_tc.nvfp4_tc_gemv_flags_bytes(
        hidden, 2, 16
    )
    tmp_bytes = wo_tc.wo_a16_tc_gemv_tmp_bytes(max_tokens, groups, rank)
    woa_tail = (
        wo_tc.wo_a16_tc_gemv_scratch_bytes(
            max_tokens,
            groups,
            rank,
            2,
            16,
            group_width=group_width,
            sm_count=114,
        )
        - tmp_bytes
    )
    assert woa_tail > 0
    assert layout.total_bytes == tmp_bytes + max(
        woa_tail,
        nv_tc.nvfp4_tc_gemv_workspace_bytes(max_tokens, hidden, 2, 16),
    )
    mx_layout = wo_prep._a16_wo_scratch_layout(
        caps,
        config,
        woa_use_dsmem=False,
        wob_use_dsmem=False,
        sm_count=114,
        recipe="mxfp8",
    )
    assert mx_layout.wob_partials_bytes == mxfp8_tc.mxfp8_tc_gemv_partials_bytes(
        max_tokens, hidden, 2, 16, active_k=k_b, sm_count=114
    )
    assert mx_layout.wob_flags_bytes == mxfp8_tc.mxfp8_tc_gemv_flags_bytes(
        hidden, 2, 16, active_k=k_b, sm_count=114
    )
    assert mx_layout.total_bytes == tmp_bytes + max(
        woa_tail,
        mxfp8_tc.mxfp8_tc_gemv_workspace_bytes(
            max_tokens, hidden, 2, 16, active_k=k_b, sm_count=114
        ),
    )

    # Prove the recipe branch selects nvfp4 vs mxfp8 size helpers.
    probe_config = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
        wo_a_tile_n=16,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            nv_tc,
            "nvfp4_tc_gemv_partials_bytes",
            lambda *args, **kwargs: 111,
        )
        mp.setattr(
            nv_tc, "nvfp4_tc_gemv_flags_bytes", lambda *args, **kwargs: 222
        )
        mp.setattr(
            nv_tc,
            "nvfp4_tc_gemv_workspace_bytes",
            lambda *args, **kwargs: 333,
        )
        mp.setattr(
            mxfp8_tc,
            "mxfp8_tc_gemv_partials_bytes",
            lambda *args, **kwargs: 999,
        )
        mp.setattr(
            mxfp8_tc, "mxfp8_tc_gemv_flags_bytes", lambda *args, **kwargs: 888
        )
        mp.setattr(
            mxfp8_tc,
            "mxfp8_tc_gemv_workspace_bytes",
            lambda *args, **kwargs: 777,
        )
        nv_probe = wo_prep._a16_wo_scratch_layout(
            caps,
            probe_config,
            woa_use_dsmem=False,
            wob_use_dsmem=False,
            sm_count=114,
            recipe="mxfp4",
        )
        assert nv_probe.wob_partials_bytes == 111
        assert nv_probe.wob_flags_bytes == 222
        assert nv_probe.total_bytes == tmp_bytes + 333
        mx_probe = wo_prep._a16_wo_scratch_layout(
            caps,
            probe_config,
            woa_use_dsmem=False,
            wob_use_dsmem=False,
            sm_count=114,
            recipe="mxfp8",
        )
        assert mx_probe.wob_partials_bytes == 999
        assert mx_probe.wob_flags_bytes == 888
        assert mx_probe.total_bytes == tmp_bytes + 777

    scratch = _as_cuda_tensor(
        torch.zeros(scratch_state._layout.total_bytes, dtype=torch.uint8)
    )
    source = _as_cuda_tensor(
        torch.zeros((max_tokens, groups, group_width), dtype=torch.bfloat16)
    )
    wo_a = MXFP8Rows(
        values=_as_cuda_tensor(
            torch.zeros(
                (groups, rank, group_width // 2), dtype=torch.uint8
            )
        ),
        scale_rows=None,
        scale_mma=_as_cuda_tensor(
            torch.zeros(
                _mxfp4_scale_total(groups, rank, group_width),
                dtype=torch.uint8,
            )
        ),
    )
    wo_b = MXFP8Rows(
        values=_as_cuda_tensor(
            torch.zeros((hidden, k_b // 2), dtype=torch.uint8)
        ),
        scale_rows=None,
        scale_mma=_as_cuda_tensor(
            torch.zeros(
                _mxfp4_scale_total(1, hidden, k_b), dtype=torch.uint8
            )
        ),
    )
    weights = WOProjectionMXFP8Weights(
        wo_a, wo_b, groups, group_width, rank, hidden, False
    )
    out_2d = _as_cuda_tensor(
        torch.zeros((max_tokens, hidden), dtype=torch.bfloat16)
    )

    a16_calls = {"a": 0, "b": 0}

    def fake_wo_a(*args, **kwargs):
        a16_calls["a"] += 1
        return None

    def fake_wo_b(*args, **kwargs):
        a16_calls["b"] += 1
        return None

    prepared = wo_prep._PreparedWO(
        scratch_state,
        query,
        None,
        None,
        None,
        None,
        a16_wo_a=fake_wo_a,
        a16_wo_b=fake_wo_b,
        a16_split_k=2,
        a16_wob_split_k=2,
    )
    binding = prepared.bind(
        source_tgd=source,
        weights=weights,
        out=out_2d,
        scratch=scratch,
    )

    zero_calls = []
    monkeypatch.setattr(
        device_mod,
        "zero_u32_async",
        lambda *args, **kwargs: zero_calls.append((args, kwargs)),
    )
    device_contexts = []

    @contextlib.contextmanager
    def fake_cuda_device(ordinal):
        if isinstance(ordinal, torch.device):
            device_contexts.append(
                -1 if ordinal.index is None else int(ordinal.index)
            )
        else:
            device_contexts.append(int(ordinal))
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    bad_stream = SimpleNamespace(
        device=torch.device("cuda", 1), cuda_stream=0x1234
    )

    # Bad stream fails closed before zero_u32_async in run/run_wo_a/run_wo_b.
    for call in (
        lambda stream: prepared.run(binding, stream=stream),
        lambda stream: prepared.run_wo_a(
            source_tgd=source, wo_a=wo_a, scratch=scratch, stream=stream
        ),
        lambda stream: prepared.run_wo_b(
            wo_b=wo_b, out=out_2d, scratch=scratch, stream=stream
        ),
    ):
        zero_calls.clear()
        a16_calls["a"] = a16_calls["b"] = 0
        device_contexts.clear()
        with pytest.raises(ValueError, match="stream must reside on cuda:0"):
            call(bad_stream)
        assert zero_calls == []
        assert a16_calls == {"a": 0, "b": 0}
        assert device_contexts == []

    # Valid stream=0 reaches zero_u32_async and the A16 kernels.
    for call, expected_zero, expected_calls in (
        (lambda: prepared.run(binding, stream=0), 2, {"a": 1, "b": 1}),
        (
            lambda: prepared.run_wo_a(
                source_tgd=source, wo_a=wo_a, scratch=scratch, stream=0
            ),
            1,
            {"a": 1, "b": 0},
        ),
        (
            lambda: prepared.run_wo_b(
                wo_b=wo_b, out=out_2d, scratch=scratch, stream=0
            ),
            1,
            {"a": 0, "b": 1},
        ),
    ):
        zero_calls.clear()
        a16_calls["a"] = a16_calls["b"] = 0
        call()
        assert len(zero_calls) == expected_zero
        assert all(args[1] == 0 for args, _ in zero_calls)
        assert a16_calls == expected_calls


def test_wo_a16_compile_forwarding_and_wob_context_key(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    context_calls = []

    def fake_context_key(ordinal, *, pdl_env_var, explicit_dsmem=False):
        context_calls.append((ordinal, pdl_env_var, explicit_dsmem))
        return ("ctx", ordinal, pdl_env_var, explicit_dsmem)

    monkeypatch.setattr(wo_prep, "_wo_a16_context_key", fake_context_key)

    assert wo_prep._wo_a16_woa_context_key(
        0, 2, 64, 512, 8, 2, 4, True, 64, 48, 16, "int64", use_dsmem=True
    ) == ("ctx", 0, "B12X_WO_TC_GEMV_PDL", True)
    assert context_calls[-1] == (
        0,
        "B12X_WO_TC_GEMV_PDL",
        True,
    )
    assert wo_prep._wo_a16_wob_context_key(
        0,
        128,
        128,
        128,
        8,
        2,
        4,
        16,
        use_dsmem=True,
        recipe="mxfp4",
    ) == ("ctx", 0, "B12X_NVFP4_TC_GEMV_PDL", True)
    assert wo_prep._wo_a16_wob_context_key(
        0, 128, 128, 128, 8, 2, 4, 16, True, "mxfp4"
    ) == ("ctx", 0, "B12X_NVFP4_TC_GEMV_PDL", True)
    assert wo_prep._wo_a16_wob_context_key(
        0, 128, 128, 128, 8, 2, 4, 16, False, "mxfp8"
    ) == ("ctx", 0, "B12X_MXFP8_TC_GEMV_PDL", False)
    assert wo_prep._wo_a16_wob_context_key(
        0, 128, 128, 128, 8, 2, 4, 16
    ) == ("ctx", 0, "B12X_MXFP8_TC_GEMV_PDL", False)
    assert wo_prep._wo_a16_wob_context_key(
        0, 128, 128, 128, 8, 2, 4, 16, recipe="mxfp4"
    ) == ("ctx", 0, "B12X_NVFP4_TC_GEMV_PDL", False)

    wo_calls = []
    monkeypatch.setattr(
        wo_tc,
        "compile_grouped_woa_tc_gemv",
        lambda *args, **kwargs: wo_calls.append((args, kwargs)) or "WO",
    )
    assert (
        wo_prep.compile_a16_wo_a(
            0,
            2,
            64,
            512,
            8,
            2,
            4,
            True,
            64,
            48,
            16,
            "int64",
            use_dsmem=True,
            recipe="mxfp4",
        )
        == "WO"
    )
    assert wo_calls == [
        (
            (0, 2, 64, 512, 8, 2, 4, True, 64, 48, 16, "int64"),
            {"n_per_cta": 16, "use_dsmem": True, "recipe": "mxfp4"},
        )
    ]
    wo_calls.clear()
    wo_prep.compile_a16_wo_a.cache_clear()
    assert (
        wo_prep.compile_a16_wo_a(
            0,
            2,
            64,
            512,
            8,
            1,
            4,
            False,
            64,
            48,
            16,
            "int64",
            recipe="mxfp8",
        )
        == "WO"
    )
    assert wo_calls == [
        (
            (0, 2, 64, 512, 8, 1, 4, False, 64, 48, 16, "int64"),
            {"n_per_cta": 16},
        )
    ]

    monkeypatch.setattr(wo_tc, "_device_supports_wo_mxfp4", lambda _ord: True)
    nv_calls = []
    mxfp8_calls = []
    monkeypatch.setattr(
        nv_tc,
        "compile_nvfp4_tc_gemv",
        lambda *args, **kwargs: nv_calls.append((args, kwargs)) or "NV",
    )
    monkeypatch.setattr(
        mxfp8_tc,
        "compile_mxfp8_tc_gemv",
        lambda *args, **kwargs: (
            mxfp8_calls.append((args, kwargs)) or "MX8"
        ),
    )
    assert (
        wo_prep.compile_a16_wo_b(
            0,
            128,
            128,
            128,
            8,
            2,
            4,
            16,
            use_dsmem=False,
            recipe="mxfp4",
        )
        == "NV"
    )
    assert nv_calls == [
        (
            (0, 128, 128, 128, 8, 2, 4, 16),
            {"recipe": "mxfp4", "use_dsmem": False},
        )
    ]
    assert mxfp8_calls == []
    wo_prep.compile_a16_wo_b.cache_clear()
    assert (
        wo_prep.compile_a16_wo_b(
            0, 128, 128, 128, 8, 2, 4, 16, use_dsmem=False, recipe="mxfp8"
        )
        == "MX8"
    )
    assert nv_calls == [
        (
            (0, 128, 128, 128, 8, 2, 4, 16),
            {"recipe": "mxfp4", "use_dsmem": False},
        )
    ]
    assert mxfp8_calls == [
        (
            (0, 128, 128, 128, 8, 2, 4, 16),
            {"use_dsmem": False},
        )
    ]


# ---------------------------------------------------------------------------
# Part 2 — Item 5b: Optional fused RMSNorm prologue on MXFP4 A16 TC-GEMV
# ---------------------------------------------------------------------------


def test_mxfp4_rmsnorm_compile_key_abi_isolation_and_exports(monkeypatch) -> None:
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    from b12x._lib.compiler import KernelCompileSpec
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    records = _record_compile(monkeypatch, nv_tc)
    monkeypatch.setattr(
        nv_tc, "_device_supports_mxfp4_rmsnorm", lambda _ord: True
    )

    src = Path(nv_tc.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    kernel_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "NVFP4MultiRowTCGemvKernel"
    )
    methods = {
        node.name: node
        for node in kernel_cls.body
        if isinstance(node, ast.FunctionDef)
    }
    call_args = [arg.arg for arg in methods["__call__"].args.args[1:]]
    assert len(call_args) == 10
    assert call_args == [
        "x",
        "w_u8",
        "s_u8",
        "global_scale",
        "out",
        "scratch",
        "flags",
        "rows",
        "x_stride_elems",
        "stream",
    ]
    rmsnorm_args = [
        arg.arg for arg in methods["launch_rmsnorm"].args.args[1:]
    ]
    assert len(rmsnorm_args) == 12
    assert rmsnorm_args == [
        "x",
        "w_u8",
        "s_u8",
        "global_scale",
        "out",
        "scratch",
        "flags",
        "rmsnorm_weight",
        "rows",
        "x_stride_elems",
        "rmsnorm_eps",
        "stream",
    ]

    n, in_features, padded_k, max_rows = 3072, 1280, 1280, 16
    split_k, warps, n_per_cta = 1, 4, 16

    fn_unfused = nv_tc.compile_nvfp4_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        use_pdl=False,
        use_dsmem=False,
        recipe="mxfp4",
    )
    assert callable(fn_unfused)
    assert len(records) == 1
    fn, args, spec, _ = records[0]
    assert type(fn) is nv_tc.NVFP4MultiRowTCGemvKernel
    assert fn.recipe == "mxfp4"
    assert fn.fuse_rmsnorm is False
    assert len(args) == 10
    assert args[0].dtype is BFloat16
    assert args[1].dtype is Uint8
    assert args[2].dtype is Uint8
    assert args[3].dtype is Float32
    assert args[4].dtype is BFloat16
    assert args[5].dtype is Float32
    assert args[6].dtype is Uint32
    max_m_tiles = (max_rows + 7) // 8
    chunk_k = nv_tc.effective_nvfp4_tc_gemv_chunk_k(
        padded_k, split_k, warps, n_per_cta, max_rows=max_rows
    )
    eff_warps = nv_tc.effective_nvfp4_tc_gemv_warps(
        padded_k, split_k, warps, n_per_cta, max_rows=max_rows
    )
    unfused_key = (
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k,
        chunk_k,
        eff_warps,
        n_per_cta,
        False,
        False,
        False,
        "mxfp4",
    )
    assert len(unfused_key) == 12
    assert spec == KernelCompileSpec.from_key(
        "gemm.blockscaled.nvfp4_tc_gemv", 11, unfused_key
    )
    assert spec.kernel_id == "gemm.blockscaled.nvfp4_tc_gemv"
    assert spec.version == 11

    fused_specs = {}
    for rw_name, rw_ct in (("bfloat16", BFloat16), ("float32", Float32)):
        records.clear()
        nv_tc._compile_nvfp4_tc_gemv_cached.cache_clear()
        nv_tc._compile_mxfp4_tc_gemv_rmsnorm_cached.cache_clear()
        fn_rw = nv_tc.compile_nvfp4_tc_gemv(
            0,
            n,
            in_features,
            padded_k,
            max_rows,
            split_k,
            warps,
            n_per_cta,
            use_pdl=False,
            use_dsmem=False,
            recipe="mxfp4",
            rmsnorm_weight_dtype=rw_name,
        )
        assert callable(fn_rw)
        assert len(records) == 1
        method, args, spec, _ = records[0]
        kernel = getattr(method, "__self__", None)
        assert type(kernel) is nv_tc.NVFP4MultiRowTCGemvKernel
        assert kernel.fuse_rmsnorm is True
        assert kernel.rmsnorm_weight_dtype == rw_name
        assert kernel.rmsnorm_weight_is_fp32 is (rw_name == "float32")
        assert len(args) == 12
        assert args[7].dtype is rw_ct and args[7]._assumed_align == 16
        assert args[10].value == pytest.approx(1e-6)
        assert isinstance(args[8], Int32)
        assert isinstance(args[9], Int64)
        rmsnorm_key = (*unfused_key, rw_name)
        assert len(rmsnorm_key) == 13
        assert spec == KernelCompileSpec.from_key(
            "gemm.blockscaled.mxfp4_tc_gemv_rmsnorm", 1, rmsnorm_key
        )
        assert spec.kernel_id == "gemm.blockscaled.mxfp4_tc_gemv_rmsnorm"
        assert spec.version == 1
        fused_specs[rw_name] = spec

    assert fused_specs["bfloat16"] != fused_specs["float32"]
    assert fused_specs["bfloat16"].json_key != fused_specs["float32"].json_key
    assert fused_specs["bfloat16"] != spec

    import b12x.gemm.blockscaled as blockscaled

    assert blockscaled.SUPPORTS_MXFP4_FUSED_RMSNORM is True
    assert blockscaled.MXFP4_RMSNORM_SUPPORTED_CAPABILITIES == (
        (12, 0),
        (12, 1),
    )
    assert callable(blockscaled.is_mxfp4_rmsnorm_supported)
    assert "SUPPORTS_MXFP4_FUSED_RMSNORM" in blockscaled.__all__
    assert "MXFP4_RMSNORM_SUPPORTED_CAPABILITIES" in blockscaled.__all__
    assert "is_mxfp4_rmsnorm_supported" in blockscaled.__all__


def test_mxfp4_rmsnorm_support_gate_capabilities(monkeypatch) -> None:
    from b12x._lib import sm80_pipeline
    from b12x.gemm.blockscaled import api as bs_api

    supported = [(12, 0), (12, 1)]
    rejected = [(8, 9), (9, 0), (10, 0), (12, 2), (13, 0)]
    current = {"cap": (12, 1), "default": True, "arch": (12, 1)}

    monkeypatch.setattr(
        sm80_pipeline, "target_arch_major_minor", lambda: current["arch"]
    )
    monkeypatch.setattr(
        bs_api,
        "default_is_supported",
        lambda device, *, requires=(), allow_sm89=False: current["default"]
        and getattr(device, "type", None) == "cuda",
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _device=None: current["cap"],
    )

    for cap in supported:
        current["cap"] = cap
        current["arch"] = cap
        current["default"] = True
        assert bs_api.is_mxfp4_rmsnorm_supported(0) is True
        assert bs_api.is_mxfp4_rmsnorm_supported("cuda:0") is True
        assert (
            bs_api.is_mxfp4_rmsnorm_supported(torch.device("cuda", 0)) is True
        )
    for cap in rejected:
        current["arch"] = (12, 1)
        current["cap"] = cap
        assert bs_api.is_mxfp4_rmsnorm_supported(0) is False
        assert (
            bs_api.is_mxfp4_rmsnorm_supported(torch.device("cuda", 0)) is False
        )
        current["arch"] = cap
        current["cap"] = (12, 1)
        assert bs_api.is_mxfp4_rmsnorm_supported(0) is False
        assert (
            bs_api.is_mxfp4_rmsnorm_supported(torch.device("cuda", 0)) is False
        )

    current["cap"] = (12, 1)
    current["arch"] = (12, 1)
    assert bs_api.is_mxfp4_rmsnorm_supported("cpu") is False
    assert bs_api.is_mxfp4_rmsnorm_supported(torch.device("cpu")) is False

    current["default"] = False
    assert bs_api.is_mxfp4_rmsnorm_supported(0) is False
    current["default"] = True

    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _device=None: (_ for _ in ()).throw(RuntimeError("no device")),
    )
    assert bs_api.is_mxfp4_rmsnorm_supported(0) is False


def _rmsnorm_query(
    *,
    num_tokens: int = 8,
    in_features: int = 1280,
    padded_in_features: int = 1280,
    out_features: int = 3072,
    rmsnorm_weight_dtype: str | None = "bfloat16",
    **overrides,
):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    fields = dict(
        recipe="mxfp4",
        num_tokens=num_tokens,
        in_features=in_features,
        padded_in_features=padded_in_features,
        out_features=out_features,
        rmsnorm_weight_dtype=rmsnorm_weight_dtype,
    )
    fields.update(overrides)
    return BlockscaledQuery(**fields)


def test_mxfp4_rmsnorm_tuning_accepts_and_validates_configs() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled import _tuning as bs_tuning
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from b12x.preparation import DeviceIdentity

    assert bs_tuning.TUNING.query_schema_version == 28
    assert "rmsnorm_weight_dtype" in bs_tuning.TUNING.query_fields

    for cap, sm_count in (((12, 0), 188), ((12, 1), 48)):
        ident = DeviceIdentity("nvidia", cap, sm_count, "Synthetic SM12x")
        wrapper = SimpleNamespace(identity=ident)
        assert not hasattr(wrapper, "compute_capability")
        assert bs_tuning._device_compute_capability(ident) == cap
        assert bs_tuning._device_compute_capability(wrapper) == cap

        for rw_name in ("bfloat16", "float32"):
            for m in range(1, 17):
                query = _rmsnorm_query(
                    num_tokens=m, rmsnorm_weight_dtype=rw_name
                )
                bs_tuning.TUNING.validate_query(query, ident)
                bs_tuning.TUNING.validate_query(query, wrapper)
                default = bs_tuning.TUNING.default_config(query, ident)
                assert default.mode == "a16"
                assert default.a16_backend == "tc_gemv"
                assert default.tile_n in (16, 32)
                assert default.tile_m == 16 and default.tile_k == 64
                bs_tuning.TUNING.validate_config(query, default, ident)
                space = bs_tuning.TUNING.parameters(query, ident)
                assert space is not None
                choices = tuple(bs_tuning.TUNING.choices(query, ident))
                assert choices
                assert default in {cfg for _, cfg in choices}
                for _, cfg in choices:
                    assert cfg.mode == "a16"
                    assert cfg.a16_backend == "tc_gemv"
                    assert cfg.tile_m == 16
                    assert cfg.tile_n in (16, 32)
                    assert cfg.tile_k == 64
                    assert cfg.tc_gemv_dsmem is None
                    assert cfg.fuse_swiglu is False
                    assert cfg.dense_config is None
                    assert cfg.prefill_variant is None
                    bs_tuning.TUNING.validate_config(query, cfg, ident)
                    space.validate(bs_tuning.TUNING.config_payload(cfg))

            # General K: logical K % 32 == 0, padded K % 64 == 0.
            for m in (1, 8, 16):
                query = _rmsnorm_query(
                    num_tokens=m,
                    in_features=1248,
                    padded_in_features=1280,
                    rmsnorm_weight_dtype=rw_name,
                )
                bs_tuning.TUNING.validate_query(query, ident)
                bs_tuning.TUNING.validate_query(query, wrapper)
                default = bs_tuning.TUNING.default_config(query, ident)
                assert default.mode == "a16"
                assert default.a16_backend == "tc_gemv"
                assert default.tile_n in (16, 32)
                bs_tuning.TUNING.validate_config(query, default, ident)
                choices = tuple(bs_tuning.TUNING.choices(query, ident))
                assert choices and default in {cfg for _, cfg in choices}
                for _, cfg in choices:
                    assert cfg.mode == "a16" and cfg.a16_backend == "tc_gemv"
                    assert cfg.tile_n in (16, 32)
                    bs_tuning.TUNING.validate_config(query, cfg, ident)

            # _validate_config rejects non-tc_gemv modes and oversized tile_n.
            query = _rmsnorm_query(rmsnorm_weight_dtype=rw_name)
            for bad in (
                BlockscaledConfig(mode="quantized"),
                BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=16,
                    tile_k=64,
                    split_k=1,
                    mma_warps=4,
                    a16_backend="auto",
                ),
                BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=64,
                    tile_k=64,
                    split_k=1,
                    mma_warps=4,
                    a16_backend="tc_gemv",
                ),
                BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=128,
                    tile_k=64,
                    split_k=1,
                    mma_warps=4,
                    a16_backend="tc_gemv",
                ),
            ):
                with pytest.raises(ValueError):
                    bs_tuning.TUNING.validate_config(query, bad, ident)

    # Wrapper validation rejects invalid capabilities through the fallback.
    bad_wrapper = SimpleNamespace(
        identity=DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")
    )
    with pytest.raises(ValueError):
        bs_tuning.TUNING.validate_query(_rmsnorm_query(), bad_wrapper)

    base = _rmsnorm_query()
    valid_dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def reject_query(query, dev=valid_dev):
        with pytest.raises(ValueError):
            bs_tuning.TUNING.validate_query(query, dev)

    for cap in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
        reject_query(base, DeviceIdentity("nvidia", cap, 48, "Bad Device"))

    old_target_arch = bs_tuning.target_arch_major_minor
    try:
        for bad_arch in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
            bs_tuning.target_arch_major_minor = lambda arch=bad_arch: arch
            reject_query(base, None)
            with pytest.raises(ValueError):
                bs_tuning.TUNING.parameters(base, None)
        bs_tuning.target_arch_major_minor = lambda: (12, 1)
        bs_tuning.TUNING.validate_query(base, None)
    finally:
        bs_tuning.target_arch_major_minor = old_target_arch

    reject_query(replace(base, recipe="nvfp4"))
    reject_query(replace(base, recipe="mxfp8"))
    reject_query(replace(base, activation_mode="quantized"))
    reject_query(replace(base, output_dtype="float32"))
    reject_query(replace(base, source_activation="swiglu_bf16"))
    reject_query(replace(base, num_tokens=17))
    reject_query(replace(base, in_features=1272))
    reject_query(replace(base, in_features=1248, padded_in_features=1248))
    reject_query(replace(base, out_features=3070))
    reject_query(replace(base, source_aligned=False))
    reject_query(replace(base, rmsnorm_weight_dtype="float16"))


def test_mxfp4_rmsnorm_compile_rejects_invalid_devices_and_arguments(
    monkeypatch,
) -> None:
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    records = _record_compile(monkeypatch, nv_tc)
    current = {"sm": 121, "arch": (12, 1)}
    monkeypatch.setattr(nv_tc, "get_sm_version", lambda _ord: current["sm"])
    monkeypatch.setattr(
        nv_tc, "target_arch_major_minor", lambda: current["arch"]
    )
    monkeypatch.setattr(
        nv_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_k: True
    )
    monkeypatch.setattr(
        nv_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_k: True
    )

    base = dict(
        ordinal=0,
        n=3072,
        in_features=1280,
        padded_k=1280,
        max_rows=16,
        split_k=1,
        warps=4,
        n_per_cta=16,
        use_pdl=False,
        use_dsmem=False,
        recipe="mxfp4",
        rmsnorm_weight_dtype="bfloat16",
    )

    def reject(**overrides):
        kwargs = dict(base)
        kwargs.update(overrides)
        records.clear()
        with pytest.raises(ValueError):
            nv_tc.compile_nvfp4_tc_gemv(**kwargs)
        assert records == []

    for bad_arch in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
        current["sm"] = 121
        current["arch"] = bad_arch
        reject()
    current["arch"] = (12, 1)
    for sm in (89, 90, 100, 122, 130):
        current["sm"] = sm
        reject()
    current["sm"] = 121
    current["arch"] = (12, 1)

    reject(recipe="nvfp4")
    reject(n_per_cta=64)
    reject(n_per_cta=128)
    reject(max_rows=17)
    reject(in_features=1240, padded_k=1280)
    reject(in_features=1280, padded_k=1312)
    reject(in_features=1280, padded_k=1216)
    reject(rmsnorm_weight_dtype="float16")
    reject(rmsnorm_weight_dtype="bad")


def test_nvfp4_tc_gemv_smem_bytes_fused_rmsnorm_delta() -> None:
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
        effective_nvfp4_tc_gemv_warps,
        nvfp4_tc_gemv_smem_bytes,
    )

    for (
        max_rows,
        n_per_cta,
        padded_k,
        split_k,
        warps,
    ) in (
        (8, 16, 1280, 1, 4),
        (16, 16, 1280, 1, 8),
        (8, 32, 1280, 2, 4),
        (16, 32, 1280, 2, 4),
        (8, 16, 512, 2, 4),
    ):
        plain = nvfp4_tc_gemv_smem_bytes(
            max_rows,
            n_per_cta,
            padded_k,
            split_k,
            warps,
            fuse_rmsnorm=False,
        )
        fused = nvfp4_tc_gemv_smem_bytes(
            max_rows,
            n_per_cta,
            padded_k,
            split_k,
            warps,
            fuse_rmsnorm=True,
        )
        max_m_tiles = (max_rows + 7) // 8
        max_m = max_m_tiles * 8
        expected_delta = _align_up(max_m * 4, 16)
        assert fused - plain == expected_delta


# ---------------------------------------------------------------------------
# Fused RMSNorm runner hardening
# ---------------------------------------------------------------------------


def test_mxfp4_rmsnorm_runner_valid_inputs(monkeypatch) -> None:
    from cutlass import BFloat16, Float32, Int64, Uint8, Uint32

    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    n, in_features, padded_k, rows, max_rows = 512, 512, 512, 4, 8
    runners = {}
    for rw_name in ("bfloat16", "float32"):
        runners[rw_name], _ = _mxfp4_rmsnorm_runner(
            monkeypatch,
            n=n,
            in_features=in_features,
            padded_k=padded_k,
            max_rows=max_rows,
            split_k=1,
            warps=4,
            n_per_cta=16,
            rmsnorm_weight_dtype=rw_name,
        )
    spies = _install_runner_spies(monkeypatch, nv_tc)

    nt = (n + 127) // 128
    k_blocks4 = ((padded_k // 32) + 3) // 4
    scale_elements = nt * k_blocks4 * 512
    mma_base = torch.zeros(
        (1, nt, k_blocks4, 32, 4, 4), dtype=torch.uint8
    )
    scale_mma_cpu = mma_base.permute(3, 4, 1, 5, 2, 0)
    assert tuple(scale_mma_cpu.shape) == (32, 4, nt, 4, k_blocks4, 1)
    assert scale_mma_cpu.permute(5, 2, 4, 0, 1, 3).is_contiguous()

    source_cpu = torch.zeros((rows, in_features), dtype=torch.bfloat16)
    values_cpu = torch.zeros((n, padded_k // 2), dtype=torch.uint8)
    scale_flat_cpu = torch.zeros(scale_elements, dtype=torch.uint8)
    output_cpu = torch.zeros((rows, n), dtype=torch.bfloat16)
    weight_cpu = {
        "bfloat16": torch.zeros(in_features, dtype=torch.bfloat16),
        "float32": torch.zeros(in_features, dtype=torch.float32),
    }

    for rw_name in ("bfloat16", "float32"):
        rw_dtype = BFloat16 if rw_name == "bfloat16" else Float32
        for scale_cpu in (scale_flat_cpu, scale_mma_cpu):
            for eps in (0.0, 1e-6, 1e-5):
                _clear_runner_spies(spies)
                runner = runners[rw_name]
                runner(
                    _as_cuda_tensor(source_cpu),
                    _as_cuda_tensor(values_cpu),
                    _as_cuda_tensor(scale_cpu),
                    None,
                    _as_cuda_tensor(output_cpu),
                    None,
                    None,
                    0,
                    rmsnorm_weight=_as_cuda_tensor(weight_cpu[rw_name]),
                    rmsnorm_eps=eps,
                )
                assert len(spies["run"]) == 1
                assert spies["zero"] == []
                assert spies["converted"] == [0]
                assert spies["device_contexts"] == [0]
                args = spies["run"][0][1]
                assert len(args) == 12
                assert args[0].dtype is BFloat16
                assert args[1].dtype is Uint8
                assert args[2].dtype is Uint8
                assert args[3].dtype is Float32
                assert args[4].dtype is BFloat16
                assert args[5].dtype is Float32
                assert args[6].dtype is Uint32
                assert args[7].dtype is rw_dtype
                assert args[7]._assumed_align == 16
                assert int(args[8]) == rows
                assert int(args[9]) == int(
                    _as_cuda_tensor(source_cpu).stride(0)
                )
                assert args[10].value == pytest.approx(eps, abs=1e-12)
                assert args[11] == 0


def test_mxfp4_rmsnorm_runner_rejects_invalid_inputs(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    n, in_features, padded_k, rows, max_rows = 512, 512, 512, 4, 8
    runner_bf16, _ = _mxfp4_rmsnorm_runner(
        monkeypatch,
        n=n,
        in_features=in_features,
        padded_k=padded_k,
        max_rows=max_rows,
        split_k=1,
        warps=4,
        n_per_cta=16,
        rmsnorm_weight_dtype="bfloat16",
    )
    runner_fp32, _ = _mxfp4_rmsnorm_runner(
        monkeypatch,
        n=n,
        in_features=in_features,
        padded_k=padded_k,
        max_rows=max_rows,
        split_k=1,
        warps=4,
        n_per_cta=16,
        rmsnorm_weight_dtype="float32",
    )
    spies = _install_runner_spies(monkeypatch, nv_tc)

    nt = (n + 127) // 128
    k_blocks4 = ((padded_k // 32) + 3) // 4
    scale_elements = nt * k_blocks4 * 512
    base = dict(
        source=_as_cuda_tensor(
            torch.zeros((rows, in_features), dtype=torch.bfloat16)
        ),
        values=_as_cuda_tensor(
            torch.zeros((n, padded_k // 2), dtype=torch.uint8)
        ),
        scale_bytes=_as_cuda_tensor(
            torch.zeros(scale_elements, dtype=torch.uint8)
        ),
        global_scale=None,
        output=_as_cuda_tensor(
            torch.zeros((rows, n), dtype=torch.bfloat16)
        ),
        scratch=None,
        flags=None,
        stream=0,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros(in_features, dtype=torch.bfloat16)
        ),
        rmsnorm_eps=1e-6,
    )

    def reject(runner=runner_bf16, **overrides):
        params = dict(base)
        params.update(overrides)
        _clear_runner_spies(spies)
        with pytest.raises(ValueError):
            runner(
                params["source"],
                params["values"],
                params["scale_bytes"],
                params["global_scale"],
                params["output"],
                params["scratch"],
                params["flags"],
                params["stream"],
                rmsnorm_weight=params["rmsnorm_weight"],
                rmsnorm_eps=params["rmsnorm_eps"],
            )
        assert spies["make_ptr"] == []
        assert spies["zero"] == []
        assert spies["run"] == []
        assert spies["converted"] == []
        assert spies["device_contexts"] == []

    # Missing/invalid weight.
    reject(rmsnorm_weight=None)
    reject(runner_fp32, rmsnorm_weight=base["rmsnorm_weight"])
    reject(
        runner_bf16,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros(in_features, dtype=torch.float32)
        ),
    )
    reject(runner_bf16, rmsnorm_weight=base["rmsnorm_weight"].to(torch.float16))
    reject(
        runner_bf16,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros(in_features - 1, dtype=torch.bfloat16)
        ),
    )
    reject(
        runner_bf16,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros((1, in_features), dtype=torch.bfloat16)
        ),
    )
    reject(
        runner_bf16,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros(in_features, dtype=torch.bfloat16), 1
        ),
    )
    reject(
        runner_bf16,
        rmsnorm_weight=_as_misaligned_cuda_tensor(
            torch.zeros(in_features, dtype=torch.bfloat16)
        ),
    )
    reject(
        runner_bf16,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros(2 * in_features, dtype=torch.bfloat16)[::2]
        ),
    )

    # Invalid eps.
    for bad_eps in (-1e-6, float("nan"), float("inf"), True, "bad"):
        reject(rmsnorm_eps=bad_eps)

    # Source shape/dtype/stride/alignment/device and row gap.
    reject(
        source=_as_cuda_tensor(
            torch.zeros((in_features, rows), dtype=torch.bfloat16).T
        )
    )
    reject(
        source=_as_cuda_tensor(
            torch.zeros((rows, in_features - 8), dtype=torch.bfloat16)
        )
    )
    reject(
        source=_as_cuda_tensor(
            torch.zeros((max_rows + 1, in_features), dtype=torch.bfloat16)
        )
    )
    reject(
        source=_as_cuda_tensor(
            torch.zeros((rows, in_features), dtype=torch.float16)
        )
    )
    reject(
        source=_as_misaligned_cuda_tensor(
            torch.zeros((rows, in_features), dtype=torch.bfloat16)
        )
    )
    reject(
        source=_as_cuda_tensor(
            torch.zeros((rows, in_features), dtype=torch.bfloat16), 1
        )
    )
    bad_source_stride = torch.zeros(
        (rows, in_features + 4), dtype=torch.bfloat16
    )[:, :in_features]
    reject(source=_as_cuda_tensor(bad_source_stride))
    bad_source_inner = torch.zeros(
        (rows, 2 * in_features), dtype=torch.bfloat16
    )[:, ::2]
    reject(source=_as_cuda_tensor(bad_source_inner))

    # Weight values.
    reject(
        values=_as_cuda_tensor(
            torch.zeros((n, padded_k // 2), dtype=torch.int8)
        )
    )
    reject(
        values=_as_cuda_tensor(
            torch.zeros((n - 1, padded_k // 2), dtype=torch.uint8)
        )
    )
    reject(
        values=_as_cuda_tensor(
            torch.zeros((padded_k // 2, n), dtype=torch.uint8).T
        )
    )
    reject(
        values=_as_misaligned_cuda_tensor(
            torch.zeros((n, padded_k // 2), dtype=torch.uint8)
        )
    )
    reject(
        values=_as_cuda_tensor(
            torch.zeros((n, padded_k // 2), dtype=torch.uint8), 1
        )
    )
    values_backing = torch.zeros(
        n * (padded_k // 2) + 4, dtype=torch.uint8
    )
    reject(
        values=_as_cuda_tensor(
            values_backing[1 : 1 + n * (padded_k // 2)].view(
                n, padded_k // 2
            )
        )
    )

    # Scale storage: flat/swizzled shape/contiguity/dtype/alignment.
    reject(
        scale_bytes=_as_cuda_tensor(
            torch.zeros(scale_elements - 1, dtype=torch.uint8)
        )
    )
    reject(
        scale_bytes=_as_cuda_tensor(
            torch.zeros(scale_elements, dtype=torch.int8)
        )
    )
    reject(
        scale_bytes=_as_cuda_tensor(
            torch.zeros(2 * scale_elements, dtype=torch.uint8)[::2]
        )
    )
    bad_scale_6d_noncontig = torch.zeros(
        (64, 4, nt, 4, k_blocks4, 1), dtype=torch.uint8
    )[::2]
    reject(scale_bytes=_as_cuda_tensor(bad_scale_6d_noncontig))
    reject(
        scale_bytes=_as_cuda_tensor(
            torch.zeros(
                (32, 4, nt, 4, k_blocks4, 2), dtype=torch.uint8
            )
        )
    )
    reject(
        scale_bytes=_as_misaligned_cuda_tensor(
            torch.zeros(scale_elements, dtype=torch.uint8)
        )
    )
    scale_backing = torch.zeros(scale_elements + 4, dtype=torch.uint8)
    reject(
        scale_bytes=_as_cuda_tensor(scale_backing[1 : 1 + scale_elements])
    )
    reject(
        scale_bytes=_as_cuda_tensor(
            torch.zeros(scale_elements, dtype=torch.uint8), 1
        )
    )

    # Output shape/dtype/stride/alignment/device.
    reject(
        output=_as_cuda_tensor(
            torch.zeros((rows, n + 1), dtype=torch.bfloat16)
        )
    )
    reject(
        output=_as_cuda_tensor(
            torch.zeros((rows, n), dtype=torch.float32)
        )
    )
    reject(
        output=_as_cuda_tensor(
            torch.zeros((rows, 2 * n), dtype=torch.bfloat16)[:, ::2]
        )
    )
    reject(
        output=_as_misaligned_cuda_tensor(
            torch.zeros((rows, n), dtype=torch.bfloat16)
        )
    )
    reject(
        output=_as_cuda_tensor(
            torch.zeros((rows, n), dtype=torch.bfloat16), 1
        )
    )

    # Row count > max_m and m==0 capacity check.
    reject(
        source=_as_cuda_tensor(
            torch.zeros((max_rows + 1, in_features), dtype=torch.bfloat16)
        ),
        output=_as_cuda_tensor(
            torch.zeros((max_rows + 1, n), dtype=torch.bfloat16)
        ),
    )
    reject(
        source=_as_cuda_tensor(
            torch.zeros((0, in_features), dtype=torch.bfloat16)
        ),
        output=_as_cuda_tensor(torch.zeros((0, n), dtype=torch.bfloat16)),
    )


def test_mxfp4_rmsnorm_runner_rejects_overlaps_and_splitk_workspace(
    monkeypatch,
) -> None:
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    n, in_features, padded_k, rows, max_rows = 512, 512, 512, 4, 8
    runner, _ = _mxfp4_rmsnorm_runner(
        monkeypatch,
        n=n,
        in_features=in_features,
        padded_k=padded_k,
        max_rows=max_rows,
        split_k=1,
        warps=4,
        n_per_cta=16,
        rmsnorm_weight_dtype="bfloat16",
    )
    split_runner, _ = _mxfp4_rmsnorm_runner(
        monkeypatch,
        n=n,
        in_features=in_features,
        padded_k=padded_k,
        max_rows=max_rows,
        split_k=2,
        warps=4,
        n_per_cta=16,
        rmsnorm_weight_dtype="bfloat16",
    )
    spies = _install_runner_spies(monkeypatch, nv_tc)

    scale_elements = (
        (n + 127) // 128 * (((padded_k // 32) + 3) // 4) * 512
    )
    base = dict(
        source=_as_cuda_tensor(
            torch.zeros((rows, in_features), dtype=torch.bfloat16)
        ),
        values=_as_cuda_tensor(
            torch.zeros((n, padded_k // 2), dtype=torch.uint8)
        ),
        scale_bytes=_as_cuda_tensor(
            torch.zeros(scale_elements, dtype=torch.uint8)
        ),
        global_scale=None,
        output=_as_cuda_tensor(
            torch.zeros((rows, n), dtype=torch.bfloat16)
        ),
        scratch=None,
        flags=None,
        stream=0,
        rmsnorm_weight=_as_cuda_tensor(
            torch.zeros(in_features, dtype=torch.bfloat16)
        ),
        rmsnorm_eps=1e-6,
    )

    def reject(runner_=runner, **overrides):
        params = dict(base)
        params.update(overrides)
        _clear_runner_spies(spies)
        with pytest.raises(ValueError):
            runner_(
                params["source"],
                params["values"],
                params["scale_bytes"],
                params["global_scale"],
                params["output"],
                params["scratch"],
                params["flags"],
                params["stream"],
                rmsnorm_weight=params["rmsnorm_weight"],
                rmsnorm_eps=params["rmsnorm_eps"],
            )
        assert spies["make_ptr"] == []
        assert spies["zero"] == []
        assert spies["run"] == []
        assert spies["converted"] == []
        assert spies["device_contexts"] == []

    operand_specs = {
        "source": ((rows, in_features), torch.bfloat16),
        "values": ((n, padded_k // 2), torch.uint8),
        "scale_bytes": ((scale_elements,), torch.uint8),
        "rmsnorm_weight": ((in_features,), torch.bfloat16),
        "output": ((rows, n), torch.bfloat16),
    }
    partials_bytes = nv_tc.nvfp4_tc_gemv_partials_bytes(8, n, 2, 16)
    flags_bytes = nv_tc.nvfp4_tc_gemv_flags_bytes(n, 2, 16)
    required_workspace = nv_tc.nvfp4_tc_gemv_workspace_bytes(
        8, n, 2, 16
    )
    valid_scratch = _as_cuda_tensor(
        torch.zeros(partials_bytes, dtype=torch.uint8)
    )
    valid_flags = _as_cuda_tensor(
        torch.zeros(flags_bytes // 4, dtype=torch.uint32)
    )

    # Split-K workspace presence/size/dtype/alignment and valid paths.
    reject(split_runner, scratch=None, flags=None)
    reject(
        split_runner,
        scratch=_as_cuda_tensor(
            torch.zeros(required_workspace - 1, dtype=torch.uint8)
        ),
        flags=None,
    )
    reject(
        split_runner,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros(max(1, flags_bytes // 4 - 1), dtype=torch.uint32)
        ),
    )
    reject(
        split_runner,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros(flags_bytes // 4, dtype=torch.int32)
        ),
    )
    reject(
        split_runner,
        scratch=valid_scratch,
        flags=_as_cuda_tensor(
            torch.zeros(2 * (flags_bytes // 4), dtype=torch.uint32)[::2]
        ),
    )
    reject(
        split_runner,
        scratch=_as_misaligned_cuda_tensor(
            torch.zeros(required_workspace, dtype=torch.uint8)
        ),
        flags=None,
    )
    reject(
        split_runner,
        scratch=valid_scratch,
        flags=_as_misaligned_cuda_tensor(
            torch.zeros(flags_bytes // 4, dtype=torch.uint32)
        ),
    )
    reject(split_runner, scratch="bad", flags=None)

    _clear_runner_spies(spies)
    split_runner(
        base["source"],
        base["values"],
        base["scale_bytes"],
        base["global_scale"],
        base["output"],
        valid_scratch,
        valid_flags,
        0,
        rmsnorm_weight=base["rmsnorm_weight"],
        rmsnorm_eps=base["rmsnorm_eps"],
    )
    assert len(spies["run"]) == 1
    assert spies["zero"] == []

    combined = _as_cuda_tensor(
        torch.zeros(required_workspace, dtype=torch.uint8)
    )
    _clear_runner_spies(spies)
    split_runner(
        base["source"],
        base["values"],
        base["scale_bytes"],
        base["global_scale"],
        base["output"],
        combined,
        None,
        0,
        rmsnorm_weight=base["rmsnorm_weight"],
        rmsnorm_eps=base["rmsnorm_eps"],
    )
    assert len(spies["run"]) == 1
    assert len(spies["zero"]) == 1
    zeroed, zero_stream = spies["zero"][0][0][:2]
    assert zeroed.dtype is torch.uint32
    assert zeroed.numel() == flags_bytes // 4
    assert int(zeroed.data_ptr()) == int(combined.data_ptr()) + partials_bytes
    assert zero_stream == 0

    # Pairwise overlaps: output/scratch/flags vs inputs and scratch vs flags.
    for operand_name, operand_spec in operand_specs.items():
        if operand_name == "output":
            continue
        _, (out_ov, operand_ov) = _make_overlap_views(
            operand_specs["output"], operand_spec
        )
        reject(output=out_ov, **{operand_name: operand_ov})
        _, (scratch_ov, operand_ov) = _make_overlap_views(
            ((partials_bytes,), torch.uint8), operand_spec
        )
        reject(
            split_runner,
            scratch=scratch_ov,
            flags=valid_flags,
            **{operand_name: operand_ov},
        )
        _, (flags_ov, operand_ov) = _make_overlap_views(
            ((flags_bytes // 4,), torch.uint32), operand_spec
        )
        reject(
            split_runner,
            scratch=valid_scratch,
            flags=flags_ov,
            **{operand_name: operand_ov},
        )
        _, (combined_ov, operand_ov) = _make_overlap_views(
            ((required_workspace,), torch.uint8), operand_spec
        )
        reject(
            split_runner,
            scratch=combined_ov,
            flags=None,
            **{operand_name: operand_ov},
        )

    _, (scratch_ov, flags_ov) = _make_overlap_views(
        ((partials_bytes,), torch.uint8), ((flags_bytes // 4,), torch.uint32)
    )
    reject(split_runner, scratch=scratch_ov, flags=flags_ov)
    _, (scratch_ov, out_ov) = _make_overlap_views(
        ((partials_bytes,), torch.uint8), operand_specs["output"]
    )
    reject(split_runner, scratch=scratch_ov, flags=valid_flags, output=out_ov)
    _, (flags_ov, out_ov) = _make_overlap_views(
        ((flags_bytes // 4,), torch.uint32), operand_specs["output"]
    )
    reject(split_runner, scratch=valid_scratch, flags=flags_ov, output=out_ov)
    _, (combined_ov, out_ov) = _make_overlap_views(
        ((required_workspace,), torch.uint8), operand_specs["output"]
    )
    reject(split_runner, scratch=combined_ov, flags=None, output=out_ov)


def test_mxfp4_rmsnorm_runner_stream_locality_fails_closed(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    runner, _ = _mxfp4_rmsnorm_runner(
        monkeypatch,
        n=512,
        in_features=512,
        padded_k=512,
        max_rows=8,
        split_k=1,
        warps=4,
        n_per_cta=16,
        rmsnorm_weight_dtype="bfloat16",
    )
    spies = _install_runner_spies(monkeypatch, nv_tc)
    scale_elements = (
        (512 + 127) // 128 * (((512 // 32) + 3) // 4) * 512
    )
    source = _as_cuda_tensor(
        torch.zeros((4, 512), dtype=torch.bfloat16)
    )
    values = _as_cuda_tensor(
        torch.zeros((512, 256), dtype=torch.uint8)
    )
    scale_bytes = _as_cuda_tensor(
        torch.zeros(scale_elements, dtype=torch.uint8)
    )
    output = _as_cuda_tensor(
        torch.zeros((4, 512), dtype=torch.bfloat16)
    )
    rmsnorm_weight = _as_cuda_tensor(
        torch.zeros(512, dtype=torch.bfloat16)
    )

    def invoke(stream):
        runner(
            source,
            values,
            scale_bytes,
            None,
            output,
            None,
            None,
            stream,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=1e-6,
        )

    _exercise_stream_locality_matrix(
        mod=nv_tc, monkeypatch=monkeypatch, invoke=invoke, spies=spies
    )


def test_mxfp4_rmsnorm_runner_dsmem_require_min_compute_sms(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc

    runner, _ = _mxfp4_rmsnorm_runner(
        monkeypatch,
        n=512,
        in_features=512,
        padded_k=512,
        max_rows=8,
        split_k=2,
        warps=4,
        n_per_cta=16,
        use_pdl=False,
        use_dsmem=True,
        rmsnorm_weight_dtype="bfloat16",
    )
    spies = _install_runner_spies(monkeypatch, nv_tc)
    scale_elements = (
        (512 + 127) // 128 * (((512 // 32) + 3) // 4) * 512
    )
    source = _as_cuda_tensor(
        torch.zeros((4, 512), dtype=torch.bfloat16)
    )
    values = _as_cuda_tensor(
        torch.zeros((512, 256), dtype=torch.uint8)
    )
    scale_bytes = _as_cuda_tensor(
        torch.zeros(scale_elements, dtype=torch.uint8)
    )
    output = _as_cuda_tensor(
        torch.zeros((4, 512), dtype=torch.bfloat16)
    )
    rmsnorm_weight = _as_cuda_tensor(
        torch.zeros(512, dtype=torch.bfloat16)
    )

    def invoke(stream=0):
        runner(
            source,
            values,
            scale_bytes,
            None,
            output,
            None,
            None,
            stream,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=1e-6,
        )

    _clear_runner_spies(spies)
    invoke(0)
    assert len(spies["run"]) == 1
    assert spies["zero"] == []
    assert spies["require"] == [
        (
            (2,),
            {
                "device": torch.device("cuda", 0),
                "stream": 0,
                "owner": "MXFP4TCGemv(rmsnorm,dsmem)",
            },
        )
    ]

    def raise_require(*args, **kwargs):
        spies["require"].append((args, kwargs))
        raise ValueError("dsmem needs 2 SMs")

    monkeypatch.setattr(nv_tc, "require_min_compute_sms", raise_require)
    _clear_runner_spies(spies)
    with pytest.raises(ValueError, match="dsmem needs 2 SMs"):
        invoke(0)
    assert len(spies["require"]) == 1
    assert spies["run"] == []
    assert spies["make_ptr"] == []
    assert spies["zero"] == []


# ---------------------------------------------------------------------------
# blockscaled custom ops, prep, and mm validation
# ---------------------------------------------------------------------------


def test_blockscaled_ops_rmsnorm_schemas_and_fake_meta_shapes() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.gemm.blockscaled import _ops as bs_ops

    expected = {
        "blockscaled_bf16_rmsnorm": (
            "b12x::blockscaled_bf16_rmsnorm(Tensor source, Tensor values, "
            "Tensor scales, Tensor? global_scale, Tensor? activation_scale, "
            "Tensor rmsnorm_weight, float rmsnorm_eps, str global_scale_kind, "
            "SymInt? stream, SymInt plan_handle, str required_mode, "
            "SymInt? expected_m=None) -> Tensor",
            set(),
        ),
        "blockscaled_bf16_rmsnorm_workspace": (
            "b12x::blockscaled_bf16_rmsnorm_workspace(Tensor source, "
            "Tensor values, Tensor scales, Tensor? global_scale, "
            "Tensor? activation_scale, Tensor(a5!) workspace, "
            "Tensor rmsnorm_weight, float rmsnorm_eps, str global_scale_kind, "
            "SymInt? stream, SymInt plan_handle, str required_mode, "
            "SymInt? expected_m=None) -> Tensor",
            {"workspace"},
        ),
        "blockscaled_bf16_rmsnorm_out": (
            "b12x::blockscaled_bf16_rmsnorm_out(Tensor source, Tensor values, "
            "Tensor scales, Tensor? global_scale, Tensor? activation_scale, "
            "Tensor(a5!) out, Tensor rmsnorm_weight, float rmsnorm_eps, "
            "str global_scale_kind, SymInt? stream, SymInt plan_handle, "
            "str required_mode, SymInt? expected_m=None) -> ()",
            {"out"},
        ),
        "blockscaled_bf16_rmsnorm_out_workspace": (
            "b12x::blockscaled_bf16_rmsnorm_out_workspace(Tensor source, "
            "Tensor values, Tensor scales, Tensor? global_scale, "
            "Tensor? activation_scale, Tensor(a5!) out, "
            "Tensor(a6!) workspace, Tensor rmsnorm_weight, float rmsnorm_eps, "
            "str global_scale_kind, SymInt? stream, SymInt plan_handle, "
            "str required_mode, SymInt? expected_m=None) -> ()",
            {"out", "workspace"},
        ),
    }
    for name, (schema_str, mutated) in expected.items():
        assert hasattr(torch.ops.b12x, name)
        schema = getattr(torch.ops.b12x, name).default._schema
        assert str(schema) == schema_str
        actual_mutated = {
            arg.name for arg in schema.arguments if arg.is_write
        }
        assert actual_mutated == mutated
        assert schema.is_mutable is bool(mutated)

    for name in (
        "_functional_rmsnorm",
        "_functional_rmsnorm_workspace",
        "_out_rmsnorm",
        "_out_workspace_rmsnorm",
    ):
        assert callable(getattr(bs_ops, name))

    def operands(device=None, *, fake=False):
        kwargs = {} if device is None else {"device": device}
        # [3072, 1280] MXFP4 scale storage: ceil(3072/128) * ceil((1280/32)/4) * 512 = 122,880.
        scale_count = ((3072 + 127) // 128) * (((1280 // 32) + 3) // 4) * 512
        assert scale_count == 122880
        if fake:
            source = torch.empty((4, 1280), dtype=torch.bfloat16)
            values = torch.empty((3072, 640), dtype=torch.uint8)
            scales = torch.empty((scale_count,), dtype=torch.uint8)
            rmsnorm_weight = torch.empty((1280,), dtype=torch.bfloat16)
            workspace = torch.empty((1024,), dtype=torch.uint8)
            out = torch.empty((4, 3072), dtype=torch.bfloat16)
        else:
            source = torch.empty(
                (4, 1280), dtype=torch.bfloat16, **kwargs
            )
            values = torch.empty((3072, 640), dtype=torch.uint8, **kwargs)
            scales = torch.empty((scale_count,), dtype=torch.uint8, **kwargs)
            rmsnorm_weight = torch.empty(
                (1280,), dtype=torch.bfloat16, **kwargs
            )
            workspace = torch.empty((1024,), dtype=torch.uint8, **kwargs)
            out = torch.empty((4, 3072), dtype=torch.bfloat16, **kwargs)
        return source, values, scales, rmsnorm_weight, workspace, out

    def check_ops(*, fake: bool):
        source, values, scales, rmsnorm_weight, workspace, out = operands(
            None if fake else "meta", fake=fake
        )
        result = torch.ops.b12x.blockscaled_bf16_rmsnorm(
            source,
            values,
            scales,
            None,
            None,
            rmsnorm_weight,
            1e-6,
            "none",
            None,
            0,
            "any",
            None,
        )
        assert tuple(result.shape) == (4, 3072)
        assert result.dtype == torch.bfloat16
        result_ws = torch.ops.b12x.blockscaled_bf16_rmsnorm_workspace(
            source,
            values,
            scales,
            None,
            None,
            workspace,
            rmsnorm_weight,
            1e-6,
            "none",
            None,
            0,
            "any",
            None,
        )
        assert tuple(result_ws.shape) == (4, 3072)
        assert result_ws.dtype == torch.bfloat16
        assert (
            torch.ops.b12x.blockscaled_bf16_rmsnorm_out(
                source,
                values,
                scales,
                None,
                None,
                out,
                rmsnorm_weight,
                1e-6,
                "none",
                None,
                0,
                "any",
                None,
            )
            is None
        )
        assert (
            torch.ops.b12x.blockscaled_bf16_rmsnorm_out_workspace(
                source,
                values,
                scales,
                None,
                None,
                out,
                workspace,
                rmsnorm_weight,
                1e-6,
                "none",
                None,
                0,
                "any",
                None,
            )
            is None
        )

    with FakeTensorMode():
        check_ops(fake=True)
    check_ops(fake=False)


def test_blockscaled_ops_linear_rmsnorm_stream_validation_before_custom_ops(
    monkeypatch,
) -> None:
    from b12x.gemm.blockscaled import _ops as bs_ops

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    op_names = (
        "blockscaled_bf16_rmsnorm",
        "blockscaled_bf16_rmsnorm_workspace",
        "blockscaled_bf16_rmsnorm_out",
        "blockscaled_bf16_rmsnorm_out_workspace",
    )
    invoked = []
    for name in op_names:
        monkeypatch.setattr(
            torch.ops.b12x,
            name,
            lambda *args, _name=name, **kwargs: invoked.append(
                (_name, args, kwargs)
            )
            or "sentinel",
        )

    source = _as_cuda_tensor(
        torch.zeros((4, 1280), dtype=torch.bfloat16)
    )
    rmsnorm_weight = _as_cuda_tensor(
        torch.zeros((1280,), dtype=torch.bfloat16)
    )
    values = _as_cuda_tensor(
        torch.zeros((3072, 640), dtype=torch.uint8)
    )
    scales = _as_cuda_tensor(torch.zeros((122880,), dtype=torch.uint8))
    out = _as_cuda_tensor(
        torch.zeros((4, 3072), dtype=torch.bfloat16)
    )
    workspace = _as_cuda_tensor(torch.zeros((1024,), dtype=torch.uint8))

    wrong_device = MagicMock(spec=torch.cuda.Stream)
    wrong_device.device = torch.device("cuda", 1)
    wrong_device.cuda_stream = 0x1000

    for bad_stream in (
        wrong_device,
        True,
        -1,
        SimpleNamespace(cuda_stream=0x1234),
        object(),
    ):
        invoked.clear()
        with pytest.raises(ValueError):
            bs_ops.linear(
                source,
                values,
                scales,
                None,
                plan=SimpleNamespace(handle=0),
                global_scale_kind="none",
                out=out,
                rmsnorm_weight=rmsnorm_weight,
                stream=bad_stream,
            )
        assert invoked == []
        invoked.clear()
        with pytest.raises(ValueError):
            bs_ops.linear(
                source,
                values,
                scales,
                None,
                plan=SimpleNamespace(handle=0),
                global_scale_kind="none",
                workspace=workspace,
                rmsnorm_weight=rmsnorm_weight,
                stream=bad_stream,
            )
        assert invoked == []

    # Valid stream=0 reaches the functional custom op with the stream int.
    invoked.clear()
    result = bs_ops.linear(
        source,
        values,
        scales,
        None,
        plan=SimpleNamespace(handle=0),
        global_scale_kind="none",
        rmsnorm_weight=rmsnorm_weight,
        stream=0,
    )
    assert result == "sentinel"
    assert len(invoked) == 1
    assert invoked[0][0] == "blockscaled_bf16_rmsnorm"
    assert invoked[0][1][8] == 0


def test_blockscaled_ops_linear_unfused_stream_forwarding_all_four_paths(
    monkeypatch,
) -> None:
    from b12x.gemm.blockscaled import _ops as bs_ops

    op_names = (
        "blockscaled_bf16",
        "blockscaled_bf16_workspace",
        "blockscaled_bf16_out",
        "blockscaled_bf16_out_workspace",
    )
    calls = []
    for name in op_names:

        def fake_op(*args, _name=name, **kwargs):
            calls.append((_name, args, kwargs))
            return f"sentinel-{_name}"

        monkeypatch.setattr(torch.ops.b12x, name, fake_op)

    source = _as_cuda_tensor(torch.zeros((4, 1280), dtype=torch.bfloat16))
    values = _as_cuda_tensor(torch.zeros((3072, 640), dtype=torch.uint8))
    scales = _as_cuda_tensor(torch.zeros((122880,), dtype=torch.uint8))
    out = _as_cuda_tensor(torch.zeros((4, 3072), dtype=torch.bfloat16))
    workspace = _as_cuda_tensor(torch.zeros((1024,), dtype=torch.uint8))
    plan = SimpleNamespace(handle=0)
    stream = SimpleNamespace(cuda_stream=0x1234)
    expected_stream_int = 0x1234

    cases = (
        (
            "blockscaled_bf16",
            None,
            None,
            "sentinel-blockscaled_bf16",
            (
                source,
                values,
                scales,
                None,
                None,
                "none",
                expected_stream_int,
                0,
                "any",
                None,
            ),
        ),
        (
            "blockscaled_bf16_workspace",
            None,
            workspace,
            "sentinel-blockscaled_bf16_workspace",
            (
                source,
                values,
                scales,
                None,
                None,
                workspace,
                "none",
                expected_stream_int,
                0,
                "any",
                None,
            ),
        ),
        (
            "blockscaled_bf16_out",
            out,
            None,
            out,
            (
                source,
                values,
                scales,
                None,
                None,
                out,
                "none",
                expected_stream_int,
                0,
                "any",
                None,
            ),
        ),
        (
            "blockscaled_bf16_out_workspace",
            out,
            workspace,
            out,
            (
                source,
                values,
                scales,
                None,
                None,
                out,
                workspace,
                "none",
                expected_stream_int,
                0,
                "any",
                None,
            ),
        ),
    )
    for name, case_out, case_workspace, expected_result, expected_args in cases:
        calls.clear()
        result = bs_ops.linear(
            source,
            values,
            scales,
            None,
            plan=plan,
            global_scale_kind="none",
            out=case_out,
            workspace=case_workspace,
            stream=stream,
            rmsnorm_weight=None,
        )
        if isinstance(expected_result, torch.Tensor):
            assert result is expected_result
        else:
            assert result == expected_result
        assert len(calls) == 1
        called_name, args, kwargs = calls[0]
        assert called_name == name
        assert kwargs == {}
        assert len(args) == len(expected_args)
        for got, expected_arg in zip(args, expected_args):
            if isinstance(expected_arg, torch.Tensor):
                assert got is expected_arg
            else:
                assert got == expected_arg


def test_blockscaled_query_from_call_and_mm_rmsnorm_validation() -> None:
    from b12x.gemm.blockscaled import _linear as bs_linear
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._a16 import (
        MXFP4LinearWeight,
        NVFP4LinearWeight,
    )
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled._linear import (
        MXFP8LinearWeight,
        TensorFP8LinearWeight,
    )
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    source = torch.zeros((4, 1280), dtype=torch.bfloat16)
    weight = _make_mxfp4_linear_weight()
    rw_bf16 = torch.zeros(1280, dtype=torch.bfloat16)
    rw_fp32 = torch.zeros(1280, dtype=torch.float32)

    query = bs_prep.query_from_call(source, weight, rmsnorm_weight=rw_bf16)
    assert isinstance(query, BlockscaledQuery)
    assert query.rmsnorm_weight_dtype == "bfloat16"
    assert query.recipe == "mxfp4"
    assert query.in_features == 1280
    assert query.padded_in_features == 1280
    assert query.out_features == 3072
    query_named = bs_prep.query_from_call(
        source, weight, rmsnorm_weight_dtype="bfloat16"
    )
    assert query_named.rmsnorm_weight_dtype == "bfloat16"
    query_fp32 = bs_prep.query_from_call(
        source, weight, rmsnorm_weight=rw_fp32
    )
    assert query_fp32.rmsnorm_weight_dtype == "float32"
    assert (
        bs_prep.query_from_call(
            source, weight, rmsnorm_weight_dtype=torch.float32
        ).rmsnorm_weight_dtype
        == "float32"
    )
    with pytest.raises(ValueError, match="conflicts"):
        bs_prep.query_from_call(
            source,
            weight,
            rmsnorm_weight=rw_bf16,
            rmsnorm_weight_dtype="float32",
        )
    with pytest.raises(ValueError, match="conflicts"):
        bs_prep.query_from_call(
            source,
            weight,
            rmsnorm_weight=rw_fp32,
            rmsnorm_weight_dtype="bfloat16",
        )
    with pytest.raises(ValueError):
        bs_prep.query_from_call(
            source,
            weight,
            rmsnorm_weight=torch.zeros(1280, dtype=torch.float16),
        )
    with pytest.raises(ValueError):
        bs_prep.query_from_call(
            source, weight, rmsnorm_weight_dtype="float16"
        )

    # General padded K: logical K=1248 fits stored K=1280.
    source_1248 = torch.zeros((4, 1248), dtype=torch.bfloat16)
    weight_1248 = _make_mxfp4_linear_weight(
        in_features=1248,
        out_features=3072,
        padded_in_features=1280,
    )
    query_1248 = bs_prep.query_from_call(
        source_1248,
        weight_1248,
        rmsnorm_weight=torch.zeros(1248, dtype=torch.bfloat16),
    )
    assert query_1248.in_features == 1248
    assert query_1248.padded_in_features == 1280
    assert query_1248.rmsnorm_weight_dtype == "bfloat16"

    # Non-MXFP4 weights reject fused RMSNorm in query_from_call.
    tfp8 = TensorFP8LinearWeight(
        values=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
        scale_mma=torch.zeros((1,), dtype=torch.uint8),
        block_scale=torch.ones(1),
        output_scale=torch.ones(1),
        in_features=128,
        padded_in_features=128,
        out_features=128,
    )
    src_128 = torch.zeros((4, 128), dtype=torch.bfloat16)
    rw_128 = torch.zeros(128, dtype=torch.bfloat16)
    for kwargs in (
        {"rmsnorm_weight": rw_128},
        {"rmsnorm_weight_dtype": "bfloat16"},
    ):
        with pytest.raises(ValueError, match="MXFP4"):
            bs_prep.query_from_call(src_128, tfp8, **kwargs)

    nvfp4 = NVFP4LinearWeight(
        values=torch.zeros((3072, 640), dtype=torch.uint8),
        scale_mma=torch.zeros((1,), dtype=torch.uint8),
        global_scale=torch.ones(1),
        global_scale_kind="multiplier",
        in_features=1280,
        out_features=3072,
    )
    mxfp8_weight = MXFP8LinearWeight(
        MXFP8Rows(
            values=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
            scale_rows=None,
            scale_mma=torch.zeros((1,), dtype=torch.uint8),
        ),
        128,
        128,
        128,
    )
    for bad_rhs in (nvfp4, tfp8, mxfp8_weight):
        src_bad = torch.zeros((4, bad_rhs.in_features), dtype=torch.bfloat16)
        rw_bad = torch.zeros(bad_rhs.in_features, dtype=torch.bfloat16)
        for kwargs in (
            {"rmsnorm_weight": rw_bad},
            {"rmsnorm_weight_dtype": "bfloat16"},
        ):
            with pytest.raises(ValueError, match="MXFP4"):
                bs_prep.query_from_call(src_bad, bad_rhs, **kwargs)
        with pytest.raises(ValueError, match="MXFP4"):
            bs_linear.blockscaled_mm(
                src_bad,
                bad_rhs,
                rmsnorm_weight=rw_bad,
            )

    bf16_plan = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp4",
            num_tokens=4,
            in_features=1280,
            padded_in_features=1280,
            out_features=3072,
            rmsnorm_weight_dtype="bfloat16",
        )
    )
    with pytest.raises(ValueError, match="requires rmsnorm_weight"):
        bs_linear.blockscaled_mm(source, weight, plan=bf16_plan)
    with pytest.raises(ValueError, match="rmsnorm_weight_dtype differs"):
        bs_linear.blockscaled_mm(
            source, weight, plan=bf16_plan, rmsnorm_weight=rw_fp32
        )
    fp32_plan = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp4",
            num_tokens=4,
            in_features=1280,
            padded_in_features=1280,
            out_features=3072,
            rmsnorm_weight_dtype="float32",
        )
    )
    with pytest.raises(ValueError, match="rmsnorm_weight_dtype differs"):
        bs_linear.blockscaled_mm(
            source, weight, plan=fp32_plan, rmsnorm_weight=rw_bf16
        )

    # Overlap of out/bias with rmsnorm_weight rejects before dispatch.
    src_cuda = _as_cuda_tensor(
        torch.zeros((4, 1280), dtype=torch.bfloat16)
    )
    _, (out_ov, rw_ov) = _make_overlap_views(
        ((4, 3072), torch.bfloat16), ((1280,), torch.bfloat16)
    )
    with pytest.raises(ValueError, match="out must not overlap rmsnorm_weight"):
        bs_linear.blockscaled_mm(
            src_cuda, weight, out=out_ov, rmsnorm_weight=rw_ov
        )
    _, (bias_ov, rw_ov) = _make_overlap_views(
        ((3072,), torch.bfloat16), ((1280,), torch.bfloat16)
    )
    with pytest.raises(ValueError, match="bias must not overlap rmsnorm_weight"):
        bs_linear.blockscaled_mm(
            src_cuda, weight, bias=bias_ov, rmsnorm_weight=rw_ov
        )


def test_blockscaled_packed_state_run_rmsnorm_validation() -> None:
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
    )

    n, k, m = 3072, 1280, 4
    query = BlockscaledQuery(
        recipe="mxfp4",
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode="a16",
        rmsnorm_weight_dtype="bfloat16",
    )
    config = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=1,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    gemm_calls = []
    state = bs_prep._PackedExecutionState(
        query=query,
        config=config,
        device=torch.device("cuda", 0),
        programs={"gemm": lambda *a, **kw: gemm_calls.append((a, kw))},
        dense=None,
        alpha_one=None,
        offsets=None,
        required_workspace=0,
    )
    source = _as_cuda_tensor(
        torch.zeros((m, k), dtype=torch.bfloat16)
    )
    values = _as_cuda_tensor(
        torch.zeros((n, k // 2), dtype=torch.uint8)
    )
    nt = (n + 127) // 128
    k_blocks4 = ((k // 32) + 3) // 4
    scales = _as_cuda_tensor(
        torch.zeros((nt * k_blocks4 * 512,), dtype=torch.uint8)
    )
    rw_bf16 = _as_cuda_tensor(
        torch.zeros((k,), dtype=torch.bfloat16)
    )
    rw_fp32 = _as_cuda_tensor(
        torch.zeros((k,), dtype=torch.float32)
    )
    bad_stream = MagicMock(spec=torch.cuda.Stream)
    bad_stream.device = torch.device("cuda", 1)
    bad_stream.cuda_stream = 0x1000

    with pytest.raises(ValueError, match="stream must reside on cuda:0, got cuda:1"):
        state.run(
            source,
            values,
            scales,
            None,
            out=None,
            stream=bad_stream,
            rmsnorm_weight=rw_bf16,
        )
    assert gemm_calls == []

    with pytest.raises(ValueError, match="requires rmsnorm_weight"):
        state.run(source, values, scales, None, out=None, stream=0)
    assert gemm_calls == []

    with pytest.raises(ValueError, match="rmsnorm_weight dtype"):
        state.run(
            source,
            values,
            scales,
            None,
            out=None,
            stream=0,
            rmsnorm_weight=rw_fp32,
        )
    assert gemm_calls == []

    with pytest.raises(ValueError, match="rmsnorm_eps"):
        state.run(
            source,
            values,
            scales,
            None,
            out=None,
            stream=0,
            rmsnorm_weight=rw_bf16,
            rmsnorm_eps=-1e-6,
        )
    assert gemm_calls == []



# ---------------------------------------------------------------------------
# Wave 2.1 repair regressions (W2F-01 .. W2F-09 CPU coverage)
# ---------------------------------------------------------------------------


def _mxfp4_wo_weights(
    groups: int,
    rank: int,
    group_width: int,
    hidden: int,
):
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights

    k_b = groups * rank

    def rows(num_groups, row_count, width):
        shape = (
            (row_count, width // 2)
            if num_groups == 1
            else (num_groups, row_count, width // 2)
        )
        values = _as_cuda_tensor(torch.zeros(shape, dtype=torch.uint8))
        scales = _as_cuda_tensor(
            torch.zeros(
                _mxfp4_scale_total(num_groups, row_count, width),
                dtype=torch.uint8,
            )
        )
        return MXFP8Rows(values=values, scale_rows=None, scale_mma=scales)

    return WOProjectionMXFP8Weights(
        rows(groups, rank, group_width),
        rows(1, hidden, k_b),
        groups,
        group_width,
        rank,
        hidden,
        False,
    )


def _mxfp4_reference_scale_physical(
    groups: int, rank: int, k: int
) -> torch.Tensor:
    k_blocks4 = ((int(k) // 32) + 3) // 4
    rt = (int(rank) + 127) // 128
    physical = torch.empty(
        (int(groups), rt, k_blocks4, 32, 4, 4), dtype=torch.uint8
    )
    for group in range(int(groups)):
        for row in range(int(rank)):
            for k_block in range(k_blocks4):
                exponent = 1 + (
                    (group * int(rank) + row) * k_blocks4 + k_block
                ) % 254
                physical[
                    group,
                    row // 128,
                    k_block // 4,
                    row % 32,
                    (row % 128) // 32,
                    k_block % 4,
                ] = exponent
    return physical


def _f8_128x4_offset_model(
    row: int, group_k: int, k_blocks4: int, groups: int
) -> int:
    del groups
    tile_r = row // 128
    tile_k = group_k // 4
    r_in = row % 128
    return ((tile_r * k_blocks4 + tile_k) * 32 + (r_in % 32)) * 16 + (
        (r_in // 32) * 4 + (group_k % 4)
    )


def test_w2f01_real_mxfp4_bind_bind_inv_rope_and_public_run_out(monkeypatch):
    from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import api as wo_api
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig

    groups, rank, group_width, hidden, max_tokens = 2, 1024, 4096, 5120, 2
    caps = WOProjectionScratchCaps(
        device=torch.device("cuda", 0),
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        recipe="mxfp4",
    )
    config = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=1,
        wo_a_warps=4,
        wo_b_warps=4,
        wo_a_tile_n=16,
    )
    plain_decl = wo_api.plan(caps, invocation={"operation": "plain"})
    inv_decl = wo_api.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": 8,
            "nope_dim": 448,
            "rope_dim": 64,
            "cos_sin_dtype": "float32",
        },
    )
    assert plain_decl.query.recipe == "mxfp4"
    assert inv_decl.query.recipe == "mxfp4"

    calls = {"a": 0, "b": 0}

    def make_prepared(declaration):
        def fake_a(*args, **kwargs):
            calls["a"] += 1
            return None

        def fake_b(*args, **kwargs):
            calls["b"] += 1
            return None

        state = wo_prep._A16WOScratchState(
            caps,
            config,
            use_dsmem=False,
            wob_use_dsmem=False,
            sm_count=114,
            recipe="mxfp4",
        )
        prepared = wo_prep._PreparedWO(
            state,
            declaration.query,
            None,
            None,
            None,
            None,
            a16_wo_a=fake_a,
            a16_wo_b=fake_b,
            a16_split_k=1,
            a16_wob_split_k=1,
        )
        declaration._install(
            SimpleNamespace(
                state=prepared,
                scratch=state.scratch_specs(),
                closed=False,
                device=SimpleNamespace(ordinal=0),
            )
        )
        return state, prepared

    plain_state, plain_prepared = make_prepared(plain_decl)
    inv_state, inv_prepared = make_prepared(inv_decl)
    monkeypatch.setattr(
        wo_prep, "_optional_cuda_device", lambda _d: contextlib.nullcontext()
    )
    # Route the public custom-op wrappers to their Python kernel bodies so the
    # real host binding runs with CPU-backed fake CUDA tensors.
    monkeypatch.setattr(wo_api, "_run_out", wo_api._run_out._init_fn)
    monkeypatch.setattr(
        wo_api, "_run_inv_rope_out", wo_api._run_inv_rope_out._init_fn
    )

    weights = _mxfp4_wo_weights(groups, rank, group_width, hidden)
    assert tuple(weights.wo_a.values.shape) == (2, 1024, 2048)
    assert tuple(weights.wo_b.values.shape) == (5120, 1024)
    source = _as_cuda_tensor(
        torch.zeros((max_tokens, groups, group_width), dtype=torch.bfloat16)
    )
    out = _as_cuda_tensor(
        torch.zeros((max_tokens, hidden), dtype=torch.bfloat16)
    )
    scratch = _as_cuda_tensor(
        torch.zeros(plain_state._layout.total_bytes, dtype=torch.uint8)
    )

    binding = plain_prepared.bind(
        source_tgd=source, weights=weights, out=out, scratch=scratch
    )
    assert isinstance(binding, wo_prep._SavedBinding)
    assert tuple(binding.tmp.shape) == (max_tokens, groups * rank)
    result = plain_prepared.run(binding, stream=0)
    assert tuple(result.shape) == (max_tokens, hidden)
    assert calls == {"a": 1, "b": 1}

    calls.update(a=0, b=0)
    ret = wo_api.run_out(
        source, weights, out=out, scratch=scratch, plan=plain_decl
    )
    assert ret is out
    assert calls == {"a": 1, "b": 1}

    positions = _as_cuda_tensor(torch.arange(max_tokens, dtype=torch.int64))
    cos_sin = _as_cuda_tensor(torch.zeros((4, 64), dtype=torch.float32))
    heads = groups * 8
    o = _as_cuda_tensor(
        torch.zeros((max_tokens, heads, 512), dtype=torch.bfloat16)
    )
    inv_scratch = _as_cuda_tensor(
        torch.zeros(inv_state._layout.total_bytes, dtype=torch.uint8)
    )
    calls.update(a=0, b=0)
    inv_binding = inv_prepared.bind_inv_rope(
        o=o,
        positions=positions,
        cos_sin_cache=cos_sin,
        weights=weights,
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        out=out,
        scratch=inv_scratch,
    )
    assert isinstance(inv_binding, wo_prep._SavedInverse)
    inv_result = inv_prepared.run_inv_rope(inv_binding, stream=0)
    assert tuple(inv_result.shape) == (max_tokens, hidden)
    assert calls == {"a": 1, "b": 1}

    calls.update(a=0, b=0)
    inv_ret = wo_api.run_inv_rope_out(
        o,
        positions,
        cos_sin,
        weights,
        out=out,
        scratch=inv_scratch,
        plan=inv_decl,
    )
    assert inv_ret is out
    assert calls == {"a": 1, "b": 1}


def test_w2f02_scale_layout_rejects_linear_and_accepts_swizzled(monkeypatch):
    from b12x.gemm.blockscaled import _a16 as bs_a16
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    device = torch.device("cuda", 0)

    # F8_128x4 indexing across row-tile boundaries 31/32 and 127/128.
    groups, rank, k = 2, 256, 128
    k_blocks4 = 1
    rt = 2
    physical_idx = _mxfp4_reference_scale_physical(groups, rank, k)
    mma_idx = physical_idx.permute(3, 4, 1, 5, 2, 0)
    flat_idx = physical_idx.reshape(-1)
    for row in (31, 32, 127, 128):
        for group in range(groups):
            for k_block in range(k_blocks4):
                expected = physical_idx[
                    group,
                    row // 128,
                    k_block // 4,
                    row % 32,
                    (row % 128) // 32,
                    k_block % 4,
                ]
                offset = _f8_128x4_offset_model(
                    row, k_block, k_blocks4, groups
                ) + group * rt * k_blocks4 * 512
                assert int(flat_idx[offset]) == int(expected)
                assert int(
                    mma_idx[
                        row % 32,
                        (row % 128) // 32,
                        row // 128,
                        k_block % 4,
                        k_block // 4,
                        group,
                    ]
                ) == int(expected)
                assert int(
                    physical_idx[
                        group,
                        row // 128,
                        k_block // 4,
                        row % 32,
                        (row % 128) // 32,
                        k_block % 4,
                    ]
                ) == int(expected)
    assert int(
        _f8_128x4_offset_model(31, 0, k_blocks4, groups)
    ) == 31 * 16
    assert int(_f8_128x4_offset_model(32, 0, k_blocks4, groups)) == 4
    assert int(
        _f8_128x4_offset_model(127, 0, k_blocks4, groups)
    ) == 31 * 16 + 12
    assert int(
        _f8_128x4_offset_model(128, 0, k_blocks4, groups)
    ) == k_blocks4 * 512

    def check_wo_scale_groups(scale_groups, scale_rank, scale_k):
        k_b4 = ((scale_k // 32) + 3) // 4
        r_tiles = (scale_rank + 127) // 128
        physical = _mxfp4_reference_scale_physical(
            scale_groups, scale_rank, scale_k
        )
        flat = physical.contiguous().reshape(-1)
        mma = physical.permute(3, 4, 1, 5, 2, 0)
        valid = [flat, physical, mma]
        if scale_groups == 1:
            valid.append(physical[0])
        for scale in valid:
            wo_tc._validate_wo_mxfp4_w_scale(
                _as_cuda_tensor(scale),
                expected_device=device,
                groups=scale_groups,
                rank=scale_rank,
                k=scale_k,
            )
        linear = physical.contiguous().reshape(
            scale_groups, scale_rank, scale_k // 32
        )
        reshaped = physical.contiguous().reshape(2, -1)
        for bad in (linear, reshaped):
            with pytest.raises(ValueError, match="F8_128x4"):
                wo_tc._validate_wo_mxfp4_w_scale(
                    _as_cuda_tensor(bad),
                    expected_device=device,
                    groups=scale_groups,
                    rank=scale_rank,
                    k=scale_k,
                )
        del k_b4, r_tiles

    check_wo_scale_groups(2, 1024, 4096)
    check_wo_scale_groups(1, 5120, 2048)
    # Exact equal-byte-count linear and arbitrary reshaped-2D rejection shapes.
    for scale_groups, scale_rank, scale_k, linear_shape, reshaped_shape in (
        (2, 1024, 4096, (2, 1024, 128), (2, 131072)),
        (1, 5120, 2048, (1, 5120, 64), (5120, 64)),
    ):
        total = _mxfp4_scale_total(scale_groups, scale_rank, scale_k)
        payload = (
            torch.arange(total, dtype=torch.int64) % 254 + 1
        ).to(torch.uint8)
        for shape in (linear_shape, reshaped_shape):
            with pytest.raises(ValueError, match="F8_128x4"):
                wo_tc._validate_wo_mxfp4_w_scale(
                    _as_cuda_tensor(payload.reshape(shape)),
                    expected_device=device,
                    groups=scale_groups,
                    rank=scale_rank,
                    k=scale_k,
                )

    # WO-A raw runner rejects linear scale storage before launching.
    with monkeypatch.context() as mp:
        runner, _ = _wo_mxfp4_runner(
            mp,
            fuse_inv_rope=False,
            split_k=1,
            use_dsmem=False,
            groups=2,
            rank=128,
            group_width=512,
            max_rows=8,
            warps=4,
        )
        spies = _install_runner_spies(mp, wo_tc)
        plain = _wo_plain_params(groups=2, rank=128, group_width=512, tokens=4)
        linear_scale = (
            torch.arange(_mxfp4_scale_total(2, 128, 512), dtype=torch.int64) % 254 + 1
        ).to(torch.uint8).reshape(2, 128, 16)
        _clear_runner_spies(spies)
        with pytest.raises(ValueError, match="F8_128x4"):
            runner(
                plain["source"],
                plain["positions"],
                plain["cos_sin"],
                plain["w_values"],
                _as_cuda_tensor(linear_scale),
                plain["tmp_out"],
                None,
                None,
                0,
            )
        assert spies["make_ptr"] == [] and spies["run"] == [] and spies["zero"] == []

    # Fused RMSNorm raw runner: accept flat/physical 6D/5D/MMA; reject linear 3D/2D.
    with monkeypatch.context() as mp:
        n, in_features, padded_k, rows, max_rows = 512, 512, 512, 4, 8
        rms_runner, _ = _mxfp4_rmsnorm_runner(
            mp,
            n=n,
            in_features=in_features,
            padded_k=padded_k,
            max_rows=max_rows,
            split_k=1,
            warps=4,
            n_per_cta=16,
            rmsnorm_weight_dtype="bfloat16",
        )
        rms_spies = _install_runner_spies(mp, nv_tc)
        nt = (n + 127) // 128
        kb4 = ((padded_k // 32) + 3) // 4
        rms_physical = _mxfp4_reference_scale_physical(1, n, padded_k)
        rms_flat = rms_physical.reshape(-1)
        rms_mma = rms_physical.permute(3, 4, 1, 5, 2, 0)
        source_cpu = torch.zeros((rows, in_features), dtype=torch.bfloat16)
        values_cpu = torch.zeros((n, padded_k // 2), dtype=torch.uint8)
        output_cpu = torch.zeros((rows, n), dtype=torch.bfloat16)
        weight_cpu = torch.zeros(in_features, dtype=torch.bfloat16)
        assert tuple(rms_physical.shape) == (1, nt, kb4, 32, 4, 4)
        for scale_cpu in (rms_flat, rms_physical, rms_physical[0], rms_mma):
            _clear_runner_spies(rms_spies)
            rms_runner(
                _as_cuda_tensor(source_cpu),
                _as_cuda_tensor(values_cpu),
                _as_cuda_tensor(scale_cpu),
                None,
                _as_cuda_tensor(output_cpu),
                None,
                None,
                0,
                rmsnorm_weight=_as_cuda_tensor(weight_cpu),
                rmsnorm_eps=1e-6,
            )
            assert len(rms_spies["run"]) == 1
        for bad_scale in (
            rms_physical.reshape(1, n, padded_k // 32),
            rms_physical.reshape(n, padded_k // 32),
            rms_physical.reshape(2, -1),
        ):
            _clear_runner_spies(rms_spies)
            with pytest.raises(ValueError, match="F8_128x4"):
                rms_runner(
                    _as_cuda_tensor(source_cpu),
                    _as_cuda_tensor(values_cpu),
                    _as_cuda_tensor(bad_scale),
                    None,
                    _as_cuda_tensor(output_cpu),
                    None,
                    None,
                    0,
                    rmsnorm_weight=_as_cuda_tensor(weight_cpu),
                    rmsnorm_eps=1e-6,
                )
            assert (
                rms_spies["make_ptr"] == []
                and rms_spies["run"] == []
                and rms_spies["zero"] == []
            )

    # _PackedExecutionState.run validates the swizzled layout before scale_storage().
    n, k, m = 3072, 1280, 4
    query = BlockscaledQuery(
        recipe="mxfp4",
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode="a16",
        output_mode="provided",
        rmsnorm_weight_dtype="bfloat16",
    )
    config = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=1,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    gemm_calls = []
    state = bs_prep._PackedExecutionState(
        query=query,
        config=config,
        device=device,
        programs={"gemm": lambda *a, **kw: gemm_calls.append((a, kw))},
        dense=None,
        alpha_one=None,
        offsets=None,
        required_workspace=0,
    )
    source = _as_cuda_tensor(torch.zeros((m, k), dtype=torch.bfloat16))
    values = _as_cuda_tensor(torch.zeros((n, k // 2), dtype=torch.uint8))
    state_out = _as_cuda_tensor(torch.zeros((m, n), dtype=torch.bfloat16))
    rw_bf16 = _as_cuda_tensor(torch.zeros((k,), dtype=torch.bfloat16))
    state_physical = _mxfp4_reference_scale_physical(1, n, k)
    state_flat = state_physical.reshape(-1)
    state_mma = state_physical.permute(3, 4, 1, 5, 2, 0)
    scale_calls = []
    original_scale_storage = bs_a16.scale_storage

    def spy_scale_storage(*args, **kwargs):
        scale_calls.append((args, kwargs))
        return original_scale_storage(*args, **kwargs)

    monkeypatch.setattr(bs_a16, "scale_storage", spy_scale_storage)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    for bad_scale in (
        state_physical.reshape(1, n, k // 32),
        state_physical.reshape(n, k // 32),
    ):
        scale_calls.clear()
        gemm_calls.clear()
        with pytest.raises(ValueError, match="F8_128x4"):
            state.run(
                source,
                values,
                _as_cuda_tensor(bad_scale),
                None,
                out=state_out,
                stream=None,
                rmsnorm_weight=rw_bf16,
            )
        assert scale_calls == [] and gemm_calls == []
    for good_scale in (state_flat, state_physical, state_mma):
        scale_calls.clear()
        gemm_calls.clear()
        state.run(
            source,
            values,
            _as_cuda_tensor(good_scale),
            None,
            out=state_out,
            stream=None,
            rmsnorm_weight=rw_bf16,
        )
        assert len(scale_calls) == 1 and len(gemm_calls) == 1


def test_w2f02_public_pack_weight_and_scale_storage_reject_linear(monkeypatch):
    from b12x._lib import gating
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import _a16 as bs_a16
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
    from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight

    monkeypatch.setattr(gating, "is_sm89", lambda _device=None: False)

    for n, k in ((3072, 1280), (5120, 2048)):
        k_blocks = k // 32
        k_blocks4 = (k_blocks + 3) // 4
        nt = (n + 127) // 128
        rt = nt
        total = nt * k_blocks4 * 512
        payload_2d = (
            (torch.arange(total, dtype=torch.int64) % 254 + 1)
            .to(torch.uint8)
            .reshape(n, k_blocks)
        )
        payload_3d = payload_2d.unsqueeze(0)
        reshaped_payload = payload_2d.reshape(2, -1)
        assert tuple(payload_3d.shape) == (1, n, k // 32)
        assert tuple(payload_2d.shape) == (n, k // 32)
        assert tuple(reshaped_payload.shape) == (2, total // 2)
        weight_fake = _as_cuda_tensor(
            torch.zeros((n, k // 2), dtype=torch.uint8)
        )

        for bad_payload in (payload_3d, payload_2d, reshaped_payload):
            bad = _as_cuda_tensor(bad_payload.contiguous())
            with pytest.raises(ValueError, match="F8_128x4"):
                blockscaled.pack_weight(weight_fake, bad, recipe="mxfp4")
            with pytest.raises(ValueError, match="F8_128x4"):
                bs_a16.pack_mxfp4_weight(weight_fake, bad)

        # scale_storage rejects raw linear 3D/2D UE8M0 scales off SM89.
        with pytest.raises(ValueError, match="SM89"):
            bs_a16.scale_storage(
                _as_cuda_tensor(payload_3d), n, k, 32
            )
        with pytest.raises(ValueError, match="F8_128x4"):
            bs_a16.scale_storage(_as_cuda_tensor(payload_2d), n, k, 32)
        # The SM89 linear path remains byte-preserving.
        with monkeypatch.context() as mp:
            mp.setattr(gating, "is_sm89", lambda _device=None: True)
            flat_sm89 = bs_a16.scale_storage(
                _as_cuda_tensor(payload_3d), n, k, 32
            )
            assert (
                flat_sm89.reshape(-1).tolist()
                == payload_3d.reshape(-1).tolist()
            )

        # swizzle_block_scale tags both allocation paths.
        swizzled = swizzle_block_scale(payload_2d)
        assert bool(getattr(swizzled, "_b12x_f8_128x4_swizzled", False))
        assert tuple(swizzled.shape) == (nt * 128, k_blocks4 * 4)
        allocated = {}
        swizzled_alloc = swizzle_block_scale(
            payload_2d,
            allocate=lambda shape, dtype, device: allocated.setdefault(
                "out", torch.empty(shape, dtype=dtype)
            ),
        )
        assert swizzled_alloc is allocated["out"]
        assert bool(
            getattr(swizzled_alloc, "_b12x_f8_128x4_swizzled", False)
        )
        assert torch.equal(swizzled_alloc, swizzled)

        # Default layout validator rejects tagged 2D; pack_weight allows it.
        swizzled_fake = _as_cuda_tensor(swizzled)
        swizzled_fake._b12x_f8_128x4_swizzled = True
        assert (
            nv_tc._validate_mxfp4_swizzled_scale_layout(
                swizzled_fake,
                groups=1,
                rank=n,
                k=k,
                name="scale",
                allow_tagged_2d=True,
            )
            == total
        )
        with pytest.raises(ValueError, match="F8_128x4"):
            nv_tc._validate_mxfp4_swizzled_scale_layout(
                swizzled_fake, groups=1, rank=n, k=k, name="scale"
            )
        for bad_validator_scale in (
            _as_cuda_tensor(payload_2d),
            _as_cuda_tensor(payload_3d),
        ):
            with pytest.raises(ValueError, match="F8_128x4"):
                nv_tc._validate_mxfp4_swizzled_scale_layout(
                    bad_validator_scale,
                    groups=1,
                    rank=n,
                    k=k,
                    name="scale",
                    allow_tagged_2d=True,
                )

        swizzled_e8m0 = swizzle_block_scale(
            payload_2d.view(torch.float8_e8m0fnu)
        )
        assert bool(
            getattr(swizzled_e8m0, "_b12x_f8_128x4_swizzled", False)
        )
        swizzled_e8m0_fake = _as_cuda_tensor(swizzled_e8m0)
        swizzled_e8m0_fake._b12x_f8_128x4_swizzled = True

        physical = swizzled.view(1, rt, k_blocks4, 32, 4, 4)
        flat = physical.reshape(-1).contiguous()
        physical_5d = physical[0]
        physical_6d = physical
        mma_6d = physical.permute(3, 4, 1, 5, 2, 0)
        candidates = (
            swizzled_fake,
            swizzled_e8m0_fake,
            _as_cuda_tensor(flat),
            _as_cuda_tensor(physical_5d),
            _as_cuda_tensor(physical_6d),
            _as_cuda_tensor(mma_6d),
        )
        expected_physical = swizzled.reshape(-1).tolist()
        reference_canonical = None
        for candidate in candidates:
            packed = blockscaled.pack_weight(
                weight_fake, candidate, recipe="mxfp4"
            )
            assert isinstance(packed, MXFP4LinearWeight)
            assert tuple(packed.scale_mma.shape) == (
                32,
                4,
                rt,
                4,
                k_blocks4,
                1,
            )
            canonical = (
                packed.scale_mma.contiguous()
                .view(torch.uint8)
                .reshape(-1)
                .tolist()
            )
            if reference_canonical is None:
                reference_canonical = canonical
            else:
                assert canonical == reference_canonical
            physical_bytes = (
                packed.scale_mma.permute(5, 2, 4, 0, 1, 3)
                .contiguous()
                .view(torch.uint8)
                .reshape(-1)
                .tolist()
            )
            assert physical_bytes == expected_physical


def test_w2f03_rmsnorm_canonical_reduction_is_tuning_invariant():
    import ast
    import ctypes
    import ctypes.util
    import struct
    from pathlib import Path

    libm_name = ctypes.util.find_library("m") or "libm.so.6"
    libm = ctypes.CDLL(libm_name)
    libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    libm.fmaf.restype = ctypes.c_float

    def f32(value: float) -> float:
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]

    def f32_bits(value: float) -> int:
        return struct.unpack("<I", struct.pack("<f", f32(value)))[0]

    def from_bits(bits: int) -> float:
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    def addf(a: float, b: float) -> float:
        return f32(f32(a) + f32(b))

    def mulf(a: float, b: float) -> float:
        return f32(f32(a) * f32(b))

    def divf(a: float, b: float) -> float:
        return f32(f32(a) / f32(b))

    def sqrtf(a: float) -> float:
        return f32(math.sqrt(f32(a)))

    def rcpf(a: float) -> float:
        return f32(1.0 / f32(a))

    def fmaf(a: float, b: float, c: float) -> float:
        return float(
            libm.fmaf(
                ctypes.c_float(f32(a)),
                ctypes.c_float(f32(b)),
                ctypes.c_float(f32(c)),
            )
        )

    def bf16_round_bits(value: float) -> int:
        bits = f32_bits(value)
        lsb = (bits >> 16) & 1
        return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF

    def rsqrt_f32(value: float) -> float:
        return rcpf(sqrtf(value))

    K = 1280
    eps = f32(1e-6)
    values = [f32(0.0)] * K
    values[0] = f32(129.0 / 128.0)
    values[8] = f32(2.0**-12)
    values[520] = f32(2.0**-12)
    gamma0 = from_bits(0x3CE6033A)
    assert f32_bits(gamma0) == 0x3CE6033A

    vecs_per_row = K // 8

    def square_chain(vec: int) -> float:
        x = [values[vec * 8 + i] for i in range(8)]
        acc = mulf(x[0], x[0])
        for i in range(1, 8):
            acc = addf(acc, mulf(x[i], x[i]))
        return acc

    def warp_reduce_ascending(lane_values: list[float]) -> float:
        cur = list(lane_values)
        for offset in (1, 2, 4, 8, 16):
            cur = [
                addf(cur[lane], cur[lane ^ offset]) for lane in range(32)
            ]
        return cur[0]

    def finish_inv_rms(q_tot: float) -> tuple[float, float]:
        mean_sq = divf(q_tot, f32(float(K)))
        return mean_sq, rsqrt_f32(addf(mean_sq, eps))

    def mla_norm_reference_model() -> tuple[float, float]:
        # FusedMlaNormMxfp8Kernel (quantization/mla_norm_mxfp8/_kernels.py:608-644):
        # contiguous 8-element vectors map one-per-thread across 5 warps;
        # each lane computes x0^2+...+x7^2, warp_reduce sums each warp with
        # ascending butterfly offsets, and q_tot accumulates warps ascending.
        q_warps = (vecs_per_row + 31) // 32
        warp_sums = []
        for w_idx in range(q_warps):
            lane_sq = []
            for lane in range(32):
                v = w_idx * 32 + lane
                lane_sq.append(
                    square_chain(v) if v < vecs_per_row else f32(0.0)
                )
            warp_sums.append(warp_reduce_ascending(lane_sq))
        q_tot = f32(0.0)
        for w_sq in warp_sums:
            q_tot = addf(q_tot, w_sq)
        _, inv_rms = finish_inv_rms(q_tot)
        return q_tot, inv_rms

    def new_kernel_model(
        *, warps: int, split_k: int, tile_n: int
    ) -> tuple[float, float]:
        del split_k, tile_n
        num_chunks = (vecs_per_row + 31) // 32
        for r in range(1):
            assert r % warps == 0
            q_tot = f32(0.0)
            for c in range(num_chunks):
                lane_sq = []
                for lane in range(32):
                    v = c * 32 + lane
                    lane_sq.append(
                        square_chain(v) if v < vecs_per_row else f32(0.0)
                    )
                w_sq = warp_reduce_ascending(lane_sq)
                q_tot = addf(q_tot, w_sq)
            _, inv_rms = finish_inv_rms(q_tot)
            return q_tot, inv_rms
        raise AssertionError("unreachable")

    def old_strided_lane_model() -> tuple[float, float]:
        # Wave 2.1: each lane summed 5 strided vectors using
        # _bf16x2_sum_sq_f32 (mul + fma), then one descending-butterfly
        # _warp_reduce_sum_f32 (offsets 16, 8, 4, 2, 1).
        vec_sq = []
        for vec in range(vecs_per_row):
            total = f32(0.0)
            for pair in range(4):
                x0 = values[vec * 8 + pair * 2]
                x1 = values[vec * 8 + pair * 2 + 1]
                s = mulf(x0, x0)
                s = fmaf(x1, x1, s)
                total = addf(total, s)
            vec_sq.append(total)
        lane_locals = []
        for lane in range(32):
            local_sq = f32(0.0)
            for vi in range(5):
                v = lane + vi * 32
                if v < vecs_per_row:
                    local_sq = addf(local_sq, vec_sq[v])
            lane_locals.append(local_sq)
        cur = lane_locals
        for offset in (16, 8, 4, 2, 1):
            cur = [
                addf(cur[lane], cur[lane ^ offset]) for lane in range(32)
            ]
        q_tot = cur[0]
        _, inv_rms = finish_inv_rms(q_tot)
        return q_tot, inv_rms

    def normalized_element0_bf16(inv_rms: float) -> int:
        y = mulf(mulf(values[0], inv_rms), gamma0)
        return bf16_round_bits(y)

    mla_q, mla_inv = mla_norm_reference_model()
    assert f32_bits(mla_q) == f32_bits(1.01568603515625)
    assert f32_bits(mla_inv) == f32_bits(35.47739791870117)
    assert normalized_element0_bf16(mla_inv) == 0x3F81

    results = set()
    for warps in (1, 2, 4, 8, 16):
        for split_k in (1, 2, 4):
            for tile_n in (16, 32):
                total_sq, inv_rms = new_kernel_model(
                    warps=warps, split_k=split_k, tile_n=tile_n
                )
                assert f32_bits(total_sq) == f32_bits(mla_q)
                assert f32_bits(inv_rms) == f32_bits(mla_inv)
                norm = normalized_element0_bf16(inv_rms)
                assert norm == 0x3F81
                results.add(
                    (f32_bits(total_sq), f32_bits(inv_rms), norm)
                )
    assert len(results) == 1

    # The old strided-lane model diverges by one BF16 ULP (0x3F80 vs 0x3F81).
    old_q, old_inv = old_strided_lane_model()
    assert f32_bits(old_q) == f32_bits(1.0156861543655396)
    assert f32_bits(old_q) == f32_bits(mla_q) + 1
    assert f32_bits(old_inv) + 1 == f32_bits(mla_inv)
    old_norm = normalized_element0_bf16(old_inv)
    assert old_norm == 0x3F80
    assert old_norm + 1 == normalized_element0_bf16(mla_inv)

    # Source invariants matching the canonical mla_norm reduction.
    repo = Path(__file__).resolve().parents[3]
    nv_source = (
        repo
        / "flashinfer/experimental/b12x/gemm/blockscaled/_nvfp4_tc_gemv.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(nv_source)
    methods = _class_methods(tree, "NVFP4MultiRowTCGemvKernel")
    fn = methods["kernel_kwarp_rmsnorm"]
    fn_src = ast.unparse(fn)
    assert "warp_reduce(chunk_sq, _add_f32)" in fn_src
    assert "div_rn_f32" in fn_src
    assert "cute.math.rsqrt" in fn_src
    assert "fastmath=False" in fn_src
    assert "u32_as_f32" in fn_src
    assert "rms_reduce" not in fn_src
    assert "warp == Int32(r % self.warps)" in fn_src
    assert "n_threads = self.warps * _LANES" not in fn_src
    assert "_bf16x2_sum_sq_f32" not in fn_src
    assert "_warp_reduce_sum_f32" not in fn_src
    assert "_rsqrt_f32" not in fn_src
    rsqrt_calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "rsqrt"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "math"
        and isinstance(node.func.value.value, ast.Name)
        and node.func.value.value.id == "cute"
    ]
    assert len(rsqrt_calls) == 1
    rsqrt_keywords = {
        kw.arg: kw.value
        for kw in rsqrt_calls[0].keywords
        if kw.arg is not None
    }
    assert (
        isinstance(rsqrt_keywords.get("fastmath"), ast.Constant)
        and rsqrt_keywords["fastmath"].value is False
    )
    defs = _top_level_functions(tree)
    assert "_add_f32" in defs
    assert "return a + b" in ast.unparse(defs["_add_f32"])
    storage_cls = methods["_shared_storage_cls"]
    class_src = ast.unparse(storage_cls)
    assert "rms_reduce" not in class_src
    assert "inv_rms" in class_src


def test_w2f04_raw_woa_runner_rejects_insufficient_backing_before_side_effects(
    monkeypatch,
):
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    groups, rank, group_width, tokens, max_rows = 2, 64, 512, 4, 8
    runner, _ = _wo_mxfp4_runner(
        monkeypatch,
        fuse_inv_rope=True,
        split_k=2,
        use_dsmem=False,
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_rows=max_rows,
        warps=4,
    )
    spies = _install_runner_spies(monkeypatch, wo_tc)
    splitk_bytes = wo_tc.wo_a16_tc_gemv_splitk_bytes(
        max_rows, groups, rank, 2, n_per_cta=16
    )
    flags_bytes = wo_tc.wo_a16_tc_gemv_flags_bytes(
        groups, rank, 2, n_per_cta=16
    )
    valid_scratch = _as_cuda_tensor(torch.zeros(splitk_bytes, dtype=torch.uint8))
    valid_flags = _as_cuda_tensor(
        torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32)
    )
    base_params = _wo_rope_params(
        groups=groups, rank=rank, group_width=group_width, tokens=tokens
    )

    def invoke(params):
        runner(
            params["source"],
            params["positions"],
            params["cos_sin"],
            params["w_values"],
            params["w_scale_mma"],
            params["tmp_out"],
            params["scratch"],
            params["flags"],
            params["stream"],
        )

    def reject_with(params):
        _clear_runner_spies(spies)
        with pytest.raises(ValueError, match="backing storage"):
            invoke(params)
        assert spies["make_ptr"] == []
        assert spies["zero"] == []
        assert spies["run"] == []
        assert spies["converted"] == []
        assert spies["device_contexts"] == []

    # Valid padded-stride activation view succeeds with sufficient backing.
    padded_backing = torch.zeros(
        (tokens, groups, group_width + 8), dtype=torch.bfloat16
    )
    padded_source = padded_backing[:, :, :group_width]
    assert (
        int(padded_source.stride(0)) * 2 % 16 == 0
        and int(padded_source.stride(1)) * 2 % 16 == 0
    )
    padded_params = dict(
        base_params,
        source=_as_cuda_tensor(padded_source),
        scratch=valid_scratch,
        flags=valid_flags,
        stream=0,
    )
    _clear_runner_spies(spies)
    invoke(padded_params)
    assert len(spies["run"]) == 1

    # Insufficient backing for the padded-stride activation view.
    padded_shrunk_backing = torch.zeros(
        (tokens, groups, group_width + 8), dtype=torch.bfloat16
    )
    padded_shrunk = padded_shrunk_backing[:, :, :group_width]
    padded_shrunk_backing.untyped_storage().resize_(8000)
    reject_with(
        dict(
            base_params,
            source=_as_cuda_tensor(padded_shrunk),
            scratch=valid_scratch,
            flags=valid_flags,
            stream=0,
        )
    )

    # Insufficient backing for a contiguous source.
    contiguous_shrunk = torch.zeros(
        (tokens, groups, group_width), dtype=torch.bfloat16
    )
    contiguous_shrunk.untyped_storage().resize_(
        contiguous_shrunk.nbytes - 1
    )
    reject_with(
        dict(
            base_params,
            source=_as_cuda_tensor(contiguous_shrunk),
            scratch=valid_scratch,
            flags=valid_flags,
            stream=0,
        )
    )

    # Insufficient backing for separate split-K scratch storage.
    scratch_shrunk = torch.zeros(splitk_bytes, dtype=torch.uint8)
    scratch_shrunk.untyped_storage().resize_(splitk_bytes - 1)
    reject_with(
        dict(
            base_params,
            source=_as_cuda_tensor(
                torch.zeros(
                    (tokens, groups, group_width), dtype=torch.bfloat16
                )
            ),
            scratch=_as_cuda_tensor(scratch_shrunk),
            flags=valid_flags,
            stream=0,
        )
    )

    # Insufficient backing for separately supplied flags storage.
    flags_shrunk = torch.zeros((flags_bytes + 3) // 4, dtype=torch.uint32)
    flags_shrunk.untyped_storage().resize_(flags_shrunk.nbytes - 4)
    reject_with(
        dict(
            base_params,
            source=_as_cuda_tensor(
                torch.zeros(
                    (tokens, groups, group_width), dtype=torch.bfloat16
                )
            ),
            scratch=valid_scratch,
            flags=_as_cuda_tensor(flags_shrunk),
            stream=0,
        )
    )


def test_w2f05_saved_wo_binding_covers_wob_views_and_permits_shared_tail(
    monkeypatch,
):
    from dataclasses import replace as dataclass_replace

    from b12x._lib.utils import device as device_mod
    from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection._tuning import (
        WoProjectionConfig,
        WoProjectionQuery,
    )

    groups, rank, group_width, hidden, max_tokens = 2, 64, 512, 128, 4
    query = WoProjectionQuery(
        dtype="bfloat16",
        recipe="mxfp4",
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    config = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
        wo_a_tile_n=16,
    )
    caps = WOProjectionScratchCaps(
        device=torch.device("cuda", 0),
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        recipe="mxfp4",
    )
    scratch_state = wo_prep._A16WOScratchState(
        caps,
        config,
        use_dsmem=False,
        wob_use_dsmem=False,
        sm_count=114,
        recipe="mxfp4",
    )
    layout = scratch_state._layout
    assert layout.woa_splitk_bytes > 0
    assert layout.wob_partials_bytes > 0

    calls = {"a": 0, "b": 0}

    def fake_wo_a(*args, **kwargs):
        calls["a"] += 1
        return None

    def fake_wo_b(*args, **kwargs):
        calls["b"] += 1
        return None

    prepared = wo_prep._PreparedWO(
        scratch_state,
        query,
        None,
        None,
        None,
        None,
        a16_wo_a=fake_wo_a,
        a16_wo_b=fake_wo_b,
        a16_split_k=2,
        a16_wob_split_k=2,
    )
    weights = _mxfp4_wo_weights(groups, rank, group_width, hidden)
    source = _as_cuda_tensor(
        torch.zeros((max_tokens, groups, group_width), dtype=torch.bfloat16)
    )
    out = _as_cuda_tensor(
        torch.zeros((max_tokens, hidden), dtype=torch.bfloat16)
    )
    scratch = _as_cuda_tensor(
        torch.zeros(layout.total_bytes, dtype=torch.uint8)
    )
    zero_calls = []
    monkeypatch.setattr(
        device_mod,
        "zero_u32_async",
        lambda *args, **kwargs: zero_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        wo_prep, "_optional_cuda_device", lambda _d: contextlib.nullcontext()
    )

    def fresh_binding():
        return prepared.bind(
            source_tgd=source,
            weights=weights,
            out=out,
            scratch=scratch,
        )

    binding = fresh_binding()
    assert isinstance(binding, wo_prep._SavedBinding)
    assert binding.x_q is not None and binding.wob_scratch is not None
    assert binding.tmp_q is not None and binding.wob_flags is not None
    base = int(scratch.data_ptr())
    assert int(binding.x_q.data_ptr()) == base + layout.tmp_bytes
    assert int(binding.wob_scratch.data_ptr()) == base + layout.tmp_bytes
    assert int(binding.tmp_q.data_ptr()) == (
        base + layout.tmp_bytes + layout.woa_splitk_bytes
    )
    assert int(binding.wob_flags.data_ptr()) == (
        base + layout.tmp_bytes + layout.wob_partials_bytes
    )
    assert binding.x_q.data_ptr() == binding.wob_scratch.data_ptr()

    # Valid sequential reuse of the scratch tail launches both stages.
    calls.update(a=0, b=0)
    zero_calls.clear()
    prepared.run(binding, stream=0)
    assert calls == {"a": 1, "b": 1}
    assert len(zero_calls) == 2

    # set_() redirect of wob_flags into output storage is rejected before launch/zero.
    mutated_flags = fresh_binding()
    mutated_flags.wob_flags.set_(
        out.untyped_storage(),
        0,
        mutated_flags.wob_flags.shape,
        mutated_flags.wob_flags.stride(),
    )
    calls.update(a=0, b=0)
    zero_calls.clear()
    with pytest.raises(ValueError, match="WO binding layout or prepared generation changed"):
        prepared.run(mutated_flags, stream=0)
    assert calls == {"a": 0, "b": 0} and zero_calls == []

    # Storage-offset shift on wob_scratch within the same backing allocation.
    mutated_scratch = fresh_binding()
    shifted = int(mutated_scratch.wob_scratch.storage_offset()) - 4
    assert shifted > 0
    mutated_scratch.wob_scratch.set_(
        mutated_scratch.storage.untyped_storage(),
        shifted,
        mutated_scratch.wob_scratch.shape,
        mutated_scratch.wob_scratch.stride(),
    )
    calls.update(a=0, b=0)
    zero_calls.clear()
    with pytest.raises(ValueError, match="WO binding layout or prepared generation changed"):
        prepared.run(mutated_scratch, stream=0)
    assert calls == {"a": 0, "b": 0} and zero_calls == []

    # Even a recomputed signature cannot bless a view outside its scratch slice.
    wrong_scratch = _as_cuda_tensor(
        torch.zeros(binding.wob_scratch.shape, dtype=torch.float32)
    )
    bad = dataclass_replace(binding, wob_scratch=wrong_scratch)
    bad = dataclass_replace(
        bad,
        signature=wo_prep._signature(
            bad, scratch, prepared.generation, binding.plan
        ),
    )
    calls.update(a=0, b=0)
    zero_calls.clear()
    with pytest.raises(ValueError, match="does not match its scratch slice"):
        prepared.run(bad, stream=0)
    assert calls == {"a": 0, "b": 0} and zero_calls == []


def test_w2f06_recipe_aware_wo_caps_accept_64_aligned_mxfp4():
    from dataclasses import replace as dataclass_replace

    from b12x.gemm import wo_projection as wo
    from b12x.gemm.wo_projection import _tuning as wo_tuning
    from b12x.gemm.wo_projection._tuning import WoProjectionQuery
    from b12x.preparation import DeviceIdentity

    ident = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    for k in (64, 192, 320, 4096):
        caps = wo.Caps(
            device="cpu",
            max_tokens=8,
            groups=1,
            group_width=k,
            rank=64,
            hidden=128,
            recipe="mxfp4",
        )
        declaration = wo.plan(caps)
        assert declaration.query.recipe == "mxfp4"
        assert declaration.query.group_width == k
        wo_tuning.TUNING.validate_query(declaration.query, ident)
        wo_tuning.TUNING.default_config(declaration.query, ident)

    for rank in (64, 192):
        caps = wo.Caps(
            device="cpu",
            max_tokens=8,
            groups=1,
            group_width=192,
            rank=rank,
            hidden=128,
            recipe="mxfp4",
        )
        declaration = wo.plan(caps, invocation={"recipe": "mxfp4"})
        assert declaration.query.rank == rank
        wo_tuning.TUNING.validate_query(declaration.query, ident)

    # MXFP8 caps keep the 128-alignment requirement.
    for kwargs in (
        dict(groups=1, group_width=192, rank=128, hidden=128),
        dict(groups=1, group_width=128, rank=192, hidden=128),
    ):
        with pytest.raises(ValueError):
            wo.Caps(
                device="cpu", max_tokens=8, recipe="mxfp8", **kwargs
            )
    with pytest.raises(ValueError):
        wo.Caps(
            device="cpu",
            max_tokens=8,
            groups=1,
            group_width=128,
            rank=128,
            hidden=128,
            recipe="bogus",
        )

    # MXFP4 caps reject non-64-aligned K, non-16-aligned rank, non-8-aligned hidden.
    with pytest.raises(ValueError):
        wo.Caps(
            device="cpu",
            max_tokens=8,
            groups=1,
            group_width=160,
            rank=64,
            hidden=128,
            recipe="mxfp4",
        )
    with pytest.raises(ValueError):
        wo.Caps(
            device="cpu",
            max_tokens=8,
            groups=16,
            group_width=64,
            rank=20,
            hidden=128,
            recipe="mxfp4",
        )
    with pytest.raises(ValueError):
        wo.Caps(
            device="cpu",
            max_tokens=8,
            groups=1,
            group_width=128,
            rank=128,
            hidden=130,
            recipe="mxfp4",
        )

    mxfp4_caps = wo.Caps(
        device="cpu",
        max_tokens=8,
        groups=1,
        group_width=192,
        rank=64,
        hidden=128,
        recipe="mxfp4",
    )
    with pytest.raises(ValueError, match="cannot prepare an MXFP8 plan"):
        wo.plan(mxfp4_caps, invocation={"recipe": "mxfp8"})

    # 128-aligned MXFP8 caps remain usable for an explicit MXFP4 invocation.
    mxfp8_caps = wo.Caps(
        device="cpu",
        max_tokens=8,
        groups=1,
        group_width=128,
        rank=128,
        hidden=128,
    )
    compat = wo.plan(mxfp8_caps, invocation={"recipe": "mxfp4"})
    assert compat.query.recipe == "mxfp4"
    wo_tuning.TUNING.validate_query(compat.query, ident)

    # Legacy MXFP8 query validation stays backwards-compatible (e.g., groups=1, rank=96),
    # while public Caps / plan enforce the 128-alignment contract for MXFP8.
    legacy_mxfp8_query = WoProjectionQuery(
        dtype="bfloat16",
        recipe="mxfp8",
        max_tokens=8,
        groups=1,
        group_width=4096,
        rank=96,
        hidden=4096,
        operation="plain",
        positions_dtype="int64",
        cos_sin_dtype="bfloat16",
    )
    wo_tuning.TUNING.validate_query(legacy_mxfp8_query, ident)
    assert dataclass_replace(legacy_mxfp8_query, rank=128).rank == 128


def test_w2f07_wob_dsmem_sm_guard_and_compile_a16_wo_b_arch_allowlist(
    monkeypatch,
):
    from b12x._lib.utils import device as device_mod
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.gemm.wo_projection._tuning import (
        WoProjectionConfig,
        WoProjectionQuery,
    )

    nv_calls = []
    monkeypatch.setattr(
        wo_prep,
        "_wo_a16_context_key",
        lambda ordinal, *, pdl_env_var, explicit_dsmem=False: (
            "ctx",
            ordinal,
            pdl_env_var,
            explicit_dsmem,
        ),
    )
    monkeypatch.setattr(
        nv_tc,
        "compile_nvfp4_tc_gemv",
        lambda *args, **kwargs: nv_calls.append((args, kwargs)) or "NV",
    )
    current = {"sm": 121, "arch": (12, 1)}
    monkeypatch.setattr(wo_tc, "get_sm_version", lambda _ord: current["sm"])
    monkeypatch.setattr(
        wo_tc, "target_arch_major_minor", lambda: current["arch"]
    )
    for bad_arch in ((8, 9), (9, 0), (10, 0), (12, 2), (13, 0)):
        wo_prep.compile_a16_wo_b.cache_clear()
        current["sm"] = 121
        current["arch"] = bad_arch
        nv_calls.clear()
        with pytest.raises(ValueError, match="SM120 or SM121"):
            wo_prep.compile_a16_wo_b(
                0,
                5120,
                2048,
                2048,
                8,
                2,
                4,
                16,
                use_dsmem=False,
                recipe="mxfp4",
            )
        assert nv_calls == []
    current["arch"] = (12, 1)
    for bad_sm in (89, 90, 100, 122, 130):
        wo_prep.compile_a16_wo_b.cache_clear()
        current["sm"] = bad_sm
        nv_calls.clear()
        with pytest.raises(ValueError, match="SM120 or SM121"):
            wo_prep.compile_a16_wo_b(
                0,
                5120,
                2048,
                2048,
                8,
                2,
                4,
                16,
                use_dsmem=False,
                recipe="mxfp4",
            )
        assert nv_calls == []
    # Supported SM121 compiles through the delegated unfused launcher.
    wo_prep.compile_a16_wo_b.cache_clear()
    current["sm"] = 121
    assert (
        wo_prep.compile_a16_wo_b(
            0,
            5120,
            2048,
            2048,
            8,
            2,
            4,
            16,
            use_dsmem=False,
            recipe="mxfp4",
        )
        == "NV"
    )
    assert len(nv_calls) == 1

    # Combined run and standalone run_wo_b enforce WO-B DSMEM SM co-residency.
    groups, rank, group_width, hidden, max_tokens = 2, 64, 512, 128, 4
    query = WoProjectionQuery(
        dtype="bfloat16",
        recipe="mxfp4",
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    config = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
        wo_a_tile_n=16,
    )
    caps = WOProjectionScratchCaps(
        device=torch.device("cuda", 0),
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        recipe="mxfp4",
    )
    scratch_state = wo_prep._A16WOScratchState(
        caps,
        config,
        use_dsmem=False,
        wob_use_dsmem=True,
        sm_count=114,
        recipe="mxfp4",
    )
    assert scratch_state._layout.wob_partials_bytes == 0
    assert scratch_state._layout.wob_flags_bytes == 0
    calls = {"a": 0, "b": 0, "b_args": []}

    def fake_wo_a(*args, **kwargs):
        calls["a"] += 1
        return None

    def fake_wo_b(*args, **kwargs):
        calls["b"] += 1
        calls["b_args"].append(args)
        return None

    fake_wo_b.use_dsmem = True
    prepared = wo_prep._PreparedWO(
        scratch_state,
        query,
        None,
        None,
        None,
        None,
        a16_wo_a=fake_wo_a,
        a16_wo_b=fake_wo_b,
        a16_split_k=1,
        a16_wob_split_k=2,
    )
    weights = _mxfp4_wo_weights(groups, rank, group_width, hidden)
    source = _as_cuda_tensor(
        torch.zeros((max_tokens, groups, group_width), dtype=torch.bfloat16)
    )
    out = _as_cuda_tensor(
        torch.zeros((max_tokens, hidden), dtype=torch.bfloat16)
    )
    scratch = _as_cuda_tensor(
        torch.zeros(scratch_state._layout.total_bytes, dtype=torch.uint8)
    )
    monkeypatch.setattr(
        wo_prep, "_optional_cuda_device", lambda _d: contextlib.nullcontext()
    )
    zero_calls = []
    monkeypatch.setattr(
        device_mod,
        "zero_u32_async",
        lambda *args, **kwargs: zero_calls.append((args, kwargs)),
    )
    binding = prepared.bind(
        source_tgd=source, weights=weights, out=out, scratch=scratch
    )
    active_sms = {"value": 1}
    monkeypatch.setattr(
        device_mod,
        "get_active_sm_count",
        lambda *args, **kwargs: active_sms["value"],
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)

    calls.update(a=0, b=0)
    calls["b_args"].clear()
    with track_capture_min_compute_sms() as rejected_tracker:
        with pytest.raises(
            ValueError,
            match=r"WOProjection\(wo_b,mxfp4,dsmem\) requires 2 co-resident SMs",
        ):
            prepared.run(binding, stream=0)
    assert rejected_tracker["min_compute_sms"] == 0
    assert calls["a"] == 0 and calls["b"] == 0

    calls.update(a=0, b=0)
    with track_capture_min_compute_sms() as rejected_tracker:
        with pytest.raises(ValueError, match="requires 2 co-resident SMs"):
            prepared.run_wo_b(
                wo_b=weights.wo_b, out=out, scratch=scratch, stream=0
            )
    assert rejected_tracker["min_compute_sms"] == 0
    assert calls["a"] == 0 and calls["b"] == 0

    active_sms["value"] = 48
    calls.update(a=0, b=0)
    with track_capture_min_compute_sms() as tracker:
        prepared.run(binding, stream=0)
    assert tracker["min_compute_sms"] == 2
    assert calls["a"] == 1 and calls["b"] == 1

    calls.update(a=0, b=0)
    with track_capture_min_compute_sms() as tracker:
        prepared.run_wo_b(
            wo_b=weights.wo_b, out=out, scratch=scratch, stream=0
        )
    assert tracker["min_compute_sms"] == 2
    assert calls["a"] == 0 and calls["b"] == 1

    # The runtime guard receives the original stream object while launches and
    # flag zeroing receive the normalized integer stream handle.
    require_calls = []
    monkeypatch.setattr(
        device_mod,
        "require_min_compute_sms",
        lambda *args, **kwargs: require_calls.append((args, kwargs)),
    )
    original_stream = SimpleNamespace(
        device=torch.device("cuda", 0), cuda_stream=0
    )
    calls.update(a=0, b=0)
    calls["b_args"].clear()
    prepared.run_wo_b(
        wo_b=weights.wo_b,
        out=out,
        scratch=scratch,
        stream=original_stream,
    )
    assert len(require_calls) == 1
    assert require_calls[0][0] == (2,)
    assert require_calls[0][1]["stream"] is original_stream
    assert require_calls[0][1]["owner"] == "WOProjection(wo_b,mxfp4,dsmem)"
    assert calls["b_args"][0][-1] == 0


def test_w2f08_composite_plan_regimes_resolution_and_fake_metadata(monkeypatch):
    from dataclasses import replace as dataclass_replace

    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.gemm.blockscaled import _linear as bs_linear
    from b12x.gemm.blockscaled import _ops as bs_ops
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    query = BlockscaledQuery(
        recipe="mxfp4",
        num_tokens=16,
        in_features=1280,
        padded_in_features=1280,
        out_features=3072,
        rmsnorm_weight_dtype="bfloat16",
    )
    plan = bs_prep.plan_regimes(query, exact_m=(1, 5, 8))
    assert plan.token_counts == (1, 5, 8, 16)
    assert dict(plan.capacity_metadata) == {
        "max_rows": 16,
        "exact_m": (1, 5, 8),
    }
    assert bs_prep._resolve_plan_query(plan) is plan.variants[16].query
    for rows in (1, 5, 8, 16):
        assert bs_prep._resolve_plan_query(plan, rows=rows) is plan.variants[rows].query
    for rows in (3, 4, 7, 15):
        assert bs_prep._resolve_plan_query(plan, rows=rows) is plan.variants[16].query

    # Variants must agree on invariants; disagreement raises clearly.
    q_bf16 = plan.variants[16].query
    disagree_plan = SimpleNamespace(
        variants={
            1: SimpleNamespace(
                query=dataclass_replace(
                    q_bf16,
                    num_tokens=1,
                    expected_m=1,
                    rmsnorm_weight_dtype="float32",
                )
            ),
            16: SimpleNamespace(query=q_bf16),
        },
        capacity_metadata={},
    )
    with pytest.raises(ValueError, match="rmsnorm_weight_dtype"):
        bs_prep._resolve_plan_query(disagree_plan, rows=1)

    weight = MXFP4LinearWeight(
        values=torch.zeros((3072, 640), dtype=torch.uint8),
        scale_mma=torch.zeros((122880,), dtype=torch.uint8),
        in_features=1280,
        out_features=3072,
    )
    rw_bf16 = torch.zeros(1280, dtype=torch.bfloat16)
    rw_fp32 = torch.zeros(1280, dtype=torch.float32)
    linear_calls = []
    resolved_queries = []
    original_resolve = bs_linear._resolve_plan_query

    def spy_resolve(p, rows=None):
        resolved = original_resolve(p, rows=rows)
        resolved_queries.append(resolved)
        return resolved

    def spy_linear(lhs, values, scales, global_scale, **kwargs):
        linear_calls.append((lhs, kwargs))
        return torch.zeros(
            (lhs.shape[0], values.shape[0]), dtype=lhs.dtype
        )

    monkeypatch.setattr(bs_linear, "_resolve_plan_query", spy_resolve)
    monkeypatch.setattr(bs_ops, "linear", spy_linear)
    for rows, expected_key in ((1, 1), (5, 5), (8, 8), (3, 16), (16, 16)):
        source = torch.zeros((rows, 1280), dtype=torch.bfloat16)
        linear_calls.clear()
        resolved_queries.clear()
        result = bs_linear.blockscaled_mm(
            source,
            weight,
            plan=plan,
            rmsnorm_weight=rw_bf16,
        )
        assert tuple(result.shape) == (rows, 3072)
        assert len(linear_calls) == 1
        assert linear_calls[0][1]["rmsnorm_weight"] is rw_bf16
        assert resolved_queries == [plan.variants[expected_key].query]

    for rows in (1, 3, 16):
        source = torch.zeros((rows, 1280), dtype=torch.bfloat16)
        linear_calls.clear()
        with pytest.raises(ValueError, match="rmsnorm_weight_dtype differs"):
            bs_linear.blockscaled_mm(
                source, weight, plan=plan, rmsnorm_weight=rw_fp32
            )
        assert linear_calls == []
        with pytest.raises(ValueError, match="requires rmsnorm_weight"):
            bs_linear.blockscaled_mm(source, weight, plan=plan)
        assert linear_calls == []

    with pytest.raises(ValueError, match="disagree on rmsnorm_weight_dtype"):
        bs_linear.blockscaled_mm(
            torch.zeros((1, 1280), dtype=torch.bfloat16),
            weight,
            plan=disagree_plan,
            rmsnorm_weight=rw_bf16,
        )
    assert linear_calls == []

    # Fake metadata resolution with a nonzero composite plan handle.
    assert plan.handle != 0
    with FakeTensorMode():
        values = torch.empty((3072, 640), dtype=torch.uint8)
        scales = torch.empty((122880,), dtype=torch.uint8)
        rw = torch.empty((1280,), dtype=torch.bfloat16)
        for rows in (1, 3, 5, 8, 16):
            source = torch.empty((rows, 1280), dtype=torch.bfloat16)
            meta = bs_ops._metadata(source, values, plan.handle)
            assert meta.dtype is torch.bfloat16
            assert tuple(meta.shape) == (rows, 3072)
            via_op = torch.ops.b12x.blockscaled_bf16_rmsnorm(
                source,
                values,
                scales,
                None,
                None,
                rw,
                1e-6,
                "none",
                None,
                plan.handle,
                "any",
                None,
            )
            assert via_op.dtype is torch.bfloat16
            assert tuple(via_op.shape) == (rows, 3072)


def test_w2f09_bias_workspace_overlap_rejected_before_dispatch(monkeypatch):
    from b12x.gemm.blockscaled import _linear as bs_linear
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as nv_tc
    from b12x.gemm.blockscaled import _ops as bs_ops
    from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight

    source = _as_cuda_tensor(
        torch.zeros((4, 1280), dtype=torch.bfloat16)
    )
    weight = MXFP4LinearWeight(
        values=_as_cuda_tensor(torch.zeros((3072, 640), dtype=torch.uint8)),
        scale_mma=_as_cuda_tensor(torch.zeros((122880,), dtype=torch.uint8)),
        in_features=1280,
        out_features=3072,
    )
    workspace_nbytes = nv_tc.nvfp4_tc_gemv_workspace_bytes(4, 3072, 2, 16)
    assert workspace_nbytes > 3072 * 2

    base = torch.zeros(workspace_nbytes + 3072 * 2, dtype=torch.uint8)
    workspace = _as_cuda_tensor(base[:workspace_nbytes])
    bias_overlap = _as_cuda_tensor(base[: 3072 * 2].view(torch.bfloat16))
    calls = []

    def spy_linear(*args, **kwargs):
        calls.append((args, kwargs))
        return _as_cuda_tensor(
            torch.zeros((4, 3072), dtype=torch.bfloat16)
        )

    original_linear = bs_ops.linear
    bs_ops.linear = spy_linear
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    try:
        with pytest.raises(ValueError, match="bias must not overlap workspace"):
            bs_linear.blockscaled_mm(
                source,
                weight,
                bias=bias_overlap,
                workspace=workspace,
            )
        assert calls == []

        # Disjoint views of one larger base allocation remain legal.
        base_disjoint = torch.zeros(
            workspace_nbytes + 3072 * 2, dtype=torch.uint8
        )
        workspace_disjoint = _as_cuda_tensor(
            base_disjoint[:workspace_nbytes]
        )
        bias_disjoint = _as_cuda_tensor(
            base_disjoint[workspace_nbytes:].view(torch.bfloat16)
        )
        result = bs_linear.blockscaled_mm(
            source,
            weight,
            bias=bias_disjoint,
            workspace=workspace_disjoint,
        )
        assert tuple(result.shape) == (4, 3072)
        assert len(calls) == 1
        assert calls[0][1]["workspace"] is workspace_disjoint
    finally:
        bs_ops.linear = original_linear

# ---------------------------------------------------------------------------
# Part 3 — Static AST invariants and live CUTLASS DSL sm_121a compilation
# ---------------------------------------------------------------------------


def _assert_no_control_flow_early_exits(
    func_node: ast.FunctionDef, label: str
) -> None:
    for node in ast.walk(func_node):
        if isinstance(node, (ast.If, ast.For, ast.While)):
            for sub in ast.walk(node):
                assert not isinstance(
                    sub, (ast.Return, ast.Break, ast.Continue)
                ), (
                    f"{label}: found {type(sub).__name__} at line "
                    f"{sub.lineno} inside {type(node).__name__}"
                )


def _class_methods(tree: ast.AST, class_name: str):
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return {
        node.name: node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
    }


def _top_level_functions(tree: ast.AST):
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def test_wave2_ast_zero_early_exits_and_source_lints() -> None:
    repo = Path(__file__).resolve().parents[3]
    wo_path = repo / "flashinfer/experimental/b12x/gemm/wo_projection/_tc_gemv.py"
    nv_path = repo / "flashinfer/experimental/b12x/gemm/blockscaled/_nvfp4_tc_gemv.py"
    wo_source = wo_path.read_text(encoding="utf-8")
    nv_source = nv_path.read_text(encoding="utf-8")
    wo_tree = ast.parse(wo_source)
    nv_tree = ast.parse(nv_source)

    wo_methods = _class_methods(wo_tree, "GroupedWoaTCGemvKernel")
    for name in ("__call__", "kernel", "_store_epilogue_tile"):
        assert name in wo_methods
        _assert_no_control_flow_early_exits(
            wo_methods[name], f"GroupedWoaTCGemvKernel.{name}"
        )

    nv_methods = _class_methods(nv_tree, "NVFP4MultiRowTCGemvKernel")
    for name in (
        "launch_rmsnorm",
        "kernel_kwarp_rmsnorm",
        "_mma_kwarp_chunk_n1",
        "_mma_kwarp_chunk_n2",
        "_run_kwarp_loop_n1",
        "_run_kwarp_loop_n2",
    ):
        assert name in nv_methods
        _assert_no_control_flow_early_exits(
            nv_methods[name], f"NVFP4MultiRowTCGemvKernel.{name}"
        )

    wo_functions = _top_level_functions(wo_tree)
    nv_functions = _top_level_functions(nv_tree)
    for name in ("_load_weight_v2_u32", "_ld_global_v2_u32", "_ld_global_nc_v2_u32"):
        assert name in wo_functions
        _assert_no_control_flow_early_exits(wo_functions[name], name)
    for name in (
        "_ld_global_nc_v2_u32",
        "_scale_bf16x2_by_bf16x2_f32",
        "_scale_bf16x2_by_f32x2",
    ):
        assert name in nv_functions
        _assert_no_control_flow_early_exits(nv_functions[name], name)

    dsl_helpers = (
        "_ld_global_v2_u32",
        "_ld_global_nc_v2_u32",
        "_scale_bf16x2_by_bf16x2_f32",
        "_scale_bf16x2_by_f32x2",
    )
    for functions in (wo_functions, nv_functions):
        for name in dsl_helpers:
            node = functions.get(name)
            if node is None:
                continue
            decorators = {
                dec.id
                if isinstance(dec, ast.Name)
                else getattr(dec, "attr", None)
                for dec in node.decorator_list
            }
            assert "dsl_user_op" in decorators, f"{name} must be @dsl_user_op"

    for label, source, path in (
        ("wo_projection/_tc_gemv.py", wo_source, wo_path),
        ("blockscaled/_nvfp4_tc_gemv.py", nv_source, nv_path),
    ):
        pdl_checked, pdl_errs, clustered, dsmem, cluster_errs = (
            _scan_source_lints(source, str(path))
        )
        assert pdl_errs == [], f"{label} PDL lint errors: {pdl_errs}"
        assert cluster_errs == [], f"{label} DSMEM lint errors: {cluster_errs}"
        assert pdl_checked >= 1
        assert clustered >= 1 and dsmem >= 1


def _live_compile_wo_mxfp4(kernel) -> None:
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    pos_ct = Int64 if kernel.positions_is_i64 else Int32
    pos_align = 8 if kernel.positions_is_i64 else 4
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(pos_ct, 16, cute.AddressSpace.gmem, assumed_align=pos_align),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    compiled = cute.compile(
        kernel,
        *fake,
        Int32(1),
        Int64(kernel.groups * kernel.k * 2),
        Int64(kernel.k * 2),
        Int64(kernel.rope_dim),
        cuda.CUstream(0),
        options="--gpu-arch sm_121a --enable-tvm-ffi",
    )
    assert compiled is not None


def _live_compile_rmsnorm_mxfp4(kernel) -> None:
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr

    rw_ct = BFloat16 if kernel.rmsnorm_weight_dtype == "bfloat16" else Float32
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(rw_ct, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    compiled = cute.compile(
        kernel.launch_rmsnorm,
        *fake,
        Int32(1),
        Int64(kernel.in_features),
        Float32(1e-6),
        cuda.CUstream(0),
        options="--gpu-arch sm_121a --enable-tvm-ffi",
    )
    assert compiled is not None


def test_live_cute_compile_grouped_woa_mxfp4_sm121a() -> None:
    from b12x.gemm.wo_projection._tc_gemv import GroupedWoaTCGemvKernel

    # DSpark TP4 inv_rope, pipelined pair_steps, int64 positions, PDL on.
    k1 = GroupedWoaTCGemvKernel(
        groups=2,
        rank=1024,
        group_width=4096,
        max_m_tiles=1,
        split_k=1,
        warps=8,
        fuse_inv_rope=True,
        head_dim=512,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int64",
        use_pdl=True,
        use_dsmem=False,
        recipe="mxfp4",
    )
    assert k1.pair_steps > 0
    assert k1.positions_is_i64 is True
    assert k1.use_pdl is True and k1.use_dsmem is False
    _live_compile_wo_mxfp4(k1)

    # DSpark TP4 inv_rope, DSMEM cluster split_k=2 + multi-M-tile + int32.
    k2 = GroupedWoaTCGemvKernel(
        groups=2,
        rank=1024,
        group_width=4096,
        max_m_tiles=2,
        split_k=2,
        warps=4,
        fuse_inv_rope=True,
        head_dim=512,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int32",
        use_pdl=True,
        use_dsmem=True,
        recipe="mxfp4",
    )
    assert k2.max_m_tiles == 2
    assert k2.positions_is_i64 is False
    assert k2.use_pdl is True and k2.use_dsmem is True
    assert k2.pair_steps > 0
    _live_compile_wo_mxfp4(k2)

    # Plain odd-chunk tail loop (168? no: 192 = 3 chunks, no pair steps).
    k3 = GroupedWoaTCGemvKernel(
        groups=2,
        rank=64,
        group_width=192,
        max_m_tiles=1,
        split_k=1,
        warps=1,
        fuse_inv_rope=False,
        positions_dtype="int64",
        use_pdl=True,
        use_dsmem=False,
        recipe="mxfp4",
    )
    assert k3.pair_steps == 0
    assert k3.chunks_per_warp == 3 and k3.warps == 1
    assert k3.use_pdl is True and k3.fuse_inv_rope is False
    _live_compile_wo_mxfp4(k3)

    # Inverse-RoPE odd-chunk tail loop with multi-M-tile, PDL off.
    k4 = GroupedWoaTCGemvKernel(
        groups=2,
        rank=64,
        group_width=192,
        max_m_tiles=2,
        split_k=1,
        warps=1,
        fuse_inv_rope=True,
        head_dim=64,
        nope_dim=48,
        rope_dim=16,
        positions_dtype="int64",
        use_pdl=False,
        use_dsmem=False,
        recipe="mxfp4",
    )
    assert k4.pair_steps == 0
    assert k4.max_m_tiles == 2
    assert k4.fuse_inv_rope is True and k4.use_pdl is False
    _live_compile_wo_mxfp4(k4)


def test_live_cute_compile_mxfp4_rmsnorm_sm121a() -> None:
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
        NVFP4MultiRowTCGemvKernel,
    )

    # DSpark wq_b, BF16 RMSNorm weight, PDL on, single M-tile.
    k1 = NVFP4MultiRowTCGemvKernel(
        3072,
        1280,
        1280,
        1,
        split_k=1,
        warps=4,
        n_per_cta=16,
        use_pdl=True,
        use_dsmem=False,
        recipe="mxfp4",
        rmsnorm_weight_dtype="bfloat16",
    )
    assert k1.fuse_rmsnorm is True
    assert k1.rmsnorm_weight_dtype == "bfloat16"
    assert k1.rmsnorm_weight_is_fp32 is False
    assert k1.max_m_tiles == 1 and k1.use_pdl is True
    _live_compile_rmsnorm_mxfp4(k1)

    # Multi-M-tile + n_per_cta=32 + DSMEM split_k=2 + FP32 weight.
    k2 = NVFP4MultiRowTCGemvKernel(
        3072,
        1280,
        1280,
        2,
        split_k=2,
        warps=4,
        n_per_cta=32,
        use_pdl=True,
        use_dsmem=True,
        recipe="mxfp4",
        rmsnorm_weight_dtype="float32",
    )
    assert k2.fuse_rmsnorm is True
    assert k2.max_m_tiles == 2 and k2.n_per_cta == 32
    assert k2.use_dsmem is True and k2.rmsnorm_weight_is_fp32 is True
    _live_compile_rmsnorm_mxfp4(k2)

    # Padded K (in=1248, padded=1280), non-DSMEM split_k=2, PDL on, FP32.
    k3 = NVFP4MultiRowTCGemvKernel(
        3072,
        1248,
        1280,
        1,
        split_k=2,
        warps=4,
        n_per_cta=16,
        use_pdl=True,
        use_dsmem=False,
        recipe="mxfp4",
        rmsnorm_weight_dtype="float32",
    )
    assert k3.in_features == 1248 and k3.k == 1280
    assert k3.fuse_rmsnorm is True
    assert k3.use_pdl is True and k3.use_dsmem is False
    assert k3.rmsnorm_weight_is_fp32 is True
    _live_compile_rmsnorm_mxfp4(k3)


# ---------------------------------------------------------------------------
# Hardware-gated SM120/SM121 numerical parity and CUDA-graph skeletons (W2F-10)
# ---------------------------------------------------------------------------


def _gpu_require_sm12x():
    if not torch.cuda.is_available():
        pytest.skip("requires SM120/SM121 CUDA GPU")
    cap = torch.cuda.get_device_capability(torch.device("cuda"))
    if (int(cap[0]), int(cap[1])) not in ((12, 0), (12, 1)):
        pytest.skip(f"SM12x (SM120/SM121) GPU required, found sm_{cap[0]}{cap[1]}")


def _gpu_mxfp4_dequantize(
    values: torch.Tensor, physical_scales: torch.Tensor, groups: int, rank: int, k: int
) -> torch.Tensor:
    """FP32 dequantization of grouped E2M1 values with physical F8_128x4 scales."""
    magnitudes = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        device=values.device,
        dtype=torch.float32,
    )
    flat_values = values.reshape(groups, rank, k // 2)
    k_blocks4 = ((k // 32) + 3) // 4
    rt = (rank + 127) // 128
    scale_flat = physical_scales.reshape(-1)
    out = torch.empty((groups, rank, k), device=values.device, dtype=torch.float32)
    row = torch.arange(rank, device=values.device)
    k_block = torch.arange(k // 32, device=values.device)
    for group in range(groups):
        nibbles_lo = (flat_values[group] & 0xF).long()
        nibbles_hi = (flat_values[group] >> 4).long()
        nibbles = torch.stack((nibbles_lo, nibbles_hi), dim=-1).reshape(rank, k)
        decoded = magnitudes[(nibbles & 0x7)] * torch.where(
            (nibbles & 0x8) != 0, -1.0, 1.0
        )
        scale_offset = (
            group * rt * k_blocks4 * 512
            + (row[:, None] // 128) * (k_blocks4 * 512)
            + (k_block[None, :] // 4) * 512
            + (row[:, None] % 32) * 16
            + ((row[:, None] % 128) // 32) * 4
            + (k_block[None, :] % 4)
        )
        scale_bytes = scale_flat[scale_offset].float()
        scale = torch.where(
            scale_bytes == 0,
            torch.zeros_like(scale_bytes),
            torch.exp2(scale_bytes - 127.0),
        ).repeat_interleave(32, dim=1)
        out[group] = decoded * scale
    return out


def _gpu_mxfp4_physical_scales(
    groups: int, rank: int, k: int, *, device
) -> torch.Tensor:
    k_blocks = k // 32
    k_blocks4 = (k_blocks + 3) // 4
    rt = (rank + 127) // 128
    exponents = (
        torch.arange(
            groups * rank * k_blocks, device=device, dtype=torch.int64
        )
        % 7
        + 122
    ).to(torch.uint8)
    # Pad per-32-element exponents to full k_blocks4 x 4 F8_128x4 K tiles.
    padded_blocks = k_blocks4 * 4
    logical = torch.zeros(
        (groups, rank, padded_blocks), device=device, dtype=torch.uint8
    )
    logical[:, :, :k_blocks] = exponents.reshape(groups, rank, k_blocks)
    logical = logical.reshape(groups, rank, k_blocks4, 4)
    physical = torch.zeros(
        (groups, rt, k_blocks4, 32, 4, 4),
        device=device,
        dtype=torch.uint8,
    )
    for group in range(groups):
        for row in range(rank):
            physical[
                group,
                row // 128,
                :,
                row % 32,
                (row % 128) // 32,
                :,
            ] = logical[group, row]
    return physical


@pytest.mark.parametrize("k", (64, 192, 320, 384, 4096))
def test_mxfp4_physical_scales_and_dequantize_cpu_helpers(k):
    groups, rank = 2, 5
    device = torch.device("cpu")
    k_blocks = k // 32
    k_blocks4 = (k_blocks + 3) // 4
    physical = _gpu_mxfp4_physical_scales(groups, rank, k, device=device)
    assert tuple(physical.shape) == (
        groups,
        (rank + 127) // 128,
        k_blocks4,
        32,
        4,
        4,
    )
    exponents = (
        (torch.arange(groups * rank * k_blocks, dtype=torch.int64) % 7 + 122)
        .to(torch.uint8)
        .reshape(groups, rank, k_blocks)
    )
    for group in range(groups):
        for row in range(rank):
            got = physical[
                group,
                row // 128,
                :,
                row % 32,
                (row % 128) // 32,
                :,
            ].reshape(-1)
            assert torch.equal(got[:k_blocks], exponents[group, row])
            assert int(got[k_blocks:].abs().sum()) == 0

    values = torch.randint(
        0, 256, (groups, rank, k // 2), device=device, dtype=torch.uint8
    )
    decoded = _gpu_mxfp4_dequantize(values, physical, groups, rank, k)
    assert tuple(decoded.shape) == (groups, rank, k)
    assert bool(torch.isfinite(decoded).all())
    magnitudes = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        device=device,
        dtype=torch.float32,
    )
    flat = values.reshape(groups, rank, k // 2)
    nibbles = torch.stack(
        ((flat & 0xF).long(), (flat >> 4).long()), dim=-1
    ).reshape(groups, rank, k)
    signed = magnitudes[nibbles & 0x7] * torch.where(
        (nibbles & 0x8) != 0, -1.0, 1.0
    )
    scales = torch.exp2(exponents.float() - 127.0).repeat_interleave(
        32, dim=-1
    )
    torch.testing.assert_close(decoded, signed * scales, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires SM120/SM121 CUDA GPU"
)
def test_gpu_mxfp4_woa_numerical_parity_matrix_skeleton():
    """Section 5 WO-A parity: M, K, grouped scales, inv-RoPE, int32/int64 positions."""
    _gpu_require_sm12x()
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    torch.manual_seed(20261220)
    device = torch.device("cuda")
    ordinal = torch.cuda.current_device()
    groups, rank = 2, 128
    max_m = 32
    ks = (64, 192, 320, 384, 4096)
    ms = (1, 5, 8, 9, 16, 24, 32)
    for k in ks:
        values_a = torch.randint(
            0, 256, (groups, rank, k // 2), device=device, dtype=torch.uint8
        )
        physical_scales = _gpu_mxfp4_physical_scales(groups, rank, k, device=device)
        flat_scales = physical_scales.reshape(-1)
        decoded_w = _gpu_mxfp4_dequantize(
            values_a, physical_scales, groups, rank, k
        )
        source_full = (
            torch.randn((max_m, groups, k), device=device, dtype=torch.bfloat16)
            / math.sqrt(k)
        )
        rope_modes = [(False, 0, 0, 0)]
        if k % 512 == 0:
            rope_modes.append((True, 512, 448, 64))
        if k % 64 == 0:
            rope_modes.append((True, 64, 48, 16))
        for fuse_inv_rope, head_dim, nope_dim, rope_dim in rope_modes:
            position_dtypes = ("int32", "int64") if fuse_inv_rope else ("int64",)
            for positions_dtype in position_dtypes:
                launcher = wo_tc.compile_grouped_woa_tc_gemv(
                    ordinal,
                    groups,
                    rank,
                    k,
                    max_m,
                    1,
                    8,
                    fuse_inv_rope=fuse_inv_rope,
                    head_dim=head_dim,
                    nope_dim=nope_dim,
                    rope_dim=rope_dim,
                    positions_dtype=positions_dtype,
                    use_pdl=False,
                    use_dsmem=False,
                    recipe="mxfp4",
                )
                if fuse_inv_rope:
                    cache_rows = 16
                    half_rope = rope_dim // 2
                    angles = (
                        torch.arange(
                            cache_rows * half_rope,
                            device=device,
                            dtype=torch.float32,
                        ).reshape(cache_rows, half_rope)
                        * 0.03125
                    )
                    cos_sin = torch.cat(
                        (torch.cos(angles), torch.sin(angles)), dim=1
                    ).contiguous()
                    positions_full = torch.tensor(
                        [(tok * 5 + 3) % cache_rows for tok in range(max_m)],
                        device=device,
                        dtype=torch.int32
                        if positions_dtype == "int32"
                        else torch.int64,
                    )
                else:
                    positions_full = None
                    cos_sin = None
                for m in ms:
                    source = source_full[:m].contiguous()
                    positions = (
                        None
                        if positions_full is None
                        else positions_full[:m].contiguous()
                    )
                    out = torch.empty(
                        (m, groups * rank), device=device, dtype=torch.bfloat16
                    )
                    launcher(
                        source,
                        positions,
                        cos_sin,
                        values_a,
                        flat_scales,
                        out,
                        None,
                        None,
                        torch.cuda.current_stream().cuda_stream,
                    )
                    eff_source = source.float()
                    if fuse_inv_rope:
                        eff_heads = eff_source.reshape(m, -1, head_dim).clone()
                        rope_slice = eff_heads[:, :, nope_dim:]
                        a = rope_slice[:, :, 0::2]
                        b = rope_slice[:, :, 1::2]
                        cs_m = cos_sin[positions.long()]
                        c = cs_m[:, :half_rope].unsqueeze(1)
                        s = cs_m[:, half_rope:rope_dim].unsqueeze(1)
                        ra = (a * c + b * s).to(torch.bfloat16).float()
                        rb = (b * c - a * s).to(torch.bfloat16).float()
                        eff_heads[:, :, nope_dim::2] = ra
                        eff_heads[:, :, nope_dim + 1 :: 2] = rb
                        eff_source = eff_heads.reshape(m, groups, k)
                    reference = torch.einsum(
                        "mgk,grk->mgr",
                        eff_source,
                        decoded_w,
                    ).reshape(m, groups * rank)
                    torch.testing.assert_close(
                        out.float(),
                        reference,
                        rtol=2e-2,
                        atol=2e-2,
                    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires SM120/SM121 CUDA GPU"
)
def test_gpu_mxfp4_rmsnorm_parity_and_counterexample_skeleton(monkeypatch):
    """Section 5 RMSNorm parity: M/K/padded K, BF16+FP32 gamma, split-K/DSMEM/PDL."""
    _gpu_require_sm12x()
    from dataclasses import replace
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig

    torch.manual_seed(20261220)
    device = torch.device("cuda")
    weight_scale_exponent = 124

    def make_mxfp4_weight(
        n: int, in_features: int, padded_k: int, values: torch.Tensor
    ):
        if in_features < padded_k:
            values[:, in_features // 2 :] = 0
        scale_rows = torch.full(
            (n, padded_k // 32),
            weight_scale_exponent,
            device=device,
            dtype=torch.uint8,
        )
        storage = swizzle_block_scale(scale_rows)
        weight = blockscaled.pack_weight(values, storage, recipe="mxfp4")
        if in_features < padded_k:
            weight = replace(weight, in_features=in_features)
        return weight

    # Numerical parity over M=1..16, padded K, BF16/FP32 gamma and split-K/PDL.
    for in_features, padded_k in ((1280, 1280), (1248, 1280), (96, 128)):
        n = 128
        values = torch.randint(
            0, 256, (n, padded_k // 2), device=device, dtype=torch.uint8
        )
        weight = make_mxfp4_weight(n, in_features, padded_k, values)
        physical_ref = torch.full(
            (
                1,
                (n + 127) // 128,
                ((padded_k // 32) + 3) // 4,
                32,
                4,
                4,
            ),
            weight_scale_exponent,
            device=device,
            dtype=torch.uint8,
        )
        decoded = _gpu_mxfp4_dequantize(
            values.view(1, n, padded_k // 2),
            physical_ref,
            1,
            n,
            padded_k,
        ).view(n, padded_k)[:, :in_features]
        for gamma_dtype in (torch.bfloat16, torch.float32):
            gamma = torch.ones(in_features, device=device, dtype=gamma_dtype)
            for m in range(1, 17):
                source = (
                    torch.randn((m, in_features), device=device, dtype=torch.bfloat16)
                    / 8
                )
                for tile_n, split_k in ((16, 1), (32, 2)):
                    cfg = BlockscaledConfig(
                        mode="a16",
                        tile_m=16,
                        tile_n=tile_n,
                        tile_k=64,
                        split_k=split_k,
                        mma_warps=4,
                        a16_backend="tc_gemv",
                    )
                    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
                    query = blockscaled.query_from_call(
                        source,
                        weight,
                        activation_mode="a16",
                        rmsnorm_weight=gamma,
                        out=out,
                    )
                    plan = blockscaled.plan(query, override=cfg)
                    from b12x.preparation import PreparationSession, PreparedCall

                    with PreparationSession(
                        device=device, autotune=False, compile_workers=2
                    ) as session:
                        session.prepare(
                            (
                                plan.request(
                                    name="rmsnorm",
                                    prepare_call=lambda state: PreparedCall(
                                        run=lambda: state.run(
                                            source,
                                            weight.values,
                                            weight.scale_mma,
                                            None,
                                            out=out,
                                            rmsnorm_weight=gamma,
                                            rmsnorm_eps=1e-6,
                                        )
                                    ),
                                ),
                            )
                        )
                        session.freeze()
                        blockscaled.mm(
                            source,
                            weight,
                            out=out,
                            plan=plan,
                            rmsnorm_weight=gamma,
                            rmsnorm_eps=1e-6,
                        )
                    norm = (
                        source.float()
                        * torch.rsqrt(
                            source.float().pow(2).mean(-1, keepdim=True) + 1e-6
                        )
                        * gamma.float()
                    ).to(torch.bfloat16)
                    reference = norm.float() @ decoded.T
                    torch.testing.assert_close(
                        out.float(), reference, rtol=3e-2, atol=3e-2
                    )

    # W2F-03 rounding counterexample with a one-hot MXFP4 projection.
    k = 1280
    n = 128
    packed = torch.zeros((n, k // 2), device=device, dtype=torch.uint8)
    packed[0, 0] = 0b0010  # E2M1 1.0 in the low nibble of element 0.
    storage = swizzle_block_scale(
        torch.full((n, k // 32), 127, device=device, dtype=torch.uint8)
    )
    weight = blockscaled.pack_weight(packed, storage, recipe="mxfp4")
    source = torch.zeros((1, k), device=device, dtype=torch.bfloat16)
    source[0, 0] = 129.0 / 128.0
    source[0, 8] = 2.0**-12
    source[0, 520] = 2.0**-12
    gamma = torch.zeros(k, device=device, dtype=torch.float32)
    gamma[0] = torch.tensor(
        [0x3CE6033A], dtype=torch.int32, device=device
    ).view(torch.float32)[0]
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as bs_nv_tc
    from b12x.gemm.blockscaled import _preparation as bs_prep

    for tile_n in (16, 32):
        for split_k in (1, 2):
            for use_dsmem in (False, True):
                if use_dsmem and split_k == 1:
                    continue
                monkeypatch.setenv(
                    "B12X_TC_GEMV_DSMEM_SPLIT", "1" if use_dsmem else "0"
                )
                for use_pdl in (False, True):
                    if use_pdl:
                        monkeypatch.setenv("B12X_NVFP4_TC_GEMV_PDL", "1")
                    else:
                        monkeypatch.delenv("B12X_NVFP4_TC_GEMV_PDL", raising=False)
                    bs_prep.compile_packed.cache_clear()
                    bs_nv_tc._compile_nvfp4_tc_gemv_cached.cache_clear()
                    bs_nv_tc._compile_mxfp4_tc_gemv_rmsnorm_cached.cache_clear()
                    cfg = BlockscaledConfig(
                        mode="a16",
                        tile_m=16,
                        tile_n=tile_n,
                        tile_k=64,
                        split_k=split_k,
                        mma_warps=4,
                        a16_backend="tc_gemv",
                    )
                    out = torch.empty((1, n), device=device, dtype=torch.bfloat16)
                    query = blockscaled.query_from_call(
                        source,
                        weight,
                        activation_mode="a16",
                        rmsnorm_weight=gamma,
                        out=out,
                    )
                    plan = blockscaled.plan(query, override=cfg)
                    from b12x.preparation import PreparationSession, PreparedCall

                    with PreparationSession(
                        device=device, autotune=False, compile_workers=2
                    ) as session:
                        session.prepare(
                            (
                                plan.request(
                                    name="rmsnorm-counterexample",
                                    prepare_call=lambda state: PreparedCall(
                                        run=lambda: state.run(
                                            source,
                                            weight.values,
                                            weight.scale_mma,
                                            None,
                                            out=out,
                                            rmsnorm_weight=gamma,
                                            rmsnorm_eps=1e-6,
                                        )
                                    ),
                                ),
                            )
                        )
                        session.freeze()
                        blockscaled.mm(
                            source,
                            weight,
                            out=out,
                            plan=plan,
                            rmsnorm_weight=gamma,
                            rmsnorm_eps=1e-6,
                        )
                    assert out[0, 0].view(torch.uint16).item() == 0x3F81


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires SM120/SM121 CUDA GPU"
)
def test_gpu_mxfp4_cuda_graph_replay_and_dual_stream_skeleton():
    """Section 5 graph/concurrency gates: 5x poisoned replay + dual streams."""
    _gpu_require_sm12x()
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.gemm import blockscaled
    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(20261220)
    device = torch.device("cuda")
    groups, rank, group_width, hidden, tokens = 2, 64, 512, 128, 4
    caps = wo.Caps(
        device=device,
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        recipe="mxfp4",
    )
    plan = wo.plan(caps, invocation={"operation": "plain"})
    inv_heads_per_group = 1
    inv_nope_dim = 448
    inv_rope_dim = 64
    inv_plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": inv_heads_per_group,
            "nope_dim": inv_nope_dim,
            "rope_dim": inv_rope_dim,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
    )

    def make_weights():
        war = torch.randint(
            0,
            256,
            (groups, rank, group_width // 2),
            device=device,
            dtype=torch.uint8,
        )
        wbr = torch.randint(
            0,
            256,
            (hidden, (groups * rank) // 2),
            device=device,
            dtype=torch.uint8,
        )
        # Use flat physical F8_128x4-sized storage with exponent 127 (scale 1.0).
        sa = torch.full(
            (
                groups
                * ((rank + 127) // 128)
                * (((group_width // 32) + 3) // 4)
                * 512,
            ),
            127,
            device=device,
            dtype=torch.uint8,
        )
        sb = torch.full(
            (
                ((hidden + 127) // 128)
                * ((((groups * rank) // 32) + 3) // 4)
                * 512,
            ),
            127,
            device=device,
            dtype=torch.uint8,
        )
        return WOProjectionMXFP8Weights(
            MXFP8Rows(war, None, sa),
            MXFP8Rows(wbr, None, sb),
            groups,
            group_width,
            rank,
            hidden,
            False,
        )

    weights = make_weights()
    source = torch.randn(
        (tokens, groups, group_width), device=device, dtype=torch.bfloat16
    )
    out = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
    scratch_specs = plan.scratch_specs()
    inv_scratch_specs = inv_plan.scratch_specs()

    inv_cache_rows = 16
    inv_half_rope = inv_rope_dim // 2
    inv_angles = (
        torch.arange(
            inv_cache_rows * inv_half_rope,
            device=device,
            dtype=torch.float32,
        ).reshape(inv_cache_rows, inv_half_rope)
        * 0.01
    )
    cos_sin_cache = torch.cat(
        (torch.cos(inv_angles), torch.sin(inv_angles)), dim=1
    ).contiguous()
    inv_heads = groups * inv_heads_per_group
    inv_head_dim = inv_nope_dim + inv_rope_dim
    inv_o = torch.randn(
        (tokens, inv_heads, inv_head_dim), device=device, dtype=torch.bfloat16
    )
    positions = torch.arange(tokens, device=device, dtype=torch.int64)
    inv_out = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)

    # Fused RMSNorm MXFP4: in_features=512, padded_k=512, N=128, tile_n=32, split_k=2
    # with explicit workspace (tile_n=32 keeps DSMEM off so every replay poisons
    # live split-K partials + atomic flags).
    from b12x.gemm.blockscaled import _nvfp4_tc_gemv as bs_nv_tc

    rms_n, rms_k = 128, 512
    rms_values = torch.randint(
        0, 256, (rms_n, rms_k // 2), device=device, dtype=torch.uint8
    )
    rms_storage = swizzle_block_scale(
        torch.full(
            (rms_n, rms_k // 32), 127, device=device, dtype=torch.uint8
        )
    )
    rms_weight = blockscaled.pack_weight(
        rms_values, rms_storage, recipe="mxfp4"
    )
    rms_gamma = torch.ones(rms_k, device=device, dtype=torch.bfloat16)
    rms_source = torch.randn(
        (tokens, rms_k), device=device, dtype=torch.bfloat16
    )
    rms_out = torch.empty(
        (tokens, rms_n), device=device, dtype=torch.bfloat16
    )
    rms_ref_out = torch.empty_like(rms_out)
    rms_ws_bytes = bs_nv_tc.nvfp4_tc_gemv_workspace_bytes(
        tokens, rms_n, 2, n_per_cta=32
    )
    rms_workspace = torch.empty(
        (rms_ws_bytes,), device=device, dtype=torch.uint8
    )
    rms_ref_workspace = torch.empty_like(rms_workspace)
    rms_cfg = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=32,
        tile_k=64,
        split_k=2,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    rms_query = blockscaled.query_from_call(
        rms_source,
        rms_weight,
        activation_mode="a16",
        rmsnorm_weight=rms_gamma,
        out=rms_out,
        workspace=rms_workspace,
    )
    rms_plan = blockscaled.plan(rms_query, override=rms_cfg)

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in scratch_specs
        )
        binding = state.bind(
            source_tgd=source, weights=weights, out=out, scratch=scratch
        )
        return PreparedCall(
            run=lambda: state.run(binding), owners=(scratch, binding)
        )

    def prepare_inv_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in inv_scratch_specs
        )
        binding = state.bind_inv_rope(
            o=inv_o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=inv_heads_per_group,
            nope_dim=inv_nope_dim,
            rope_dim=inv_rope_dim,
            out=inv_out,
            scratch=scratch,
        )
        return PreparedCall(
            run=lambda: state.run_inv_rope(binding),
            owners=(scratch, binding),
        )

    def prepare_rmsnorm_call(state):
        return PreparedCall(
            run=lambda: state.run(
                rms_source,
                rms_weight.values,
                rms_weight.scale_mma,
                None,
                workspace=rms_workspace,
                out=rms_out,
                rmsnorm_weight=rms_gamma,
                rmsnorm_eps=1e-6,
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                plan.request(name="wo-graph", prepare_call=prepare_call),
                inv_plan.request(
                    name="wo-inv-rope-graph", prepare_call=prepare_inv_call
                ),
                rms_plan.request(
                    name="mxfp4-rmsnorm-graph",
                    prepare_call=prepare_rmsnorm_call,
                ),
            )
        )
        session.freeze()

        # Plain WO: five replays with distinct inputs + eager references.
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in scratch_specs
        )
        ref_scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in scratch_specs
        )
        ref_out = torch.empty_like(out)
        binding = wo.bind(
            plan,
            scratch=scratch,
            source_tgd=source,
            weights=weights,
            out=out,
        )
        ref_binding = wo.bind(
            plan,
            scratch=ref_scratch,
            source_tgd=source,
            weights=weights,
            out=ref_out,
        )
        wo.run(binding=binding, plan=plan)
        torch.cuda.synchronize()
        replay_inputs = [
            torch.randn(
                (tokens, groups, group_width),
                device=device,
                dtype=torch.bfloat16,
            )
            for _ in range(5)
        ]
        source.copy_(replay_inputs[0])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            wo.run(binding=binding, plan=plan)
        try:
            for replay in range(5):
                source.copy_(replay_inputs[replay])
                for buf in scratch:
                    buf.fill_((replay * 37 + 11) % 256)
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                for buf in ref_scratch:
                    buf.fill_((replay * 53 + 7) % 256)
                ref_out.fill_(float("nan"))
                wo.run(binding=ref_binding, plan=plan)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        finally:
            graph.reset()

        # Inverse-RoPE WO: five replays varying o and positions.
        inv_scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in inv_scratch_specs
        )
        inv_ref_scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in inv_scratch_specs
        )
        inv_ref_out = torch.empty_like(inv_out)
        inv_binding = wo.bind_inv_rope(
            inv_plan,
            scratch=inv_scratch,
            o=inv_o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=inv_heads_per_group,
            nope_dim=inv_nope_dim,
            rope_dim=inv_rope_dim,
            out=inv_out,
        )
        inv_ref_binding = wo.bind_inv_rope(
            inv_plan,
            scratch=inv_ref_scratch,
            o=inv_o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=inv_heads_per_group,
            nope_dim=inv_nope_dim,
            rope_dim=inv_rope_dim,
            out=inv_ref_out,
        )
        inv_o_replays = [
            torch.randn(
                (tokens, inv_heads, inv_head_dim),
                device=device,
                dtype=torch.bfloat16,
            )
            for _ in range(5)
        ]
        inv_pos_replays = [
            torch.tensor(
                [
                    (replay * 3 + tok) % inv_cache_rows
                    for tok in range(tokens)
                ],
                device=device,
                dtype=torch.int64,
            )
            for replay in range(5)
        ]
        inv_o.copy_(inv_o_replays[0])
        positions.copy_(inv_pos_replays[0])
        wo.run_inv_rope(binding=inv_binding, plan=inv_plan)
        torch.cuda.synchronize()
        inv_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(inv_graph):
            wo.run_inv_rope(binding=inv_binding, plan=inv_plan)
        try:
            for replay in range(5):
                inv_o.copy_(inv_o_replays[replay])
                positions.copy_(inv_pos_replays[replay])
                for buf in inv_scratch:
                    buf.fill_((replay * 29 + 5) % 256)
                inv_out.fill_(float("nan"))
                inv_graph.replay()
                torch.cuda.synchronize()
                for buf in inv_ref_scratch:
                    buf.fill_((replay * 41 + 3) % 256)
                inv_ref_out.fill_(float("nan"))
                wo.run_inv_rope(binding=inv_ref_binding, plan=inv_plan)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    inv_out, inv_ref_out, rtol=0, atol=0
                )
        finally:
            inv_graph.reset()

        # Fused RMSNorm MXFP4: five replays varying source + poisoning split-K workspace.
        rms_replay_inputs = [
            torch.randn((tokens, rms_k), device=device, dtype=torch.bfloat16)
            for _ in range(5)
        ]
        rms_source.copy_(rms_replay_inputs[0])
        rms_workspace.fill_(0)
        rms_out.fill_(float("nan"))
        blockscaled.mm(
            rms_source,
            rms_weight,
            out=rms_out,
            workspace=rms_workspace,
            plan=rms_plan,
            rmsnorm_weight=rms_gamma,
            rmsnorm_eps=1e-6,
        )
        torch.cuda.synchronize()
        rms_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rms_graph):
            blockscaled.mm(
                rms_source,
                rms_weight,
                out=rms_out,
                workspace=rms_workspace,
                plan=rms_plan,
                rmsnorm_weight=rms_gamma,
                rmsnorm_eps=1e-6,
            )
        try:
            for replay in range(5):
                rms_source.copy_(rms_replay_inputs[replay])
                rms_workspace.fill_((replay * 31 + 17) % 256)
                rms_out.fill_(float("nan"))
                rms_graph.replay()
                torch.cuda.synchronize()
                rms_ref_workspace.fill_((replay * 43 + 9) % 256)
                rms_ref_out.fill_(float("nan"))
                blockscaled.mm(
                    rms_source,
                    rms_weight,
                    out=rms_ref_out,
                    workspace=rms_ref_workspace,
                    plan=rms_plan,
                    rmsnorm_weight=rms_gamma,
                    rmsnorm_eps=1e-6,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    rms_out, rms_ref_out, rtol=0, atol=0
                )
        finally:
            rms_graph.reset()

        # Two independent streams with distinct inputs, independent scratch, and bindings.
        source_a = replay_inputs[0].clone()
        source_b = replay_inputs[1].clone()
        source.copy_(source_a)
        for buf in ref_scratch:
            buf.fill_(0)
        ref_out.fill_(float("nan"))
        wo.run(binding=ref_binding, plan=plan)
        torch.cuda.synchronize()
        reference_a = ref_out.clone()
        source.copy_(source_b)
        for buf in ref_scratch:
            buf.fill_(0)
        ref_out.fill_(float("nan"))
        wo.run(binding=ref_binding, plan=plan)
        torch.cuda.synchronize()
        reference_b = ref_out.clone()
        assert not torch.equal(reference_a, reference_b)
        stream_a = torch.cuda.Stream()
        stream_b = torch.cuda.Stream()
        scratch_a = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in scratch_specs
        )
        scratch_b = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in scratch_specs
        )
        out_a = torch.empty_like(out)
        out_b = torch.empty_like(out)
        binding_a = wo.bind(
            plan,
            scratch=scratch_a,
            source_tgd=source_a,
            weights=weights,
            out=out_a,
        )
        binding_b = wo.bind(
            plan,
            scratch=scratch_b,
            source_tgd=source_b,
            weights=weights,
            out=out_b,
        )
        torch.cuda.synchronize()
        stream_a.wait_stream(torch.cuda.current_stream())
        stream_b.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream_a):
            wo.run(binding=binding_a, plan=plan, stream=stream_a)
        with torch.cuda.stream(stream_b):
            wo.run(binding=binding_b, plan=plan, stream=stream_b)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_a, reference_a, rtol=0, atol=0)
        torch.testing.assert_close(out_b, reference_b, rtol=0, atol=0)
