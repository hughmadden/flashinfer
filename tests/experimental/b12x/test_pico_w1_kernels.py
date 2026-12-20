"""CPU contract, compile-key, and AST lint tests for Pico Wave 1 kernels.

Covers:
1. CTA-masked BF16 ``TensorCoreGemvKernel`` (Item 2)
2. MXFP8 A16 TC-GEMV optional ``output_dtype=torch.float32`` (Item 2 coarse head)
3. SM121 48-SM ``FusedRouterTopKKernel`` DSMEM split-K support (Item 5b)
"""

from __future__ import annotations

import ast
import contextlib
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def _isolate_kernel_caches():
    def clear():
        from b12x.gemm.bf16_gemv import _tensor_core as tc
        from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8
        from b12x.moe import _fused_router_topk as router

        tc._clear_tc_projection_caches()
        mxfp8._clear_mxfp8_tc_gemv_caches()
        router.compile_fused_router_topk.cache_clear()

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


def _make_mxfp8_weight(n: int = 256, k: int = 512):
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    values = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    scale_mma = torch.empty(
        (32, 4, (n + 127) // 128, 4, (k // 32 + 3) // 4, 1), dtype=torch.uint8
    )
    return MXFP8LinearWeight(
        MXFP8Rows(values=values, scale_rows=None, scale_mma=scale_mma), k, k, n
    )


# ---------------------------------------------------------------------------
# 1. CTA-masked BF16 TensorCoreGemvKernel
# ---------------------------------------------------------------------------


def test_tc_cta_mask_tiles_geometry_and_exports() -> None:
    from b12x.gemm.bf16_gemv import META, api as bf16_api
    from b12x.gemm.bf16_gemv._tensor_core import tc_cta_mask_tiles

    assert tc_cta_mask_tiles(32320) == 2020
    assert tc_cta_mask_tiles(32320, 16) == 2020
    assert tc_cta_mask_tiles(17) == 2
    assert tc_cta_mask_tiles(16) == 1
    assert tc_cta_mask_tiles(17, 8) == 3
    assert tc_cta_mask_tiles(1, 16) == 1

    assert bf16_api.tc_cta_mask_tiles is tc_cta_mask_tiles
    assert "bf16_gemv_masked" in bf16_api.__all__
    assert "tc_cta_mask_tiles" in bf16_api.__all__
    assert "bf16_gemv_masked" in META.entry_points
    assert "tc_cta_mask_tiles" in META.entry_points
    assert callable(bf16_api.bf16_gemv_masked)


def test_cta_mask_query_validation() -> None:
    from dataclasses import replace

    from b12x.gemm.bf16_gemv._preparation import query_from_call
    from b12x.gemm.bf16_gemv._tensor_core import tc_cta_mask_tiles
    from b12x.gemm.bf16_gemv._tuning import TUNING

    x = torch.zeros((4, 1024), dtype=torch.bfloat16)
    weight = torch.zeros((320, 1024), dtype=torch.bfloat16)
    tiles = tc_cta_mask_tiles(320, 16)
    assert tiles == 20

    base = query_from_call(x, weight)
    assert base.use_cta_mask is False

    mask = torch.zeros(tiles, dtype=torch.uint8)
    masked = query_from_call(x, weight, cta_mask=mask)
    assert masked.use_cta_mask is True
    assert query_from_call(x, weight, use_cta_mask=True).use_cta_mask is True

    bad_masks = [
        torch.zeros(tiles, dtype=torch.int32),
        torch.zeros(tiles, dtype=torch.bool),
        torch.zeros(tiles + 1, dtype=torch.uint8),
        torch.zeros((tiles, 1), dtype=torch.uint8),
        torch.zeros(2 * tiles, dtype=torch.uint8)[::2],
        torch.zeros(tiles, dtype=torch.uint8, device="meta"),
        [0] * tiles,
    ]
    for bad in bad_masks:
        with pytest.raises(ValueError):
            query_from_call(x, weight, cta_mask=bad)

    # CTA-masked projection is ineligible for small-K16 and non-TC K.
    x16 = torch.zeros((4, 16), dtype=torch.bfloat16)
    w16 = torch.zeros((64, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        query_from_call(
            x16,
            w16,
            cta_mask=torch.zeros(tc_cta_mask_tiles(64, 16), dtype=torch.uint8),
        )
    x_bad_k = torch.zeros((4, 48), dtype=torch.bfloat16)
    w_bad_k = torch.zeros((64, 48), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        query_from_call(
            x_bad_k,
            w_bad_k,
            cta_mask=torch.zeros(tc_cta_mask_tiles(64, 16), dtype=torch.uint8),
        )

    with pytest.raises(TypeError):
        TUNING.validate_query(replace(masked, use_cta_mask=1), None)


def test_cta_mask_tuning_contract_invariants() -> None:
    from dataclasses import replace

    from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
    from b12x.preparation import DeviceIdentity

    assert TUNING.candidate_contract_version == 37
    assert TUNING.query_schema_version == 25
    assert "use_cta_mask" in TUNING.query_fields

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm89 = DeviceIdentity("nvidia", (8, 9), 114, "RTX 4090 D")

    def _q(m: int) -> GemvQuery:
        return GemvQuery(
            source_dtype="bfloat16",
            weight_dtype="bfloat16",
            max_rows=m,
            in_features=5120,
            out_features=32320,
            source_contiguous=True,
            source_aligned=True,
            weight_contiguous=True,
            weight_aligned=True,
            use_cta_mask=True,
            autotune_effort="default",
        )

    for device in (sm121, sm120, sm89, None):
        for m in (1, 4, 8, 9, 16):
            query = _q(m)
            TUNING.validate_query(query, device)
            config = TUNING.default_config(query, device)
            assert config.backend == "tc"
            assert type(config.split_k) is int and config.split_k >= 1
            TUNING.validate_config(query, config, device)
            space = TUNING.parameter_space(query, device)
            knobs = {knob.name: knob for knob in space.knobs}
            assert knobs["backend"].values == ("tc",)
            space.validate(TUNING.config_payload(config))
            choices = {c for _, c in TUNING.choices(query, device)}
            assert config in choices
            assert choices and all(c.backend == "tc" for c in choices)
            off = {
                c
                for _, c in TUNING.choices(
                    replace(query, autotune_effort="off"), device
                )
            }
            assert off == {config}
        for bad in (
            GemvConfig(backend="simt"),
            GemvConfig(backend="torch"),
            GemvConfig(backend="mma"),
            GemvConfig(backend="prefill"),
            GemvConfig(backend="tc_n8", split_k=1),
            GemvConfig(backend="simt_n2", rows_per_tile=4, block_threads=128),
        ):
            with pytest.raises(ValueError):
                TUNING.validate_config(_q(1), bad, device)


def test_cta_mask_compile_key_isolation_and_launch(monkeypatch) -> None:
    from cutlass import BFloat16, Uint8

    from b12x._lib.compiler import KernelCompileSpec
    from b12x.gemm.bf16_gemv import _tensor_core as tc
    from b12x.gemm.bf16_gemv._tensor_core import (
        SM89TensorCoreGemvKernel,
        SingleRowTCGemvKernel,
        TensorCoreGemvKernel,
        WarpContigTCGemvKernel,
    )

    records = _record_compile(monkeypatch, tc)
    monkeypatch.setenv("B12X_SM89_W11A_GEMV", "1")

    src = Path(tc.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    tc_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TensorCoreGemvKernel"
    )
    methods = {
        node.name: node for node in tc_cls.body if isinstance(node, ast.FunctionDef)
    }
    assert len(methods["__call__"].args.args) - 1 == 12
    assert len(methods["launch_masked"].args.args) - 1 == 13
    assert methods["kernel"].args.args[-1].arg == "cta_mask"
    cta_mask_default = methods["kernel"].args.defaults[-1]
    assert isinstance(cta_mask_default, ast.Constant)
    assert cta_mask_default.value is None

    # Unmasked SM12x path (N >= 1024): exact unchanged tc_multirow 11/10 specs and 12 args.
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: False)
    tc._clear_tc_projection_caches()
    records.clear()
    tc.compile_tc_projection(
        0,
        8,
        1,
        2048,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=False,
    )
    assert len(records) == 2
    base_key = (1, 1, 2048, 1024, "bfloat16", None, False, False, False)
    expected_unmasked = {
        "gemm.bf16_projection.tc_multirow": {
            11: (*base_key, False),
            10: (*base_key, True),
        }
    }
    seen_versions = set()
    for fn, args, spec, _ in records:
        assert type(fn) is TensorCoreGemvKernel
        assert fn.use_cta_mask is False
        assert spec.kernel_id == "gemm.bf16_projection.tc_multirow"
        seen_versions.add(spec.version)
        assert spec == KernelCompileSpec.from_key(
            spec.kernel_id,
            spec.version,
            expected_unmasked[spec.kernel_id][spec.version],
        )
        assert len(args) == 12
        assert args[3].dtype is BFloat16
    assert seen_versions == {10, 11}

    # Narrow unmasked shape (N=320 < 1024, K=1024 % 256 == 0, split_k=1) still uses SingleRowTCGemvKernel.
    tc._clear_tc_projection_caches()
    records.clear()
    tc.compile_tc_projection(
        0,
        8,
        1,
        320,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=False,
    )
    assert len(records) == 1
    assert type(records[0][0]) is SingleRowTCGemvKernel
    assert records[0][2].kernel_id == "gemm.bf16_projection.tc_single_row"

    # Unmasked SM89 path preserves tc_multirow_sm89 version 10.
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: True)
    tc._clear_tc_projection_caches()
    records.clear()
    tc.compile_tc_projection(
        0,
        8,
        1,
        320,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=False,
    )
    assert len(records) == 1
    fn, args, spec, _ = records[0]
    assert type(fn) is SM89TensorCoreGemvKernel and fn.use_cta_mask is False
    assert spec == KernelCompileSpec.from_key(
        "gemm.bf16_projection.tc_multirow_sm89",
        10,
        (1, 1, 320, 1024, "bfloat16", 16, "stream", True),
    )
    assert len(args) == 10

    # Masked SM12x path: dedicated tc_multirow_masked specs and 13 runtime args.
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: False)
    tc._clear_tc_projection_caches()
    records.clear()
    masked_launcher = tc.compile_tc_projection(
        0,
        8,
        1,
        1024,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=True,
    )
    assert len(records) == 2
    seen_w = set()
    for fn, args, spec, _ in records:
        kernel = getattr(fn, "__self__", None)
        if kernel is not None:
            assert type(kernel) is TensorCoreGemvKernel
            assert kernel.use_cta_mask is True
        assert not isinstance(
            fn, (SingleRowTCGemvKernel, WarpContigTCGemvKernel)
        )
        assert spec.kernel_id == "gemm.bf16_projection.tc_multirow_masked"
        assert spec.version == 1
        masked_base_key = (1, 1, 1024, 1024, "bfloat16", None, False, False, False)
        if kernel is not None:
            assert spec == KernelCompileSpec.from_key(
                "gemm.bf16_projection.tc_multirow_masked",
                1,
                (*masked_base_key, kernel.w_aligned32),
            )
            seen_w.add(kernel.w_aligned32)
        assert len(args) == 13
        assert args[3].dtype is BFloat16
        assert args[6].dtype is Uint8
        assert args[6]._assumed_align == 1
    assert seen_w in ({False, True}, set())

    # Even single-row-eligible narrow shapes never route masked calls to
    # SingleRowTCGemvKernel or WarpContigTCGemvKernel.
    tc._clear_tc_projection_caches()
    records.clear()
    tc.compile_tc_projection(
        0,
        4,
        2,
        256,
        5120,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=True,
    )
    assert len(records) == 2
    for fn, args, spec, _ in records:
        kernel = getattr(fn, "__self__", None)
        if kernel is not None:
            assert type(kernel) is TensorCoreGemvKernel
            assert kernel.use_cta_mask is True
        assert not isinstance(
            fn, (SingleRowTCGemvKernel, WarpContigTCGemvKernel)
        )
        assert spec.kernel_id == "gemm.bf16_projection.tc_multirow_masked"
        assert spec.version == 1
        assert len(args) == 13

    # Masked SM89 path: dedicated tc_multirow_sm89_masked spec.
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: True)
    tc._clear_tc_projection_caches()
    records.clear()
    sm89_masked_launcher = tc.compile_tc_projection(
        0,
        8,
        1,
        320,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=True,
    )
    assert len(records) == 1
    fn, args, spec, _ = records[0]
    kernel = getattr(fn, "__self__", None)
    if kernel is not None:
        assert type(kernel) is SM89TensorCoreGemvKernel
        assert kernel.use_cta_mask is True
    assert spec == KernelCompileSpec.from_key(
        "gemm.bf16_projection.tc_multirow_sm89_masked",
        1,
        (1, 1, 320, 1024, "bfloat16", 16, "stream", True),
    )
    assert len(args) == 11
    assert args[2].dtype is BFloat16
    assert args[5].dtype is Uint8
    assert args[5]._assumed_align == 1

    # Invalid masked compile requests fail closed.
    with pytest.raises(ValueError):
        tc.compile_tc_projection(
            0,
            8,
            1,
            320,
            1024,
            "bfloat16",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=8,
            use_cta_mask=True,
        )
    with pytest.raises(ValueError):
        tc.compile_tc_projection(
            0,
            8,
            1,
            320,
            16,
            "bfloat16",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=16,
            use_cta_mask=True,
        )

    # Launch validation + mask pointer passing for masked and unmasked runners.
    run_calls = []
    monkeypatch.setattr(
        tc, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )
    x = torch.zeros((4, 1024), dtype=torch.bfloat16)
    weight = torch.zeros((320, 1024), dtype=torch.bfloat16)
    out = torch.zeros((4, 320), dtype=torch.bfloat16)
    mask = torch.zeros(20, dtype=torch.uint8)
    weight_1024 = torch.zeros((1024, 1024), dtype=torch.bfloat16)
    out_1024 = torch.zeros((4, 1024), dtype=torch.bfloat16)
    mask_1024 = torch.zeros(64, dtype=torch.uint8)

    masked_launcher(x, weight_1024, out_1024, cta_mask=mask_1024)
    assert len(run_calls) == 1
    masked_args = run_calls[-1][1]
    assert len(masked_args) == 13
    assert masked_args[6].dtype is Uint8
    assert masked_args[6]._assumed_align == 1

    for bad in (
        None,
        torch.zeros(64, dtype=torch.int32),
        torch.zeros(64, dtype=torch.bool),
        torch.zeros(63, dtype=torch.uint8),
        torch.zeros((64, 1), dtype=torch.uint8),
        torch.zeros(128, dtype=torch.uint8)[::2],
        torch.zeros(64, dtype=torch.uint8, device="meta"),
    ):
        with pytest.raises(ValueError):
            masked_launcher(x, weight_1024, out_1024, cta_mask=bad)
    assert len(run_calls) == 1

    # Unmasked TensorCoreGemvKernel launcher (N >= 1024) still emits the unchanged 12-argument ABI.
    run_calls.clear()
    tc._clear_tc_projection_caches()
    records.clear()
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: False)
    unmasked_launcher = tc.compile_tc_projection(
        0,
        8,
        1,
        2048,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=False,
    )
    weight_2048 = torch.zeros((2048, 1024), dtype=torch.bfloat16)
    out_2048 = torch.zeros((4, 2048), dtype=torch.bfloat16)
    unmasked_launcher(x, weight_2048, out_2048, alpha=1.0)
    assert len(run_calls) == 1
    assert len(run_calls[-1][1]) == 12

    # Unmasked narrow SingleRowTCGemvKernel launcher (N=320) still emits its unchanged 10-argument ABI.
    run_calls.clear()
    tc._clear_tc_projection_caches()
    records.clear()
    unmasked_narrow = tc.compile_tc_projection(
        0,
        8,
        1,
        320,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=False,
    )
    unmasked_narrow(x, weight, out, alpha=1.0)
    assert len(run_calls) == 1
    assert len(run_calls[-1][1]) == 10

    # SM89 masked runner validates cta_mask and passes it at index 5.
    run_calls.clear()
    sm89_masked_launcher(x, weight, out, cta_mask=mask)
    assert len(run_calls) == 1
    sm89_args = run_calls[-1][1]
    assert len(sm89_args) == 11
    assert sm89_args[5].dtype is Uint8
    assert sm89_args[5]._assumed_align == 1
    with pytest.raises(ValueError):
        sm89_masked_launcher(x, weight, out, cta_mask=None)


def test_bf16_gemv_mask_api_and_custom_ops() -> None:
    from dataclasses import replace

    from b12x.gemm.bf16_gemv import _preparation as bf16_prep
    from b12x.gemm.bf16_gemv import api as bf16_api
    from b12x.gemm.bf16_gemv._tuning import GemvQuery

    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=4,
        in_features=1024,
        out_features=320,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        use_cta_mask=True,
    )
    plan_masked = SimpleNamespace(query=query, handle=0)
    plan_plain = SimpleNamespace(
        query=replace(query, use_cta_mask=False), handle=0
    )
    x = torch.zeros((4, 1024), dtype=torch.bfloat16)
    weight = torch.zeros((320, 1024), dtype=torch.bfloat16)
    out = torch.zeros((4, 320), dtype=torch.bfloat16)
    mask = torch.zeros(20, dtype=torch.uint8)

    with pytest.raises(ValueError, match="caller-owned out"):
        bf16_api.mm(x, weight, plan=plan_masked, out=None, cta_mask=mask)
    with pytest.raises(ValueError, match="use_cta_mask=True"):
        bf16_api.mm(x, weight, plan=plan_masked, out=out, cta_mask=None)
    with pytest.raises(ValueError, match="use_cta_mask=True"):
        bf16_api.mm(x, weight, plan=plan_plain, out=out, cta_mask=mask)
    with pytest.raises(ValueError, match="caller-owned out"):
        bf16_api.bf16_gemv_masked(x, weight, mask, out=None, plan=plan_masked)

    # Custom ops are registered with fake implementations.
    names = (
        "bf16_gemv_masked_out",
        "bf16_gemv_masked_out_workspace",
        "bf16_gemv_masked_out_flags",
        "bf16_gemv_masked_out_workspace_flags",
    )
    for name in names:
        assert hasattr(torch.ops.b12x, name)
    assert callable(bf16_prep.bf16_gemv_masked_out)
    assert callable(bf16_prep.bf16_gemv_masked_out_workspace)
    assert callable(bf16_prep.bf16_gemv_masked_out_flags)
    assert callable(bf16_prep.bf16_gemv_masked_out_workspace_flags)

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fx = torch.empty((4, 1024), dtype=torch.bfloat16)
        fw = torch.empty((320, 1024), dtype=torch.bfloat16)
        fo = torch.empty((4, 320), dtype=torch.bfloat16)
        fm = torch.empty((20,), dtype=torch.uint8)
        fws = torch.empty((128,), dtype=torch.uint8)
        ffl = torch.empty((32,), dtype=torch.uint32)
        fb = torch.empty((320,), dtype=torch.bfloat16)
        assert (
            torch.ops.b12x.bf16_gemv_masked_out(fx, fw, fo, fm, 0, None) is None
        )
        assert (
            torch.ops.b12x.bf16_gemv_masked_out_workspace(
                fx, fw, fo, fws, fm, 0, fb
            )
            is None
        )
        assert (
            torch.ops.b12x.bf16_gemv_masked_out_flags(fx, fw, fo, ffl, fm, 0, None)
            is None
        )
        assert (
            torch.ops.b12x.bf16_gemv_masked_out_workspace_flags(
                fx, fw, fo, fws, ffl, fm, 0, None
            )
            is None
        )


def test_tensor_core_masked_kernel_ast_and_source_invariants() -> None:
    from b12x.gemm.bf16_gemv import _tensor_core as tc

    filename = str(Path(tc.__file__))
    source = Path(tc.__file__).read_text(encoding="utf-8")
    pdl_checked, pdl_errs, clustered, dsmem, cluster_errs = _scan_source_lints(
        source, filename
    )
    assert pdl_errs == []
    assert cluster_errs == []
    assert pdl_checked >= 1 and clustered >= 1 and dsmem >= 1

    tree = ast.parse(source)
    classes = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    tc_cls = classes["TensorCoreGemvKernel"]
    methods = {
        node.name: node for node in tc_cls.body if isinstance(node, ast.FunctionDef)
    }
    kernel = methods["kernel"]
    execute_tile = methods["_execute_tile"]

    assert not any(isinstance(node, ast.Return) for node in ast.walk(kernel))
    assert not any(isinstance(node, ast.Return) for node in ast.walk(execute_tile))

    # Coherent 1-byte mask load intrinsic: ld.global.u8, never .nc, side-effecting.
    ld_u8 = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_ld_global_u8"
    )
    asm_call = next(
        node
        for node in ast.walk(ld_u8)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "inline_asm"
    )
    assert ast.literal_eval(asm_call.args[2]) == "ld.global.u8 $0, [$1];"
    assert ".nc" not in ast.literal_eval(asm_call.args[2])
    assert ast.literal_eval(asm_call.args[3]) == "=r,l"
    assert any(
        kw.arg == "has_side_effects"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in asm_call.keywords
    )

    def _lines_with_call(node: ast.AST, name: str) -> list[int]:
        lines = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                func = sub.func
                attr = getattr(func, "attr", None)
                ident = getattr(func, "id", None)
                if attr == name or ident == name:
                    lines.append(sub.lineno)
        return lines

    wait_lines = _lines_with_call(kernel, "griddepcontrol_wait")
    mask_lines = _lines_with_call(kernel, "_ld_global_u8")
    exec_lines = _lines_with_call(kernel, "_execute_tile")
    launch_lines = _lines_with_call(kernel, "griddepcontrol_launch_dependents")
    assert wait_lines and mask_lines and exec_lines and launch_lines
    assert min(wait_lines) < min(mask_lines) < min(exec_lines) < min(launch_lines)

    # Wait precedes mask read and mask read gates _execute_tile; the else
    # branch runs _execute_tile unconditionally for unmasked kernels.
    cta_if = next(
        stmt
        for stmt in kernel.body
        if isinstance(stmt, ast.If) and "use_cta_mask" in ast.unparse(stmt.test)
    )
    inner_if = cta_if.body[0]
    assert isinstance(inner_if, ast.If)
    assert "_ld_global_u8" in ast.unparse(inner_if.test)
    assert _lines_with_call(inner_if.body[0], "_execute_tile")
    assert inner_if.orelse == []
    assert cta_if.orelse and _lines_with_call(cta_if.orelse[0], "_execute_tile")

    wait_if = next(
        stmt
        for stmt in kernel.body
        if isinstance(stmt, ast.If)
        and "use_pdl" in ast.unparse(stmt.test)
        and _lines_with_call(stmt, "griddepcontrol_wait")
    )
    launch_if = next(
        stmt
        for stmt in kernel.body
        if isinstance(stmt, ast.If)
        and "use_pdl" in ast.unparse(stmt.test)
        and _lines_with_call(stmt, "griddepcontrol_launch_dependents")
    )
    assert kernel.body.index(wait_if) < kernel.body.index(cta_if)
    assert kernel.body.index(cta_if) < kernel.body.index(launch_if)

    # Skipped CTAs execute no cluster ops and no weight/output access.
    kernel_calls = {
        getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        for node in ast.walk(kernel)
        if isinstance(node, ast.Call)
    }
    for forbidden in (
        "cluster_arrive",
        "cluster_arrive_relaxed",
        "cluster_wait",
        "cluster_sync",
        "ld_dsm_v4_f32",
        "_st_cluster",
    ):
        assert forbidden not in kernel_calls
    for sub in ast.walk(kernel):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
            assert sub.value.id not in ("weight", "output", "source", "bias")
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
            assert not sub.func.id.startswith("ld_global")

    # Shared execute path keeps cluster barriers/DSMEM and output stores.
    exec_calls = {
        getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        for node in ast.walk(execute_tile)
        if isinstance(node, ast.Call)
    }
    assert "cluster_arrive" in exec_calls
    assert "cluster_wait" in exec_calls
    assert "ld_dsm_v4_f32" in exec_calls
    assert any(
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "output"
        and isinstance(node.ctx, ast.Store)
        for node in ast.walk(execute_tile)
    )


# ---------------------------------------------------------------------------
# 2. MXFP8 A16 TC-GEMV output_dtype=float32
# ---------------------------------------------------------------------------


def test_mxfp8_tc_gemv_output_dtype_validation_and_rope_rejection() -> None:
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8

    def _mx(**kwargs):
        return mxfp8.MXFP8MultiRowTCGemvKernel(
            256, 512, 512, 1, split_k=1, warps=4, n_per_cta=16, **kwargs
        )

    k_bf = _mx()
    assert k_bf.output_dtype == "bfloat16"
    assert k_bf.output_is_fp32 is False
    k_fp = _mx(output_dtype="float32")
    assert k_fp.output_dtype == "float32"
    assert k_fp.output_is_fp32 is True
    assert _mx(output_dtype=torch.float32).output_is_fp32 is True
    with pytest.raises(ValueError):
        _mx(output_dtype="float16")
    with pytest.raises(ValueError):
        _mx(output_dtype=torch.float16)
    with pytest.raises(ValueError, match="RoPE"):
        mxfp8.MXFP8MultiRowTCGemvKernel(
            256,
            512,
            512,
            1,
            split_k=1,
            warps=4,
            n_per_cta=16,
            rope_head_dim=128,
            rope_dim=64,
            output_dtype="float32",
        )

    def _sm(**kwargs):
        return mxfp8.SM89MXFP8MultiRowTCGemvKernel(
            256, 512, 512, 1, split_k=1, warps=4, n_per_cta=16, **kwargs
        )

    assert _sm().output_is_fp32 is False
    assert _sm(output_dtype=torch.float32).output_dtype == "float32"
    with pytest.raises(ValueError):
        _sm(output_dtype="float16")
    with pytest.raises(ValueError, match="RoPE"):
        mxfp8.SM89MXFP8MultiRowTCGemvKernel(
            256,
            512,
            512,
            1,
            split_k=1,
            warps=4,
            n_per_cta=16,
            rope_head_dim=128,
            rope_dim=64,
            output_dtype="float32",
        )

    def _sk(**kwargs):
        return mxfp8.MXFP8StreamKTCGemvKernel(
            256, 512, 512, max_rows=8, num_ctas=114, warps=4, **kwargs
        )

    assert _sk().output_is_fp32 is False
    assert _sk(output_dtype="float32").output_is_fp32 is True
    with pytest.raises(ValueError):
        _sk(output_dtype="float16")
    with pytest.raises(ValueError, match="RoPE"):
        mxfp8.MXFP8StreamKTCGemvKernel(
            256,
            512,
            512,
            max_rows=8,
            num_ctas=114,
            warps=4,
            rope_head_dim=128,
            rope_dim=64,
            output_dtype="float32",
        )


def test_mxfp8_tc_gemv_compile_key_isolation(monkeypatch) -> None:
    from cutlass import BFloat16, Float32

    from b12x._lib.compiler import KernelCompileSpec
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8

    records = _record_compile(monkeypatch, mxfp8)
    monkeypatch.setenv("B12X_SM89_W11A_GEMV", "1")
    run_calls = []
    monkeypatch.setattr(
        mxfp8, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )

    n, in_features, padded_k, max_rows = 256, 512, 512, 8
    split_k, warps, n_per_cta = 1, 4, 16
    active_k = 512
    eff_warps = mxfp8.effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    assert eff_warps == 4

    source = torch.zeros((4, in_features), dtype=torch.bfloat16)
    values = torch.zeros((n, padded_k), dtype=torch.uint8)
    scales = torch.zeros((16,), dtype=torch.uint8)
    scratch = torch.zeros(1 << 16, dtype=torch.uint8)
    flags = torch.zeros(32, dtype=torch.uint32)

    def _check(records_, kernel_id, version, key, cls, fp32, num_args):
        assert len(records_) == 1
        fn, args, spec, _ = records_[0]
        assert type(fn) is cls
        assert fn.output_is_fp32 is fp32
        assert fn.output_dtype == ("float32" if fp32 else "bfloat16")
        assert spec == KernelCompileSpec.from_key(kernel_id, version, key)
        assert len(args) == num_args
        out_ptr = args[3]
        assert out_ptr.dtype is (Float32 if fp32 else BFloat16)
        assert out_ptr._assumed_align == (4 if fp32 else 16)

    # SM120/SM121: bfloat16 preserves the exact existing spec.
    monkeypatch.setattr(mxfp8, "target_is_pre_hopper", lambda: False)
    mxfp8._clear_mxfp8_tc_gemv_caches()
    records.clear()
    launcher_bf = mxfp8.compile_mxfp8_tc_gemv(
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
    )
    sm120_key = (
        n,
        in_features,
        padded_k,
        1,
        split_k,
        eff_warps,
        n_per_cta,
        False,
        False,
    )
    _check(
        records,
        "gemm.blockscaled.mxfp8_tc_gemv",
        20,
        sm120_key,
        mxfp8.MXFP8MultiRowTCGemvKernel,
        False,
        9,
    )
    # bf16 runner rejects a mismatched float32 output before launching.
    with pytest.raises(ValueError):
        launcher_bf(
            source,
            values,
            scales,
            torch.zeros((4, n), dtype=torch.float32),
            None,
            None,
            0,
        )
    run_calls.clear()
    out_bf16 = torch.zeros((4, n), dtype=torch.bfloat16)
    launcher_bf(source, values, scales, out_bf16, None, None, 0)
    assert len(run_calls) == 1
    assert len(run_calls[0][1]) == 9
    assert run_calls[0][1][3].dtype is BFloat16
    assert run_calls[0][1][3]._assumed_align == 16

    # SM120/SM121: float32 uses the dedicated _fp32 spec and 4-byte align.
    mxfp8._clear_mxfp8_tc_gemv_caches()
    records.clear()
    launcher_fp32 = mxfp8.compile_mxfp8_tc_gemv(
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
        output_dtype=torch.float32,
    )
    _check(
        records,
        "gemm.blockscaled.mxfp8_tc_gemv_fp32",
        1,
        sm120_key,
        mxfp8.MXFP8MultiRowTCGemvKernel,
        True,
        9,
    )
    with pytest.raises(ValueError):
        launcher_fp32(source, values, scales, out_bf16, None, None, 0)
    run_calls.clear()
    out_fp32 = torch.zeros((4, n), dtype=torch.float32)
    launcher_fp32(source, values, scales, out_fp32, None, None, 0)
    assert len(run_calls) == 1
    assert run_calls[0][1][3].dtype is Float32
    assert run_calls[0][1][3]._assumed_align == 4

    # SM89: bfloat16 preserves the existing spec/version and float32 gets _fp32.
    monkeypatch.setattr(mxfp8, "target_is_pre_hopper", lambda: True)
    sm89_key = (
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        eff_warps,
        n_per_cta,
        "f32",
        "stream",
        True,
        True,
    )
    mxfp8._clear_mxfp8_tc_gemv_caches()
    records.clear()
    launcher_sm89_bf = mxfp8.compile_mxfp8_tc_gemv(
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
    )
    _check(
        records,
        "gemm.blockscaled.mxfp8_tc_gemv_sm89",
        14,
        sm89_key,
        mxfp8.SM89MXFP8MultiRowTCGemvKernel,
        False,
        10,
    )
    run_calls.clear()
    launcher_sm89_bf(source, values, scales, out_bf16, None, None, 0)
    assert len(run_calls) == 1
    assert len(run_calls[0][1]) == 10
    assert run_calls[0][1][3].dtype is BFloat16

    mxfp8._clear_mxfp8_tc_gemv_caches()
    records.clear()
    launcher_sm89_fp32 = mxfp8.compile_mxfp8_tc_gemv(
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
        output_dtype=torch.float32,
    )
    _check(
        records,
        "gemm.blockscaled.mxfp8_tc_gemv_sm89_fp32",
        1,
        sm89_key,
        mxfp8.SM89MXFP8MultiRowTCGemvKernel,
        True,
        10,
    )
    with pytest.raises(ValueError):
        launcher_sm89_fp32(source, values, scales, out_bf16, None, None, 0)
    run_calls.clear()
    launcher_sm89_fp32(source, values, scales, out_fp32, None, None, 0)
    assert len(run_calls) == 1
    assert run_calls[0][1][3].dtype is Float32
    assert run_calls[0][1][3]._assumed_align == 4

    # SM89 Stream-K: existing spec/version preserved; float32 gets _fp32.
    streamk_key = (
        n,
        in_features,
        padded_k,
        max_rows,
        114,
        warps,
        "f32",
        "stream",
        False,
        True,
    )
    mxfp8._clear_mxfp8_tc_gemv_caches()
    records.clear()
    launcher_sk_bf = mxfp8.compile_mxfp8_streamk_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        num_ctas=114,
        warps=warps,
        w12d=False,
    )
    _check(
        records,
        "gemm.blockscaled.mxfp8_streamk_tc_gemv",
        3,
        streamk_key,
        mxfp8.MXFP8StreamKTCGemvKernel,
        False,
        10,
    )
    run_calls.clear()
    launcher_sk_bf(
        source, values, scales, out_bf16, scratch=scratch, flags=flags, stream=0
    )
    assert len(run_calls) == 1
    assert len(run_calls[0][1]) == 10
    assert run_calls[0][1][3].dtype is BFloat16

    mxfp8._clear_mxfp8_tc_gemv_caches()
    records.clear()
    launcher_sk_fp32 = mxfp8.compile_mxfp8_streamk_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        num_ctas=114,
        warps=warps,
        w12d=False,
        output_dtype="float32",
    )
    _check(
        records,
        "gemm.blockscaled.mxfp8_streamk_tc_gemv_fp32",
        1,
        streamk_key,
        mxfp8.MXFP8StreamKTCGemvKernel,
        True,
        10,
    )
    with pytest.raises(ValueError):
        launcher_sk_fp32(
            source,
            values,
            scales,
            out_bf16,
            scratch=scratch,
            flags=flags,
            stream=0,
        )
    run_calls.clear()
    launcher_sk_fp32(
        source, values, scales, out_fp32, scratch=scratch, flags=flags, stream=0
    )
    assert len(run_calls) == 1
    assert run_calls[0][1][3].dtype is Float32
    assert run_calls[0][1][3]._assumed_align == 4

    # Invalid output dtype is rejected by public compilers too.
    with pytest.raises(ValueError):
        mxfp8.compile_mxfp8_tc_gemv(
            0, n, in_features, padded_k, max_rows, 1, warps, n_per_cta,
            use_pdl=False, use_dsmem=False, output_dtype="float16",
        )
    with pytest.raises(ValueError):
        mxfp8.compile_mxfp8_streamk_tc_gemv(
            0, n, in_features, padded_k, max_rows, num_ctas=114,
            warps=warps, w12d=False, output_dtype=torch.float16,
        )


def test_mxfp8_output_dtype_tuning_contracts() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    assert TUNING.candidate_contract_version == 85
    assert TUNING.query_schema_version >= 27
    assert "output_dtype" in TUNING.query_fields

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm89 = DeviceIdentity("nvidia", (8, 9), 114, "RTX 4090 D")

    def _q(
        m: int = 4,
        *,
        n: int = 32320,
        k: int = 5120,
        recipe: str = "mxfp8",
        activation_mode: str = "auto",
        output_dtype: str = "float32",
        source_contiguous: bool = True,
    ) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe=recipe,
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            output_dtype=output_dtype,
            activation_mode=activation_mode,
            source_contiguous=source_contiguous,
            source_aligned=True,
            autotune_effort="default",
        )

    for device in (sm121, sm120, sm89):
        for m in (1, 4, 8, 9, 16):
            query = _q(m)
            TUNING.validate_query(query, device)
            config = TUNING.default_config(query, device)
            assert config.mode == "a16"
            assert config.a16_backend == "tc_gemv"
            TUNING.validate_config(query, config, device)
            space = TUNING.parameter_space(query, device)
            knobs = {knob.name: knob for knob in space.knobs}
            assert knobs["mode"].values == ("a16",)
            assert knobs["a16_backend"].values == ("tc_gemv",)
            space.validate(TUNING.config_payload(config))
            choices = {c for _, c in TUNING.choices(query, device)}
            assert config in choices and choices
            assert all(
                c.mode == "a16" and c.a16_backend == "tc_gemv" for c in choices
            )
            off = {
                c
                for _, c in TUNING.choices(
                    replace(query, autotune_effort="off"), device
                )
            }
            assert off == {config}

        query = _q(4)
        for rejected in (
            BlockscaledConfig(mode="quantized"),
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=1,
                mma_warps=4,
                a16_backend="simt_gemv",
            ),
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=1,
                mma_warps=4,
                a16_backend="auto",
            ),
        ):
            with pytest.raises(ValueError):
                TUNING.validate_config(query, rejected, device)

    for bad_recipe in ("nvfp4", "mxfp4", "iq2_xs", "q8_0"):
        with pytest.raises(ValueError):
            TUNING.validate_query(_q(recipe=bad_recipe), sm121)
    with pytest.raises(ValueError):
        TUNING.validate_query(_q(activation_mode="quantized"), sm121)
    TUNING.validate_query(_q(activation_mode="a16"), sm121)
    TUNING.validate_query(_q(16), None)
    with pytest.raises(ValueError):
        TUNING.validate_query(_q(65), None)
    with pytest.raises(ValueError):
        TUNING.validate_query(_q(33, source_contiguous=False), None)
    assert _q(output_dtype="bfloat16").output_dtype == "bfloat16"
    assert (
        BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=5120,
            padded_in_features=5120,
            out_features=32320,
        ).output_dtype
        == "bfloat16"
    )


def test_mxfp8_query_from_call_and_linear_validation(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _linear as bs_linear
    from b12x.gemm.blockscaled import _ops as bs_ops
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._a16 import MXFP4LinearWeight, NVFP4LinearWeight
    from b12x.gemm.blockscaled._iq2_xs import IQ2XSLinearWeight
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    monkeypatch.setattr(
        bs_prep, "_mxfp8_weight_view", lambda scales, n, k, device: scales
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    weight = _make_mxfp8_weight()
    source = torch.zeros((4, 512), dtype=torch.bfloat16)
    out_fp32 = torch.zeros((4, 256), dtype=torch.float32)

    assert bs_prep.query_from_call(source, weight).output_dtype == "bfloat16"
    assert (
        bs_prep.query_from_call(source, weight, out_dtype=torch.float32).output_dtype
        == "float32"
    )
    assert (
        bs_prep.query_from_call(source, weight, out=out_fp32).output_dtype
        == "float32"
    )
    with pytest.raises(ValueError):
        bs_prep.query_from_call(
            source, weight, out=out_fp32, out_dtype=torch.bfloat16
        )
    with pytest.raises(ValueError):
        bs_prep.query_from_call(source, weight, out_dtype=torch.float16)

    nvfp4 = NVFP4LinearWeight(
        values=torch.empty((1,), dtype=torch.uint8),
        scale_mma=torch.empty((1,), dtype=torch.uint8),
        global_scale=torch.ones(1),
        global_scale_kind="multiplier",
        in_features=512,
        out_features=256,
    )
    mxfp4 = MXFP4LinearWeight(
        values=torch.empty((256, 256), dtype=torch.uint8),
        scale_mma=torch.empty((1,), dtype=torch.uint8),
        in_features=512,
        out_features=256,
    )
    iq2 = IQ2XSLinearWeight(
        values=torch.empty((1,), dtype=torch.uint8),
        metadata=torch.empty((1,), dtype=torch.float16),
        in_features=512,
        out_features=256,
    )
    for other in (nvfp4, mxfp4, iq2):
        with pytest.raises(ValueError):
            bs_prep.query_from_call(source, other, out_dtype=torch.float32)
        with pytest.raises(ValueError):
            bs_prep.query_from_call(source, other, out=out_fp32)

    # blockscaled_mm accepts float32 for MXFP8 BF16 source and forwards cleanly.
    monkeypatch.setattr(bs_linear, "_check_gpu_tensor", lambda _name, _tensor: None)
    calls = []

    def spy_linear(lhs, values, scales, global_scale, **kwargs):
        calls.append((lhs, values, scales, global_scale, kwargs))
        out = kwargs.get("out")
        if out is not None:
            return out
        return torch.zeros((lhs.shape[0], 256), dtype=torch.float32)

    monkeypatch.setattr(bs_ops, "linear", spy_linear)
    out = torch.zeros((4, 256), dtype=torch.float32)
    bias = torch.ones((256,), dtype=torch.float32)
    result = bs_linear.blockscaled_mm(
        source, weight, out=out, out_dtype=torch.float32, bias=bias
    )
    assert result is out
    assert torch.equal(out, torch.ones_like(out))
    assert len(calls) == 1
    assert calls[0][4]["out"] is out
    assert "out_dtype" not in calls[0][4]
    assert calls[0][3] is None
    assert calls[0][4]["global_scale_kind"] == "none"

    calls.clear()
    functional_heuristic = bs_linear.blockscaled_mm(
        source, weight, out_dtype=torch.float32
    )
    assert functional_heuristic.dtype == torch.float32
    assert len(calls) == 1
    assert (
        calls[0][4]["out"] is not None
        and calls[0][4]["out"].dtype == torch.float32
        and tuple(calls[0][4]["out"].shape) == (4, 256)
    )

    calls.clear()
    fp32_plan = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=512,
            padded_in_features=512,
            out_features=256,
            output_dtype="float32",
        )
    )
    functional_planned = bs_linear.blockscaled_mm(
        source, weight, plan=fp32_plan, out_dtype=torch.float32
    )
    assert functional_planned.dtype == torch.float32
    assert len(calls) == 1 and calls[0][4]["out"] is None

    bf16_plan = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=512,
            padded_in_features=512,
            out_features=256,
            output_dtype="bfloat16",
        )
    )
    with pytest.raises(ValueError, match="prepared plan output_dtype"):
        bs_linear.blockscaled_mm(
            source, weight, plan=bf16_plan, out_dtype=torch.float32
        )
    with pytest.raises(ValueError, match="prepared plan output_dtype"):
        bs_linear.blockscaled_mm(source, weight, out=out, plan=bf16_plan)

    with pytest.raises(ValueError):
        bs_linear.blockscaled_mm(
            source,
            weight,
            out=out,
            out_dtype=torch.float32,
            bias=torch.ones((256,), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError):
        bs_linear.blockscaled_mm(
            source, weight, out=out, out_dtype=torch.bfloat16
        )
    with pytest.raises(ValueError):
        bs_linear.blockscaled_mm(source, nvfp4, out_dtype=torch.float32)
    with pytest.raises(ValueError):
        bs_linear.blockscaled_mm(source, nvfp4, out=out)
    with pytest.raises(ValueError):
        bs_linear.blockscaled_mm(source, mxfp4, out_dtype=torch.float32)

    # mxfp8_linear forwards BF16-source float32 to blockscaled_mm while FP16
    # and prequantized sources keep the existing dtype contract.
    mm_calls = []

    def spy_mm(lhs, rhs, out=None, **kwargs):
        mm_calls.append((lhs, rhs, out, kwargs))
        return torch.zeros((lhs.shape[0], rhs.out_features), dtype=torch.float32)

    monkeypatch.setattr(bs_linear, "blockscaled_mm", spy_mm)
    bs_linear.mxfp8_linear(source, weight, out_dtype=torch.float32)
    assert len(mm_calls) == 1
    assert mm_calls[-1][3]["out_dtype"] == torch.float32

    source_fp16 = torch.zeros((4, 512), dtype=torch.float16)
    with pytest.raises(ValueError):
        bs_linear.mxfp8_linear(source_fp16, weight, out_dtype=torch.float32)
    prequantized_values = torch.zeros((4, 512), dtype=torch.float8_e4m3fn)
    prequantized_scales = torch.zeros((4, 16), dtype=torch.uint8)
    with pytest.raises(ValueError):
        bs_linear.mxfp8_linear(
            (prequantized_values, prequantized_scales),
            weight,
            out_dtype=torch.float32,
        )


def test_blockscaled_ops_metadata_and_heuristic_fallback(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _ops as bs_ops
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    source = torch.zeros((4, 512), dtype=torch.bfloat16)
    values = torch.zeros((256, 512), dtype=torch.float8_e4m3fn)
    declaration = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=512,
            padded_in_features=512,
            out_features=256,
            output_dtype="float32",
        )
    )
    monkeypatch.setattr(bs_ops, "plan_from_handle", lambda handle: declaration)
    meta = bs_ops._metadata(source, values, 7)
    assert meta.dtype == torch.float32
    assert meta.shape == (4, 256)
    assert bs_ops._metadata(source, values, 0).dtype == torch.bfloat16

    captured = {}
    fake_query = SimpleNamespace(global_scale_kind="none", recipe="mxfp8")

    def fake_heuristic(query, device):
        captured["query"] = query
        captured["device"] = device
        fake_query.global_scale_kind = query.global_scale_kind
        fake_query.recipe = query.recipe
        return SimpleNamespace(query=fake_query)

    class FakeState:
        config = SimpleNamespace(mode="a16")
        query = fake_query

        def run(self, *args, **kwargs):
            return "ran"

    monkeypatch.setattr(bs_prep, "heuristic_plan", fake_heuristic)
    monkeypatch.setattr(
        bs_ops, "require_prepared", lambda declaration, name, device: FakeState()
    )
    monkeypatch.setattr(bs_ops, "plan_from_handle", lambda handle: None)

    out_fp32 = torch.zeros((4, 256), dtype=torch.float32)
    scales = torch.zeros((16,), dtype=torch.uint8)
    result = bs_ops._execute(
        source,
        values,
        scales,
        None,
        None,
        None,
        out_fp32,
        "none",
        None,
        0,
        "any",
    )
    assert result == "ran"
    query = captured["query"]
    assert isinstance(query, BlockscaledQuery)
    assert query.output_dtype == "float32"
    assert query.activation_mode == "a16"

    captured.clear()
    bs_ops._execute(
        source,
        values,
        scales,
        None,
        None,
        None,
        out_fp32,
        "none",
        None,
        0,
        "a16",
    )
    assert captured["query"].activation_mode == "a16"
    assert captured["query"].output_dtype == "float32"


# ---------------------------------------------------------------------------
# 3. SM121 48-SM FusedRouterTopKKernel
# ---------------------------------------------------------------------------


def test_fused_router_supports_sm121_and_rejects_sm89(monkeypatch) -> None:
    from b12x.moe import _fused_router_topk as mod

    current = [(12, 1)]
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _device: current[0]
    )
    device = torch.device("cuda", 0)
    for m in (1, 4, 8, 10, 11, 16):
        assert mod.supports_fused_router_topk(device, m, 5120, 384, 6) is True
    assert mod.supports_fused_router_topk(torch.device("cpu"), 16, 5120, 384, 6) is False
    expected = {
        (8, 9): False,
        (9, 0): False,
        (10, 0): False,
        (12, 0): True,
        (12, 1): True,
        (12, 2): False,
        (13, 0): False,
    }
    for cap, supported in expected.items():
        current[0] = cap
        assert mod.supports_fused_router_topk(device, 16, 5120, 384, 6) is supported


def test_fused_router_split_k_policy_matrix() -> None:
    from b12x.moe._fused_router_topk import fused_router_topk_split_k

    assert fused_router_topk_split_k(5120, 384, 188, allow_dsmem=True) == 4
    assert fused_router_topk_split_k(5120, 384, 170, allow_dsmem=True) == 4
    assert fused_router_topk_split_k(5120, 384, 170, allow_dsmem=False) == 5
    assert fused_router_topk_split_k(5120, 384, 84, allow_dsmem=True) == 2
    assert fused_router_topk_split_k(5120, 384, 48, allow_dsmem=True) == 2
    assert fused_router_topk_split_k(5120, 384, 48, allow_dsmem=False) == 1
    assert fused_router_topk_split_k(5120, 384, 46, allow_dsmem=True) == 1
    assert fused_router_topk_split_k(5120, 384, 46, allow_dsmem=False) == 1
    assert fused_router_topk_split_k(5120, 128, 48, allow_dsmem=True) == 4
    assert fused_router_topk_split_k(5120, 128, 48, allow_dsmem=False) == 5


def test_fused_router_kernel_degree_and_ast_lints() -> None:
    from b12x.moe import _fused_router_topk as mod

    for m in (1, 8, 10, 11, 16):
        kernel = mod.FusedRouterTopKKernel(
            5120,
            384,
            6,
            max_rows=m,
            split_k=2,
            use_dsmem=True,
            has_image_bias=True,
        )
        assert kernel.n_blocks == 24
        assert kernel.total_ctas == 48
        assert kernel.total_ctas == kernel.n_blocks * kernel.split_k
        assert kernel.total_ctas % kernel.split_k == 0
        assert kernel.warps == 10
        assert kernel.chunks_per_warp == 4
        assert kernel.multi_cta_final == (m > 10)
        assert (
            mod._fused_router_dsmem_smem_bytes(kernel.warps, m)
            == kernel._shared_storage_cls().size_in_bytes()
        )

    filename = str(Path(mod.__file__))
    source = Path(mod.__file__).read_text(encoding="utf-8")
    pdl_checked, pdl_errs, clustered, dsmem, cluster_errs = _scan_source_lints(
        source, filename
    )
    assert pdl_errs == []
    assert cluster_errs == []
    assert pdl_checked >= 1 and clustered >= 1 and dsmem >= 1


def test_compile_fused_router_topk_sm121_selection(monkeypatch) -> None:
    from b12x._lib.utils import dsmem as dsmem_mod
    from b12x.moe import _fused_router_topk as mod

    current_sms = [48]
    calls: list[tuple[int, bool]] = []

    def fake_cached(
        ordinal,
        hidden,
        experts,
        top_k,
        max_rows,
        eff_split_k,
        score_func,
        renormalize,
        has_correction_bias,
        has_image_bias,
        has_valid_tokens,
        bias_dtype,
        use_pdl,
        eff_use_dsmem,
    ):
        calls.append((eff_split_k, eff_use_dsmem))
        return SimpleNamespace(split_k=eff_split_k, use_dsmem=eff_use_dsmem)

    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(mod, "_compile_fused_router_topk_cached", fake_cached)
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _ord: current_sms[0])
    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", lambda *_a, **_k: True)
    monkeypatch.setattr(dsmem_mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(
        dsmem_mod, "get_active_sm_count", lambda _ord, stream=None: current_sms[0]
    )
    monkeypatch.setattr(
        dsmem_mod, "device_cluster_launch_supported", lambda _ord: True
    )
    monkeypatch.setattr(dsmem_mod, "device_sm_limits", lambda _ord: (102400, 65536))
    monkeypatch.setattr(dsmem_mod, "_cuda_device_ordinal", lambda _ord: 0)

    calls.clear()
    selected = mod.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
    assert selected.split_k == 2 and selected.use_dsmem is True
    assert calls == [(2, True)]

    current_sms[0] = 46
    calls.clear()
    fallback = mod.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
    assert fallback.split_k == 1 and fallback.use_dsmem is False
    assert calls == [(1, False)]

    current_sms[0] = 48
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")
    calls.clear()
    env_off = mod.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
    assert env_off.split_k == 1 and env_off.use_dsmem is False
    assert calls == [(1, False)]


def test_fused_router_run_require_min_compute_sms_contract(monkeypatch) -> None:
    from b12x._lib.utils import device as device_mod
    from b12x.moe import _fused_router_topk as mod

    _record_compile(monkeypatch, mod)
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    run_calls = []
    monkeypatch.setattr(
        mod, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", lambda _stream: 0)

    rows, hidden, experts, top_k = 2, 5120, 384, 6
    x = _as_cuda_tensor(torch.zeros((rows, hidden), dtype=torch.bfloat16))
    weight = _as_cuda_tensor(torch.zeros((experts, hidden), dtype=torch.bfloat16))
    partials = _as_cuda_tensor(torch.zeros(1, dtype=torch.float32))
    counter = _as_cuda_tensor(torch.zeros(25, dtype=torch.int32))
    router_logits = _as_cuda_tensor(torch.zeros((rows, experts), dtype=torch.float32))
    topk_logits = _as_cuda_tensor(torch.zeros((rows, top_k), dtype=torch.float32))
    topk_ids = _as_cuda_tensor(torch.zeros((rows, top_k), dtype=torch.int32))
    topk_weights = _as_cuda_tensor(torch.zeros((rows, top_k), dtype=torch.float32))
    correction_bias = _as_cuda_tensor(torch.zeros((experts,), dtype=torch.float32))

    def _run(runner):
        runner(
            x,
            weight,
            partials,
            counter,
            topk_logits,
            topk_ids,
            topk_weights,
            router_logits=router_logits,
            correction_bias=correction_bias,
            routed_scaling_factor=1.0,
            stream=None,
        )

    # Real require_min_compute_sms against an emulated active SM partition.
    active_sms = [48]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device_mod, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(device_mod, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(
        device_mod,
        "_normalize_cuda_device",
        lambda _device: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_mod,
        "get_active_sm_count",
        lambda *_a, **_k: active_sms[0],
    )
    real_require = mod.require_min_compute_sms
    require_calls = []

    def recording_require(required_sms, **kwargs):
        require_calls.append((required_sms, kwargs))
        return real_require(required_sms, **kwargs)

    monkeypatch.setattr(mod, "require_min_compute_sms", recording_require)

    mod._compile_fused_router_topk_cached.cache_clear()
    dsmem_runner = mod._compile_fused_router_topk_cached(
        0,
        hidden,
        experts,
        top_k,
        16,
        2,
        "sigmoid",
        True,
        True,
        False,
        False,
        torch.float32,
        True,
        True,
    )
    with device_mod.track_capture_min_compute_sms() as box:
        _run(dsmem_runner)
    assert require_calls[-1][0] == 2
    assert require_calls[-1][1]["owner"] == "FusedRouterTopK(dsmem)"
    assert require_calls[-1][1]["device"] == x.device
    assert require_calls[-1][1]["stream"] is None
    assert box["min_compute_sms"] == 2
    assert len(run_calls) == 1

    # Fail closed when the active SM partition is smaller than eff_split_k.
    active_sms[0] = 1
    run_calls.clear()
    with pytest.raises(ValueError, match=r"FusedRouterTopK\(dsmem\) requires 2"):
        _run(dsmem_runner)
    assert run_calls == []

    # Non-DSMEM runner never invokes require_min_compute_sms.
    calls_before = len(require_calls)
    mod._compile_fused_router_topk_cached.cache_clear()
    nodsmem_runner = mod._compile_fused_router_topk_cached(
        0,
        hidden,
        experts,
        top_k,
        16,
        1,
        "sigmoid",
        True,
        True,
        False,
        False,
        torch.float32,
        True,
        False,
    )
    with device_mod.track_capture_min_compute_sms() as box_plain:
        _run(nodsmem_runner)
    assert len(require_calls) == calls_before
    assert box_plain["min_compute_sms"] == 0
    assert len(run_calls) == 1


def test_fused_router_run_w1_07_stream_locality_fails_closed(monkeypatch) -> None:
    from unittest.mock import MagicMock

    import cuda.bindings.driver as cu

    from b12x.moe import _fused_router_topk as mod

    _record_compile(monkeypatch, mod)
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    device_contexts: list[int] = []

    @contextlib.contextmanager
    def fake_cuda_device(ordinal):
        device_contexts.append(int(ordinal))
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    converted_streams: list[int | None] = []

    def fake_stream_from_int_or_current(stream_int):
        converted_streams.append(stream_int)
        return stream_int if stream_int is not None else 0

    monkeypatch.setattr(
        mod, "cuda_stream_from_int_or_current", fake_stream_from_int_or_current
    )
    mod._compile_fused_router_topk_cached.cache_clear()
    runner = mod._compile_fused_router_topk_cached(
        0,
        5120,
        384,
        6,
        16,
        1,
        "sigmoid",
        True,
        True,
        False,
        False,
        torch.float32,
        True,
        False,
    )

    rows, hidden, experts, top_k = 2, 5120, 384, 6
    x = _as_cuda_tensor(torch.zeros((rows, hidden), dtype=torch.bfloat16))
    weight = _as_cuda_tensor(torch.zeros((experts, hidden), dtype=torch.bfloat16))
    partials = _as_cuda_tensor(torch.zeros(1, dtype=torch.float32))
    counter = _as_cuda_tensor(torch.zeros(25, dtype=torch.int32))
    router_logits = _as_cuda_tensor(torch.zeros((rows, experts), dtype=torch.float32))
    topk_logits = _as_cuda_tensor(torch.zeros((rows, top_k), dtype=torch.float32))
    topk_ids = _as_cuda_tensor(torch.zeros((rows, top_k), dtype=torch.int32))
    topk_weights = _as_cuda_tensor(torch.zeros((rows, top_k), dtype=torch.float32))
    correction_bias = _as_cuda_tensor(torch.zeros((experts,), dtype=torch.float32))
    make_ptr_calls = []
    run_calls = []

    def spy_make_ptr(*args, **kwargs):
        make_ptr_calls.append((args, kwargs))
        return "ptr"

    monkeypatch.setattr(mod, "make_ptr", spy_make_ptr)
    monkeypatch.setattr(
        mod, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )

    def invoke(stream):
        runner(
            x,
            weight,
            partials,
            counter,
            topk_logits,
            topk_ids,
            topk_weights,
            router_logits=router_logits,
            correction_bias=correction_bias,
            routed_scaling_factor=1.0,
            stream=stream,
        )

    cuda_initialized = [True]
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized[0])
    query_calls: list[int] = []

    def set_query(result):
        def fake_query(handle):
            query_calls.append(int(handle))
            return result

        monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", fake_query)

    def clear_spies():
        make_ptr_calls.clear()
        run_calls.clear()
        query_calls.clear()
        converted_streams.clear()
        device_contexts.clear()

    def assert_rejected(stream, match):
        clear_spies()
        with pytest.raises(ValueError, match=match):
            invoke(stream)
        assert make_ptr_calls == []
        assert run_calls == []
        assert converted_streams == []
        assert device_contexts == []

    def assert_accepted(stream, *, expected_stream_int):
        clear_spies()
        invoke(stream)
        assert len(make_ptr_calls) == 12
        assert len(run_calls) == 1
        assert converted_streams == [expected_stream_int]
        assert device_contexts == [0]

    success_0 = (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(0))
    foreign_1 = (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(1))
    error_result = (cu.CUresult.CUDA_ERROR_INVALID_HANDLE, cu.CUdevice(0))

    # 1. Wrapper exposing only cuda_stream (no device metadata).
    stream_only_wrapper = SimpleNamespace(cuda_stream=0x1234)

    cuda_initialized[0] = False
    set_query(success_0)
    assert_rejected(stream_only_wrapper, "CUDA is not initialized")
    assert query_calls == []

    cuda_initialized[0] = True
    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
    assert_rejected(stream_only_wrapper, "cuStreamGetDevice is unavailable")

    set_query(error_result)
    assert_rejected(stream_only_wrapper, "cuStreamGetDevice returned")

    set_query(foreign_1)
    assert_rejected(
        stream_only_wrapper, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == [0x1234]

    set_query(success_0)
    assert_accepted(stream_only_wrapper, expected_stream_int=0x1234)
    assert query_calls == [0x1234]

    # 2. Wrapper with spoofed matching device metadata still requires driver
    # confirmation of the raw handle's locality.
    spoofed_wrapper = SimpleNamespace(
        device=torch.device("cuda", 0), cuda_stream=0x1234
    )
    cuda_initialized[0] = True
    set_query(foreign_1)
    assert_rejected(
        spoofed_wrapper, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == [0x1234]

    # 3. Raw int and CUstream handles.
    for raw_stream in (0x1234, cu.CUstream(0x1234)):
        cuda_initialized[0] = False
        set_query(success_0)
        assert_rejected(raw_stream, "CUDA is not initialized")
        assert query_calls == []

        cuda_initialized[0] = True
        monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
        assert_rejected(raw_stream, "cuStreamGetDevice is unavailable")

        set_query(error_result)
        assert_rejected(raw_stream, "cuStreamGetDevice returned")

        set_query(foreign_1)
        assert_rejected(
            raw_stream, "stream must reside on cuda:0, got cuda:1"
        )
        assert query_calls == [0x1234]

        set_query(success_0)
        assert_accepted(raw_stream, expected_stream_int=0x1234)
        assert query_calls == [0x1234]

    # Default null stream (raw 0 / CUstream(0)) is bound to expected_device via
    # torch.cuda.device(ordinal) and never queries the driver.
    cuda_initialized[0] = False
    zero_query_calls: list[int] = []

    def fake_zero_query(handle):
        zero_query_calls.append(int(handle))
        return success_0

    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", fake_zero_query)
    for zero_stream in (0, cu.CUstream(0)):
        assert_accepted(zero_stream, expected_stream_int=0)
    assert zero_query_calls == []

    # Invalid handle types and unrecognized stream objects fail closed.
    cuda_initialized[0] = True
    set_query(success_0)
    assert_rejected(-1, "invalid CUDA stream handle -1")
    for bool_stream in (True, False):
        assert_rejected(
            bool_stream,
            "stream must be None, a torch.cuda.Stream, CUstream, or non-negative int",
        )
    assert_rejected("cuda:0", "unsupported stream object of type str")
    assert_rejected(object(), "unsupported stream object of type object")
    assert_rejected(
        SimpleNamespace(device=torch.device("cuda", 0)),
        "unsupported stream object of type SimpleNamespace",
    )
    assert_rejected(
        SimpleNamespace(cuda_stream=True),
        "invalid cuda_stream=True",
    )
    assert_rejected(
        SimpleNamespace(cuda_stream=-1),
        "invalid CUDA stream handle -1",
    )

    # 4. torch.cuda.Stream validates .device metadata before any driver query,
    # and explicit nonzero handles still require driver confirmation.
    valid_stream = MagicMock(spec=torch.cuda.Stream)
    valid_stream.device = torch.device("cuda", 0)
    valid_stream.cuda_stream = 0x5678

    cuda_initialized[0] = False
    set_query(success_0)
    assert_rejected(valid_stream, "CUDA is not initialized")
    assert query_calls == []

    cuda_initialized[0] = True
    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
    assert_rejected(valid_stream, "cuStreamGetDevice is unavailable")

    set_query(error_result)
    assert_rejected(valid_stream, "cuStreamGetDevice returned")
    assert query_calls == [0x5678]

    set_query(foreign_1)
    assert_rejected(
        valid_stream, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == [0x5678]

    set_query(success_0)
    assert_accepted(valid_stream, expected_stream_int=0x5678)
    assert query_calls == [0x5678]

    zero_handle_stream = MagicMock(spec=torch.cuda.Stream)
    zero_handle_stream.device = torch.device("cuda", 0)
    zero_handle_stream.cuda_stream = 0
    cuda_initialized[0] = False
    set_query(foreign_1)
    assert_accepted(zero_handle_stream, expected_stream_int=0)
    assert query_calls == []

    foreign_stream = MagicMock(spec=torch.cuda.Stream)
    foreign_stream.device = torch.device("cuda", 1)
    foreign_stream.cuda_stream = 0x5678
    cuda_initialized[0] = True
    set_query(success_0)
    assert_rejected(
        foreign_stream, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == []

    foreign_zero_stream = MagicMock(spec=torch.cuda.Stream)
    foreign_zero_stream.device = torch.device("cuda", 1)
    foreign_zero_stream.cuda_stream = 0
    assert_rejected(
        foreign_zero_stream, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == []

    missing_device_stream = MagicMock(spec=torch.cuda.Stream)
    missing_device_stream.device = None
    missing_device_stream.cuda_stream = 0x5678
    assert_rejected(
        missing_device_stream,
        "stream must expose a CUDA device matching cuda:0",
    )
    assert query_calls == []

    # 5. ExternalStream wraps caller-supplied raw handles so non-zero handles
    # still require driver confirmation, and malformed .device fails closed.
    spoofed_external = MagicMock(spec=torch.cuda.ExternalStream)
    spoofed_external.device = torch.device("cuda", 0)
    spoofed_external.cuda_stream = 0x5678
    cuda_initialized[0] = True
    set_query(foreign_1)
    assert_rejected(
        spoofed_external,
        "stream must reside on cuda:0, got cuda:1",
    )
    assert query_calls == [0x5678]

    set_query(success_0)
    clear_spies()
    invoke(spoofed_external)
    assert len(make_ptr_calls) == 12
    assert len(run_calls) == 1
    assert query_calls == [0x5678]

    assert_rejected(
        SimpleNamespace(device=object(), cuda_stream=0x5678),
        "stream has invalid device metadata",
    )


def _pack_router_key(sel: float, expert_id: int) -> int:
    if math.isnan(sel):
        return 0
    clean = sel + 0.0
    if math.isnan(clean):
        return 0
    bits = struct.unpack("<I", struct.pack("<f", clean))[0]
    key_u32 = bits | 0x80000000
    if bits & 0x80000000:
        key_u32 = (~bits) & 0xFFFFFFFF
    return ((key_u32 << 16) | (expert_id & 0xFFFF))


def test_fused_router_key_packing_ieee754_reference() -> None:
    ids = list(range(8))
    values = [-float("inf"), -1e30, -2.5, -1.0, -0.0, 0.0, 1e-30, 1.0, 2.5, 1e30, float("inf")]
    keys = [_pack_router_key(v, i) for i, v in enumerate(values)]
    # Non-decreasing in float32 value; -0.0 and +0.0 normalize identically.
    ordered = sorted(
        [(struct.unpack("<f", struct.pack("<f", v))[0], i) for i, v in enumerate(values)]
    )
    ordered_keys = [_pack_router_key(v, i) for v, i in ordered]
    assert ordered_keys == sorted(ordered_keys)
    assert _pack_router_key(-0.0, 5) == _pack_router_key(0.0, 5)
    # Tie-breaking is descending expert ID: -0.0 and +0.0 must tie, so ID 5 wins.
    assert _pack_router_key(-0.0, 5) > _pack_router_key(0.0, 2)
    assert _pack_router_key(1.0, 7) > _pack_router_key(1.0, 3)
    # Negative values sort below zero, below positive values; infinities at ends.
    assert (
        _pack_router_key(-float("inf"), 0)
        < _pack_router_key(-1.0, 0)
        < _pack_router_key(-0.0, 0)
        < _pack_router_key(1.0, 0)
        < _pack_router_key(float("inf"), 0)
    )
    # NaN is excluded (packed key 0, lower than every valid score key).
    assert _pack_router_key(float("nan"), 999) == 0
    assert _pack_router_key(float("nan"), 999) < _pack_router_key(-float("inf"), 0)
    entries = [
        (-2.0, 2),
        (float("nan"), 900),
        (2.5, 3),
        (2.5, 1),
        (-0.0, 4),
        (0.0, 7),
    ]
    selected = sorted(
        ((_pack_router_key(score, idx), idx) for score, idx in entries),
        reverse=True,
    )
    top_ids = [idx for _, idx in selected[:4]]
    assert top_ids == [3, 1, 7, 4]
    assert 900 not in top_ids
    assert _pack_router_key(float("nan"), 0) == 0

# ---------------------------------------------------------------------------
# Wave 1.1 repair-round regressions: W1-01
# ---------------------------------------------------------------------------


def test_w1_01_masked_splitk_buffer_validation_and_non_aliasing(monkeypatch) -> None:
    from b12x.gemm.bf16_gemv import _tensor_core as tc

    for is_sm89, n, k, max_rows in (
        (True, 32, 512, 1),
        (False, 1024, 1024, 8),
    ):
        monkeypatch.setattr(tc, "target_is_pre_hopper", lambda is_sm89=is_sm89: is_sm89)
        monkeypatch.setenv("B12X_SM89_W11A_GEMV", "1")
        records = _record_compile(monkeypatch, tc)
        tc._clear_tc_projection_caches()
        records.clear()
        launcher = tc.compile_tc_projection(
            0,
            max_rows,
            2,
            n,
            k,
            "bfloat16",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=16,
            use_cta_mask=True,
        )
        assert records
        compiled_rows = ((max_rows + 7) // 8) * 8
        partials_bytes = tc.tc_splitk_partials_bytes(
            compiled_rows, n, 2, tile_n=16
        )
        flags_bytes = tc.tc_splitk_flags_bytes(n, 2, tile_n=16)
        required_workspace = tc.tc_splitk_workspace_bytes(
            compiled_rows, n, 2, tile_n=16
        )
        assert partials_bytes > 0 and flags_bytes > 0
        flags_numel = flags_bytes // 4
        assert flags_numel >= 2

        m = 1
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        weight = torch.zeros((n, k), dtype=torch.bfloat16)
        out = torch.zeros((m, n), dtype=torch.bfloat16)
        tiles = tc.tc_cta_mask_tiles(n, 16)
        mask = torch.zeros(tiles, dtype=torch.uint8)
        run_calls = []
        zero_calls = []
        monkeypatch.setattr(tc, "run_compiled", lambda prog, args: run_calls.append(args))
        monkeypatch.setattr(
            tc,
            "zero_u32_async",
            lambda tensor, stream: zero_calls.append((tensor, stream)),
        )

        def reject(**overrides):
            run_calls.clear()
            zero_calls.clear()
            call_x = overrides.pop("x", x)
            call_weight = overrides.pop("weight", weight)
            call_out = overrides.pop("out", out)
            bias = overrides.pop("bias", None)
            kwargs = dict(scratch=None, flags=None, cta_mask=mask)
            kwargs.update(overrides)
            with pytest.raises(ValueError):
                launcher(call_x, call_weight, call_out, bias, **kwargs)
            assert run_calls == []
            assert zero_calls == []

        valid_scratch = torch.zeros(partials_bytes, dtype=torch.uint8)
        valid_flags = torch.zeros(flags_numel, dtype=torch.uint32)

        # Separate flags: undersized, wrong dtype, noncontiguous.
        reject(
            scratch=valid_scratch,
            flags=torch.zeros(flags_numel - 1, dtype=torch.uint32),
        )
        reject(
            scratch=valid_scratch,
            flags=torch.zeros(flags_numel, dtype=torch.int32),
        )
        reject(
            scratch=valid_scratch,
            flags=torch.zeros(flags_bytes, dtype=torch.uint8),
        )
        reject(
            scratch=valid_scratch,
            flags=torch.zeros(flags_numel * 2, dtype=torch.uint32)[::2],
        )

        # Aliased flags overlapping out / scratch / cta_mask / x / weight / bias.
        out_bytes = m * n * 2
        base = torch.zeros(max(out_bytes, flags_bytes), dtype=torch.uint8)
        reject(
            out=base[:out_bytes].view(torch.bfloat16).view(m, n),
            scratch=valid_scratch,
            flags=base[:flags_bytes].view(torch.uint32),
        )
        scratch_alias = torch.zeros(required_workspace, dtype=torch.uint8)
        reject(
            scratch=scratch_alias,
            flags=scratch_alias[:flags_bytes].view(torch.uint32),
        )
        mask_base = torch.zeros(max(tiles, flags_bytes), dtype=torch.uint8)
        reject(
            scratch=valid_scratch,
            flags=mask_base[:flags_bytes].view(torch.uint32),
            cta_mask=mask_base[:tiles],
        )
        x_bytes = m * k * 2
        x_base = torch.zeros(max(x_bytes, flags_bytes), dtype=torch.uint8)
        reject(
            x=x_base[:x_bytes].view(torch.bfloat16).view(m, k),
            scratch=valid_scratch,
            flags=x_base[:flags_bytes].view(torch.uint32),
        )
        weight_bytes = n * k * 2
        weight_base = torch.zeros(max(weight_bytes, flags_bytes), dtype=torch.uint8)
        reject(
            weight=weight_base[:weight_bytes].view(torch.bfloat16).view(n, k),
            scratch=valid_scratch,
            flags=weight_base[:flags_bytes].view(torch.uint32),
        )
        bias_base = torch.zeros(max(n * 2, flags_bytes), dtype=torch.uint8)
        reject(
            bias=bias_base[: n * 2].view(torch.bfloat16),
            scratch=valid_scratch,
            flags=bias_base[:flags_bytes].view(torch.uint32),
        )

        # Unaligned / undersized / noncontiguous scratch.
        unaligned_base = torch.zeros(required_workspace + 32, dtype=torch.uint8)
        offset = 1
        while (int(unaligned_base.data_ptr()) + offset) % 16 == 0:
            offset += 1
        unaligned_scratch = unaligned_base[offset : offset + required_workspace]
        reject(scratch=unaligned_scratch)
        reject(scratch=unaligned_scratch, flags=valid_flags)
        reject(scratch=torch.zeros(required_workspace - 1, dtype=torch.uint8))
        reject(
            scratch=torch.zeros(max(1, partials_bytes - 1), dtype=torch.uint8),
            flags=valid_flags,
        )
        reject(scratch=torch.zeros(required_workspace * 2, dtype=torch.uint8)[::2])
        reject(
            scratch=torch.zeros(partials_bytes * 2, dtype=torch.uint8)[::2],
            flags=valid_flags,
        )

        # Combined-workspace alias rejection happens before zero_u32_async.
        scratch_out_base = torch.zeros(required_workspace, dtype=torch.uint8)
        reject(
            out=scratch_out_base[:out_bytes].view(torch.bfloat16).view(m, n),
            scratch=scratch_out_base,
        )
        scratch_mask_base = torch.zeros(required_workspace, dtype=torch.uint8)
        reject(
            scratch=scratch_mask_base,
            cta_mask=scratch_mask_base[:tiles],
        )
        scratch_x_base = torch.zeros(required_workspace, dtype=torch.uint8)
        reject(
            x=scratch_x_base[:x_bytes].view(torch.bfloat16).view(m, k),
            scratch=scratch_x_base,
        )

        # Output overlapping read-only operands is always rejected.
        out_mask_base = torch.zeros(max(out_bytes, tiles), dtype=torch.uint8)
        reject(
            out=out_mask_base[:out_bytes].view(torch.bfloat16).view(m, n),
            scratch=valid_scratch,
            flags=valid_flags,
            cta_mask=out_mask_base[:tiles],
        )
        out_x_base = torch.zeros(max(out_bytes, x_bytes), dtype=torch.uint8)
        reject(
            out=out_x_base[:out_bytes].view(torch.bfloat16).view(m, n),
            x=out_x_base[:x_bytes].view(torch.bfloat16).view(m, k),
            scratch=valid_scratch,
            flags=valid_flags,
        )

        # Valid separate flags path.
        run_calls.clear()
        zero_calls.clear()
        launcher(
            x,
            weight,
            out,
            None,
            scratch=valid_scratch,
            flags=valid_flags,
            cta_mask=mask,
        )
        assert len(run_calls) == 1
        assert zero_calls == []

        # Valid combined-workspace path zeroes flags after all validation.
        run_calls.clear()
        zero_calls.clear()
        combined = torch.zeros(required_workspace, dtype=torch.uint8)
        launcher(x, weight, out, None, scratch=combined, cta_mask=mask)
        assert len(run_calls) == 1
        assert len(zero_calls) == 1
        zeroed, zero_stream = zero_calls[0]
        assert zeroed.dtype is torch.uint32
        assert zeroed.numel() == flags_numel
        assert zeroed.is_contiguous()
        assert int(zeroed.data_ptr()) == int(combined.data_ptr()) + partials_bytes
        assert zero_stream == 0


def test_w1_01_preparation_state_masked_buffer_validation(monkeypatch) -> None:
    from b12x.gemm.bf16_gemv import _kernel, _preparation as prep
    from b12x.gemm.bf16_gemv import _tensor_core as tc
    from b12x.gemm.bf16_gemv._tuning import GemvQuery

    monkeypatch.setattr(_kernel, "_validate", lambda *args, **kwargs: None)
    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=1,
        in_features=512,
        out_features=32,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        bias_dtype="bfloat16",
        use_cta_mask=True,
    )
    required_workspace = tc.tc_splitk_workspace_bytes(1, 32, 2, tile_n=16)
    calls = []

    def launcher(*args, **kwargs):
        calls.append((args, kwargs))
        return args[2]

    state = prep._GemvExecutionState(
        query=query,
        device=torch.device("cpu"),
        launcher=launcher,
        tc_split_k=2,
        required_workspace=required_workspace,
        persistent_flags_bytes=128,
    )
    x = torch.zeros((1, 512), dtype=torch.bfloat16)
    weight = torch.zeros((32, 512), dtype=torch.bfloat16)
    out = torch.zeros((1, 32), dtype=torch.bfloat16)
    bias = torch.zeros((32,), dtype=torch.bfloat16)
    mask = torch.zeros(2, dtype=torch.uint8)
    workspace = torch.zeros(required_workspace, dtype=torch.uint8)
    flags = torch.zeros(2, dtype=torch.uint32)

    def reject(**overrides):
        calls.clear()
        call_x = overrides.pop("x", x)
        call_weight = overrides.pop("weight", weight)
        kwargs = dict(
            out=out,
            bias=bias,
            workspace=None,
            flags=None,
            cta_mask=mask,
        )
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            state.run(call_x, call_weight, **kwargs)
        assert calls == []

    reject(flags=torch.zeros(1, dtype=torch.uint32))
    reject(flags=torch.zeros(2, dtype=torch.int32))
    reject(flags=torch.zeros(8, dtype=torch.uint8))
    reject(flags=torch.zeros(4, dtype=torch.uint32)[::2])

    out_base = torch.zeros(64, dtype=torch.uint8)
    reject(
        out=out_base.view(torch.bfloat16).view(1, 32),
        flags=out_base[:8].view(torch.uint32),
    )
    workspace_alias = torch.zeros(required_workspace, dtype=torch.uint8)
    reject(
        workspace=workspace_alias,
        flags=workspace_alias[:8].view(torch.uint32),
    )
    mask_base = torch.zeros(8, dtype=torch.uint8)
    reject(
        cta_mask=mask_base[:2],
        flags=mask_base[:8].view(torch.uint32),
    )
    x_base = torch.zeros(1024, dtype=torch.uint8)
    reject(
        x=x_base.view(torch.bfloat16).view(1, 512),
        flags=x_base[:8].view(torch.uint32),
    )
    weight_base = torch.zeros(32 * 512 * 2, dtype=torch.uint8)
    reject(
        weight=weight_base.view(torch.bfloat16).view(32, 512),
        flags=weight_base[:8].view(torch.uint32),
    )
    bias_base = torch.zeros(64, dtype=torch.uint8)
    reject(
        bias=bias_base.view(torch.bfloat16),
        flags=bias_base[:8].view(torch.uint32),
    )
    ws_base = torch.zeros(required_workspace, dtype=torch.uint8)
    reject(
        out=ws_base[:64].view(torch.bfloat16).view(1, 32),
        workspace=ws_base,
    )
    ws_mask_base = torch.zeros(required_workspace, dtype=torch.uint8)
    reject(
        workspace=ws_mask_base,
        cta_mask=ws_mask_base[:2],
    )

    calls.clear()
    result = state.run(
        x,
        weight,
        out=out,
        bias=bias,
        workspace=workspace,
        flags=flags,
        cta_mask=mask,
    )
    assert result is out
    assert len(calls) == 1
    assert calls[0][1]["scratch"] is workspace
    assert calls[0][1]["flags"] is flags

    binding_a = state.bind(x, weight, out=out, bias=bias, cta_mask=mask)
    binding_b = state.bind(x, weight, out=out, bias=bias, cta_mask=mask)
    assert binding_a.persistent_flags is not None
    assert binding_b.persistent_flags is not None
    assert binding_a.persistent_flags is not binding_b.persistent_flags
    assert not tc._tensors_byte_overlap(
        binding_a.persistent_flags, binding_b.persistent_flags
    )
    calls.clear()
    binding_a.run()
    binding_b.run()
    assert len(calls) == 2
    assert calls[0][1]["flags"] is binding_a.persistent_flags
    assert calls[1][1]["flags"] is binding_b.persistent_flags


# ---------------------------------------------------------------------------
# Wave 1.1 repair-round regressions: W1-02
# ---------------------------------------------------------------------------


def _masked_query(
    *,
    m: int,
    n: int,
    k: int,
    output_dtype: str = "bfloat16",
    bias_dtype: str | None = None,
    alpha: float = 1.0,
):
    from b12x.gemm.bf16_gemv._tuning import GemvQuery

    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=m,
        in_features=k,
        out_features=n,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype=output_dtype,
        bias_dtype=bias_dtype,
        alpha=alpha,
        use_cta_mask=True,
    )


def test_w1_02_masked_reduction_bit_exactness_gating(monkeypatch) -> None:
    from b12x._lib.compiler import KernelCompileSpec
    from b12x.gemm.bf16_gemv import _tensor_core as tc
    from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm89 = DeviceIdentity("nvidia", (8, 9), 114, "RTX 4090 D")
    records = _record_compile(monkeypatch, tc)
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: False)
    monkeypatch.setenv("B12X_SM89_W11A_GEMV", "1")

    # Exact counterexample and the N=768/K=1024 split_k=1 family.
    tc._clear_tc_projection_caches()
    records.clear()
    with pytest.raises(ValueError):
        tc.compile_tc_projection(
            0,
            1,
            1,
            384,
            1024,
            "float32",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=16,
            use_cta_mask=True,
        )
    assert records == []
    with pytest.raises(ValueError):
        tc._compile_tc_projection_masked_cached(
            0, 1, 1, 384, 1024, "float32", False, False, False, None
        )
    assert records == []
    with pytest.raises(ValueError):
        TUNING.validate_config(
            _masked_query(m=1, n=384, k=1024, output_dtype="float32"),
            GemvConfig(backend="tc", split_k=1),
            sm121,
        )

    for m in (1, 8, 9, 16):
        query = _masked_query(m=m, n=768, k=1024, output_dtype="float32")
        tc._clear_tc_projection_caches()
        records.clear()
        with pytest.raises(ValueError):
            tc.compile_tc_projection(
                0,
                m,
                1,
                768,
                1024,
                "float32",
                None,
                has_alpha=False,
                use_pdl=False,
                use_dsmem=False,
                tile_n=16,
                use_cta_mask=True,
            )
        assert records == []
        TUNING.validate_query(query, sm121)
        with pytest.raises(ValueError):
            TUNING.validate_config(query, GemvConfig(backend="tc", split_k=1), sm121)

    from b12x._lib import sm80_pipeline

    with monkeypatch.context() as mp:
        mp.setattr(sm80_pipeline, "target_is_pre_hopper", lambda: False)
        for device in (sm121, sm120, None):
            query = _masked_query(m=1, n=768, k=1024)
            config = TUNING.default_config(query, device)
            assert config.backend == "tc" and config.split_k > 1
            TUNING.validate_config(query, config, device)
            choices = [c for _, c in TUNING.choices(query, device)]
            assert choices and all(c.split_k != 1 for c in choices)
            assert any(c.split_k > 1 for c in choices)

    with monkeypatch.context() as mp:
        mp.setattr(sm80_pipeline, "target_is_pre_hopper", lambda: True)
        query = _masked_query(m=1, n=768, k=1024)
        TUNING.validate_config(query, GemvConfig(backend="tc", split_k=1), None)
        choices = [c for _, c in TUNING.choices(query, None)]
        assert any(c.split_k == 1 for c in choices)

    # Un-splittable narrow shape fails closed cleanly in default/candidates.
    narrow = _masked_query(m=1, n=16, k=256)
    TUNING.validate_query(narrow, sm121)
    with pytest.raises(ValueError):
        TUNING.default_config(narrow, sm121)
    with pytest.raises(ValueError):
        TUNING.parameter_space(narrow, sm121)
    with pytest.raises(ValueError):
        list(TUNING.choices(narrow, sm121))
    with pytest.raises(ValueError):
        TUNING.validate_config(narrow, GemvConfig(backend="tc", split_k=1), sm121)
    tc._clear_tc_projection_caches()
    records.clear()
    with pytest.raises(ValueError):
        tc.compile_tc_projection(
            0,
            1,
            1,
            16,
            256,
            "bfloat16",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=16,
            use_cta_mask=True,
        )
    assert records == []

    # Certified vocabulary shapes and narrow split_k>1 match unmasked reduction.
    real_kernel_cls = tc.TensorCoreGemvKernel

    def collect_kernels(use_cta_mask, *, m, split_k, n, k):
        instances = []

        class _RecordingKernel(real_kernel_cls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                instances.append(self)

        monkeypatch.setattr(tc, "TensorCoreGemvKernel", _RecordingKernel)
        tc._clear_tc_projection_caches()
        records.clear()
        tc.compile_tc_projection(
            0,
            m,
            split_k,
            n,
            k,
            "bfloat16",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=16,
            use_cta_mask=use_cta_mask,
        )
        specs = [spec for _, _, spec, _ in records]
        return instances, specs

    for n in (1024, 16160, 32320):
        for split_k in (1, 2):
            unmasked_kernels, unmasked_specs = collect_kernels(
                False, m=8, split_k=split_k, n=n, k=5120
            )
            masked_kernels, masked_specs = collect_kernels(
                True, m=8, split_k=split_k, n=n, k=5120
            )
            monkeypatch.setattr(tc, "TensorCoreGemvKernel", real_kernel_cls)
            assert len(unmasked_kernels) == len(masked_kernels) == 2
            assert len(unmasked_specs) == len(masked_specs) == 2
            assert {s.kernel_id for s in unmasked_specs} == {
                "gemm.bf16_projection.tc_multirow"
            }
            assert {s.kernel_id for s in masked_specs} == {
                "gemm.bf16_projection.tc_multirow_masked"
            }
            assert all(s.version == 1 for s in masked_specs)
            for u, m_kernel in zip(unmasked_kernels, masked_kernels):
                assert m_kernel.use_cta_mask is True
                assert u.use_cta_mask is False
                assert m_kernel.n == u.n and m_kernel.k == u.k
                assert m_kernel.split_k == u.split_k == split_k
                assert m_kernel.max_m_tiles == u.max_m_tiles
                assert m_kernel.chunk_k == u.chunk_k
                assert m_kernel.warps == u.warps
                assert m_kernel.chunks_per_split == u.chunks_per_split
                assert m_kernel.w_aligned32 == u.w_aligned32
            query = _masked_query(m=8, n=n, k=5120)
            cfg = GemvConfig(backend="tc", split_k=split_k)
            TUNING.validate_config(query, cfg, sm121)
            tc._clear_tc_projection_caches()
            records.clear()
            launcher = tc.compile_tc_projection(
                0,
                8,
                split_k,
                n,
                5120,
                "bfloat16",
                None,
                has_alpha=False,
                use_pdl=False,
                use_dsmem=False,
                tile_n=16,
                use_cta_mask=True,
            )
            assert callable(launcher)

    # Narrow split_k=2 remains supported and bit-exact.
    unmasked_kernels, _ = collect_kernels(False, m=1, split_k=2, n=384, k=1024)
    masked_kernels, _ = collect_kernels(True, m=1, split_k=2, n=384, k=1024)
    monkeypatch.setattr(tc, "TensorCoreGemvKernel", real_kernel_cls)
    assert len(masked_kernels) == len(unmasked_kernels) == 2
    for u, m_kernel in zip(unmasked_kernels, masked_kernels):
        assert m_kernel.split_k == u.split_k == 2
        assert m_kernel.max_m_tiles == u.max_m_tiles
        assert m_kernel.chunk_k == u.chunk_k
        assert m_kernel.warps == u.warps
        assert m_kernel.chunks_per_split == u.chunks_per_split
    narrow_query = _masked_query(m=1, n=384, k=1024)
    TUNING.validate_config(
        narrow_query, GemvConfig(backend="tc", split_k=2), sm121
    )
    with pytest.raises(ValueError):
        TUNING.validate_config(
            narrow_query, GemvConfig(backend="tc", split_k=1), sm121
        )
    narrow_default = TUNING.default_config(narrow_query, sm121)
    assert narrow_default.backend == "tc" and narrow_default.split_k > 1
    assert all(
        c.split_k != 1 for _, c in TUNING.choices(narrow_query, sm121)
    )

    # SM89 matched specialized path succeeds; bias/alpha at N<1024 split_k=1 fail closed.
    monkeypatch.setattr(tc, "target_is_pre_hopper", lambda: True)
    tc._clear_tc_projection_caches()
    records.clear()
    sm89_launcher = tc.compile_tc_projection(
        0,
        1,
        1,
        384,
        1024,
        "bfloat16",
        None,
        has_alpha=False,
        use_pdl=False,
        use_dsmem=False,
        tile_n=16,
        use_cta_mask=True,
    )
    assert callable(sm89_launcher)
    assert len(records) == 1
    sm89_query = _masked_query(m=1, n=384, k=1024)
    TUNING.validate_query(sm89_query, sm89)
    TUNING.validate_config(sm89_query, GemvConfig(backend="tc", split_k=1), sm89)
    assert tc.tc_masked_matches_unmasked_reduction(
        384, 1024, 1, is_sm89=True, bias_dtype=None, has_alpha=False, use_dsmem=False, max_rows=1
    )
    real_sm89_kernel_cls = tc.SM89TensorCoreGemvKernel

    def collect_sm89_kernels(use_cta_mask):
        instances = []

        class _RecordingSM89Kernel(real_sm89_kernel_cls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                instances.append(self)

        monkeypatch.setattr(tc, "SM89TensorCoreGemvKernel", _RecordingSM89Kernel)
        tc._clear_tc_projection_caches()
        records.clear()
        tc.compile_tc_projection(
            0,
            1,
            1,
            384,
            1024,
            "bfloat16",
            None,
            has_alpha=False,
            use_pdl=False,
            use_dsmem=False,
            tile_n=16,
            use_cta_mask=use_cta_mask,
        )
        assert records
        return instances

    sm89_unmasked_kernels = collect_sm89_kernels(False)
    sm89_masked_kernels = collect_sm89_kernels(True)
    monkeypatch.setattr(tc, "SM89TensorCoreGemvKernel", real_sm89_kernel_cls)
    assert len(sm89_unmasked_kernels) == len(sm89_masked_kernels) == 1
    u, m_kernel = sm89_unmasked_kernels[0], sm89_masked_kernels[0]
    assert u.use_cta_mask is False and m_kernel.use_cta_mask is True
    assert m_kernel.n == u.n and m_kernel.k == u.k
    assert m_kernel.split_k == u.split_k == 1
    assert m_kernel.tile_n == u.tile_n == 16
    assert m_kernel.max_rows == u.max_rows
    assert m_kernel.max_m_tiles == u.max_m_tiles
    assert m_kernel.chunk_k == u.chunk_k
    assert m_kernel.warps == u.warps
    assert m_kernel.chunks_per_split == u.chunks_per_split
    assert m_kernel.chunks_per_warp == u.chunks_per_warp
    for bias_dtype, alpha in (("bfloat16", 1.0), (None, 1.5)):
        tc._clear_tc_projection_caches()
        records.clear()
        with pytest.raises(ValueError):
            tc.compile_tc_projection(
                0,
                1,
                1,
                384,
                1024,
                "bfloat16",
                bias_dtype,
                has_alpha=(alpha != 1.0),
                use_pdl=False,
                use_dsmem=False,
                tile_n=16,
                use_cta_mask=True,
            )
        assert records == []
        bad_query = _masked_query(
            m=1, n=384, k=1024, bias_dtype=bias_dtype, alpha=alpha
        )
        with pytest.raises(ValueError):
            TUNING.validate_config(
                bad_query, GemvConfig(backend="tc", split_k=1), sm89
            )


# ---------------------------------------------------------------------------
# Wave 1.1 repair-round regressions: W1-11
# ---------------------------------------------------------------------------


def test_w1_11_mxfp8_fp32_plan_dtype_precedence_and_contradictions(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _linear as bs_linear
    from b12x.gemm.blockscaled import _ops as bs_ops
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    source = torch.zeros((4, 512), dtype=torch.bfloat16)
    weight = _make_mxfp8_weight()
    fp32_plan = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=512,
            padded_in_features=512,
            out_features=256,
            output_dtype="float32",
        )
    )
    bf16_plan = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=512,
            padded_in_features=512,
            out_features=256,
            output_dtype="bfloat16",
        )
    )
    monkeypatch.setattr(bs_linear, "_check_gpu_tensor", lambda _name, _tensor: None)
    calls = []

    def spy_linear(lhs, values, scales, global_scale, **kwargs):
        calls.append(kwargs)
        out = kwargs.get("out")
        if out is not None:
            return out
        plan = kwargs.get("plan")
        dtype = (
            torch.float32
            if plan is not None
            and getattr(plan.query, "output_dtype", "bfloat16") == "float32"
            else torch.bfloat16
        )
        return torch.zeros((lhs.shape[0], values.shape[0]), dtype=dtype)

    monkeypatch.setattr(bs_ops, "linear", spy_linear)
    bias_fp32 = torch.ones((256,), dtype=torch.float32)
    bias_bf16 = torch.ones((256,), dtype=torch.bfloat16)

    out = bs_linear.mxfp8_linear(source, weight, plan=fp32_plan)
    assert out.dtype == torch.float32
    assert tuple(out.shape) == (4, 256)
    assert calls[-1]["plan"] is fp32_plan
    assert calls[-1]["out"] is None

    calls.clear()
    out_bias = bs_linear.mxfp8_linear(
        source, weight, plan=fp32_plan, bias=bias_fp32
    )
    assert out_bias.dtype == torch.float32
    torch.testing.assert_close(out_bias, torch.ones((4, 256)))
    with pytest.raises(ValueError):
        bs_linear.mxfp8_linear(source, weight, plan=fp32_plan, bias=bias_bf16)

    calls.clear()
    mm_bias = bs_linear.blockscaled_mm(
        source, weight, plan=fp32_plan, bias=bias_fp32
    )
    assert mm_bias.dtype == torch.float32
    with pytest.raises(ValueError):
        bs_linear.blockscaled_mm(
            source, weight, plan=fp32_plan, bias=bias_bf16
        )

    out_fp32 = torch.zeros((4, 256), dtype=torch.float32)
    out_bf16 = torch.zeros((4, 256), dtype=torch.bfloat16)
    for kwargs in (
        {"plan": fp32_plan, "out_dtype": torch.bfloat16},
        {"plan": fp32_plan, "out": out_bf16},
        {"plan": bf16_plan, "out_dtype": torch.float32},
        {"plan": bf16_plan, "out": out_fp32},
        {"out": out_fp32, "out_dtype": torch.bfloat16},
        {"out": out_bf16, "out_dtype": torch.float32},
    ):
        with pytest.raises(ValueError):
            bs_linear.blockscaled_mm(source, weight, **kwargs)

    monkeypatch.setattr(
        bs_prep, "_mxfp8_weight_view", lambda scales, n, k, device: scales
    )
    with pytest.raises(ValueError):
        bs_prep.query_from_call(
            source, weight, out=out_bf16, out_dtype=torch.float32
        )
    with pytest.raises(ValueError):
        bs_prep.query_from_call(
            source, weight, out=out_fp32, out_dtype=torch.bfloat16
        )
    assert (
        bs_prep.query_from_call(
            source, weight, out=out_fp32
        ).output_dtype
        == "float32"
    )
    assert (
        bs_prep.query_from_call(
            source, weight, out_dtype=torch.float32
        ).output_dtype
        == "float32"
    )

    declaration = SimpleNamespace(
        query=BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=4,
            in_features=512,
            padded_in_features=512,
            out_features=256,
            output_dtype="float32",
        )
    )
    monkeypatch.setattr(
        bs_ops, "plan_from_handle", lambda handle: declaration if handle else None
    )
    values = torch.zeros((256, 512), dtype=torch.uint8)
    meta = bs_ops._metadata(source, values, 7)
    assert meta.dtype is torch.float32
    assert tuple(meta.shape) == (4, 256)
    assert meta.dtype == bs_prep.resolve_blockscaled_output_dtype(
        is_mxfp8_bf16=True, plan=declaration
    )


# ---------------------------------------------------------------------------
# Wave 1.1 repair-round regressions: W1-12
# ---------------------------------------------------------------------------


def test_w1_12_mxfp8_fp32_direct_runner_output_validation(monkeypatch) -> None:
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8

    records = _record_compile(monkeypatch, mxfp8)
    monkeypatch.setenv("B12X_SM89_W11A_GEMV", "1")
    n, in_features, padded_k, max_rows = 256, 512, 512, 8
    records.clear()
    monkeypatch.setattr(mxfp8, "target_is_pre_hopper", lambda: False)
    mxfp8._clear_mxfp8_tc_gemv_caches()
    launcher_sm12x = mxfp8.compile_mxfp8_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        1,
        4,
        16,
        use_pdl=False,
        use_dsmem=False,
        output_dtype=torch.float32,
    )
    monkeypatch.setattr(mxfp8, "target_is_pre_hopper", lambda: True)
    mxfp8._clear_mxfp8_tc_gemv_caches()
    launcher_sm89 = mxfp8.compile_mxfp8_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        1,
        4,
        16,
        use_pdl=False,
        use_dsmem=False,
        output_dtype=torch.float32,
    )
    mxfp8._clear_mxfp8_tc_gemv_caches()
    launcher_streamk = mxfp8.compile_mxfp8_streamk_tc_gemv(
        0,
        n,
        in_features,
        padded_k,
        max_rows,
        num_ctas=114,
        warps=4,
        w12d=False,
        output_dtype="float32",
    )
    assert records

    source = torch.zeros((4, in_features), dtype=torch.bfloat16)
    values = torch.zeros((n, padded_k), dtype=torch.uint8)
    scales = torch.zeros((16,), dtype=torch.uint8)
    out_fp32 = torch.zeros((4, n), dtype=torch.float32)
    run_calls = []
    make_ptr_calls = []
    zero_calls = []
    original_make_ptr = mxfp8.make_ptr

    def spy_make_ptr(*args, **kwargs):
        make_ptr_calls.append((args, kwargs))
        return original_make_ptr(*args, **kwargs)

    monkeypatch.setattr(mxfp8, "make_ptr", spy_make_ptr)
    monkeypatch.setattr(
        mxfp8, "run_compiled", lambda prog, args: run_calls.append(args)
    )
    monkeypatch.setattr(
        mxfp8,
        "zero_u32_async",
        lambda tensor, stream: zero_calls.append((tensor, stream)),
    )

    class _MisalignedOutput(torch.Tensor):
        def data_ptr(self):
            return super().data_ptr() + 1

    streamk_scratch = torch.zeros(1 << 16, dtype=torch.uint8)
    streamk_flags = torch.zeros(32, dtype=torch.uint32)
    runners = (
        ("sm12x", launcher_sm12x, None, None),
        ("sm89", launcher_sm89, None, None),
        ("sm89_streamk", launcher_streamk, streamk_scratch, streamk_flags),
    )
    for label, launcher, scratch, flags in runners:
        run_calls.clear()
        make_ptr_calls.clear()
        zero_calls.clear()
        launcher(source, values, scales, out_fp32, scratch, flags, 0)
        assert len(run_calls) == 1, label
        assert len(make_ptr_calls) > 0, label
        assert zero_calls == [], label

        def expect_bad(
            src, out, *, stream=0, scratch=scratch, flags=flags, label=label
        ):
            run_calls.clear()
            make_ptr_calls.clear()
            zero_calls.clear()
            with pytest.raises(ValueError):
                launcher(src, values, scales, out, scratch, flags, stream)
            assert run_calls == [], label
            assert make_ptr_calls == [], label
            assert zero_calls == [], label

        padded = torch.zeros((4, 2 * n), dtype=torch.float32)
        expect_bad(source, padded[:, :n])
        expect_bad(source, torch.zeros((n, 4), dtype=torch.float32).T)
        expect_bad(source, torch.zeros((4, n - 1), dtype=torch.float32))
        expect_bad(source, torch.zeros((3, n), dtype=torch.float32))
        expect_bad(source, torch.zeros((4 * n,), dtype=torch.float32))
        big_source = torch.zeros((max_rows + 1, in_features), dtype=torch.bfloat16)
        expect_bad(big_source, torch.zeros((max_rows + 1, n), dtype=torch.float32))
        expect_bad(
            _as_cuda_tensor(torch.zeros((4, in_features), dtype=torch.bfloat16)),
            out_fp32,
        )
        expect_bad(source, _as_cuda_tensor(out_fp32))
        expect_bad(source, torch.zeros((4, n), dtype=torch.bfloat16))
        bad_aligned = torch.Tensor._make_subclass(
            _MisalignedOutput, torch.zeros((4, n), dtype=torch.float32)
        )
        expect_bad(source, bad_aligned)


def test_sm89_w4a8_moe_rejects_canonical_presplit_weight_pack(monkeypatch):
    """Defense-in-depth: SM89 W4A8 MoE preparation, compile_fused_moe, _sm89_launches, _w4a8_prepared_dict, and b12x_moe_fp4 fail closed on canonical_presplit."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.moe._shared.kernels import w4a8_sm89
    from b12x.moe.fused_moe import _impl, _preparation

    # 1. _w4a8_prepared_dict preserves weight_pack/n64_repack metadata and _w4a8_weight_pack_of resolves both aliases.
    t_u8 = torch.zeros((2, 64, 32), dtype=torch.uint8)
    prepared_obj = _impl._PreparedW4A8Weights(
        w13_rp=t_u8,
        w13_sfb=t_u8,
        w2_rp=t_u8,
        w2_sfb=t_u8,
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        params_dtype=torch.bfloat16,
        w13_layout="w31",
        n64_repack=True,
        weight_pack="canonical_presplit",
    )
    prepared_dict = _impl._w4a8_prepared_dict(prepared_obj)
    assert prepared_dict["weight_pack"] == "canonical_presplit"
    assert prepared_dict["n64_repack"] is True
    assert _impl._w4a8_weight_pack_of(prepared_dict) == "canonical_presplit"

    alias_obj = SimpleNamespace(
        w13_rp=t_u8,
        w13_sfb=t_u8,
        w2_rp=t_u8,
        w2_sfb=t_u8,
        w4a8_weight_pack="canonical_presplit",
    )
    alias_dict = _impl._w4a8_prepared_dict(alias_obj)
    assert alias_dict["weight_pack"] == "canonical_presplit"
    assert _impl._w4a8_weight_pack_of(alias_obj) == "canonical_presplit"
    assert _impl._w4a8_weight_pack_of(alias_dict) == "canonical_presplit"

    raw_alias_dict = {
        "w13_rp": t_u8,
        "w13_sfb": t_u8,
        "w2_rp": t_u8,
        "w2_sfb": t_u8,
        "w4a8_weight_pack": "canonical_presplit",
    }
    norm_alias_dict = _impl._w4a8_prepared_dict(raw_alias_dict)
    assert norm_alias_dict["weight_pack"] == "canonical_presplit"
    assert "weight_pack" not in raw_alias_dict  # input dict is not mutated
    assert _impl._w4a8_weight_pack_of(raw_alias_dict) == "canonical_presplit"

    with pytest.raises(ValueError, match="conflicting W4A8 weight_pack metadata"):
        _impl._w4a8_weight_pack_of(
            {"weight_pack": "standard", "w4a8_weight_pack": "canonical_presplit"}
        )

    # 2. _prepare_w4a8_from_e8m0_source fails closed on sm89_unpadded=True + canonical_presplit.
    dummy_u8 = torch.zeros((1, 64, 32), dtype=torch.uint8)
    dummy_f32 = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="SM89 W4A8 MoE preparation only supports"):
        _impl._prepare_w4a8_from_e8m0_source(
            w1_fp4=dummy_u8,
            w1_blockscale=dummy_u8,
            w1_global_scale=dummy_f32,
            w2_fp4=dummy_u8,
            w2_blockscale=dummy_u8,
            w2_global_scale=dummy_f32,
            activation="silu",
            params_dtype=torch.bfloat16,
            source_format="fp4_e8m0_k32",
            w13_layout="w31",
            weight_pack="canonical_presplit",
            sm89_unpadded=True,
        )

    # 3. _sm89_launches fails closed on SM89 w4a8_mx + canonical_presplit, allows standard, and is None on SM12x.
    fake_plan = SimpleNamespace(
        device=torch.device("cuda", 0),
        activation="silu",
        dtype=torch.bfloat16,
        quant_mode="w4a8_mx",
        k=5120,
        n=288,
        num_topk=6,
        weight_E=384,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        deterministic_output=False,
        decode_config=SimpleNamespace(csf_inline_scales=True),
    )
    fake_caps = SimpleNamespace(
        max_tokens=32,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        split_fc1_scales=False,
        skip_zero_scatter=False,
        w4a16_fast_math=False,
        output_layout="tokens",
        prequantized_input=False,
        weight_plan=SimpleNamespace(source_format="fp4_e8m0_k32", csf_inline_scales=True),
    )

    monkeypatch.setattr(_impl, "_is_sm89_device", lambda _dev: False)
    assert _preparation._sm89_launches(fake_plan, fake_caps, w4a8_weight_pack="canonical_presplit") is None

    monkeypatch.setattr(_impl, "_is_sm89_device", lambda _dev: True)
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        _preparation._sm89_launches(fake_plan, fake_caps, w4a8_weight_pack="canonical_presplit")

    compiled_calls = []
    monkeypatch.setattr(w4a8_sm89, "compile_sm89_w4a8_moe", lambda **kw: compiled_calls.append(kw) or "sm89-launch")
    assert _preparation._sm89_launches(fake_plan, fake_caps, w4a8_weight_pack="standard") == "sm89-launch"
    assert len(compiled_calls) == 1

    # 4. Behavioral compile_fused_moe test: verifies w4a8_weight_pack forwarding into _sm89_launches.
    fake_scratch = SimpleNamespace(
        launch_plan=SimpleNamespace(
            implementation="micro",
            device=torch.device("cuda", 0),
            activation="silu",
            dtype=torch.bfloat16,
            quant_mode="w4a8_mx",
            k=256,
            n=128,
            num_topk=2,
            weight_E=2,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            deterministic_output=False,
            decode_config=SimpleNamespace(csf_inline_scales=False),
        ),
        full_rotation=False,
        _prewarmed_fused_launches=(),
        _prewarmed_topk_sum_launches=(),
        _mixed_trellis_launches=(),
        _exl3_roofline_launches=(),
        _prewarmed_route_pack_launches=(),
    )
    fake_compile_caps = SimpleNamespace(
        max_tokens=4,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        split_fc1_scales=False,
        skip_zero_scatter=False,
        w4a16_fast_math=False,
        output_layout="token",
        prequantized_input=False,
        weight_plan=SimpleNamespace(source_format="fp4_e8m0_k32", csf_inline_scales=False),
    )
    monkeypatch.setattr(_preparation, "_decode_query", lambda _q: SimpleNamespace(source_format="fp4_e8m0_k32"))
    monkeypatch.setattr(_preparation.MoeDecodeConfig, "from_config", classmethod(lambda cls, _c: SimpleNamespace()))
    monkeypatch.setattr(
        _preparation,
        "plan_b12x_fp4_moe_weights",
        lambda **_kw: SimpleNamespace(source_format="fp4_e8m0_k32"),
    )
    monkeypatch.setattr(_impl, "_m1_fp32_atomic_source", lambda _sf: "unit")
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(_preparation, "_lower_caps", lambda *_a, **_kw: fake_compile_caps)
    monkeypatch.setattr(_preparation, "plan_tp_moe_scratch", lambda *_a, **_kw: fake_scratch)
    monkeypatch.setattr(_preparation, "_compact_launches", lambda *_a, **_kw: None)
    monkeypatch.setattr(_preparation, "_nvfp4_decode_tc_launches", lambda *_a, **_kw: None)
    monkeypatch.setattr(_preparation, "_program_carriers", lambda *_a, **_kw: ())
    monkeypatch.setattr(_preparation, "attach_programs", lambda obj, *_a: obj)

    compile_fn = getattr(_preparation.compile_fused_moe, "__wrapped__", _preparation.compile_fused_moe)
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        compile_fn(
            query_payload=(),
            config_payload=(),
            weight_payload=(("params_dtype", "bfloat16"), ("w4a8_weight_pack", "canonical_presplit")),
            scale_counts=(1, 1),
            ordinal=0,
            fp32_atomic_source="unit",
        )
    compiled_progs = compile_fn(
        query_payload=(),
        config_payload=(),
        weight_payload=(("params_dtype", "bfloat16"), ("w4a8_weight_pack", "standard")),
        scale_counts=(1, 1),
        ordinal=0,
        fp32_atomic_source="unit",
    )
    assert compiled_progs.sm89 == "sm89-launch"
    assert len(compiled_calls) == 2

    # 5. Behavioral b12x_moe_fp4 runtime dispatch test on BOTH compile (sm89_launches=None) and launch (sm89_launches!=None) branches.
    weight_plan = _impl.plan_b12x_fp4_moe_weights(
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        w13_layout="w31",
    )

    def _make_binding(weight_pack: str, sm89_launches):
        rep_val = _impl._PreparedW4A8Weights(
            w13_rp=t_u8,
            w13_sfb=t_u8,
            w2_rp=t_u8,
            w2_sfb=t_u8,
            num_experts=2,
            hidden_size=256,
            intermediate_size=128,
            params_dtype=torch.bfloat16,
            w13_layout="w31",
            weight_pack=weight_pack,
        )
        rep = _impl._PreparedWeightRepresentation(
            quant_mode="w4a8_mx",
            layout=_impl.PreparedWeightLayout.QMMA_REPACKED,
            value=rep_val,
        )
        experts = _impl.B12XFP4ExpertWeights(
            plan=weight_plan,
            a1_gscale=torch.ones((1,), dtype=torch.float32),
            w1_fp4=t_u8,
            w1_blockscale=t_u8,
            w1_alphas=torch.ones((2,), dtype=torch.float32),
            a2_gscale=torch.ones((1,), dtype=torch.float32),
            w2_fp4=t_u8,
            w2_blockscale=t_u8,
            w2_alphas=torch.ones((2,), dtype=torch.float32),
            representation=rep,
        )
        t_i32 = torch.zeros((4,), dtype=torch.int32)
        t_f32 = torch.zeros((4,), dtype=torch.float32)
        a = torch.zeros((2, 256), dtype=torch.bfloat16)
        out = torch.zeros((2, 256), dtype=torch.bfloat16)
        exec_plan = SimpleNamespace(
            implementation="micro",
            quant_mode="w4a8_mx",
            state_E=2,
            weight_E=2,
            k=256,
            n=128,
            num_topk=2,
            routed_rows=4,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            activation="silu",
            max_rows=4,
            max_tokens_per_launch=4,
            deterministic_output=False,
            spec=SimpleNamespace(source_format="fp4_e8m0_k32"),
            decode_config=SimpleNamespace(csf_inline_scales=False, nvfp4_decode_tc=False),
        )
        return _impl.TPMoEFP4Binding(
            output_layout="token",
            a=a,
            experts=experts,
            topk_weights=torch.full((2, 2), 0.5, dtype=torch.float32),
            topk_ids=torch.zeros((2, 2), dtype=torch.int32),
            implementation="micro",
            state_E=2,
            weight_E=2,
            max_rows=4,
            k=256,
            n=128,
            num_topk=2,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            execution_plan=exec_plan,
            output=out,
            sm89_launches=sm89_launches,
            quant_mode="w4a8_mx",
            row_counts=t_i32,
            token_map=t_i32,
            token_weights=t_f32,
            packed_input=t_u8,
            packed_input_scale=t_u8,
            barrier_count=t_i32,
            barrier_epoch=t_i32,
            routed_rows_capacity=4,
            active_expert_count=t_i32,
            weight_expert_ids=t_i32,
            global_to_local_expert=t_i32,
            compact_topk_ids=t_i32,
            micro_intermediate=torch.zeros((4, 128), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_impl, "_sm89_before_launch", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    launch_calls = []
    monkeypatch.setattr(
        w4a8_sm89,
        "launch_sm89_w4a8_moe",
        lambda **kw: launch_calls.append(kw) or kw["output"],
    )

    # Compile branch (sm89_launches=None): canonical_presplit fails closed before compile_sm89_w4a8_moe.
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        _impl.b12x_moe_fp4(binding=_make_binding("canonical_presplit", None))
    assert len(compiled_calls) == 2
    assert len(launch_calls) == 0

    # Precompiled launch branch (sm89_launches!=None): canonical_presplit fails closed before launch_sm89_w4a8_moe.
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        _impl.b12x_moe_fp4(binding=_make_binding("canonical_presplit", "precompiled-sm89"))
    assert len(launch_calls) == 0

    # Standard pack succeeds through both compile+launch and precompiled launch branches.
    res_compile = _impl.b12x_moe_fp4(binding=_make_binding("standard", None))
    assert res_compile.shape == (2, 256)
    assert len(compiled_calls) == 3
    assert len(launch_calls) == 1

    res_precompiled = _impl.b12x_moe_fp4(binding=_make_binding("standard", "precompiled-sm89"))
    assert res_precompiled.shape == (2, 256)
    assert len(launch_calls) == 2
