"""Unit tests for the five public b12x contracts and compiler/memory/grid fixes."""

from __future__ import annotations

import importlib
import inspect
import threading
import types
import weakref

import pytest
import torch


def test_contextual_and_finalist_tuning_retired():
    import b12x.preparation as prep

    for removed in (
        "ContextCandidate",
        "ContextRaceResult",
        "Finalist",
        "FinalistPolicy",
        "FinalistRecord",
    ):
        assert not hasattr(prep, removed)
    assert not hasattr(prep.PreparationSession, "race_contexts")
    assert not hasattr(prep.Plan, "same_declaration_except_override")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("b12x.preparation.context")


def test_discovery_compiler_context_tracks_inprocess_libdevice_switch(
    monkeypatch, tmp_path
):
    from triton import knobs
    from b12x.preparation import _discovery

    lib_a = tmp_path / "libdevice-a.bc"
    lib_b = tmp_path / "libdevice-b.bc"
    lib_a.write_bytes(b"libdevice-a")
    lib_b.write_bytes(b"libdevice-b")

    original_knob = getattr(knobs.nvidia, "libdevice_path", None)
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    try:
        knobs.nvidia.libdevice_path = None
        before = _discovery._compiler_context((12, 0))
        knobs.nvidia.libdevice_path = str(lib_a)
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", str(lib_a))
        after_a = _discovery._compiler_context((12, 0))
        knobs.nvidia.libdevice_path = str(lib_b)
        monkeypatch.setenv("TRITON_LIBDEVICE_PATH", str(lib_b))
        after_b = _discovery._compiler_context((12, 0))
        assert before != after_a
        assert after_a != after_b
    finally:
        knobs.nvidia.libdevice_path = original_knob


def test_compile_plan_jit_compile_dispatch_is_thread_safe():
    from b12x._lib import compile_plan

    calls: list[tuple[str, int]] = []
    calls_lock = threading.Lock()
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    class FakeJit:
        def __init__(self):
            self.fn = lambda: None

        def compile(self, src, target=None, options=None):
            with calls_lock:
                calls.append(("real", threading.get_ident()))
            return ("compiled", src)

    jit = FakeJit()
    compile_plan._ensure_jit_compile_dispatch(jit)
    dispatch_fn = jit.compile
    assert getattr(dispatch_fn, "__b12x_compile_dispatch__", False)

    def worker(mode: str):
        try:
            barrier.wait()
            for _ in range(50):
                assert jit.compile is dispatch_fn
                if mode == "plan":
                    with compile_plan.plan_compilations():
                        with pytest.raises(TypeError, match="Triton AST"):
                            # _plan_triton expects an ASTSource; reaching it proves dispatch!
                            jit.compile(object())
                elif mode == "forbid":
                    with compile_plan.forbid_lowering():
                        with pytest.raises(TypeError, match="Triton AST"):
                            jit.compile(object())
                elif mode == "serial":
                    with compile_plan.serialized_compilations():
                        with pytest.raises(TypeError, match="Triton AST"):
                            jit.compile(object())
                else:
                    assert jit.compile("n") == ("compiled", "n")
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(mode,))
        for mode in ("plan", "forbid", "serial", "normal")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(calls) == 50


def test_clear_tp_moe_caches_releases_w13_normalized_storages():
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _impl

    w1 = torch.zeros((2, 8, 16), dtype=torch.uint8)
    s1 = torch.zeros((2, 8, 1), dtype=torch.uint8)
    reg_key = (w1.data_ptr(), s1.data_ptr())
    _impl._W13_NORMALIZED_STORAGES[reg_key] = (w1, s1)
    assert fused_moe.is_w13_normalized(w1, s1)

    ref_w1 = weakref.ref(w1)
    del w1, s1
    # Before clearing caches, the dict held a strong reference.
    assert ref_w1() is not None

    fused_moe.clear_caches()
    assert reg_key not in _impl._W13_NORMALIZED_STORAGES
    assert ref_w1() is None


def test_island_wide_row_reductions_enforce_blocks_ge_rows():
    from b12x.comm import pcie
    from b12x.comm.pcie._island_v4_wide import (
        _validate_wide_grid,
        get_island_mix7168_wide_launcher,
        get_island_norm3584_wide_launcher,
        get_island_resnorm7168_wide_launcher,
    )

    _validate_wide_grid(rows=33, blocks=64, active_blocks=8)
    _validate_wide_grid(rows=64, blocks=64, active_blocks=16)

    with pytest.raises(ValueError, match="blocks >= rows"):
        _validate_wide_grid(rows=40, blocks=32, active_blocks=8)
    with pytest.raises(ValueError, match="blocks <= 64"):
        _validate_wide_grid(rows=40, blocks=96, active_blocks=8)
    with pytest.raises(ValueError, match="1 <= rows <= 64"):
        _validate_wide_grid(rows=65, blocks=64, active_blocks=8)
    with pytest.raises(ValueError, match="active_blocks <= blocks"):
        _validate_wide_grid(rows=16, blocks=16, active_blocks=24)

    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_norm3584_wide_launcher(0, 48, 0, blocks=32)
    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_resnorm7168_wide_launcher(0, 48, 0, blocks=32)
    with pytest.raises(ValueError, match="blocks >= rows"):
        get_island_mix7168_wide_launcher(0, 48, 1, 0, 0, False, False, 0, blocks=32)

    owner_32 = types.SimpleNamespace(blocks=32)
    owner_64 = types.SimpleNamespace(blocks=64)
    assert pcie.supports_island_fused_rows(owner_32, 32)
    assert not pcie.supports_island_fused_rows(owner_32, 33)
    assert pcie.supports_island_fused_rows(owner_64, 64)
    assert not pcie.supports_island_fused_rows(owner_64, 65)
    assert not pcie.supports_island_fused_rows(owner_32, 25, mix_active_blocks=8)
    assert pcie.supports_island_fused_rows(owner_32, 24, mix_active_blocks=8)


def test_pcie_allreduce_and_dcp_accept_explicit_kwargs():
    from b12x.comm.pcie.pcie_allreduce import PCIeAllReduce
    from b12x.comm.pcie.pcie_dcp_a2a import PCIeDCPA2A, PCIeDCPA2APool
    from b12x.comm.pcie.pcie_hierarchical import PCIeHierarchicalAllReduce

    for method in (PCIeAllReduce.from_exchange_group, PCIeAllReduce.from_process_group):
        params = inspect.signature(method).parameters
        assert {
            "algorithm_override",
            "hierarchical_deferred_consumption",
            "hierarchical_threads",
        } <= params.keys()

    hier_params = inspect.signature(PCIeHierarchicalAllReduce.__init__).parameters
    assert {"threads", "deferred_consumption"} <= hier_params.keys()

    for fn in (
        PCIeDCPA2A.__init__,
        PCIeDCPA2A.from_exchange_group,
        PCIeDCPA2A.from_process_group,
        PCIeDCPA2APool.__init__,
        PCIeDCPA2APool.from_exchange_group,
        PCIeDCPA2APool.from_process_group,
    ):
        params = inspect.signature(fn).parameters
        assert {"threads", "block_limit"} <= params.keys()


_TEST_WORKER_INIT_EVENTS: list[str] = []


def _record_test_worker_init() -> None:
    _TEST_WORKER_INIT_EVENTS.append("ran")


def test_worker_initializer_hook_and_preparation_public_api(tmp_path):
    from b12x.preparation import (
        PreparationSession,
        register_worker_initializer,
        unregister_worker_initializer,
        worker_initializers,
    )
    from b12x.preparation._cache import SelectionCache

    ref = register_worker_initializer(_record_test_worker_init)
    try:
        assert ref in worker_initializers()
        # Idempotent registration
        assert register_worker_initializer(_record_test_worker_init) == ref
        assert worker_initializers().count(ref) == 1
    finally:
        unregister_worker_initializer(_record_test_worker_init)
    assert ref not in worker_initializers()

    cache = SelectionCache(
        tmp_path,
        {
            "schema_version": 23,
            "tuning_cache_version": 1,
        },
    )
    cache.set_agreed_records({"k": {"assignment": {"x": 1}}})
    assert cache.get("k")["assignment"]["x"] == 1

    with PreparationSession(device=torch.device("cpu")) as session:
        session.check_thread()
        session.synchronize()
        assert not session.is_cancelled()
        assert session.scratch_limit is None
        session.cancel_tuning()
        assert session.is_cancelled()


def test_public_capability_flags_replace_source_sniffing():
    from b12x.gemm import blockscaled, wo_projection
    from b12x.comm import roce
    from b12x.sequence import gdn_decode

    assert wo_projection.SUPPORTS_QUANTIZE_C_MULTIROW is True
    assert blockscaled.SUPPORTS_DENSE_RESIDUAL_EPILOGUE is True
    assert blockscaled.SUPPORTS_DENSE_ROPE_EPILOGUE is True
    assert blockscaled.SUPPORTS_K_ALIGNMENT_64 is True
    assert blockscaled.SUPPORTS_SWIGLU_QUANTIZE_ROWS is True
    assert blockscaled.SUPPORTS_SWIGLU_QUANT_MTAIL_127 is True
    assert isinstance(roce.PROXY_ABI_VERSION, int) and roce.PROXY_ABI_VERSION >= 1
    assert callable(gdn_decode.plan_kda_fused_verify)


def test_plan_kda_fused_verify_registers_as_preparation_plan():
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs
    from b12x.sequence import gdn_decode

    recurrence_query = types.SimpleNamespace(
        recover_speculative_state=True,
        value_heads=4,
        key_heads=4,
        state_index_columns=4,
    )
    conv_query = types.SimpleNamespace(
        mode="decode",
        max_speculative_tokens=3,
        kernel_size=4,
        dilation=1,
        channels=3 * 4 * 128,
        round_before_silu=True,
    )
    recurrence_plan = types.SimpleNamespace(
        query=recurrence_query,
        contract=types.SimpleNamespace(
            encode_query=lambda q: {"value_heads": q.value_heads}
        ),
    )
    conv_plan = types.SimpleNamespace(
        query=conv_query,
        contract=types.SimpleNamespace(encode_query=lambda q: {"channels": q.channels}),
    )
    plan = gdn_decode.plan_kda_fused_verify(
        recurrence_plan,
        conv_plan,
        conv_weight=torch.empty((3 * 4 * 128, 4), dtype=torch.bfloat16),
        norm_weight=torch.empty((128,), dtype=torch.bfloat16),
        conv_state=torch.empty((8, 3 * 4 * 128, 3), dtype=torch.bfloat16),
    )
    assert isinstance(plan, Plan)
    jobs = plan_compile_jobs(plan, {}, None)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == CompileJob.DEVICE_ORDINAL


def test_paged_kv_write_check_layout_signature():
    from b12x.attention import paged_kv_write

    tensor = torch.empty((4, 16), dtype=torch.bfloat16)
    paged_kv_write.check_layout(
        "sample", tensor, device=torch.device("cpu"), rank=2, align=16
    )
    with pytest.raises(ValueError, match="rank 3"):
        paged_kv_write.check_layout(
            "sample", tensor, device=torch.device("cpu"), rank=3, align=16
        )


def test_public_boundary_exports_persistent():
    from b12x.moe import persistent

    expected_persistent = (
        "META",
        "Binding",
        "PERSISTENT_KINDS",
        "PersistentConfig",
        "PersistentQuery",
        "Plan",
        "bind",
        "clear_caches",
        "describe_p8_persistent_contract",
        "inbox_nbytes_for_query",
        "is_supported",
        "plan",
        "prepared_trellismx_ffn_out",
        "prepared_w4a8_ffn_out",
        "run",
        "supports",
        "workspace_nbytes_for_query",
        "PERSISTENT_FFN_HIDDEN",
        "PERSISTENT_FFN_MAX_ROWS",
        "PERSISTENT_FFN_SUPPORTED_INTERS",
        "resolve_regime_max_rows",
        "compile_w4a8_persistent_ffn",
        "launch_w4a8_persistent_ffn",
        "persistent_ffn_workspace_nbytes",
        "LAYER_HIDDEN",
        "LAYER_MAX_ROWS",
        "LAYER_ROPE_DIM",
        "LAYER_SUPPORTED_INTERS",
        "LAYER_SUPPORTED_OA",
        "PUSH_V2_SUPPORTED_WORLD_SIZES",
        "allocate_persistent_layer_inbox",
        "compile_w4a8_persistent_layer",
        "default_oa_for_intermediate",
        "launch_w4a8_persistent_layer",
        "pack_peer_ptrs_tensor",
        "persistent_layer_inbox_nbytes",
        "persistent_layer_workspace_nbytes",
        "resolve_layer_max_rows",
        "TRELLISMX_SUPPORTED_INTERS",
        "TRELLISMX_SUPPORTED_OA",
        "TRELLISMX_SUPPORTED_WORLD_SIZES",
        "compile_trellismx_pre_ffn",
        "compile_trellismx_post_ffn",
        "default_trellismx_oa_for_intermediate",
        "launch_trellismx_pre_ffn",
        "launch_trellismx_post_ffn",
        "trellismx_persistent_layer_workspace_nbytes",
    )
    assert set(expected_persistent) == set(persistent.__all__)
    for name in expected_persistent:
        assert getattr(persistent, name) is not None, f"missing persistent.{name}"


def test_public_boundary_exports_fused_moe():
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _binding_ops

    assert fused_moe.scale_templates is _binding_ops.scale_templates
    assert fused_moe.resolve_scale_buffers is _binding_ops._resolve_scale_buffers
    assert fused_moe.release_weight_views is _binding_ops.release_weight_views
    assert callable(fused_moe.plan_uses_split_materialized_dynamic)


def test_plan_uses_split_materialized_dynamic_public_facade(monkeypatch):
    """plan_uses_split_materialized_dynamic accepts Plan, _CompositePlan, TPMoEScratchPlan, and (launch_plan, caps)."""
    from types import MappingProxyType, SimpleNamespace

    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import (
        _impl,
        _preparation,
        _token_outer,
        api as fused_moe_api,
        trellismx_p8,
    )
    from b12x.preparation.types import (
        FrozenMapping,
        MemoryRequirements,
        Plan,
        Selection,
        _CompositePlan,
        _Prepared,
    )

    from b12x.moe.fused_moe._tuning import TUNING

    def _make_scratch_plan(flag: bool, max_tokens: int = 16):
        lp = SimpleNamespace(implementation="dynamic", _flag=flag)
        caps = SimpleNamespace(max_tokens=max_tokens)
        return _impl.TPMoEScratchPlan(
            caps=caps,
            layout=SimpleNamespace(),
            launch_plan=lp,
            _core_workspace_plan=SimpleNamespace(full_rotation=False),
            _scratch_specs=(),
        )

    monkeypatch.setattr(
        _preparation,
        "_plan_uses_split_materialized_dynamic",
        lambda lp, _caps: bool(getattr(lp, "_flag", False)),
    )
    monkeypatch.setattr(
        fused_moe_api,
        "_plan_uses_split_materialized_dynamic",
        lambda lp, _caps: bool(getattr(lp, "_flag", False)),
    )

    # 1. TPMoEScratchPlan (single-arg public scratch plan) and (launch_plan, caps)
    sp_true = _make_scratch_plan(True, max_tokens=16)
    sp_false = _make_scratch_plan(False, max_tokens=8)
    assert fused_moe.plan_uses_split_materialized_dynamic(sp_true) is True
    assert fused_moe.plan_uses_split_materialized_dynamic(sp_false) is False
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            sp_true.launch_plan, sp_true.caps
        )
        is True
    )
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            sp_false.launch_plan, sp_false.caps
        )
        is False
    )

    def _make_plan(state):
        p = Plan(
            contract=TUNING,
            query=SimpleNamespace(),
            _compile_jobs=lambda _c, _d: (),
            _memory_requirements=lambda _c, _d: MemoryRequirements(),
            _materialize=lambda _s, _d: state,
        )
        if state is not None:
            object.__setattr__(
                p,
                "_prepared",
                _Prepared(
                    state=state,
                    selection=Selection(
                        component_id="moe.decode",
                        query=FrozenMapping(),
                        config=SimpleNamespace(),
                        source="default",
                    ),
                    programs=frozenset(),
                    retained=None,
                    owners=(),
                    closers=(),
                    device=SimpleNamespace(ordinal=0, identity=None),
                ),
            )
        return p

    # 2. Unprepared Plan fails loudly.
    unprepared = _make_plan(None)
    with pytest.raises(RuntimeError, match="require a prepared MoE plan"):
        fused_moe.plan_uses_split_materialized_dynamic(unprepared, num_tokens=16)

    # 3. Prepared single-variant Plan (_FusedMoeState).
    state_true = _preparation._FusedMoeState(
        experts=SimpleNamespace(),
        scratch=sp_true,
        config=SimpleNamespace(),
        route_query=None,
        launchers=(),
        route_launcher=None,
    )
    state_false = _preparation._FusedMoeState(
        experts=SimpleNamespace(),
        scratch=sp_false,
        config=SimpleNamespace(),
        route_query=None,
        launchers=(),
        route_launcher=None,
    )
    plan_true = _make_plan(state_true)
    plan_false = _make_plan(state_false)
    assert fused_moe.plan_uses_split_materialized_dynamic(plan_true) is True
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(plan_true, num_tokens=16) is True
    )
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(plan_false, num_tokens=8)
        is False
    )
    with pytest.raises(ValueError, match="exceeds prepared MoE capacity"):
        fused_moe.plan_uses_split_materialized_dynamic(plan_true, num_tokens=17)

    # 4. Prepared multi-capacity _CompositePlan (_FusedMoeCapacityState).
    comp = _CompositePlan(
        component_id="moe.decode",
        capacity_metadata=FrozenMapping(),
        variants={8: plan_false, 16: plan_true},
        _assemble=lambda _states, _dev: None,
    )
    object.__setattr__(
        comp,
        "_prepared",
        _Prepared(
            state=_preparation._FusedMoeCapacityState(
                MappingProxyType({8: state_false, 16: state_true})
            ),
            selection=Selection(
                component_id="moe.decode",
                query=FrozenMapping(),
                config=SimpleNamespace(),
                source="default",
            ),
            programs=frozenset(),
            retained=None,
            owners=(),
            closers=(),
            device=SimpleNamespace(ordinal=0, identity=None),
        ),
    )
    with pytest.raises(ValueError, match="num_tokens is required"):
        fused_moe.plan_uses_split_materialized_dynamic(comp)
    assert fused_moe.plan_uses_split_materialized_dynamic(comp, num_tokens=8) is False
    assert fused_moe.plan_uses_split_materialized_dynamic(comp, num_tokens=16) is True

    # 5. Non-dynamic states (_TrellisMxP8State and _TokenOuterState) return False.
    p8_state = trellismx_p8._TrellisMxP8State(
        experts=SimpleNamespace(),
        max_tokens=16,
        config=SimpleNamespace(),
        scratch=SimpleNamespace(),
    )
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            _make_plan(p8_state), num_tokens=8
        )
        is False
    )
    tok_state = object.__new__(_token_outer.State)
    object.__setattr__(tok_state, "query", SimpleNamespace(tokens=16))
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(
            _make_plan(tok_state), num_tokens=8
        )
        is False
    )

    # 6. Unsupported input raises TypeError.
    with pytest.raises(TypeError, match="expects a prepared Plan"):
        fused_moe.plan_uses_split_materialized_dynamic(object())
