"""PCIe owner plans retain compiler identities without connecting peer GPUs."""

import pytest
import torch
from unittest.mock import Mock

from b12x._lib.compile_plan import (
    compiled_program_available,
    load_programs,
    program_keys,
)
from b12x._lib.compile_pool import CompileJob, compile_in_process, describe_compilation
from b12x.comm.pcie._owner_preparation import compile_owner_surface
from b12x.comm.pcie._dcp_preparation import compile_dcp_surface
from b12x.comm.pcie._tuning import PcieQuery, TUNING
from b12x.preparation import FrozenMapping


@pytest.mark.parametrize(
    "module,factory,args",
    [
        (
            "_oneshot_cute",
            "get_oneshot_launcher",
            ("bfloat16", 2, 0, True, False, 0, "pull", 256, 0),
        ),
        (
            "_oneshot_cute",
            "get_fused_oneshot_launcher",
            ("bfloat16", 2, 0, "stage_pull", False, False, False, 0, 256, 0),
        ),
        (
            "_twoshot_cute",
            "get_twoshot_launcher",
            ("reduce_scatter", 4, 0, False, 0, 512, 4096, 0),
        ),
        (
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_launcher",
            ("reduce_scatter", 4, 0, False, 0, 512, 4096, 0),
        ),
        (
            "_sm_allgather_cute",
            "_get_compiled_sm_p2p_all_gather",
            (4, 0, 256, 0),
        ),
        (
            "_dcp_kv_gather_cute",
            "_get_compiled_kv_gather",
            (4, 0, 512, 288, 256, False, True, 0),
        ),
        (
            "_dcp_kv_reconstruct_cute",
            "_get_compiled_dcp_kv_reconstruct",
            (4, 0, 256, False, False, 0),
        ),
    ],
)
def test_launcher_planning_memo_is_evicted_before_in_process_compile(
    monkeypatch, module, factory, args
):
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        ProgramKey,
        evict_planning_artifacts,
    )
    from importlib import import_module

    kernels = import_module(f"b12x.comm.pcie.{module}")

    program = ProgramKey("cute", f"test-{factory}")
    deferred = DeferredCuTeKernel(program, ("test", factory))
    compiled = Mock(__b12x_programs__=(program,), __b12x_dependencies__=())
    compile_kernel = Mock(side_effect=(deferred, compiled))
    monkeypatch.setattr(kernels, "b12x_compile", compile_kernel)
    monkeypatch.setattr(kernels, "make_ptr", lambda *args, **kwargs: 0)
    monkeypatch.setattr(kernels, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        kernels, "raise_if_kernel_resolution_frozen", lambda *args, **kwargs: None
    )
    launcher = getattr(kernels, factory)
    launcher.cache_clear()
    try:
        planned = launcher(*args)
        assert launcher(*args) is planned
        assert compile_kernel.call_count == 1
        evict_planning_artifacts((program,))
        ready = launcher(*args)
        assert ready is not planned
        assert ready.__b12x_dependencies__ == (compiled,)
        assert compile_kernel.call_count == 2
    finally:
        launcher.cache_clear()


@pytest.mark.parametrize("pre_hopper", (True, False))
def test_twoshot_pull_caches_effective_pdl(monkeypatch, pre_hopper):
    from b12x.comm.pcie import _twoshot_bf16_cute as kernels

    monkeypatch.setattr(kernels, "target_is_pre_hopper", lambda: pre_hopper)
    monkeypatch.setattr(kernels, "current_cuda_stream", lambda: 0)
    compiler = Mock(return_value=Mock(__b12x_programs__=()))
    monkeypatch.setattr(kernels, "b12x_compile", compiler)
    get = kernels.get_twoshot_bf16_allreduce_launcher
    args = (4, 0, True, 1, 512, 5120, 0)
    get.cache_clear()
    try:
        default = get(*args)
        assert compiler.call_args.args[0]._pdl is not pre_hopper
        default_spec = compiler.call_args.kwargs["compile_spec"]
        explicit_off = get(*args, use_pdl=False)
        assert compiler.call_args.args[0]._pdl is False
        assert (default is explicit_off) is pre_hopper
        assert (default_spec == compiler.call_args.kwargs["compile_spec"]) is pre_hopper
    finally:
        get.cache_clear()


@pytest.mark.parametrize("dtype", ("bfloat16", "float32"))
@pytest.mark.parametrize("bias", (0, 1))
@pytest.mark.parametrize("trimmed", (False, True))
def test_pull_cache_never_authorizes_unqualified_4x2(monkeypatch, dtype, bias, trimmed):
    from b12x.comm.pcie import _oneshot_cute as kernels
    from b12x.comm.pcie import pcie_oneshot as native

    compiled = Mock(__b12x_programs__=(), __b12x_dependencies__=())
    compiler = Mock(return_value=compiled)
    monkeypatch.setattr(kernels, "b12x_compile", compiler)
    monkeypatch.setattr(kernels, "make_ptr", lambda *args, **kwargs: 0)
    monkeypatch.setattr(kernels, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(kernels, "target_is_pre_hopper", lambda: True)
    monkeypatch.setattr(
        kernels, "raise_if_kernel_resolution_frozen", lambda *args, **kwargs: None
    )
    args = (dtype, 8, 2, True, True, bias, "pull", 256, 0)
    get = kernels.get_oneshot_launcher
    ready = kernels.is_oneshot_launcher_prepared
    get.cache_clear()
    try:
        assert not ready(*args, has_live_rows=trimmed)
        launcher = get(*args, has_live_rows=trimmed)
        assert ready(*args, has_live_rows=trimmed)
        assert not ready(*args, has_live_rows=not trimmed)
        assert not ready(*args[:5], 1 - bias, *args[6:], has_live_rows=trimmed)
        assert launcher is get(*args, has_live_rows=trimmed, hier4x2_2stage_max_packs=0)
        sentinel_args = (*args[:6], "hier4x2_sentinel_rsag", *args[7:])
        if trimmed:
            for check in (get, ready):
                with pytest.raises(
                    ValueError, match="does not support dynamic live_rows trimming"
                ):
                    check(*sentinel_args, has_live_rows=trimmed)
        elif dtype != "bfloat16":
            with pytest.raises(ValueError, match="requires staged BF16"):
                get(*sentinel_args, has_live_rows=trimmed)
            assert not ready(*sentinel_args, has_live_rows=trimmed)
        for check in (get, ready):
            for key in ("hier4x2_2stage_max_packs", "hier4x2_quant_min_packs"):
                with pytest.raises(ValueError, match="must be non-negative"):
                    check(*args, has_live_rows=trimmed, **{key: -1})
        assert not native.is_sm89_w11b_hier4x2_launcher_prepared(0, True, bias, 256, 0)
        compiler.assert_called_once()
        # A warmed launcher still checks the actual launch stream, not just device SMs.
        guard = Mock(side_effect=RuntimeError("constrained stream"))
        monkeypatch.setattr(kernels, "require_min_compute_sms", guard)
        extra = {"live_rows_address": 16, "row_packs": 640} if trimmed else {}
        with pytest.raises(RuntimeError, match="constrained stream"):
            launcher(16, 32, 48, 64, 81920, 0, 81920, 0, 0, 0, 0, 36, **extra)
        assert guard.call_args.args == (36,)
        assert guard.call_args.kwargs["stream"] == 0
        compiled.assert_not_called()
    finally:
        get.cache_clear()


@pytest.mark.parametrize("world", [9, 10, 12])
@pytest.mark.parametrize("owner", ["DcpAllToAll", "DcpAllToAllPool"])
@pytest.mark.parametrize("operation", ["all_gather_heads", "lse_reduce_scatter"])
def test_dcp_attention_accepts_non_power_of_two_groups(world, owner, operation):
    from b12x.comm.pcie.pcie_dcp_a2a import _staging_layout

    query = PcieQuery(
        surface=f"{owner}.{operation}",
        world_size=world,
        rank=world - 1,
        topology="pcie_ipc",
        call=FrozenMapping(),
        setup=FrozenMapping(),
    )
    TUNING.validate_query(query, None)
    layout = _staging_layout(
        signal_bytes=4096,
        world_size=world,
        max_batch_size=8,
        total_heads=world * 10,
        head_dim=512,
        query_head_dim=576,
    )
    assert layout.staging1_offset == layout.staging0_offset + layout.slot_bytes


@pytest.mark.parametrize("world", [9, 10, 12])
@pytest.mark.parametrize(
    "operation",
    [
        "all_gather_pair",
        "all_gather_pair_kimi_topk",
        "kimi_topk16",
    ],
)
def test_attention_group_support_does_not_enable_kimi_projection_shards(
    world, operation
):
    query = PcieQuery(
        surface=f"DcpAllToAll.{operation}",
        world_size=world,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(),
        setup=FrozenMapping(),
    )
    with pytest.raises(ValueError, match="supports world sizes"):
        TUNING.validate_query(query, None)


@pytest.mark.parametrize(
    "options,expected_threads", [({}, 512), ({"threads": 128}, 128)]
)
def test_prepared_pair_call_executes_both_output_bindings(options, expected_threads):
    from b12x.comm.pcie._dcp_preparation import _DcpExecutionState, prepare_call

    runtime = Mock()
    first, second = torch.ones(2, 32), torch.ones(2, 16)
    out_first, out_second = torch.empty(2, 64), torch.empty(2, 32)
    query = PcieQuery(
        surface="DcpAllToAll.all_gather_pair",
        world_size=2,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(),
        setup=FrozenMapping(),
    )
    state = _DcpExecutionState(query, runtime, {})
    call = prepare_call(
        state,
        local_first=first,
        local_second=second,
        out_first=out_first,
        out_second=out_second,
        **options,
    )
    call.run()
    runtime._all_gather_pair_on_device.assert_called_once_with(
        first,
        second,
        out_first,
        out_second,
        state=state,
        threads=expected_threads,
    )
    assert call.output == (out_first, out_second)


@pytest.mark.parametrize(
    "module,factory",
    [
        ("_hierarchical_cute", "get_hierarchical_launcher"),
        ("_island_rs_cute", "get_island_rs_launcher"),
        ("_vocab_argmax_cute", "get_vocab_argmax_launcher"),
    ],
)
def test_owner_launcher_exposes_compiler_dependencies(monkeypatch, module, factory):
    from importlib import import_module
    from b12x._lib.compile_plan import ProgramKey

    kernels = import_module(f"b12x.comm.pcie.{module}")
    program = ProgramKey("cute", "test-owner", factory)
    raw = Mock(__b12x_programs__=(program,))
    monkeypatch.setattr(kernels, "b12x_compile", lambda *args, **kwargs: raw)
    monkeypatch.setattr(kernels, "make_ptr", lambda *args, **kwargs: 0)
    monkeypatch.setattr(kernels, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        kernels, "raise_if_kernel_resolution_frozen", lambda *args, **kwargs: None
    )

    launcher = getattr(kernels, factory).__wrapped__(16, 0, 0, wait_nanosleep_cycles=24)
    assert program_keys(launcher) == (program,)
    assert launcher.__b12x_dependencies__ == (raw,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
@pytest.mark.parametrize(
    "surface,vectorized",
    [
        ("PCIeHierarchicalAllReduce.all_reduce", False),
        ("PCIeHierarchicalAllReduce.all_reduce", True),
        ("PCIeIslandRSAllReduce.all_reduce", False),
        ("VocabParallelArgmax.fused_add_argmax", False),
    ],
)
def test_owner_compile_factory_retains_native_program(surface, vectorized):
    query = PcieQuery(
        surface=surface,
        world_size=16,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            {
                "threads": 128 if "IslandRS" in surface else 256,
                "wait_nanosleep_cycles": 24,
                "double_buffered": False,
                "deferred_consumption": True,
                "vectorized": vectorized,
            }
        ),
        setup=FrozenMapping(),
    )
    payload = TUNING.encode_query(query)
    ordinal = torch.cuda.current_device()
    job = CompileJob.create(
        "b12x.comm.pcie._owner_preparation:compile_owner_surface", payload, ordinal
    )
    description = describe_compilation(job)
    assert len(description.programs) == 1
    compile_in_process((description,))
    assert all(compiled_program_available(key) for key in description.programs)
    launchers = compile_owner_surface(payload, ordinal)
    assert set(program_keys(launchers)) == set(description.programs)
    load_programs(launchers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
@pytest.mark.parametrize(
    "surface,call",
    [
        (
            "SmP2PAllGather.all_gather_to_dst",
            {"threads": 256, "blocks": 32, "shard_bytes": 1024},
        ),
        (
            "DcpKvGather.gather",
            {
                "threads": 128,
                "blocks": 16,
                "topk": 512,
                "record_bytes": 288,
                "rows": 4,
                "has_request_ids": False,
                "write_scratch_indices": True,
            },
        ),
        (
            "DcpKvGather.gather",
            {
                "threads": 256,
                "blocks": 64,
                "topk": 512,
                "record_bytes": 288,
                "rows": 48,
                "has_request_ids": True,
                "write_scratch_indices": False,
            },
        ),
        (
            "DcpKvReconstruct.reconstruct",
            {
                "threads": 256,
                "blocks": 32,
                "bounds_i64": False,
                "planar_index": False,
                "max_superpages": 8,
                "local_page_bytes": 18432,
                "group_bytes": 2304,
            },
        ),
        (
            "DcpKvReconstruct.reconstruct",
            {
                "threads": 256,
                "blocks": 32,
                "bounds_i64": True,
                "planar_index": True,
                "max_superpages": 8,
                "local_page_bytes": 8704,
                "group_bytes": 1088,
            },
        ),
    ],
)
def test_sm_p2p_owner_compile_factory_retains_native_program(surface, call):
    query = PcieQuery(
        surface=surface,
        world_size=4,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(call),
        setup=FrozenMapping(),
    )
    TUNING.validate_query(query, None)
    payload = TUNING.encode_query(query)
    ordinal = torch.cuda.current_device()
    job = CompileJob.create(
        "b12x.comm.pcie._owner_preparation:compile_owner_surface", payload, ordinal
    )
    description = describe_compilation(job)
    assert len(description.programs) == 1
    compile_in_process((description,))
    assert all(compiled_program_available(key) for key in description.programs)
    launchers = compile_owner_surface(payload, ordinal)
    assert set(program_keys(launchers)) == set(description.programs)
    load_programs(launchers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
@pytest.mark.parametrize(
    "operation",
    [
        "lse_reduce_scatter",
        "all_gather_heads",
        "all_gather_pair",
        "all_gather_pair_kimi_topk",
        "kimi_topk16",
    ],
)
def test_dcp_compile_factory_retains_eager_and_graph_programs(operation):
    query = PcieQuery(
        surface=f"DcpAllToAll.{operation}",
        world_size=16,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping({"threads": 256, "dtype": "bf16"}),
        setup=FrozenMapping(),
    )
    payload = TUNING.encode_query(query)
    ordinal = torch.cuda.current_device()
    description = describe_compilation(
        CompileJob.create(
            "b12x.comm.pcie._dcp_preparation:compile_dcp_surface", payload, ordinal
        )
    )
    assert len(description.programs) == (1 if operation == "kimi_topk16" else 2)
    compile_in_process((description,))
    launchers = compile_dcp_surface(payload, ordinal)
    assert set(program_keys(launchers)) == set(description.programs)
    load_programs(launchers)


def test_dcp_materialization_resolves_graph_program_before_capture(monkeypatch):
    from types import SimpleNamespace

    from b12x._lib import compiler
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.comm.pcie import _dcp_preparation as preparation

    kernels = {
        slot: DeferredCuTeKernel(
            ProgramKey("cute", f"dcp-materialize-{slot}"), ("dcp", slot)
        )
        for slot in (False, True)
    }
    monkeypatch.setattr(preparation, "compile_dcp_surface", lambda *args: kernels)
    monkeypatch.setattr(compiler, "_memory_cache_get", lambda key: None)
    monkeypatch.setattr(compiler, "_memory_cache_put", lambda *args: None)
    loaded = []

    def load(key):
        loaded.append(key)
        return lambda: key

    monkeypatch.setattr(compiler, "_load_cute_compile_from_disk", load)
    query = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=2,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(),
        setup=FrozenMapping(),
    )
    runtime = SimpleNamespace(rank=0, world_size=2, device=torch.device("cuda:0"))
    declaration = preparation.plan(query, runtime=runtime)
    state = declaration._materialize(None, SimpleNamespace(ordinal=0))
    with kernel_resolution_guard("prepared capture"):
        assert state.launcher(False)() == "dcp-materialize-False"
        assert state.launcher(True)() == "dcp-materialize-True"
    assert len(loaded) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
@pytest.mark.parametrize("row_blocks", [1, 2, 4, 8])
@pytest.mark.parametrize("load_batch", [1, 2])
def test_paired_gather_compiles_row_partition_geometries(row_blocks, load_batch):
    query = PcieQuery(
        surface="DcpAllToAll.all_gather_pair",
        world_size=16,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                threads=512,
                row_blocks=row_blocks,
                load_batch=load_batch,
                disjoint_output=True,
            )
        ),
        setup=FrozenMapping(),
    )
    payload = TUNING.encode_query(query)
    ordinal = torch.cuda.current_device()
    if row_blocks == 1 and load_batch != 1:
        with pytest.raises(ValueError, match="batched paired loads require"):
            compile_dcp_surface(payload, ordinal)
        return
    description = describe_compilation(
        CompileJob.create(
            "b12x.comm.pcie._dcp_preparation:compile_dcp_surface", payload, ordinal
        )
    )
    assert len(description.programs) == 2
    compile_in_process((description,))
    launchers = compile_dcp_surface(payload, ordinal)
    assert set(program_keys(launchers)) == set(description.programs)
    load_programs(launchers)


@pytest.mark.parametrize(
    "module,factory,args",
    [
        ("_ring_gather_cute", "compile_varlen_ring", (4, 0, 4096, 16384)),
        (
            "_dcp_a2a_cute",
            "_get_compiled_lse_reduce_scatter",
            (4, 0, "bf16", 128, False, False),
        ),
        (
            "_dcp_a2a_cute",
            "_get_compiled_lse_reduce_scatter",
            (4, 0, "bf16", 128, True, True),
        ),
        ("_dcp_a2a_cute", "_get_compiled_all_gather_heads", (4, 0, 128, True)),
        ("_dcp_a2a_cute", "_get_compiled_all_gather_pair", (4, 0, 128, True)),
        ("_dcp_a2a_cute", "_get_compiled_kimi_topk16", (128,)),
        (
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_launcher",
            ("reduce_scatter", 4, 0, True, 0, 128, 4096, 0, False),
        ),
        (
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_launcher",
            ("reduce_scatter", 4, 0, True, 0, 128, 4096, 0, True),
        ),
        (
            "_twoshot_bf16_cute",
            "get_twoshot_bf16_allreduce_launcher",
            (4, 0, True, 0, 128, 4096, 0),
        ),
        (
            "_sm_allgather_cute",
            "_get_compiled_sm_p2p_all_gather",
            (4, 0, 256, 0),
        ),
        (
            "_dcp_kv_gather_cute",
            "_get_compiled_kv_gather",
            (4, 0, 512, 288, 256, False, True, 0),
        ),
        (
            "_dcp_kv_reconstruct_cute",
            "_get_compiled_dcp_kv_reconstruct",
            (4, 0, 256, False, False, 0),
        ),
    ],
)
def test_transport_compile_specs_without_cuda(monkeypatch, module, factory, args):
    from importlib import import_module

    kernels = import_module(f"b12x.comm.pcie.{module}")
    compile_name = "compile_kernel" if module == "_ring_gather_cute" else "b12x_compile"
    compile_kernel = Mock(return_value=Mock(__b12x_programs__=()))
    monkeypatch.setattr(kernels, compile_name, compile_kernel)
    monkeypatch.setattr(kernels, "make_ptr", lambda *args, **kwargs: 0)
    monkeypatch.setattr(kernels, "current_cuda_stream", lambda: 0)
    if hasattr(kernels, "raise_if_kernel_resolution_frozen"):
        monkeypatch.setattr(
            kernels, "raise_if_kernel_resolution_frozen", lambda *args, **kwargs: None
        )
    getattr(kernels, factory).__wrapped__(*args)
    compile_kernel.assert_called_once()
    assert compile_kernel.call_args.kwargs["compile_spec"] is not None
