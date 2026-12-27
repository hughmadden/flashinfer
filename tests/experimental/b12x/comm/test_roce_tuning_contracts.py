"""CPU unit tests for tunable RoCE, hub-and-spoke RoCE, and EXL3 tuning contracts."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.roce import (
    HUB_SPOKE_ABI_VERSION,
    HUB_SPOKE_TUNING,
    RoceConfig,
    RoceHubSpokeConfig,
    RoceHubSpokeQuery,
    RoceQuery,
    plan as roce_plan,
    query_from_runtime,
)
from b12x.comm.roce._hub_spoke_preparation import (
    _PreparedHubSpoke,
    compile_hub_spoke,
)
from b12x.comm.roce._preparation import _PreparedRoce, compile_roce
from b12x.comm.roce._tuning import (
    THREADS_CANDIDATES,
    TUNING,
)
from b12x.comm.roce.roce_oneshot import RoceOneshotAllReduce, _grid_blocks
from b12x.moe._shared.kernels import exl3_roofline_launch as erl
from b12x.moe.fused_moe._impl import TPMoEScratchCaps, _plan_core_workspace
from b12x.moe.fused_moe._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    TUNING as MOE_TUNING,
    _exl3_roofline_hadamard_tunable,
    _uniform_trellis_w4a16_tunable,
    _validate_query as _validate_moe_query,
    validate_moe_decode_config,
)
from b12x.moe._shared.execution import (
    MoEWeightPreparationPlan,
    PreparedScaleLayout,
    PreparedWeightLayout,
    WeightStoragePolicy,
)
from b12x.preparation import (
    AutotuneEffort,
    CollectiveRequirement,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    autotune_effort,
)
from b12x._lib.compile_plan import ProgramKey
from b12x.preparation import _collective
from b12x.preparation._cache import SelectionCache, cache_identity
from b12x.preparation._collective import calibration_order, tuning_bucket
from b12x.preparation.catalog import get_tuning_contract, list_tuning_components
from b12x.preparation.session import _Obligation


SM120 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")


def _roce_query(**overrides) -> RoceQuery:
    base = dict(
        surface="AllReduce.all_reduce",
        world_size=2,
        rank=0,
        topology="roce_rdma",
        peer_hosts=("192.0.2.10", "192.0.2.11"),
        hca_names=("hca-0", "hca-1"),
        call=FrozenMapping(
            {"dtypes": ("bfloat16",), "payload_bytes": 65536, "token_count": 64}
        ),
        setup=FrozenMapping(
            {
                "threads": 512,
                "slots": 2,
                "flag_stride": 16,
                "hca_count": 2,
                "max_size": 1 << 20,
                "pipe_bytes": 8 << 20,
                "pipe_threshold": 256 << 10,
                "pipe_chunks": 32,
                "link_speed_gbps": 200,
                "traffic_class": 42,
            }
        ),
    )
    base.update(overrides)
    return RoceQuery(**base)


def _hub_spoke_query(**overrides) -> RoceHubSpokeQuery:
    base = dict(
        surface="HubSpokeTransport.dispatch",
        world_size=3,
        rank=0,
        topology="hub_spoke",
        peer_identities=("198.51.100.1", "198.51.100.2", "198.51.100.3"),
        hca_count=2,
        link_speed_gbps=200,
        traffic_class=42,
        payload_bytes=163840,
        token_count=16,
        call=FrozenMapping({"dtype": "bfloat16"}),
        setup=FrozenMapping({}),
    )
    base.update(overrides)
    return RoceHubSpokeQuery(**base)


def _moe_query(**overrides) -> MoeDecodeQuery:
    base = dict(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="exl3",
        activation="situ",
        io_dtype="bfloat16",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        routed_rows=96,
        route_num_experts=384,
        route_logits_dtype="float32",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=None,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="trellis_t256",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe="exl3_roofline_w2a16",
        controls=FrozenMapping(
            {"exl3_roofline": True, "exl3_prefill_mode": "w2a16"}
        ),
        autotune_effort=AutotuneEffort.DEFAULT.value,
        trellis_bits=2,
        trellis_codebook="lut_e4m3",
        trellis_rate_granularity="uniform",
        intermediate_hadamard=True,
    )
    base.update(overrides)
    return MoeDecodeQuery(**base)


class _FakeCudaTensor:
    """Minimal CPU-backed stand-in exposing CUDA device attributes for launcher tests."""

    def __init__(self, shape, dtype, data: torch.Tensor | None = None):
        self._t = torch.zeros(shape, dtype=dtype) if data is None else data
        self.shape = self._t.shape
        self.dtype = self._t.dtype
        self.device = torch.device("cuda", 0)

    def numel(self):
        return self._t.numel()

    def element_size(self):
        return self._t.element_size()

    def is_contiguous(self):
        return True

    @property
    def is_cuda(self):
        return True

    def data_ptr(self):
        # 16-byte aligned synthetic pointer
        return 0x100000

    def __getitem__(self, item):
        return _FakeCudaTensor(self._t[item].shape, self._t.dtype, self._t[item])

    def view(self, *args):
        v = self._t.view(*args)
        return _FakeCudaTensor(v.shape, v.dtype, v)

    def reshape(self, *args):
        r = self._t.reshape(*args)
        return _FakeCudaTensor(r.shape, r.dtype, r)

    def zero_(self):
        self._t.zero_()
        return self


def _stub_roce_runtime(
    *,
    world_size: int = 2,
    rank: int = 0,
    threads: int = 512,
    blocks: int = 16,
    rail_count: int = 2,
    max_size: int = 1 << 20,
    pipe_bytes: int = 8 << 20,
    pipe_threshold: int = 256 << 10,
    pipe_chunks: int = 32,
    traffic_class: int | None = 42,
    link_speed_gbps: int | None = 200,
):
    rt = object.__new__(RoceOneshotAllReduce)
    rt.world_size = world_size
    rt.rank = rank
    rt.hca_names = tuple(f"hca-{i}" for i in range(rail_count))
    rt.rail_count = rail_count
    rt._threads = threads
    rt._blocks = blocks
    rt._counter_classes = blocks.bit_length()
    rt._epoch_address = 0x200000
    rt._poison_address = 0x200008
    rt._ring2_step1_ready_address = 0x200010
    rt._ring2_step2_ready_address = 0x200018
    rt._pipe_counter_address = 0x200100
    rt._varlen_counter_address = 0x200400
    rt._ring2_stage2_counter_base = 0x200800
    rt._recv_base = 0x300000
    rt._flag_base = 0x400000
    rt._send_base = 0x500000
    rt._ctrl_base = 0x600000
    rt._slot_bytes = max_size
    rt._pipe_chunk_packs = 64
    rt._ring_chunk_packs = 64
    rt._closed = False
    rt._proxy = SimpleNamespace(traffic_class=traffic_class, failed=lambda: False)
    rt.link_speed_gbps = link_speed_gbps
    rt.device = torch.device("cuda", 0)
    rt.ring = False
    rt.ring_open = False
    rt.ring_rs_ag = False
    rt.ring_rsag_allreduce = False
    rt.max_size = max_size
    rt.max_gather_bytes = max_size
    rt.pipe_bytes = pipe_bytes
    rt.pipe_threshold = pipe_threshold
    rt.max_varlen_bytes = 0
    rt.spin_limit = 1000
    rt._pipe_blocks = 8
    rt._layout = SimpleNamespace(
        slots=2,
        flag_stride=16,
        max_chunks=pipe_chunks,
        varlen_max_chunks=0,
        pipe_send_off=0x1000,
        pipe_recv_off=0x2000,
        pipe_flag_off=0x3000,
        shard_cap=pipe_bytes // 2,
    )
    rt._region = torch.zeros(64, dtype=torch.uint8)
    rt._lock = nullcontext()
    rt._order_stream = lambda capturing: None
    rt._mark_stream = lambda capturing: None
    rt.check_health = lambda: None
    rt._aligned_scratch = lambda which, like: torch.zeros_like(like)
    rt._gather_scratch = lambda padded: (
        torch.zeros(padded, dtype=torch.uint8),
        torch.zeros(world_size * padded, dtype=torch.uint8),
    )
    return rt


def _install_fake_roce_compilers(monkeypatch):
    from b12x.comm.roce import (
        _allgather_cute,
        _oneshot_cute,
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _twoshot_cute,
        _varlen_cute,
    )

    observed: list[tuple[object, ...]] = []

    def _make_launcher(key):
        observed.append(key)

        def _launch(*args, **kwargs):
            return None

        _launch.__b12x_dependencies__ = ()
        _launch.__b12x_programs__ = (ProgramKey("cute", repr(key)),)
        return _launch

    monkeypatch.setattr(
        _oneshot_cute,
        "get_launcher",
        lambda *args: _make_launcher(("oneshot", *args)),
    )
    monkeypatch.setattr(
        _allgather_cute,
        "get_launcher",
        lambda *args: _make_launcher(("gather", *args)),
    )
    monkeypatch.setattr(
        _twoshot_cute,
        "get_launcher",
        lambda *args: _make_launcher(("twoshot", *args)),
    )
    monkeypatch.setattr(
        _scatter_gather_cute,
        "get_launcher",
        lambda *args: _make_launcher(("sg", *args)),
    )
    monkeypatch.setattr(
        _ring2_cute,
        "get_launcher",
        lambda *args: _make_launcher(("ring2", *args)),
    )
    monkeypatch.setattr(
        _ring_scatter_gather_cute,
        "get_launcher",
        lambda *args: _make_launcher(("ring_sg", *args)),
    )
    monkeypatch.setattr(
        _varlen_cute,
        "get_launcher",
        lambda *args: _make_launcher(("varlen", *args)),
    )
    return observed


def _stub_session_device(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda _ord: "Synthetic GPU",
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(
            name="Synthetic GPU",
            major=12,
            minor=1,
            multi_processor_count=48,
            total_memory=120 * 1024**3,
            L2_cache_size=32 * 1024**2,
        ),
    )
    from b12x._lib import compiler, program_cache
    from b12x._lib.compile_pool import CompilationPlan
    from b12x.preparation import session as session_mod

    monkeypatch.setattr(
        compiler, "_device_arch_key", lambda _ord: ("cuda", (12, 1), 48)
    )
    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(program_cache, "reclaim_device_memory", lambda *a, **kw: None)
    monkeypatch.setattr(
        session_mod,
        "describe_compilation",
        lambda job: CompilationPlan(
            job, (ProgramKey("synthetic", repr(job.args)),)
        ),
    )
    monkeypatch.setattr(
        session_mod, "compiled_program_available", lambda _program: True
    )
    monkeypatch.setattr(session_mod, "compile_in_process", lambda _plans: None)
    monkeypatch.setattr(
        session_mod, "unloaded_retained_programs", lambda *a, **kw: ()
    )
    from b12x.preparation import _measurement

    monkeypatch.setattr(_measurement, "_l2_flush_fn", lambda *a, **kw: None)
    monkeypatch.delenv("B12X_TUNING_CACHE_VERSION", raising=False)
    real_empty = torch.empty

    def _cpu_empty(*args, device=None, **kwargs):
        return real_empty(*args, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)


def _coordinate_ranks(plans, req_names, *, tmp_path, cache_device_ord=0):
    """Run multiple ranks synchronously through PreparationSession's collective protocol."""
    import threading

    out = [None] * len(plans)
    errs: list[BaseException] = []
    barrier_lock = threading.Lock()
    pending: dict[tuple[str, str], list[tuple[int, object, threading.Event, list]]] = {}

    def _make_coordinator(rank_idx):
        def _coord_mt(progress):
            ex = progress.ready_collective_tuning
            if ex is None:
                if progress.ready_collectives:
                    return progress.ready_collectives[0].key
                return None
            slot_key = (ex.key, ex.step)
            evt = threading.Event()
            box: list = []
            with barrier_lock:
                waiters = pending.setdefault(slot_key, [])
                waiters.append((rank_idx, ex, evt, box))
                if len(waiters) == len(plans):
                    ordered = tuple(
                        item[1] for item in sorted(waiters, key=lambda x: x[0])
                    )
                    for _, _, w_evt, w_box in waiters:
                        w_box.append(ordered)
                        w_evt.set()
                    del pending[slot_key]
            if not evt.wait(timeout=10.0):
                raise TimeoutError(f"collective barrier timeout on {slot_key}")
            return box[0]

        return _coord_mt

    def _worker(rank_idx):
        try:
            with PreparationSession(
                device=DetectedDevice(0, SM121, uuid=f"syn-{rank_idx}"),
                compile_workers=0,
            ) as s:
                s._cache = SelectionCache(
                    tmp_path / f"rank-{rank_idx}", cache_identity({}, cache_device_ord)
                )
                req = plans[rank_idx].request(
                    name=req_names[rank_idx],
                    prepare_call=plans[rank_idx]._benchmark_call,
                    collective=CollectiveRequirement(
                        "group/roce", tuple(range(len(plans)))
                    ),
                )
                out[rank_idx] = s.prepare(
                    (req,), coordinator=_make_coordinator(rank_idx)
                )
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [
        threading.Thread(target=_worker, args=(i,)) for i in range(len(plans))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    if errs:
        raise errs[0]
    return out


def test_roce_schema_versions_and_catalog_registration():
    assert TUNING.query_schema_version == 23
    assert TUNING.config_schema_version == 23
    assert HUB_SPOKE_TUNING.query_schema_version == 23
    assert HUB_SPOKE_TUNING.config_schema_version == 23
    regs = {(r.op_qualname, r.variant) for r in list_tuning_components()}
    assert ("comm.roce", "default") in regs
    assert ("comm.roce_hub_spoke", "default") in regs
    assert get_tuning_contract("comm.roce") is TUNING
    assert get_tuning_contract("comm.roce_hub_spoke") is HUB_SPOKE_TUNING


def test_roce_schema_23_misses_incompatible_schema_22_record(tmp_path):
    from b12x.preparation._cache import digest

    identity_v23 = {"schema_version": 23, "tuning_cache_version": 1}
    cache = SelectionCache(tmp_path, identity_v23)
    old_contract = replace(TUNING, query_schema_version=22, config_schema_version=22)
    old_key = digest({"component": old_contract.component_id, "schema": [22, 22]})
    new_key = digest({"component": TUNING.component_id, "schema": [23, 23]})
    cache.save(
        old_key,
        assignment={"threads": 256},
        config={"threads": 256},
        coverage={"measured_count": 1},
        programs=(),
    )
    reloaded = SelectionCache(tmp_path, identity_v23)
    assert reloaded.get(old_key) is not None
    assert reloaded.get(new_key) is None


def test_roce_contract_excludes_unimplemented_knobs_and_propagates_effort():
    q = _roce_query()
    default_cfg = TUNING.default_config(q, SM121)
    assert default_cfg == RoceConfig(
        backend="native",
        threads=512,
        rail_mode="dual_stripe",
        algorithm="oneshot",
        poll_backoff_ns=0,
    )
    TUNING.validate_query(q, SM121)
    TUNING.validate_config(q, default_cfg, SM121)

    with autotune_effort("default"):
        space = TUNING.parameter_space(q, SM121)
    assert space.autotune_effort is AutotuneEffort.DEFAULT
    cfgs = list(space.configurations())
    assert len(cfgs) == len(THREADS_CANDIDATES) * 2
    assert all(c["rail_mode"] == "dual_stripe" for c in cfgs)
    assert all(c["poll_backoff_ns"] == 0 for c in cfgs)

    with pytest.raises(ValueError, match="rail_mode"):
        TUNING.validate_config(q, replace(default_cfg, rail_mode="single_rail"), SM121)
    with pytest.raises(ValueError, match="poll_backoff_ns"):
        TUNING.validate_config(q, replace(default_cfg, poll_backoff_ns=128), SM121)

    # Single-rail query disables dual_stripe; non-allreduce / zero pipe_chunks disables twoshot.
    q_single = _roce_query(
        hca_names=("hca-0",),
        setup=FrozenMapping(
            {
                "threads": 256,
                "slots": 2,
                "flag_stride": 16,
                "hca_count": 1,
                "max_size": 1 << 20,
                "pipe_bytes": 0,
                "pipe_chunks": 0,
            }
        ),
    )
    with autotune_effort("default"):
        single_space = TUNING.parameter_space(q_single, SM121)
    assert all(c["rail_mode"] == "single_rail" for c in single_space.configurations())
    assert all(c["algorithm"] == "oneshot" for c in single_space.configurations())
    with pytest.raises(ValueError, match="rail_mode"):
        TUNING.validate_config(
            q_single, replace(default_cfg, rail_mode="dual_stripe"), SM121
        )

    # Autotune effort propagates accurately: off is heuristic-only; audit skips bucket reuse.
    with autotune_effort("off"):
        off_space = TUNING.parameter_space(q, SM121)
    assert off_space.autotune_effort is AutotuneEffort.OFF
    assert list(off_space.configurations()) == [
        FrozenMapping(TUNING.encode_config(default_cfg))
    ]
    with autotune_effort("audit"):
        audit_space = TUNING.parameter_space(q, SM121)
    assert audit_space.autotune_effort is AutotuneEffort.AUDIT
    assert len(list(audit_space.configurations())) == len(THREADS_CANDIDATES) * 2


def test_roce_algorithm_eligibility_respects_capacities_and_alignment():
    # One-shot only (pipe disabled)
    q_os = _roce_query(
        call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 1 << 20}),
        setup=FrozenMapping(
            {"threads": 512, "slots": 2, "flag_stride": 16, "hca_count": 2, "max_size": 2 << 20, "pipe_bytes": 0, "pipe_chunks": 0}
        ),
    )
    assert {c["algorithm"] for c in TUNING.parameter_space(q_os, SM121).configurations()} == {"oneshot"}

    # Two-shot only (payload exceeds 2 MiB max_size but fits 8 MiB pipe)
    q_ts = _roce_query(
        call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 4 << 20}),
        setup=FrozenMapping(
            {"threads": 512, "slots": 2, "flag_stride": 16, "hca_count": 2, "max_size": 2 << 20, "pipe_bytes": 8 << 20, "pipe_chunks": 32}
        ),
    )
    assert {c["algorithm"] for c in TUNING.parameter_space(q_ts, SM121).configurations()} == {"twoshot"}
    assert TUNING.default_config(q_ts, SM121).algorithm == "twoshot"
    with pytest.raises(ValueError, match="algorithm"):
        TUNING.validate_config(q_ts, replace(TUNING.default_config(q_ts, SM121), algorithm="oneshot"), SM121)

    # Overlapping size: both allowed, default switches at pipe_threshold
    q_overlap_lo = _roce_query(
        call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 128 << 10}),
        setup=FrozenMapping(
            {"threads": 512, "slots": 2, "flag_stride": 16, "hca_count": 2, "max_size": 2 << 20, "pipe_bytes": 8 << 20, "pipe_threshold": 256 << 10, "pipe_chunks": 32}
        ),
    )
    q_overlap_hi = replace(
        q_overlap_lo,
        call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 512 << 10}),
    )
    assert {c["algorithm"] for c in TUNING.parameter_space(q_overlap_lo, SM121).configurations()} == {"oneshot", "twoshot"}
    assert TUNING.default_config(q_overlap_lo, SM121).algorithm == "oneshot"
    assert TUNING.default_config(q_overlap_hi, SM121).algorithm == "twoshot"

    # Unsupported sizes (exceeds both capacities, or non-16-byte aligned)
    q_too_big = replace(
        q_ts, call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 16 << 20})
    )
    q_unaligned = replace(
        q_ts, call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 65540})
    )
    for bad in (q_too_big, q_unaligned):
        with pytest.raises(ValueError, match="no eligible RoCE algorithm"):
            TUNING.validate_query(bad, SM121)


def test_roce_selected_algorithm_and_threads_drive_execution_and_avoid_undeclared_programs(
    monkeypatch,
):
    observed = _install_fake_roce_compilers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    compile_roce.cache_clear() if hasattr(compile_roce, "cache_clear") else None

    rt = _stub_roce_runtime(threads=512, blocks=32)
    q = query_from_runtime(
        rt,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",), "payload_bytes": 65536, "token_count": 16},
        topology="roce_rdma",
        peer_hosts=("192.0.2.10", "192.0.2.11"),
    )
    device = DetectedDevice(0, SM121, uuid="syn-0")

    # Materializing 128, 256, and 64 thread selections must never resolve 512-thread launchers.
    for width in (64, 128, 256):
        q_w = replace(q, setup=FrozenMapping({**q.setup.to_dict(), "threads": width}))
        observed.clear()
        p = roce_plan(q_w, runtime=rt)
        cfg = RoceConfig(
            backend="native",
            threads=width,
            rail_mode="dual_stripe",
            algorithm="oneshot",
            poll_backoff_ns=0,
        )
        state = p._materialize(SimpleNamespace(config=cfg), device)
        assert observed, f"expected launcher resolution for width={width}"
        for key in observed:
            assert 512 not in key, f"undeclared 512-thread launcher observed: {key}"
            assert width in key, f"expected {width}-thread launcher, got: {key}"
        assert state.selected_config == cfg

    # Verify contrasting algorithm and thread choices actually invoke distinct launchers & grids.
    calls: list[tuple[str, int]] = []
    rt_exec = _stub_roce_runtime(threads=512, blocks=32)
    rt_exec._launch_twoshot = lambda inp, out, nbytes, prepared, capturing, addend=None: calls.append(
        ("twoshot", prepared.selected_config.threads)
    )
    def _oneshot_launcher(*args, **kwargs):
        calls.append(("oneshot", args[-1]))

    inp = _FakeCudaTensor((32768,), torch.bfloat16)
    out = _FakeCudaTensor((32768,), torch.bfloat16)
    prep_os = _PreparedRoce(
        rt_exec,
        {torch.bfloat16: _oneshot_launcher},
        lambda *a, **k: calls.append(("gather", a[-2])),
        {torch.bfloat16: lambda *a, **k: None},
        selected_config=RoceConfig(threads=128, rail_mode="dual_stripe", algorithm="oneshot"),
    )
    prep_ts = replace(
        prep_os,
        selected_config=RoceConfig(threads=256, rail_mode="dual_stripe", algorithm="twoshot"),
    )
    rt_exec._run_prepared_all_reduce(inp, prepared=prep_os, out=out)
    rt_exec._run_prepared_all_reduce(inp, prepared=prep_ts, out=out)
    expected_grid_128 = _grid_blocks(65536 // 16, 128, 32)
    expected_grid_512 = _grid_blocks(65536 // 16, 512, 32)
    assert expected_grid_128 != expected_grid_512
    assert calls == [("oneshot", expected_grid_128), ("twoshot", 256)]


def test_roce_preserves_64_thread_runtime_width_with_tuning_disabled(monkeypatch):
    observed = _install_fake_roce_compilers(monkeypatch)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    rt = _stub_roce_runtime(threads=64, blocks=32)
    q = query_from_runtime(
        rt,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",), "payload_bytes": 16384, "token_count": 8},
        topology="roce_rdma",
        peer_hosts=("192.0.2.10", "192.0.2.11"),
    )
    with autotune_effort("off"):
        space = TUNING.parameter_space(q, SM121)
    assert TUNING.default_config(q, SM121).threads == 64
    assert [c["threads"] for c in space.configurations()] == [64]

    p = roce_plan(q, runtime=rt)
    state = p._materialize(
        SimpleNamespace(config=TUNING.default_config(q, SM121)),
        DetectedDevice(0, SM121, uuid="syn-0"),
    )
    assert state.selected_config.threads == 64
    assert all(64 in key and 512 not in key for key in observed)

    seen_grids: list[int] = []
    state_exec = replace(
        state,
        reduce_launchers={torch.bfloat16: lambda *a, **k: seen_grids.append(a[-1])},
    )
    rt._run_prepared_all_reduce(
        _FakeCudaTensor((8192,), torch.bfloat16),
        prepared=state_exec,
        out=_FakeCudaTensor((8192,), torch.bfloat16),
    )
    assert seen_grids == [_grid_blocks(16384 // 16, 64, 32)]
    assert seen_grids[0] != _grid_blocks(16384 // 16, 512, 32)


def test_roce_query_from_runtime_isolates_link_speed_traffic_class_and_peers():
    rt_a = _stub_roce_runtime(link_speed_gbps=100, traffic_class=0)
    rt_b = _stub_roce_runtime(link_speed_gbps=200, traffic_class=42)
    rt_unknown = _stub_roce_runtime(link_speed_gbps=None, traffic_class=None)

    call = {"dtypes": ("bfloat16",), "payload_bytes": 65536, "token_count": 64}
    qa = query_from_runtime(rt_a, surface="AllReduce.all_reduce", call=call, topology="roce_rdma", peer_hosts=("192.0.2.1", "192.0.2.2"))
    qb = query_from_runtime(rt_b, surface="AllReduce.all_reduce", call=call, topology="roce_rdma", peer_hosts=("192.0.2.1", "192.0.2.2"))
    qu = query_from_runtime(rt_unknown, surface="AllReduce.all_reduce", call=call, topology="roce_rdma", peer_hosts=("192.0.2.1", "192.0.2.2"))
    q_tc0 = query_from_runtime(rt_a, surface="AllReduce.all_reduce", call=call, topology="roce_rdma", peer_hosts=("192.0.2.1", "192.0.2.2"), traffic_class=0)
    q_speed_only = query_from_runtime(rt_a, surface="AllReduce.all_reduce", call=call, topology="roce_rdma", peer_hosts=("192.0.2.1", "192.0.2.2"), link_speed_gbps=200)

    assert qa.setup["traffic_class"] == 0
    assert qu.setup["traffic_class"] is None
    assert TUNING.collective_signature(qa) != TUNING.collective_signature(qb)
    assert TUNING.collective_signature(qa) != TUNING.collective_signature(q_speed_only)
    assert TUNING.collective_signature(q_tc0) != TUNING.collective_signature(qu)
    assert TUNING.collective_bucket(qa).identity != TUNING.collective_bucket(qb).identity
    assert TUNING.collective_bucket(q_tc0).identity != TUNING.collective_bucket(qu).identity

    # Peer isolation: rank invariant, replacement and reordering change signature & bucket.
    q_rank1 = _roce_query(rank=1)
    q_orig = _roce_query()
    q_replaced = _roce_query(peer_hosts=("192.0.2.10", "192.0.2.99"))
    q_reordered = _roce_query(peer_hosts=("192.0.2.11", "192.0.2.10"))
    assert TUNING.collective_signature(q_orig) == TUNING.collective_signature(q_rank1)
    assert TUNING.collective_bucket(q_orig).identity == TUNING.collective_bucket(q_rank1).identity
    for diff_q in (q_replaced, q_reordered):
        assert TUNING.collective_signature(q_orig) != TUNING.collective_signature(diff_q)
        assert TUNING.collective_bucket(q_orig).identity != TUNING.collective_bucket(diff_q).identity


def _stub_race_timer(monkeypatch):
    from b12x.preparation import _measurement

    def _prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def _measure(race, **kwargs):
        sample_exchange = kwargs.get("sample_exchange")
        latencies = tuple(10.0 + float(i) for i in range(len(race.calls)))
        if sample_exchange is not None:
            reduced = yield from sample_exchange(
                tuple(range(len(race.calls))),
                0,
                0,
                tuple((val,) for val in latencies),
            )
            latencies = tuple(float(item[0]) for item in reduced)
        yield
        return _measurement.RaceMeasurements(latencies, 0)

    monkeypatch.setattr(_measurement, "prepare_race_steps", _prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", _measure)


def test_roce_cold_coordinated_race_bucket_reuse_and_cache_reload(monkeypatch, tmp_path):
    _install_fake_roce_compilers(monkeypatch)
    _stub_session_device(monkeypatch, tmp_path)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)
    _stub_race_timer(monkeypatch)

    runtimes = [
        _stub_roce_runtime(world_size=2, rank=r, threads=512, blocks=16) for r in (0, 1)
    ]
    for rt in runtimes:
        def _fake_ar(inp, *, prepared, out=None, addend=None, stream=None):
            out.fill_(3.0)
            return out

        rt._run_prepared_all_reduce = _fake_ar

    def _make_plans(payload_bytes: int, token_count: int):
        return [
            roce_plan(
                query_from_runtime(
                    rt,
                    surface="AllReduce.all_reduce",
                    call={
                        "dtypes": ("bfloat16",),
                        "payload_bytes": payload_bytes,
                        "token_count": token_count,
                    },
                    topology="roce_rdma",
                    peer_hosts=("192.0.2.10", "192.0.2.11"),
                ),
                runtime=rt,
            )
            for rt in runtimes
        ]

    # Cold coordinated race succeeds via plan-owned _benchmark_call.
    plans_cold = _make_plans(65536, 8)
    assert all(p._benchmark_call is not None for p in plans_cold)
    res_cold = _coordinate_ranks(plans_cold, ("ar0", "ar1"), tmp_path=tmp_path)
    assert res_cold[0].selections["ar0"].source == "tuned"
    assert res_cold[0].benchmarked_candidates == 6

    # Reload hits cache with zero benchmarked candidates.
    plans_warm = _make_plans(65536, 8)
    res_warm = _coordinate_ranks(plans_warm, ("ar0", "ar1"), tmp_path=tmp_path)
    assert res_warm[0].selections["ar0"].source == "cached"
    assert res_warm[0].benchmarked_candidates == 0

    # Bucket reuse: sibling size in the same bytes_per_token=8192 token band [1,16]
    # runs a single validation/reuse pass (no full 6-candidate cold race).
    plans_bucket = _make_plans(32768, 4)
    res_bucket = _coordinate_ranks(plans_bucket, ("ar0", "ar1"), tmp_path=tmp_path)
    assert res_bucket[0].selections["ar0"].source in ("tuned", "cached")

    # Validation rejects mismatched reduction output.
    bad_rt = _stub_roce_runtime(world_size=2, rank=0, threads=512, blocks=16)
    bad_rt._run_prepared_all_reduce = lambda inp, *, prepared, out=None, **kw: out.fill_(99.0)
    bad_plan = roce_plan(
        query_from_runtime(
            bad_rt,
            surface="AllReduce.all_reduce",
            call={"dtypes": ("bfloat16",), "payload_bytes": 4096, "token_count": 4},
            topology="roce_rdma",
            peer_hosts=("192.0.2.10", "192.0.2.11"),
        ),
        runtime=bad_rt,
    )
    bad_state = _PreparedRoce(
        bad_rt,
        {torch.bfloat16: lambda *a, **k: None},
        lambda *a, **k: None,
        {},
        selected_config=RoceConfig(threads=512, rail_mode="dual_stripe", algorithm="oneshot"),
    )
    bc = bad_plan._benchmark_call(bad_state)
    bc.reset()
    bc.produce()
    bc.invoke()
    with pytest.raises(AssertionError, match="sum mismatch"):
        bc.validate()


def test_hub_spoke_roce_contract_adapter_and_3rank_mock(monkeypatch, tmp_path):
    q = _hub_spoke_query()
    HUB_SPOKE_TUNING.validate_query(q, SM120)
    default_cfg = HUB_SPOKE_TUNING.default_config(q, SM120)
    assert default_cfg.transfer_path == "sm_copy"
    assert default_cfg.rail_mode == "dual_stripe"
    HUB_SPOKE_TUNING.validate_config(q, default_cfg, SM120)

    with autotune_effort("default"):
        space = HUB_SPOKE_TUNING.parameter_space(q, SM120)
    assert space.autotune_effort is AutotuneEffort.DEFAULT
    assert len(list(space.configurations())) == 96
    with autotune_effort("off"):
        off_space = HUB_SPOKE_TUNING.parameter_space(q, SM120)
    assert off_space.autotune_effort is AutotuneEffort.OFF
    assert list(off_space.configurations()) == [
        FrozenMapping(HUB_SPOKE_TUNING.encode_config(default_cfg))
    ]
    with autotune_effort("audit"):
        audit_space = HUB_SPOKE_TUNING.parameter_space(q, SM120)
    assert audit_space.autotune_effort is AutotuneEffort.AUDIT

    # Isolation: rank invariant, peer replacement, peer reordering, link speed, traffic class, hca_count.
    sig = HUB_SPOKE_TUNING.collective_signature(q)
    assert sig == HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(rank=1))
    assert sig != HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(link_speed_gbps=100))
    assert sig != HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(traffic_class=0))
    assert sig != HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(hca_count=1))
    assert sig != HUB_SPOKE_TUNING.collective_signature(
        _hub_spoke_query(peer_identities=("198.51.100.1", "198.51.100.9", "198.51.100.3"))
    )
    assert sig != HUB_SPOKE_TUNING.collective_signature(
        _hub_spoke_query(peer_identities=("198.51.100.2", "198.51.100.1", "198.51.100.3"))
    )
    with pytest.raises(ValueError, match="transfer_path"):
        HUB_SPOKE_TUNING.validate_config(
            q, replace(default_cfg, transfer_path="ce_dma"), SM120
        )

    # ABI-15 runtime must be explicitly rejected.
    class _MockHubSpoke:
        def __init__(self, rank: int, abi_version: int = HUB_SPOKE_ABI_VERSION):
            self.abi_version = abi_version
            self.topology = "hub_spoke"
            self.world_size = 3
            self.rank = rank
            self.hca_count = 2
            self.device = torch.device("cuda", 0)
            self.seen_configs: list[tuple[str, RoceHubSpokeConfig]] = []

        def dispatch(self, inp, *, out=None, config=None):
            self.seen_configs.append(("dispatch", config))
            out.copy_(inp)
            return out

        def combine(self, inp, *, out=None, config=None):
            self.seen_configs.append(("combine", config))
            out.copy_(inp * 3.0)
            return out

    with pytest.raises(ValueError, match="ABI-16"):
        roce_plan(q, runtime=_MockHubSpoke(0, abi_version=15))

    # Runtime knobs preserve compile keys while flowing through dispatch/combine.
    p1 = compile_hub_spoke(
        HUB_SPOKE_TUNING.encode_query(q),
        0,
        {"backend": "native", "copy_threads": 256, "transfer_path": "sm_copy"},
    )
    p2 = compile_hub_spoke(
        HUB_SPOKE_TUNING.encode_query(q),
        0,
        {"backend": "native", "copy_threads": 512, "transfer_path": "sm_copy"},
    )
    assert p1[q.surface].__b12x_programs__ != p2[q.surface].__b12x_programs__

    _stub_session_device(monkeypatch, tmp_path)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)
    _stub_race_timer(monkeypatch)
    for surface in ("HubSpokeTransport.dispatch", "HubSpokeTransport.combine"):
        rts = [_MockHubSpoke(r) for r in range(3)]
        plans = [
            roce_plan(
                _hub_spoke_query(surface=surface, rank=r, payload_bytes=4096, token_count=8),
                runtime=rts[r],
            )
            for r in range(3)
        ]
        res = _coordinate_ranks(plans, ("hs0", "hs1", "hs2"), tmp_path=tmp_path / surface.split(".")[-1])
        assert res[0].selections["hs0"].source == "tuned"
        assert res[0].benchmarked_candidates == 96
        for rt in rts:
            assert len(rt.seen_configs) == 97
            assert all(op == surface.split(".")[-1] and isinstance(cfg, RoceHubSpokeConfig) for op, cfg in rt.seen_configs)
        # Warm cache hit
        plans_warm = [
            roce_plan(
                _hub_spoke_query(surface=surface, rank=r, payload_bytes=4096, token_count=8),
                runtime=rts[r],
            )
            for r in range(3)
        ]
        res_warm = _coordinate_ranks(plans_warm, ("hs0", "hs1", "hs2"), tmp_path=tmp_path / surface.split(".")[-1])
        assert res_warm[0].selections["hs0"].source == "cached"
        assert res_warm[0].benchmarked_candidates == 0


def test_equal_byte_payloads_keep_calibration_order_valid():
    for builder, contract, extra in (
        (
            lambda t: _roce_query(
                call=FrozenMapping(
                    {"dtypes": ("bfloat16",), "payload_bytes": 16384, "token_count": t}
                )
            ),
            TUNING,
            {},
        ),
        (
            lambda t: _hub_spoke_query(payload_bytes=16384, token_count=t),
            HUB_SPOKE_TUNING,
            {},
        ),
    ):
        obligations = []
        for idx, tok in enumerate((4, 8, 16)):
            q = builder(tok)
            cfg_obj = contract.configure(q, device=SM121)
            plan_obj = SimpleNamespace(
                contract=contract,
                query=q,
                invocation=FrozenMapping(),
                _benchmark_call=object(),
            )
            req = SimpleNamespace(
                name=f"t{tok}",
                plan=plan_obj,
                collective=CollectiveRequirement(f"g/{tok}", (0, 1)),
                dependencies=(),
                benchmark_call=plan_obj._benchmark_call,
            )
            ob = _Obligation(request=req, configuration=cfg_obj)
            ob.candidates = [(FrozenMapping({}), cfg_obj.default)]
            obligations.append(ob)

        # Must not raise ValueError about missing strictly smaller anchor.
        ordered = calibration_order(obligations)
        assert len(ordered) == 3

        # Under audit effort, tuning_bucket() disables bucket reuse.
        with autotune_effort("audit"):
            audit_q = builder(8)
            audit_cfg = contract.configure(audit_q, device=SM121)
        assert audit_cfg.space.autotune_effort is AutotuneEffort.AUDIT
        audit_ob = _Obligation(
            request=SimpleNamespace(
                name="audit",
                plan=SimpleNamespace(
                    contract=contract,
                    query=audit_q,
                    invocation=FrozenMapping(),
                    _benchmark_call=object(),
                ),
                collective=CollectiveRequirement("g/audit", (0, 1)),
                dependencies=(),
                benchmark_call=None,
            ),
            configuration=audit_cfg,
        )
        assert tuning_bucket(audit_ob) is None


def test_exl3_roofline_thresholds_prefill_mode_normalization_and_dispatches(monkeypatch):
    # Exact scratch geometry check: lowered crossover raises W2A16/MXFP8 requirements deterministically.
    g_default = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=1024,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="mxfp8",
        decode_max_m=32,
        mxfp8_prefill_min_m=513,
    )
    g_override = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=1024,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="mxfp8",
        decode_max_m=64,
        mxfp8_prefill_min_m=256,
    )
    g_upper = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=1024,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="MXFP8",
        decode_max_m=64,
        mxfp8_prefill_min_m=256,
    )
    assert g_upper == g_override
    assert g_override[3] < g_default[3]

    # Case-insensitive normalization prevents R07 MXFP8/W2A16 scratch underallocation.
    g_r07_lower = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=64,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="mxfp8",
        decode_max_m=32,
        mxfp8_prefill_min_m=33,
    )
    g_r07_upper = erl.exl3_roofline_scratch_geometry(
        capacity_tokens=64,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="MXFP8",
        decode_max_m=32,
        mxfp8_prefill_min_m=33,
    )
    assert g_r07_upper == g_r07_lower
    with pytest.raises(ValueError, match="prefill_mode"):
        erl.exl3_roofline_scratch_geometry(
            capacity_tokens=64,
            top_k=6,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=384,
            prefill_mode="fp8",
        )
    with pytest.raises(ValueError, match="mxfp8_prefill_min_m"):
        erl.exl3_roofline_scratch_geometry(
            capacity_tokens=1024,
            top_k=6,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=384,
            prefill_mode="mxfp8",
            decode_max_m=128,
            mxfp8_prefill_min_m=128,
        )

    # Verify dispatch crossover at M=64/65 and M=255/256 with overridden (64, 256),
    # and MXFP8 uppercase mode dispatches MXFP8 (not W2A16).
    H, I, E, K = 512, 256, 8, 8
    rpl = SimpleNamespace(max_packed_routes=4096, max_route_blocks=128)
    monkeypatch.setattr(erl, "current_cuda_stream", lambda: 99)
    monkeypatch.setattr(erl, "pack_topk_routes_by_expert", lambda *a, **kw: None)
    monkeypatch.setattr(erl, "get_active_sm_count", lambda _dev, stream=None: 40)

    def _run_case(m_tokens: int, *, mode: str, dec_max: int, mxfp8_min: int, cap: int = 513):
        hit: list[str] = []

        def _rec(tag):
            def _fn(*_a):
                hit.append(tag)

            return _fn

        launches = erl.Exl3RooflineLaunches(
            capacity_tokens=cap,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=K,
            trellis_bits=2,
            prefill_mode=mode,
            sms=48,
            decode_max_m=dec_max,
            mxfp8_prefill_min_m=mxfp8_min,
            c_in_fp16=_rec("in_fp16"),
            c_in_mxfp8=_rec("in_mxfp8"),
            c_out_bf16=_rec("out_bf16"),
            c_out_f32=_rec("out_f32"),
            c_out_f32_bf16=_rec("out_f32_bf16"),
            c_out_f32_f32=_rec("out_f32_f32"),
            c_dec_fc1_m1=_rec("dec_fc1_m1"),
            c_dec_fc1_fused=_rec("dec_fc1_fused"),
            c_dec_act=_rec("dec_act"),
            c_dec_fc2_m1=_rec("dec_fc2_m1"),
            c_dec_fc2_pk=_rec("dec_fc2_pk"),
            c_pre_fc1=_rec("pre_fc1"),
            c_pre_fc2=_rec("pre_fc2"),
            c_mx_fc1=_rec("mx_fc1"),
            c_mx_fc2=_rec("mx_fc2"),
            rp_launches_8=((max(dec_max, 64), rpl),),
            rp_launches_64=((cap, rpl),),
        )
        _, _, _, inter_words = erl.exl3_roofline_scratch_geometry(
            capacity_tokens=cap,
            top_k=K,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            prefill_mode=mode,
            decode_max_m=dec_max,
            mxfp8_prefill_min_m=mxfp8_min,
        )
        buffers = SimpleNamespace(
            y_rot_bf16=_FakeCudaTensor((cap, H), torch.bfloat16),
            x_rot_f16=_FakeCudaTensor((cap, H), torch.float16),
            a_scales=_FakeCudaTensor((cap, H // 32), torch.uint8),
            fc1_accum_f32=_FakeCudaTensor((4096,), torch.float32),
            w13_u32=_FakeCudaTensor((16,), torch.uint32),
            w2_u32=_FakeCudaTensor((16,), torch.uint32),
            intermediate_u32=_FakeCudaTensor((inter_words,), torch.uint32),
            block_expert_ids=_FakeCudaTensor((128,), torch.int32),
            packed_route_indices=_FakeCudaTensor((4096,), torch.int32),
            packed_route_count=_FakeCudaTensor((1,), torch.int32),
            expert_offsets=_FakeCudaTensor((E + 1,), torch.int32),
            expert_counts=_FakeCudaTensor((E,), torch.int32),
            direct_lut=_FakeCudaTensor((16,), torch.uint8),
            rot_f16=_FakeCudaTensor((16,), torch.float16),
            rot_u16=_FakeCudaTensor((16,), torch.uint16),
            packed_rot=0,
            sign_patterns=_FakeCudaTensor((E,), torch.uint8),
            sign_table=_FakeCudaTensor((16,), torch.float16),
            gate_suh=_FakeCudaTensor((H,), torch.float16),
            down_svh=_FakeCudaTensor((H,), torch.float16),
        )
        erl.run_exl3_roofline_moe(
            a=_FakeCudaTensor((m_tokens, H), torch.bfloat16),
            topk_weights=_FakeCudaTensor((m_tokens, K), torch.float32),
            topk_ids=_FakeCudaTensor((m_tokens, K), torch.int32),
            output=_FakeCudaTensor((m_tokens, H), torch.bfloat16),
            launches=launches,
            buffers=buffers,
        )
        return hit

    assert "dec_fc1_fused" in _run_case(64, mode="mxfp8", dec_max=64, mxfp8_min=256)
    assert "pre_fc1" in _run_case(65, mode="mxfp8", dec_max=64, mxfp8_min=256)
    assert "pre_fc1" in _run_case(255, mode="mxfp8", dec_max=64, mxfp8_min=256)
    assert "mx_fc1" in _run_case(256, mode="mxfp8", dec_max=64, mxfp8_min=256)
    assert "mx_fc1" in _run_case(64, mode="MXFP8", dec_max=32, mxfp8_min=33, cap=64)
    assert "dec_fc1_fused" in _run_case(32, mode="mxfp8", dec_max=32, mxfp8_min=513)
    assert "pre_fc1" in _run_case(33, mode="mxfp8", dec_max=32, mxfp8_min=513)
    assert "pre_fc1" in _run_case(512, mode="mxfp8", dec_max=32, mxfp8_min=513)
    assert "mx_fc1" in _run_case(513, mode="mxfp8", dec_max=32, mxfp8_min=513)

    # Underallocated intermediate_u32 fails capacity verification immediately.
    under = _FakeCudaTensor((g_r07_lower[3] - 1,), torch.uint32)
    with pytest.raises(ValueError, match="intermediate_u32 capacity"):
        erl.verify_exl3_roofline_intermediate_capacity(
            erl.exl3_roofline_launch_spec(
                capacity_tokens=64,
                top_k=6,
                hidden_size=5120,
                intermediate_size=1152,
                num_experts=384,
                prefill_mode="MXFP8",
                decode_max_m=32,
                mxfp8_prefill_min_m=33,
            ),
            under,
        )


def test_exl3_hadamard_tuning_branch_and_numerical_policy_isolation(monkeypatch):
    aligned = _moe_query(num_tokens=1024, routed_rows=6144)
    misaligned = replace(aligned, intermediate_size=576)
    _validate_moe_query(aligned, SM120)
    _validate_moe_query(misaligned, SM120)

    assert not _uniform_trellis_w4a16_tunable(aligned)
    assert _exl3_roofline_hadamard_tunable(aligned)
    assert not _exl3_roofline_hadamard_tunable(misaligned)

    # W2A16 keeps mxfp8_prefill_min_m pinned at 513 (no duplicate race).
    w2a16_cfgs = list(MOE_TUNING.parameter_space(aligned, SM120).configurations())
    assert {(c["exl3_decode_max_m"], c["exl3_mxfp8_prefill_min_m"]) for c in w2a16_cfgs} == {
        (32, 513),
        (64, 513),
    }

    # MXFP8 under its distinct numerical policy exposes both crossover thresholds.
    mxfp8_q = replace(
        aligned,
        numerical_recipe="exl3_roofline_mxfp8",
        controls=FrozenMapping({"exl3_roofline": True, "exl3_prefill_mode": "mxfp8"}),
    )
    mxfp8_cfgs = list(MOE_TUNING.parameter_space(mxfp8_q, SM120).configurations())
    assert {(c["exl3_decode_max_m"], c["exl3_mxfp8_prefill_min_m"]) for c in mxfp8_cfgs} == {
        (32, 256),
        (32, 513),
        (64, 256),
        (64, 513),
    }

    # Conflicting numerical_recipe vs exl3_prefill_mode is rejected.
    with pytest.raises(ValueError, match="conflicts with numerical_recipe"):
        _validate_moe_query(
            replace(mxfp8_q, numerical_recipe="exl3_roofline_w2a16"), SM120
        )

    # Misaligned query rejects non-default roofline thresholds.
    bad_cfg = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        exl3_decode_max_m=64,
        exl3_mxfp8_prefill_min_m=256,
    )
    with pytest.raises(ValueError, match="eligible integer-bit"):
        validate_moe_decode_config(misaligned, bad_cfg, SM120)

    # Core workspace plan uses selected exl3_decode_max_m for route_block_size_m.
    wp = object.__new__(MoEWeightPreparationPlan)
    object.__setattr__(
        wp,
        "specs",
        (
            SimpleNamespace(
                source_format="exl3",
                quant_mode="w4a16",
                activation="situ",
                io_dtype="bfloat16",
                w13_layout="trellis_t256",
                swiglu_limit=None,
                swiglu_clamp_after_silu=False,
                swiglu_alpha=None,
                swiglu_beta=None,
                relu2_clamp_scale=None,
            ),
        ),
    )
    object.__setattr__(wp, "num_experts", 384)
    object.__setattr__(wp, "hidden_size", 5120)
    object.__setattr__(wp, "intermediate_size", 1152)
    object.__setattr__(wp, "transforms", frozenset())
    object.__setattr__(wp, "weight_layouts", frozenset({PreparedWeightLayout.TRELLIS_NATIVE}))
    object.__setattr__(wp, "scale_layouts", frozenset())
    object.__setattr__(wp, "storage_policy", WeightStoragePolicy.TRANSFER_SOURCE)
    object.__setattr__(wp, "trellis_bits", 2)
    object.__setattr__(wp, "trellis_tile_config", None)
    object.__setattr__(wp, "intermediate_hadamard", True)
    object.__setattr__(wp, "trellis_codebook", "lut_e4m3")
    object.__setattr__(wp, "trellis_rate_granularity", "uniform")
    object.__setattr__(wp, "trellis_pair_kinds", None)
    object.__setattr__(wp, "intermediate_hadamard_blocks", None)
    object.__setattr__(wp, "csf_inline_scales", False)
    caps_64 = TPMoEScratchCaps(
        max_tokens=64,
        num_topk=6,
        device=torch.device("cpu"),
        weight_plan=wp,
        quant_mode="w4a16",
        decode_config=bad_cfg,
        exl3_roofline=True,
        exl3_prefill_mode="mxfp8",
    )
    assert caps_64.exl3_decode_max_m == 64
    assert caps_64.exl3_mxfp8_prefill_min_m == 256
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    cp_32 = _plan_core_workspace(
        "w4a16", "w4a16", 384, 384, 5120, 1152, 6, torch.device("cuda", 0), torch.bfloat16,
        routed_rows=64 * 6, max_rows=64 * 6, activation="situ",
        source_format="exl3", w13_layout="w13",
        w4a16_weight_layout="trellis_t256", w4a16_scale_format="e4m3_k32",
        trellis_bits=2, trellis_codebook="lut_e4m3", intermediate_hadamard=True,
        exl3_roofline=True, exl3_prefill_mode="mxfp8",
        exl3_decode_max_m=32, exl3_mxfp8_prefill_min_m=513,
    )
    cp_64 = _plan_core_workspace(
        "w4a16", "w4a16", 384, 384, 5120, 1152, 6, torch.device("cuda", 0), torch.bfloat16,
        routed_rows=64 * 6, max_rows=64 * 6, activation="situ",
        source_format="exl3", w13_layout="w13",
        w4a16_weight_layout="trellis_t256", w4a16_scale_format="e4m3_k32",
        trellis_bits=2, trellis_codebook="lut_e4m3", intermediate_hadamard=True,
        exl3_roofline=True, exl3_prefill_mode="mxfp8",
        exl3_decode_max_m=64, exl3_mxfp8_prefill_min_m=256,
    )
    assert cp_32.route_block_size_m == 64
    assert cp_64.route_block_size_m == 8


def test_exl3_half_bit_2p5_mul1_is_tunable_and_rejects_intermediate_hadamard():
    base = MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="exl3",
        activation="situ",
        io_dtype="bfloat16",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        routed_rows=96,
        route_num_experts=384,
        route_logits_dtype="float32",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=None,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="trellis_t256",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        autotune_effort=AutotuneEffort.DEFAULT.value,
        trellis_bits=2.5,
        trellis_codebook="mul1",
        trellis_rate_granularity="uniform",
        intermediate_hadamard=False,
    )
    _validate_moe_query(base, SM121)
    assert _uniform_trellis_w4a16_tunable(base)

    bad_had = replace(base, intermediate_hadamard=True)
    with pytest.raises(ValueError, match="intermediate_hadamard"):
        _validate_moe_query(bad_had, SM121)
