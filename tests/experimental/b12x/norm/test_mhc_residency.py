"""CPU contracts for the fused Lamport consumer and installed mHC admission."""

import contextlib
import inspect
from types import SimpleNamespace as NS

import cuda.bindings.driver as cuda
import pytest
import torch

from b12x._lib import compile_plan as plan
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.comm.pcie import pcie_oneshot
from b12x.comm.pcie._cute_intrinsics import canonical_bf16x2
from b12x.norm.mhc import _split_lagged as mhc


_PHASES = ((False, 0), (True, 0), (True, 1))


@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("rsag", [False, True])
def test_wire_zero_is_decoded_after_last_exchange(rsag, add):
    # Exercise the DSL's own integer primitive on CPU, including signed zero
    # in either half, exact cancellation and nonzero neighbours.
    row = inspect.getsource(mhc.ClusterMhcAllReducePostYNorm._run_row)
    assert row.count("canonical_bf16x2(") == 1
    assert row.rindex("st_relaxed_sys_global_v4_u32(") < row.index(
        "canonical_bf16x2(xw[wd])"
    ) < row.index("p0 * xv_lo")
    assert "xv_lo = u32_as_f32(reduced << Uint32(16))" in row
    assert "xv_hi = u32_as_f32(reduced & Uint32(0xFFFF0000))" in row
    x = torch.tensor(
        [[0.0, -0.0, a, 1.0, -1.0, -0.0] for a in (2, -2, 1, -1)],
        dtype=torch.bfloat16,
    )
    if add:
        x = x + torch.tensor([0.0, -0.0, 0.0, 1.0, 0.0, -0.0], dtype=x.dtype)
    wire = torch.where(x == 0, -0.0, x).float()
    reduced = (((wire[0] + wire[1]) + wire[2]) + wire[3]).bfloat16()
    if rsag:
        reduced = torch.where(reduced == 0, -0.0, reduced)
    assert torch.signbit(reduced[0])
    if rsag:
        assert torch.signbit(reduced[2])
    words = [int(canonical_bf16x2(int(w))) for w in reduced.view(torch.uint32)]
    got = torch.tensor(words, dtype=torch.uint32).view(torch.bfloat16)
    expected = torch.tensor([0, 0, 0, 8 if add else 4, -4, 0], dtype=torch.bfloat16)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))

    def downstream(value):
        # CPU sensitivity witness, not an emulation of GPU rsqrt or warp sums.
        # Positive weights and -0 residuals propagate any unconsumed sentinel.
        mixed = value.float().repeat(6)[:32].expand(4, 32)
        for _ in range(4):
            mixed = mixed + torch.full_like(mixed, -0.0)
        residual = mixed.bfloat16()
        a, b, c, d = residual.float() * 0.25
        y = (a + b + c + d).bfloat16().float()
        y = (y * torch.rsqrt(y.square().mean() + 1e-20)).bfloat16()
        scale = torch.log2(y.float().abs().amax() / 448).ceil()
        data = (y.float() / torch.exp2(scale)).to(torch.float8_e4m3fn)
        return tuple(t.view(torch.uint8) for t in (residual, y, data)) + (
            (scale + 127).byte(),
        )

    for actual, ref in zip(downstream(got), downstream(expected)):
        assert torch.equal(actual, ref)
    for bad, ref in zip(downstream(reduced)[:3], downstream(expected)[:3]):
        assert not torch.equal(bad, ref)


def _args(m):
    def tensor(*shape):
        return NS(shape=shape, device=torch.device("cuda:0"), data_ptr=lambda: 16)

    return (
        tensor(m, 5120), tensor(m, 4, 5120), tensor(m, 4), tensor(m, 4, 4),
        tensor(m, 4), tensor(5120), tensor(m, 4, 5120), tensor(m, 5120),
    )


@pytest.fixture
def rig(monkeypatch):
    """Use real compiler carriers and launch structs; mock CUDA and group I/O."""
    ok = cuda.CUresult.CUDA_SUCCESS
    state = NS(
        rank=0, world_size=4, eager_tables=(16, 48), signal_table_address=64,
        eager_buffer_bytes=5120 * 512, plain_payload_ready_region_packs=1638400,
        eager_slot=0, device_slot_selection=False, slot_bias=0,
    )
    channel = NS(
        device=torch.device("cuda:0"), rank=0, world_size=4,
        exchange_group=object(), _ext=NS(_state=lambda _: state), _ptr=1,
        _closed=False, _sentinel_supported=True, max_size=state.eager_buffer_bytes,
    )
    r = NS(
        state=state, channel=channel, stream=41, sid=77, sms=188, ctx=19,
        active=20, blocks=1, potential=4, capturing=False, observed=[],
        launches=[], resolved=[], peers=None, installed=[], agreements=[], loads=[],
    )

    def compile_one(kernel, *args, **kwargs):
        key = (kernel.cluster_size, kernel.transport, kernel.device_slot_selection,
               kernel.slot_bias)
        program = plan.ProgramKey("cute", repr(key), "mhc")
        if plan.planning():
            plan.record_program(program)
            return plan.DeferredCuTeKernel(program, key)
        lib = 10 + len(r.installed)
        # Installed CuTe 4.8.1 exposes a lazy single-library property for
        # JIT and JITLink. Exercise bytes and str kernel names.
        module = NS(cuda_library=[lib], is_unloaded=lambda: False)
        exe = NS(
            library=lib, kernel_info={b"mhc" if lib % 2 else "mhc": {}}, key=key,
            jit_module=module, _default_executor=None,
            generate_execution_args=lambda *a: (a, None), run_compiled_program=None,
            to=lambda device: NS(jit_module=module, run_compiled_program=lambda a: None),
        )
        raw = plan.tag_compiled(exe, program)
        r.installed.append(raw)
        return raw

    def active(func, cfg):
        assert cfg.blockDimY == cfg.blockDimZ == cfg.gridDimZ == 1
        attrs = {a.id: a.value for a in cfg.attrs}
        ids = cuda.CUlaunchAttributeID
        dim = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
        assert (dim.x, dim.y, dim.z) == (cfg.gridDimX, 1, 1)
        pdl = attrs.get(ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
        assert pdl is not None and pdl.programmaticStreamSerializationAllowed == 1
        r.observed.append(
            (int(func), cfg.gridDimX, cfg.gridDimY, cfg.blockDimX,
             cfg.sharedMemBytes, int(cfg.hStream))
        )
        return ok, r.active

    def blocks(func, threads, smem):
        r.observed.append((int(func), threads, smem))
        return ok, r.blocks

    def resolve(lib, name):
        r.resolved.append((int(lib), name))
        return ok, int(lib) + 100

    def gather(value, group):
        assert group is channel.exchange_group
        r.agreements.append(value)
        replies = [(rank, value[1]) for rank in range(4)]
        return r.peers(replies) if r.peers else replies

    patch = monkeypatch.setattr
    patch(torch.cuda, "device", lambda _: contextlib.nullcontext())
    patch(torch.cuda, "get_device_capability", lambda _: (12, 0))
    patch(torch.cuda, "current_device", lambda: 0)
    patch(torch.cuda, "is_current_stream_capturing", lambda: r.capturing)
    patch(mhc, "_device_sm_count", lambda _: 188)
    patch(mhc, "_stream_green_ctx_sm_count", lambda *a, **kw: r.sms)
    patch(mhc, "current_cuda_stream", lambda: cuda.CUstream(r.stream))
    patch(mhc, "b12x_compile", compile_one)
    patch(mhc, "run_compiled", lambda raw, args: r.launches.append((raw, args)))
    patch(cuda, "cuCtxGetCurrent", lambda: (ok, 19))
    patch(cuda, "cuCtxGetDevice", lambda: (ok, 0))
    patch(cuda, "cuStreamGetCtx", lambda st: (ok, r.ctx))
    patch(cuda, "cuStreamGetId", lambda st: (ok, r.sid))
    patch(cuda, "cuStreamGetDevResource", lambda st, kind: (ok, NS(sm=NS(smCount=r.sms))))
    patch(cuda, "cuLibraryGetKernel", resolve)
    patch(cuda, "cuKernelGetFunction", lambda k: (ok, int(k) + 100))
    patch(cuda, "cuFuncGetName", lambda f: (ok, b"mhc"))
    patch(cuda, "cuFuncLoad", lambda f: (r.loads.append(int(f)) or ok,))
    loaded = cuda.CUfunctionLoadingState.CU_FUNCTION_LOADING_STATE_LOADED
    patch(cuda, "cuFuncIsLoaded", lambda f: (ok, loaded))
    patch(cuda, "cuOccupancyMaxActiveBlocksPerMultiprocessor", blocks)
    patch(cuda, "cuOccupancyMaxPotentialClusterSize", lambda f, cfg: (ok, r.potential))
    patch(cuda, "cuOccupancyMaxActiveClusters", active)
    patch(pcie_oneshot, "_broadcast_gather_object", gather)
    factory = mhc.compile_cluster_allreduce_post_y_norm
    factory.cache_clear()
    def runners(rank=0):
        return {
            phase: factory(
                0, 5120, 4, rank, 1e-20, torch.bfloat16,
                device_slot_selection=phase[0], slot_bias=phase[1],
            )
            for phase in _PHASES
        }

    r.runners = runners
    try:
        yield r
    finally:
        factory.cache_clear()


def test_channel_requires_prior_group_admission(rig):
    with pytest.raises(RuntimeError, match="admission"):
        mhc.oneshot_channel_sentinel_params(rig.channel)
    assert rig.state.eager_slot == 0


def test_raw_runner_cannot_launch_without_group_admission(rig):
    runners = rig.runners()
    with pytest.raises(RuntimeError, match="admission"):
        runners[_PHASES[0]](16, 64, *_args(8), shard_packs=640 * 8)
    assert not rig.launches


@pytest.mark.parametrize("m", [1, 2, 4, 5, 8, 128, 129, 256])
def test_only_installed_variants_for_exact_grid_and_stream(rig, m):
    r = rig
    runners = r.runners()
    assert not r.resolved and not r.observed
    ready = mhc.prepare_cluster_allreduce_post_y_norm(r.channel, runners, tokens=m)
    assert r.agreements and len(r.resolved) == len(r.observed) == 3
    assert all(name == b"mhc" for _, name in r.resolved)
    for (lib, _), probe in zip(r.resolved, r.observed):
        geometry = (4, m, 160, 132, 41) if m <= 4 else (640, 132)
        assert probe == (lib + 200, *geometry)
    assert not r.launches and r.state.eager_slot == 0
    runners.clear()  # Preparation must own all branches, not alias a mutable catalog.
    with kernel_resolution_guard():
        ready(*_args(m))
        assert r.state.eager_slot == 1
        r.capturing = True
        ready(*_args(m))
        ready(*_args(m))
    assert [raw.key[-2:] for raw, args in r.launches] == [_PHASES[i] for i in (0, 2, 2)]
    assert all(int(args[-1]) == 41 for raw, args in r.launches)
    assert len(r.resolved) == len(r.observed) == 3
    assert r.loads == [query[0] for query in r.observed]


@pytest.mark.parametrize(
    "case",
    [
        "missing", "duplicate", "absent", "ambiguous", "bad-ctx", "zero",
        "insufficient", "small-cluster", "zero-blocks", "small-stream", "peer",
        "short-group", "stale", "switched", "wrong-m", "recycled", "wrong-name",
        "driver", "load", "unloaded", "table", "unmatched-rank", "unmatched-shape",
        "executor", "sm89", "small-c1-stream", "other-device",
    ],
)
def test_reject_before_slot_or_launch(rig, case, monkeypatch):
    r = rig
    runners = r.runners()
    if case == "missing":
        runners.pop(_PHASES[2])
    elif case == "duplicate":
        runners[_PHASES[2]] = runners[_PHASES[1]]
    elif case in ("absent", "ambiguous"):
        for raw in r.installed:
            if raw.key[-2:] == _PHASES[2]:
                raw._executable.kernel_info = {} if case == "absent" else {"a": {}, "b": {}}
    elif case == "bad-ctx":
        r.ctx = 20
    elif case in ("zero", "insufficient"):
        r.active = 0 if case == "zero" else 3
    elif case == "small-cluster":
        r.potential = 2
    elif case == "zero-blocks":
        r.blocks = 0
    elif case == "small-stream":
        r.sms = 15
    elif case == "small-c1-stream":
        r.sms = 120
    elif case == "peer":
        r.peers = lambda v: v[:3] + [(3, None)]
    elif case == "short-group":
        r.peers = lambda v: v[:3]
    elif case == "unmatched-rank":
        r.peers = lambda v: [v[1], v[0], *v[2:]]
    elif case == "unmatched-shape":
        r.peers = lambda v: v[:3] + [(3, (v[3][1][0], 8, *v[3][1][2:]))]
    elif case == "wrong-name":
        monkeypatch.setattr(
            cuda, "cuFuncGetName", lambda f: (cuda.CUresult.CUDA_SUCCESS, b"other")
        )
    elif case == "driver":
        monkeypatch.setattr(
            cuda, "cuStreamGetDevResource",
            lambda *a: (cuda.CUresult.CUDA_ERROR_INVALID_VALUE, None),
        )
    elif case == "load":
        monkeypatch.setattr(
            cuda, "cuFuncLoad", lambda f: (cuda.CUresult.CUDA_ERROR_INVALID_VALUE,)
        )
    elif case == "sm89":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    m = {"zero-blocks": 8, "small-c1-stream": 128}.get(case, 4)
    if case in (
        "stale", "switched", "wrong-m", "recycled", "executor", "unloaded",
        "table", "other-device",
    ):
        ready = mhc.prepare_cluster_allreduce_post_y_norm(r.channel, runners, tokens=m)
        args = _args(m + (case == "wrong-m"))
        if case == "stale":
            r.sms = 12
        if case == "switched":
            r.stream = 42
        if case == "recycled":
            r.sid += 1
        if case == "executor":
            for raw in r.installed:
                raw._b12x_cached_default_executor = None
        if case == "unloaded":
            for raw in r.installed:
                raw._executable.jit_module.is_unloaded = lambda: True
        if case == "table":
            r.state.eager_tables = (80, 112)
        if case == "other-device":
            args[0].device = torch.device("cuda:1")
        with pytest.raises((RuntimeError, ValueError)):
            ready(*args)
    else:
        with pytest.raises((RuntimeError, ValueError)):
            mhc.prepare_cluster_allreduce_post_y_norm(r.channel, runners, tokens=m, available_sms=188)
    assert r.agreements and not r.launches
    assert (r.state.eager_slot, r.state.device_slot_selection) == (0, False)


@pytest.mark.parametrize("bad_rank", [None, 2])
def test_collective_decision_precedes_every_slot(rig, monkeypatch, bad_rank):
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy
    from threading import Barrier

    rendezvous = Barrier(4, timeout=10)
    statuses = [None] * 4
    catalogs = [rig.runners(rank) for rank in range(4)]
    if bad_rank is not None:
        # Reject only the last bias on one rank, after its other variants pass.
        catalog = catalogs[bad_rank]
        for raw in catalog[True, 1].__b12x_dependencies__:
            raw._executable.kernel_info = {}

    def gather(status, group):
        statuses[status[0]] = status
        rendezvous.wait()
        return statuses.copy()

    def prepare(rank):
        state = copy(rig.state)
        channel = copy(rig.channel)
        state.rank = channel.rank = rank
        channel._ext = NS(_state=lambda _: state)
        if bad_rank is None:
            ready = mhc.prepare_cluster_allreduce_post_y_norm(
                channel, catalogs[rank], tokens=4
            )
            assert callable(ready)
        else:
            with pytest.raises(RuntimeError, match="group admission failed"):
                mhc.prepare_cluster_allreduce_post_y_norm(channel, catalogs[rank], tokens=4)
        assert not state.eager_slot and not state.device_slot_selection

    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", gather)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare, range(4)))
    assert all((contract is None) == (rank == bad_rank) for rank, contract in statuses)
    assert not rig.launches


def test_no_deferred_or_capture_time_resolution(rig):
    r = rig
    with plan.plan_compilations():
        planned = r.runners()
    with pytest.raises(RuntimeError):
        mhc.prepare_cluster_allreduce_post_y_norm(r.channel, planned, tokens=4)
    assert all(raw._resolved is None for f in planned.values() for raw in f.__b12x_dependencies__)
    runners = r.runners()
    with kernel_resolution_guard(), pytest.raises(RuntimeError):
        mhc.prepare_cluster_allreduce_post_y_norm(r.channel, runners, tokens=4)
    r.capturing = True
    with pytest.raises(RuntimeError):
        mhc.prepare_cluster_allreduce_post_y_norm(r.channel, runners, tokens=4)
    assert not r.resolved and not r.observed and not r.launches
