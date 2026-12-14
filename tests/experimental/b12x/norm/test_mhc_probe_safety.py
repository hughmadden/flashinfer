"""CPU-only failure injection. Never enter a live probe's opt-in test."""

import contextlib
import multiprocessing as mp
import os
import signal
from types import SimpleNamespace as NS

import pytest


def _synthetic_rank(rank, pids, fault, *, checkpoint):
    # Backstop for the synthetic stalled process if the watchdog itself regresses.
    signal.alarm(30)
    pids[rank] = os.getpid()
    checkpoint("started")
    if rank == 1:
        if fault == "missing":
            os._exit(0)
        if fault == "stalled":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.pause()
        if fault == "failed":
            raise ValueError("synthetic launch failure")
    checkpoint(("bind", 1 if rank == 1 and fault == "mismatch" else 0))


@pytest.mark.parametrize("fault", [None, "missing", "mismatch", "failed", "stalled"])
def test_supervisor_contains_all_ranks(fault):
    from ._mhc_probe_workers import supervise

    pids = mp.get_context("spawn").RawArray("i", 2)
    expected = contextlib.nullcontext()
    if fault:
        expected = pytest.raises(TimeoutError if fault == "stalled" else RuntimeError)
    with expected:
        supervise(_synthetic_rank, 2, (pids, fault), timeout_s=5)
    assert all(pids)
    for pid in pids:
        with pytest.raises(ChildProcessError):  # already reaped, not a zombie
            os.waitpid(pid, os.WNOHANG)


def test_optimized_spawn_cannot_enter_worker(monkeypatch):
    from ._mhc_probe_workers import supervise

    pids = mp.get_context("spawn").RawArray("i", 2)
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")  # only the spawned interpreter
    with pytest.raises(RuntimeError, match="exited 1"):
        supervise(_synthetic_rank, 2, (pids, None), timeout_s=5)
    assert not any(pids)


@pytest.mark.parametrize(
    "error", [TimeoutError("stalled"), RuntimeError("not reaped"), SystemExit(0)]
)
def test_live_failure_is_terminal_even_if_exit_is_caught(monkeypatch, error):
    from tests.experimental.b12x.norm import _mhc_probe_workers as workers
    from . import test_mhc_allreduce_post_y_norm as probe

    starts = []

    def supervise(*args):
        starts.append(args)
        raise error

    monkeypatch.setenv("PYTEST_XDIST_WORKER", "")
    monkeypatch.setattr(probe, "_live_blocked", False, raising=False)
    monkeypatch.setattr(probe, "_live_rank", None)
    monkeypatch.setattr(probe, "_sm120_required", lambda: None)
    monkeypatch.setattr(probe.torch.cuda, "get_device_capability", lambda i: (12, 0))
    monkeypatch.setattr(probe, "_free_port", lambda: 0)
    monkeypatch.setattr(workers, "supervise", supervise)
    monkeypatch.setattr(probe.torch.cuda, "device_count", lambda: 1)
    with pytest.raises(pytest.skip.Exception):  # eligibility skip is harmless
        probe._run_live_probe(5120, 4)
    monkeypatch.setattr(probe.torch.cuda, "device_count", lambda: 4)
    for bias in (None, 0):
        with pytest.raises(pytest.exit.Exception, match="quiescence") as stopped:
            probe._run_live_probe(5120, 4, mixed_bias=bias)
        assert stopped.value.returncode == 1
    assert len(starts) == 1


@pytest.fixture
def host(monkeypatch):
    import torch
    from b12x.comm.pcie import pcie_oneshot
    from . import test_mhc_allreduce_post_y_norm as probe

    events = []
    rig = NS(
        probe=probe, events=events, capability=(12, 0), sms=188, fault=None, world=4
    )
    stream = NS(synchronize=lambda: events.append("sync"))
    world = object()
    patch = monkeypatch.setattr
    patch(torch.cuda, "set_device", lambda rank: None)
    patch(torch.cuda, "current_device", lambda: 1)
    patch(torch.cuda, "device_count", lambda: rig.world)
    patch(torch.cuda, "get_device_capability", lambda device: rig.capability)
    patch(torch.cuda, "Stream", lambda **kw: stream)
    patch(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    patch(torch.cuda, "synchronize", lambda *a: events.append("sync"))

    def partition(device, *, stream):
        assert stream is rig.stream
        return 0 if rig.fault == "unsupported" else rig.sms

    rig.stream = stream
    patch(probe._split_lagged_mod, "_stream_green_ctx_sm_count", partition)
    patch(
        pcie_oneshot,
        "_transport_policy_contract",
        lambda **kw: (False, False, True, rig.fault != "no-lamport", True),
    )
    patch(probe.dist, "group", NS(WORLD=world))
    patch(probe.dist, "get_rank", lambda: 1)
    patch(probe.dist, "get_world_size", lambda: rig.world)
    patch(probe.dist, "init_process_group", lambda **kw: events.append("group"))
    patch(probe.dist, "destroy_process_group", lambda: events.append("destroy"))
    patch(probe.dist, "barrier", lambda **kw: pytest.fail("unexpected barrier"))
    patch(
        pcie_oneshot,
        "_broadcast_gather_object",
        lambda v, g: [(i, v[1]) for i in range(rig.world)],
    )

    def record(event):
        events.append(event)
        if rig.fault == event:
            raise RuntimeError(f"injected {event}")

    @contextlib.contextmanager
    def bind(**kw):
        record("bind")  # after catalog preparation, before capture yields
        yield object()
        record("unbind")

    def allocate(**kw):
        record("allocate")
        return NS(
            prepare_channels=lambda ids: record("catalog"),
            capture=bind,
            close=lambda: record("close"),
        )

    def exercise(channel_id, channel, device, tokens, hidden, cluster_size, *args, **kw):
        rig.request = (tokens, hidden, cluster_size)
        record("launch")
        record("compare")

    patch(probe.PCIeOneshotAllReducePool, "from_process_group", allocate)
    patch(probe, "_run_mhc_probe", exercise)
    rig.run = lambda tokens=4, **kw: probe._multi_gpu_worker(
        1, rig.world, 0, 5120, tokens, checkpoint=record, **kw
    )
    return rig


@pytest.mark.parametrize("world", [2, 4, 8])
def test_named_clamp_requires_tp4_but_standalone_does_not(host, monkeypatch, world):
    from tests.experimental.b12x.norm import _mhc_probe_workers as workers

    host.world = world
    probe = host.probe
    starts = []
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "")
    monkeypatch.setattr(probe, "_live_blocked", False)
    monkeypatch.setattr(probe, "_sm120_required", lambda: None)
    monkeypatch.setattr(probe, "_live_rank", None)
    monkeypatch.setattr(probe, "_free_port", lambda: 0)
    monkeypatch.setattr(workers, "supervise", lambda *args: starts.append(args))

    if world != 4:
        with pytest.raises(pytest.skip.Exception, match="world size"):
            probe._run_live_probe(5120, 48, cluster_size=4)
        with pytest.raises(RuntimeError, match="four visible ranks"):
            host.run(tokens=48, cluster_size=4)
        # Also reject a forged TP4 argument with a different visible count.
        with pytest.raises(RuntimeError, match="four visible ranks"):
            probe._multi_gpu_worker(1, 4, 0, 5120, 48, 4, checkpoint=host.events.append)
        assert not starts and not host.events

    for cluster in (None, 4) if world == 4 else (None,):
        probe._run_live_probe(5120, 48, cluster_size=cluster)
        assert starts.pop() == (None, world, (world, 0, 5120, 48, cluster, None, False))
        host.run(tokens=48, cluster_size=cluster)
        assert host.request == (48, 5120, cluster)
        assert host.events[-2:] == ["close", "destroy"]


@pytest.mark.parametrize("sms", [188, 48, 47])
def test_worker_preflights_clamped_grid_but_preserves_request(host, sms):
    host.sms = sms
    if sms < 48:
        with pytest.raises(RuntimeError, match="unsupported"):
            host.run(tokens=48, cluster_size=4)
        assert not host.events
    else:
        host.run(tokens=48, cluster_size=4)
        assert host.request == (48, 5120, 4)


@pytest.mark.parametrize("capability", [(8, 9), (12, 1), (13, 0)])
def test_non_sm120_rank_rejected_before_allocation(host, capability):
    host.capability = capability
    with pytest.raises(RuntimeError, match="SM120"):
        host.run()
    assert not host.events


@pytest.mark.parametrize("fault", ["unsupported", "invalid-bias", "no-lamport"])
def test_bad_configuration_cannot_allocate(host, fault):
    host.fault = fault
    with pytest.raises((RuntimeError, ValueError)):
        host.run(mixed_bias=2 if fault == "invalid-bias" else None)
    assert not host.events


@pytest.mark.parametrize(
    "fault", ["bind", "bound", "launch", "compare", "drained", "unbind", "unbound"]
)
def test_uncertain_peer_never_enters_close_or_retries(host, fault):
    host.fault = fault
    with pytest.raises(RuntimeError, match=f"injected {fault}"):
        host.run()
    assert host.events.count(fault) == 1
    assert not {"close", "destroy"}.intersection(host.events)
    if fault in ("bind", "bound"):
        assert "launch" not in host.events


def test_close_requires_positive_drain(host):
    host.run()
    assert host.events.index("catalog") < host.events.index("bind")
    assert host.events.index("bound") < host.events.index("launch")
    assert host.events.index("compare") < host.events.index("drained")
    assert host.events.index("drained") < host.events.index("unbind")
    assert host.events[-2:] == ["close", "destroy"]


def test_mhc_scale_oracle_at_zero_and_exponent_boundaries():
    import torch
    from . import test_mhc_allreduce_post_y_norm as probe

    y = torch.zeros(1, 6, 32, dtype=torch.bfloat16)
    y[0, :, 31] = torch.tensor([0, -224, 225, 446, 448, -450])
    assert probe._probe_scale_bytes(y.flatten(1)).tolist() == [
        [127, 126, 127, 127, 127, 128]
    ]


def test_tp4_fold_detects_duplicate_sources():
    import torch
    from . import test_mhc_allreduce_post_y_norm as probe

    inputs = torch.zeros(4, 8, dtype=torch.bfloat16)
    for step in range(14):  # includes all warm and replay offsets
        for rank in range(4):
            probe._probe_input(inputs[rank : rank + 1], rank, step)
        values = inputs[:, 2]
        correct = values.sum()
        duplicate = values[[0, 0, 3, 3]].sum()
        assert correct != duplicate
        probe._check_tp4_sum(correct, step)
        probe._check_tp4_sum(0.5 - correct, step, staged=True)
        with pytest.raises(AssertionError):
            probe._check_tp4_sum(duplicate, step)
        with pytest.raises(AssertionError):
            probe._check_tp4_sum(0.5 - duplicate, step, staged=True)


@pytest.mark.parametrize("staged", [False, True])
def test_tp4_single_stale_contribution_changes_every_fold(staged):
    import torch
    from . import test_mhc_allreduce_post_y_norm as probe

    # Replay s uses code s for plain and -(s+1)'s signature for staged.
    # Include every earlier rank/step, notably both 2- and 4-step same-slot
    # substitutions in the six-step burst (three producers per replay).
    history = []
    for replay in range(10):
        code = replay + int(staged)
        terms = torch.tensor(
            [probe._rank_signature(rank, code) for rank in range(4)],
            dtype=torch.bfloat16,
        )
        if staged:
            terms.neg_()
        residual = 0.5 if staged else 0
        correct = terms.float().sum() + residual
        assert correct == correct.bfloat16()
        probe._check_tp4_sum(correct.bfloat16(), code, staged=staged)
        for prior in history:
            # Every row removes one current contribution; every column
            # replaces it with a single stale one. Round before comparison.
            wrong = (correct - terms[:, None].float() + prior.float()).bfloat16()
            assert (wrong != correct).all()
            with pytest.raises(AssertionError):
                probe._check_tp4_sum(wrong, code, staged=staged)
        history.append(terms)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("steps", [(0,), (1,), (2,), (3,), range(4, 10)])
def test_rotating_delay_follows_vote_without_burst_allocations(
    monkeypatch, rank, steps
):
    import torch
    from . import test_mhc_allreduce_post_y_norm as probe

    events = []
    x = torch.zeros(1, 8, dtype=torch.bfloat16)
    allocate = torch.empty_like

    def record(t):
        events.append("allocate")
        return allocate(t)

    monkeypatch.setattr(torch, "empty_like", record)
    monkeypatch.setattr(torch.cuda, "_sleep", lambda cycles: events.append(cycles))
    probe._queue_probe(
        NS(replay=lambda: events.append("replay")),
        steps,
        x,
        rank,
        (torch.zeros_like(x),),
        checkpoint=events.append,
        prepare=lambda step: events.append(("prepare", step)),
        skew=True,
    )
    expected = ["allocate"] * len(steps)
    for step in steps:
        expected.append(("prepare", step))
        if step == steps[0]:
            expected.append(("replay", tuple(steps)))
        if rank == step % 4:
            expected.append(1_000_000)
        expected.append("replay")
    assert events == expected


@pytest.mark.parametrize("skew", [False, True])
def test_one_rank_record_allocation_failure_vetoes_peer(monkeypatch, skew):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, BrokenBarrierError

    import torch
    from . import test_mhc_allreduce_post_y_norm as probe

    ballot = Barrier(2, timeout=5)
    outputs = [torch.zeros(1, 8) for _ in range(2)]
    replays = []
    allocate = torch.empty_like
    fail_record = iter((False, True))  # fail on the final save, not the first

    def fail_one(t):
        if t is outputs[1] and next(fail_record):
            raise MemoryError("checkpoint storage")
        return allocate(t)

    def enqueue(rank):
        try:
            probe._queue_probe(
                NS(replay=lambda: replays.append(rank)),
                range(2),
                torch.zeros(1, 8),
                rank,
                (outputs[rank],),
                checkpoint=lambda phase: ballot.wait(),
                skew=skew,
            )
        except MemoryError:
            ballot.abort()
            raise

    delays = []
    monkeypatch.setattr(torch.cuda, "_sleep", delays.append)
    monkeypatch.setattr(torch, "empty_like", fail_one)
    with ThreadPoolExecutor(max_workers=2) as pool:
        peer, failing = [pool.submit(enqueue, rank) for rank in range(2)]
        with pytest.raises(MemoryError, match="checkpoint storage"):
            failing.result()
        with pytest.raises(BrokenBarrierError):
            peer.result()
    assert not delays and not replays


@pytest.mark.parametrize("omitted", [None, "out", "y", "values", "scales"])
def test_queued_steps_detect_omitted_tail_store(omitted):
    import torch
    from . import test_mhc_allreduce_post_y_norm as probe

    x = torch.zeros(2, 64, dtype=torch.bfloat16)
    outputs = {
        "out": torch.zeros(2, 4, 64, dtype=x.dtype),
        "y": torch.zeros_like(x),
        "values": torch.zeros_like(x, dtype=torch.uint8),
        "scales": torch.zeros(2, 2, dtype=torch.uint8),
    }
    expected = []
    inputs = []

    def replay():
        inputs.append(x.clone())
        reference = (
            x[:, None].expand(-1, 4, -1),
            x,
            x.byte(),
            probe._probe_scale_bytes(x),
        )
        expected.append(tuple(t.clone() for t in reference))
        for (name, dst), src in zip(outputs.items(), reference, strict=True):
            end = -1 if name == omitted and len(inputs) == 3 else None
            dst[..., :end].copy_(src[..., :end])

    steps = range(4, 10)
    votes = []
    records = probe._queue_probe(
        NS(replay=replay), steps, x, 1, tuple(outputs.values()), checkpoint=votes.append
    )
    assert votes == [("replay", tuple(steps))]
    assert len(inputs) == len(steps) == len(records)
    for a, b in zip(inputs, inputs[1:]):
        assert (a != b).view(2, -1, 8).any(-1).all()
    for step, actual, ref in zip(steps, records, expected, strict=True):
        error = (
            pytest.raises(AssertionError, match=omitted)
            if omitted and step == 6
            else contextlib.nullcontext()
        )
        with error:
            probe._check_probe_outputs(step, actual, ref)


@pytest.mark.parametrize("world", [0, 1, 2, 4, 8])
def test_requested_positive_requires_exact_tp4(host, monkeypatch, world):
    from tests.experimental.b12x.norm import _mhc_probe_workers as workers

    p = host.probe
    host.world = world
    case = p._Positive("zero-alloc")
    starts = []
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(p, "_live_blocked", False)
    monkeypatch.setattr(p, "_free_port", lambda: 0)
    monkeypatch.setattr(p.torch.cuda, "is_available", lambda: world > 0)
    monkeypatch.setattr(p.torch.cuda, "get_device_capability", lambda *_: (12, 0))
    monkeypatch.setattr(workers, "supervise", lambda *args: starts.append(args))
    if world != 4:
        with pytest.raises(pytest.fail.Exception, match="cohort unavailable"):
            p._run_required_probe(5120, 1, case=case)
        with pytest.raises(RuntimeError, match="invalid mHC cohort"):
            p._multi_gpu_worker(1, 4, 0, 5120, 1, case=case, checkpoint=starts.append)
        assert not starts
    else:
        p._run_required_probe(5120, 1, case=case)
        args = (4, 0, 5120, 1, None, None, False, False, case)
        assert starts == [(p._live_rank, 4, args)]


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "counter",
        "allocation",
        "first",
        "second",
        "epoch",
        "arrival",
        "slot0",
        "slot1",
        "alias",
    ],
)
def test_positive_replay_witnesses(monkeypatch, fault):
    """CPU-only replay accounting and fault injection. No admission or launch."""
    import ctypes
    import torch
    from b12x.comm.pcie._oneshot_cute import _GRAPH_EPOCH_OFFSET
    from . import test_mhc_allreduce_post_y_norm as p

    events, records, payloads = [], [], []
    rank, device = 2, torch.device("cpu")
    case = p._Positive("zero-alloc")
    initial = [
        p._positive_data(case, 1, 5120, torch.bfloat16, device, -1, i)
        for i in range(2)
    ]
    buffers = [p._positive_buffers(rank, data, True) for data in initial]
    words = (ctypes.c_uint32 * 6)()
    slots = torch.zeros((2, 80), dtype=torch.uint8)
    ptrs = [[0, 0, row.data_ptr(), 0] for row in slots]
    state = NS(
        plain_payload_ready_region_packs=1, eager_buffer_bytes=16, eager_ptrs=ptrs
    )
    channel = NS(
        rank=rank,
        world_size=4,
        device=device,
        _ptr=0,
        _ext=NS(_state=lambda _: state),
        signal_ptrs=[ctypes.addressof(words) - _GRAPH_EPOCH_OFFSET] * 4,
        _owned_buffers=[NS(local_ptr=slots.data_ptr(), nbytes=slots.nbytes)],
        _ipc=NS(cudaMemcpyAsync=lambda dst, src, n, _: ctypes.memmove(dst, src, n)),
    )
    stream = NS(cuda_stream=0, synchronize=lambda: None)
    counter, step = 17, -2

    def stats(dev):
        nonlocal counter
        events.append("count")
        if events.count("count") == 2 and fault != "counter":
            counter += 1  # calibration allocation
        return {"allocation.all.allocated": counter}

    def reference(reduced, r, pp, pc, inc, weight, out, y, values, scales):
        out.copy_(reduced[:, None])
        y.copy_(reduced)
        scales.copy_(p._probe_scale_bytes(y))
        values.copy_(y.byte())
        records.append((out, y, values, scales))

    def replay():
        nonlocal step, counter
        step += 1
        assert events[-1] == ("replay", step, step >= 0)
        for i, (inputs, actual) in enumerate(buffers):
            payloads.append(inputs[0].clone())
            for dst, src in zip(actual, records.pop(0), strict=True):
                assert torch.all(dst.view(torch.uint8) == 0xFF)
                dst.copy_(src)
            words[4] += 1
            if step == 7 and fault == ("first", "second")[i]:
                actual[i].view(torch.int16)[..., -1] ^= 1
        if step == 7:
            if fault == "allocation":
                counter += 1
            elif fault in ("epoch", "arrival"):
                words[4 if fault == "epoch" else 5] += 1
            elif fault in ("slot0", "slot1"):
                slots[int(fault[-1]), -1] = 1
            elif fault == "alias":
                ptrs[1] = ptrs[0]

    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "memory_stats", stats)
    error = pytest.raises(AssertionError) if fault else contextlib.nullcontext()
    with error:
        p._check_positive_replays(
            NS(replay=replay),
            channel,
            stream,
            case,
            initial,
            buffers,
            reference,
            events.append,
        )
    if fault:
        assert step == (-2 if fault == "counter" else 7)
        assert not any(e[0] == "positive drained" for e in events)
    else:
        unique = {x.view(torch.uint8).numpy().tobytes() for x in payloads}
        assert len(payloads) == len(unique) == 52
        assert events.count("count") == 52  # calibration + 25 before/after pairs
        assert len({e[-1] for e in events if e[0] == "all-rank output"}) == 26
        assert events[-1] == ("positive drained", (0, 0, 52))
