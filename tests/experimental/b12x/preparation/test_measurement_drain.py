"""Drive the real measurement, gate and collective generators on a fake device."""

import gc
import weakref
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    CollectiveRequirement,
    PreparedCall,
    _measurement as m,
    capture_benchmark_call,
    types,
)
from .test_collective_buckets import coordinate, grid_declarations
from .test_defaults import contract
from .test_session import request, session


class Owner:
    pass


class Device:
    """One-shot failures: a retry would spuriously succeed. Never block pytest."""

    def __init__(self):
        self.log, self.refs, self.fail = [], [], {}
        self.held = False

    def record(self, step):
        self.log.append(step)
        if self.held and step in ("sync", "device", "free"):
            self.log.append("deadlock")
            raise AssertionError("wait before gate release")
        if step in self.fail:
            raise self.fail.pop(step)

    def track(self, obj):
        self.refs.append(weakref.ref(obj))
        return obj

    def call(self, state=None):
        return PreparedCall(
            run=lambda: self.record("run"),
            produce=lambda: self.record("produce"),
            validate=lambda: self.record("validate"),
            restore=lambda: self.record("restore"),
            close=lambda: self.record("dispose"),
            owners=(self.track(Owner()),),
        )

    def assert_terminal(self):
        assert types.cuda_work_quarantined()
        assert "deadlock" not in self.log
        assert not {"dispose", "restore", "reset", "free"}.intersection(self.log)
        before = self.log.copy()
        call = PreparedCall(run=lambda: self.record("unexpected"), produce=lambda: None)
        with pytest.raises(RuntimeError, match="quarantin"):
            call.invoke()
        with pytest.raises(RuntimeError, match="quarantin"):
            m.capture_benchmark_call(call)
        with pytest.raises(RuntimeError, match="quarantin"):
            m._prepare_race((call,), device_ordinal=0, cache_policy="warm")
        assert self.log == before
        gc.collect()
        assert self.refs and all(ref() is not None for ref in self.refs)


@pytest.fixture
def cuda(monkeypatch):
    # Reset process-terminal state only for isolated, entirely synthetic devices.
    monkeypatch.setattr(types, "_DRAIN_QUARANTINE", [])
    dev = Device()

    class Stream:
        cuda_stream = 10
        device = torch.device("cuda", 0)

        def synchronize(self):
            dev.record("sync")

        def wait_stream(self, other):
            dev.record("join")

    class Graph:
        def reset(self):
            dev.record("reset")

        def replay(self):
            dev.record("replay")

    class Event:
        def record(self, stream=None):
            dev.record("record")

        def elapsed_time(self, end):
            return 0.5

    class Flag:
        @property
        def value(self):
            raise AssertionError

        @value.setter
        def value(self, target):
            dev.record("release")
            dev.held = False

    def wait(*args):
        dev.held = True
        dev.record("hold")
        return (0,)

    def init(gate):
        dev.track(gate)
        gate.pointer = gate.device_pointer = 1
        gate.sequence, gate.streams, gate.flag = 0, {}, Flag()
        gate.driver = SimpleNamespace(
            CUresult=SimpleNamespace(CUDA_SUCCESS=0),
            CUstreamWaitValue_flags=SimpleNamespace(CU_STREAM_WAIT_VALUE_GEQ=0),
            cuStreamWaitValue32=wait,
            cuMemFreeHost=lambda pointer: (dev.record("free") or 0,),
        )

    current = Stream()
    monkeypatch.setattr(m._StreamGate, "__init__", init)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current.device.index)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: current)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: dev.track(Stream()))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: dev.track(Graph()))
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: dev.track(Event()))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(
        torch.cuda, "graph", lambda *a, **kw: nullcontext(dev.record("capture"))
    )
    yield dev
    if not gc.isenabled():
        gc.enable()


@pytest.mark.parametrize("fault", ("sync", "capture", "produce", "run"))
def test_capture_uncertain_drain_never_resets_or_restores(cuda, fault):
    cuda.fail[fault] = ValueError("primary")
    if fault in ("produce", "run"):
        cuda.fail["sync"] = RuntimeError("secondary")
    with pytest.raises(ValueError, match="primary") as exc:
        m.capture_benchmark_call(cuda.call())
    if fault in ("produce", "run"):
        assert "secondary" in str(exc.value.__notes__)
    del exc
    assert cuda.log.count("sync") == 1
    cuda.assert_terminal()


def test_warmup_callback_drains_before_cleanup_and_keeps_primary(cuda):
    cuda.fail.update(run=ValueError("primary"), restore=RuntimeError("secondary"))
    with pytest.raises(ValueError, match="primary") as exc:
        m.capture_benchmark_call(cuda.call())
    assert "secondary" in str(exc.value.__notes__)
    assert cuda.log[-4:] == ["sync", "reset", "restore", "dispose"]
    assert not types.cuda_work_quarantined()


@pytest.mark.parametrize("callback", (None, "produce", "evict"))
def test_prepare_direct_drain_retains_calls_and_eviction(cuda, callback):
    class Eviction:
        def __call__(self):
            cuda.record("evict")

    cuda.fail["sync"] = RuntimeError("drain")
    if callback:
        cuda.fail[callback] = ValueError("producer")
    with pytest.raises(ValueError if callback else RuntimeError) as exc:
        m._consume(
            m.prepare_race_steps(
                (cuda.call(),), device_ordinal=0, eviction=cuda.track(Eviction())
            )
        )
    if callback:
        assert "drain" in str(exc.value.__notes__)
    del exc
    cuda.assert_terminal()


@pytest.mark.parametrize("fault", ("hold", "run", "release", "sync"))
def test_local_gate_releases_even_on_wait_submission_failure(cuda, fault):
    race = m._prepare_race(
        (cuda.call(),), device_ordinal=0, samples=1, primed=True, cache_policy="warm"
    )
    cuda.log.clear()
    cuda.fail[fault] = ValueError("primary")
    if fault in ("hold", "run"):
        cuda.fail["sync"] = RuntimeError("secondary")
    with pytest.raises(ValueError, match="primary") as exc:
        m._measure_race(race, device_ordinal=0, rounds=1)
    if fault in ("hold", "run"):
        assert "secondary" in str(exc.value.__notes__)
    del exc
    race.close()
    race.close()
    assert cuda.log.count("sync") == int(fault != "release")
    assert cuda.log.index("hold") < cuda.log.index("release")
    assert race.timers[0].events and race.timers[0].call is not None
    del race
    cuda.assert_terminal()


def test_direct_gate_close_does_not_retry_an_uncertain_wait(cuda):
    gate = m._StreamGate()
    with gate.hold(torch.cuda.current_stream()):
        pass
    cuda.fail["sync"] = RuntimeError("drain")
    with pytest.raises(RuntimeError, match="drain"):
        gate.close()
    gate.close()
    del gate
    cuda.assert_terminal()


def collective(dev):
    return request(
        name="gated",
        tuning=replace(contract(), collective_signature=lambda query: query.rows),
        collective=CollectiveRequirement("group/gated", (0, 1)),
        benchmark=dev.call,
    )


@pytest.mark.parametrize("fault", (None, "restore", "dispose", "device"))
def test_bound_peer_cancel_requires_clean_cleanup(tmp_path, cuda, fault):
    engine = session(tmp_path, compile_workers=0)
    engine._synchronize = lambda: cuda.record("device")
    item = collective(cuda)
    failure = RuntimeError(f"failed {fault}")

    def cancel_peer(state):
        exchange = state.ready_collective_tuning
        if exchange is not None and exchange.step == "bound/0":
            cuda.record("bound")
            if fault:
                cuda.fail[fault] = failure
            peer = replace(
                exchange, payload=types.FrozenMapping({**exchange.payload, "cancel": True})
            )
            return exchange, peer
        return coordinate(state)

    if fault:
        with pytest.raises(RuntimeError) as caught:
            result = engine.prepare((item,), coordinator=cancel_peer)
            pytest.fail(f"selected {result.selections['gated'].source} after {failure}")
        assert caught.value is failure
        assert item.plan.prepared is None
    else:
        result = engine.prepare((item,), coordinator=cancel_peer)
        assert result.selections["gated"].source == "default"
        assert result.benchmarked_candidates == 0
    engine.close()
    if fault == "device":
        assert cuda.log == ["bound", "device"]
        cuda.assert_terminal()
    else:
        assert cuda.log[:4] == ["bound", "device", "restore", "dispose"]
        assert cuda.log.count("restore") == cuda.log.count("dispose") == 1
        assert not types.cuda_work_quarantined()


def test_collective_producer_error_precedes_cleanup_errors(tmp_path, cuda):
    engine = session(tmp_path, compile_workers=0)
    engine._synchronize = lambda: cuda.record("device")
    primary = ValueError("producer")
    cuda.fail.update(
        produce=primary, restore=RuntimeError("restore"), dispose=OSError("close")
    )
    with pytest.raises(ValueError) as caught:
        engine.prepare((collective(cuda),), coordinator=coordinate)
    assert caught.value is primary
    assert all(name in str(primary.__notes__) for name in ("restore", "close"))
    assert cuda.log[:4] == ["produce", "device", "restore", "dispose"]
    assert not types.cuda_work_quarantined()
    engine.close()


@pytest.mark.parametrize("fault", ("device", "validate", "run", "queued", "cancel"))
def test_real_collective_preserves_primary_and_keeps_live_owners(tmp_path, cuda, fault):
    engine = session(tmp_path, compile_workers=0, samples=1, rounds=1, cache_policy="warm")
    engine._synchronize = lambda: cuda.record("device")
    if fault in ("device", "run"):
        cuda.fail["device"] = RuntimeError("device drain")
    if fault in ("run", "validate"):
        cuda.fail[fault] = ValueError("primary")

    def coordinate_fault(state):
        exchange = state.ready_collective_tuning
        if exchange is not None:
            if fault == "validate" and exchange.step == "validated/0/0":
                cuda.fail["device"] = RuntimeError("device drain")
            if exchange.step.startswith("queued/"):
                assert cuda.held
                cuda.fail["sync"] = RuntimeError("queue drain")
                if fault == "cancel":
                    engine.cancel_tuning()
                    engine.close()
        return coordinate(state)

    primary = fault in ("validate", "run")
    with pytest.raises(ValueError if primary else RuntimeError) as exc:
        engine.prepare((collective(cuda),), coordinator=coordinate_fault)
    if primary:
        assert "primary" in str(exc.value) and "device drain" in str(exc.value.__notes__)
    else:
        assert "drain" in str(exc.value)
    del exc
    engine.close()
    if fault in ("queued", "cancel"):
        assert not cuda.held and gc.isenabled()
        assert cuda.log[-2:] == ["release", "sync"]
    else:
        assert cuda.log.count("device") == (2 if fault == "validate" else 1)
    with pytest.raises(RuntimeError, match="quarantin"):
        engine.begin(())
    del engine
    cuda.assert_terminal()


def test_reused_collective_failed_final_drain_preserves_validation(tmp_path, cuda):
    engine = session(tmp_path, compile_workers=0, samples=1, rounds=1, cache_policy="warm")
    engine._synchronize = lambda: cuda.record("device")

    def fail_reuse(state):
        exchange = state.ready_collective_tuning
        if exchange is not None and exchange.key == "group/17":
            if exchange.step.startswith("validated/"):
                cuda.fail["device"] = RuntimeError("reuse drain")
        return coordinate(state)

    with pytest.raises(ValueError, match="exact-query validation") as exc:
        engine.prepare(
            grid_declarations((17, 19), [], failing=17), coordinator=fail_reuse
        )
    assert "reuse drain" in str(exc.value.__notes__)
    assert types.cuda_work_quarantined()


@pytest.mark.parametrize("phase", ("align", "submit", "exchange", "release"))
def test_collective_sample_failure_never_discards_pending_timer(cuda, phase):
    def exchange(*args):
        yield
        cuda.record("exchange")

    race = m._prepare_race(
        (cuda.call(),), device_ordinal=0, samples=1, primed=True, cache_policy="warm"
    )
    cuda.log.clear()
    step = {"align": "produce", "submit": "run"}.get(phase, phase)
    cuda.fail[step] = ValueError("primary")
    cuda.fail["sync"] = RuntimeError("cannot drain")
    with pytest.raises(ValueError, match="primary") as exc:
        try:
            m._consume(
                m.measure_race_steps(race, device_ordinal=0, launch_exchange=exchange)
            )
        finally:
            race.close()
    if phase != "release":
        assert "cannot drain" in str(exc.value.__notes__)
    else:
        assert "sync" not in cuda.log
    del race, exc
    cuda.assert_terminal()


@pytest.mark.parametrize("phase", ("raised", "poisoned", "closed"))
def test_suspended_exchange_always_releases_before_wait(tmp_path, cuda, phase):
    engine = session(tmp_path, compile_workers=0, samples=1, rounds=1, cache_policy="warm")
    engine._synchronize = lambda: cuda.record("device")

    def interrupt(state):
        exchange = state.ready_collective_tuning
        if exchange is not None and exchange.step.startswith("queued/"):
            assert cuda.held
            cuda.log.clear()
            if phase == "poisoned":
                types.quarantine_cuda_work(Owner())  # Peer session already failed.
                engine.close()
            elif phase == "closed":
                engine.cancel_tuning()
                engine.close()
            else:
                cuda.fail["sync"] = RuntimeError("cleanup wait")
            raise KeyboardInterrupt("coordinator")
        return coordinate(state)

    with pytest.raises(KeyboardInterrupt, match="coordinator") as exc:
        engine.prepare((collective(cuda),), coordinator=interrupt)
    assert not cuda.held and gc.isenabled()
    assert cuda.log[0] == "release"
    if phase == "closed":
        assert cuda.log.index("sync") < cuda.log.index("device") < cuda.log.index("restore")
        assert cuda.log.count("dispose") == 1
        assert not types.cuda_work_quarantined()
    else:
        if phase == "raised":
            assert "cleanup wait" in str(exc.value.__notes__)
        else:
            assert cuda.log == ["release"]
        del exc, engine
        cuda.assert_terminal()


def test_coordinator_cannot_block_on_its_own_gate(tmp_path, cuda):
    engine = session(tmp_path, compile_workers=0, samples=1, rounds=1, cache_policy="warm")
    engine._synchronize = lambda: cuda.record("device")

    def wait_at_gate(state):
        if cuda.held:
            engine.synchronize()
        return coordinate(state)

    with pytest.raises(RuntimeError, match="gate"):
        engine.prepare((collective(cuda),), coordinator=wait_at_gate)
    assert not cuda.held and "deadlock" not in cuda.log
    assert not types.cuda_work_quarantined()
    engine.close()


@pytest.mark.parametrize("callback", ("queued", "producer"))
def test_queued_gate_rejects_same_device_peer_reentry(
    tmp_path, cuda, monkeypatch, callback
):
    engine = session(
        tmp_path,
        compile_workers=0,
        samples=1,
        rounds=1,
        cache_policy="warm",
        reclaim_programs=False,
    )
    peer, other = session(tmp_path), session(tmp_path)
    for owner, ordinal in ((engine, 0), (peer, 0), (other, 1)):
        owner.device = replace(owner.device, ordinal=ordinal)
    waits = []
    monkeypatch.setattr("b12x._lib.program_cache.stack_limit_bytes", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda n: waits.append((n, cuda.held)))

    pending = peer.begin(())

    def reenter():
        assert cuda.held
        other.synchronize()
        with pytest.raises(RuntimeError, match="gate"):
            peer.synchronize()
            pytest.fail(f"peer reached device wait while queued: {waits[-1]}")
        for action in (pending.advance, pending.close, peer.reclaim_programs, peer.close):
            with pytest.raises(RuntimeError, match="gate"):
                action()

    def produce():
        if callback == "producer" and cuda.held:
            reenter()

    def while_queued(state):
        exchange = state.ready_collective_tuning
        if callback == "queued" and exchange and exchange.step.startswith("queued/"):
            reenter()
        return coordinate(state)

    item = replace(
        collective(cuda),
        benchmark_call=lambda state: replace(cuda.call(state), produce=produce),
    )
    result = engine.prepare((item,), coordinator=while_queued)
    assert result.selections["gated"].source == "tuned"
    assert waits.count((1, True)) == cuda.log.count("hold") > 0
    assert (0, True) not in waits and not cuda.held
    pending.close()
    peer.synchronize()
    assert waits[-1] == (0, False) and not types.cuda_work_quarantined()
    engine.close()
    peer.close()
    other.close()


@pytest.mark.parametrize("callback", ("queued", "producer"))
def test_capture_reentry_rejects_before_stream_ordering(tmp_path, cuda, monkeypatch, callback):
    engine = session(tmp_path, compile_workers=0, samples=1, rounds=1, cache_policy="warm")
    engine.device = replace(engine.device, ordinal=0)
    engine._synchronize = lambda: cuda.record("device")
    monkeypatch.setattr("b12x._lib.program_cache.stack_limit_bytes", lambda: None)
    attempts = []
    call = cuda.call()

    def try_capture():
        before = cuda.log.copy(), len(cuda.refs)
        with pytest.raises(RuntimeError, match="gate"):
            capture_benchmark_call(call)
        assert (cuda.log, len(cuda.refs)) == before
        attempts.append(1)

    def produce():
        if callback == "producer" and cuda.held:
            try_capture()
            # An executing producer cannot unwind its own generator.
            with pytest.raises(RuntimeError, match="gate"):
                engine.close()

    def exchange(state):
        if callback == "queued" and cuda.held:
            try_capture()
        return coordinate(state)

    item = replace(
        collective(cuda),
        benchmark_call=lambda state: replace(cuda.call(state), produce=produce),
    )
    result = engine.prepare((item,), coordinator=exchange)
    assert result.selections["gated"].source == "tuned"
    assert len(attempts) == cuda.log.count("hold") > 0
    capture_benchmark_call(call).close()
    engine.close()
    assert not cuda.held and not types.cuda_work_quarantined()


@pytest.mark.parametrize("group", (False, True))
def test_timer_gate_covers_local_and_standalone_collective_calls(tmp_path, cuda, group):
    peer, other = session(tmp_path), session(tmp_path)
    peer.device = replace(peer.device, ordinal=0)
    other.device = replace(other.device, ordinal=1)
    peer._synchronize = lambda: cuda.record("device")
    other._synchronize = lambda: cuda.record("other")
    call = cuda.call()
    captured = capture_benchmark_call(call)

    def submit():
        assert cuda.held
        other.synchronize()
        before = list(cuda.log)
        for action in (
            peer.synchronize,
            peer.close,
            race.close,
            (race.collective_gate if group else race.gate).close,
            captured.close,
            lambda: capture_benchmark_call(call),
            lambda: m._prepare_race((call,), device_ordinal=0, cache_policy="warm"),
        ):
            with pytest.raises(RuntimeError, match="gate"):
                action()
        assert cuda.log == before and peer.state == "OPEN"

    def exchange(*args):
        assert cuda.held
        yield

    race = m._prepare_race(
        (replace(call, run=submit),), device_ordinal=0, samples=1, primed=True, cache_policy="warm"
    )
    cuda.log.clear()
    result = m._consume(m.measure_race_steps(
        race, device_ordinal=0, rounds=1, launch_exchange=exchange if group else None
    ))
    race.close()
    assert result == m.RaceMeasurements((500.0,), 0)
    assert cuda.log.count("other") == (2 if group else 1)
    assert cuda.log.count("sync") == 2
    assert not cuda.held and not types.cuda_work_quarantined()
    peer.synchronize()
    peer.close()
    other.close()
    captured.close()
    assert cuda.log[-3:] == ["device", "reset", "dispose"]


@pytest.mark.parametrize("ordinal", (0, None))
def test_standalone_collective_resume_rejects_before_producer_or_drain(cuda, ordinal):
    def queued(*_):
        assert cuda.held
        yield "queued"

    def resume_peer(*_):
        assert cuda.held
        before = len(cuda.log)
        with pytest.raises(RuntimeError, match="gate"):
            next(peer)
        assert not cuda.log[before:]
        assert cuda.held and not types.cuda_work_quarantined()
        yield

    def race():
        return m._prepare_race(
            (cuda.call(),), device_ordinal=ordinal, samples=1, primed=True, cache_policy="warm"
        )

    inner, outer = race(), race()
    peer = m.measure_race_steps(inner, device_ordinal=ordinal, rounds=2, launch_exchange=queued)
    assert next(peer) == "queued"
    assert next(peer) is None and not cuda.held  # Between repetitions, outside hold().
    result = m._consume(
        m.measure_race_steps(outer, device_ordinal=ordinal, rounds=1, launch_exchange=resume_peer)
    )
    assert result == m.RaceMeasurements((500.0,), 0)
    inner.close()
    outer.close()
    assert cuda.log.count("hold") == 2 and cuda.log.count("sync") == 6
    assert not cuda.held and not types.cuda_work_quarantined()


def test_resume_does_not_record_events_after_quarantine(cuda):
    steps = m.prepare_race_steps((cuda.call(),), device_ordinal=0, cache_policy="warm")
    next(steps)
    types.quarantine_cuda_work(Owner())
    with pytest.raises(RuntimeError, match="quarantin"):
        next(steps)
    assert "record" not in cuda.log
    del steps
    cuda.assert_terminal()


def test_partial_timer_setup_failure_keeps_recorded_event_owners(cuda):
    cuda.fail["record"] = RuntimeError("deferred event failure")
    with pytest.raises(RuntimeError, match="deferred event failure"):
        m._prepare_race((cuda.call(),), device_ordinal=0, primed=True, cache_policy="warm")
    cuda.assert_terminal()


@pytest.mark.parametrize("group", (False, True))
def test_successful_gated_measurements_keep_exact_sample_and_sync_counts(cuda, group):
    def exchange(*_):
        assert cuda.held
        yield

    call = m.capture_benchmark_call(cuda.call(), repetitions=2)
    race = m._prepare_race(
        (call,), device_ordinal=0, samples=2, primed=True, cache_policy="warm"
    )
    result = m._consume(
        m.measure_race_steps(
            race, device_ordinal=0, rounds=2, launch_exchange=exchange if group else None
        )
    )
    race.close()
    call.close()
    assert result == m.RaceMeasurements((500.0,), 0)
    assert cuda.log.count("sync") == (7 if group else 5)
    assert cuda.log.count("hold") == 4
    assert cuda.log.count("replay") == (8 if group else 4)
    assert cuda.log.count("run") == 4
    assert cuda.log[-2:] == ["reset", "dispose"]
    assert not cuda.held and "deadlock" not in cuda.log
    assert not types.cuda_work_quarantined()
