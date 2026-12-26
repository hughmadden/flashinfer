"""Device completion is a prerequisite for disposing preparation owners."""

import gc
import weakref
from dataclasses import replace

import pytest

from b12x.preparation import PreparedCall, require_prepared, types
from b12x.preparation import session as lifecycle
from .test_defaults import contract
from .test_session import _deterministic_timer, declaration, request, session


@pytest.fixture(autouse=True)
def isolated_process(monkeypatch):
    # Only tests with synthetic devices may discard the process quarantine.
    monkeypatch.setattr(types, "_DRAIN_QUARANTINE", [], raising=False)


class Owner:
    pass


def owner(refs):
    value = Owner()
    refs.append(weakref.ref(value))
    return value


def fail_drain(monkeypatch, log):
    def synchronize(self):
        log.append("drain")
        raise RuntimeError("device did not drain")

    monkeypatch.setattr(lifecycle.PreparationSession, "_synchronize", synchronize)


def assert_held(refs):
    gc.collect()
    assert refs and all(ref() is not None for ref in refs)


@pytest.mark.parametrize("action", ("release", "close", "context", "retained"))
def test_failed_drain_keeps_aliases_and_benchmark_owners(tmp_path, monkeypatch, action):
    log, refs = [], []

    def bind(state):
        return PreparedCall(
            run=lambda: log.append("enqueue"),
            owners=(owner(refs),),
            close=lambda: log.append("dispose"),
        )

    engine = session(tmp_path)
    reqs = tuple(
        declaration(shared=True).request(
            name=name, prepare_call=bind, benchmark_call=bind, retain_benchmark_call=True
        )
        for name in ("a", "b")
    )
    result = engine.prepare(reqs)
    a, b = result.plans.values()
    assert a.prepared is b.prepared
    result.benchmark_calls["a"].invoke()
    log.clear()
    fail_drain(monkeypatch, log)
    monkeypatch.setattr(lifecycle.PreparationSession, "_reclaim_programs", lambda s: log.append("evict"))
    if action == "context":
        with pytest.raises(ValueError, match="producer") as exc:
            with engine:
                raise ValueError("producer")
        assert "device did not drain" in str(exc.value.__notes__)
        del exc
    else:
        with pytest.raises(RuntimeError, match="device did not drain"):
            if action == "release":
                engine.release_many((a, b))
            elif action == "retained":
                result.close()
            else:
                engine.close()
    engine.close()
    engine.close()
    result.close()
    result.close()
    assert log == ["drain"]
    assert a.prepared is not None and a.prepared is b.prepared
    with pytest.raises(RuntimeError, match="quarantin"):
        require_prepared(a, a.component_id)
    with pytest.raises(RuntimeError, match="quarantin"):
        result.benchmark_calls["a"].invoke()
    with pytest.raises(RuntimeError, match="quarantin"):
        session(tmp_path).begin(())
    del a, b, reqs, engine, result
    assert_held(refs)


@pytest.mark.parametrize("phase", ("bind", "prime", "finish", "producer", "cancel"))
def test_job_failure_pins_unpublished_state_and_stops_rollback(tmp_path, monkeypatch, phase):
    log, refs = [], []

    def bind(state):
        def launch():
            log.append("enqueue")
            if phase == "producer":
                raise ValueError("producer failed")
            if phase == "cancel":
                raise KeyboardInterrupt

        return PreparedCall(
            run=launch,
            owners=(owner(refs),),
            restore=lambda: log.append("restore"),
            close=lambda: log.append("dispose"),
        )

    engine = session(tmp_path, prime=phase != "bind")
    req = replace(declaration(), _materialize=lambda *_: owner(refs)).request(
        name="sample", prepare_call=bind
    )
    job = engine.begin((req,))
    monkeypatch.setattr(engine._cache, "flush", lambda: log.append("flush"))
    monkeypatch.setattr(job._program_cache, "clear", lambda: log.append("clear"))
    monkeypatch.setattr(engine, "_discard_added", lambda *_: log.append("discard"))
    drains = iter((True, False) if phase == "finish" else (False,))

    def sync():
        if not next(drains):
            log.append("drain failed")
            raise RuntimeError("device did not drain")

    engine._synchronize = sync
    error = {"producer": ValueError, "cancel": KeyboardInterrupt}.get(phase, RuntimeError)
    with pytest.raises(error) as exc:
        while not job.advance().done:
            pass
    if phase in ("producer", "cancel"):
        assert "device did not drain" in str(exc.value.__notes__)
    else:
        assert "device did not drain" in str(exc.value)
    del exc
    engine.cancel_tuning()
    job.close()
    engine.close()
    assert log[log.index("drain failed") :] == ["drain failed"]
    assert "dispose" not in log
    with pytest.raises(RuntimeError, match="quarantin"):
        engine.begin(())
    del job, engine, req
    assert_held(refs)


@pytest.mark.parametrize("boundary", ("suspended", "race", "reject"))
def test_trial_drain_precedes_cancellation_and_candidate_release(tmp_path, monkeypatch, boundary):
    log, refs = [], []
    _deterministic_timer(monkeypatch)
    engine = session(tmp_path)

    def benchmark(state):
        def run():
            log.append(state.value)
            if boundary == "reject":
                raise types.CandidateResourceIneligibleError("candidate too large")
            return state.value

        return PreparedCall(
            run=run,
            produce=lambda: None,
            owners=(owner(refs),),
            close=lambda: log.append(("dispose", state.value)),
        )

    req = request(name="race", benchmark=benchmark, tuning=contract())
    job = engine.begin((req,))
    fail_drain(monkeypatch, log)
    if boundary == "suspended":
        monkeypatch.setattr(lifecycle, "_ADVANCE_SECONDS", 0)
        while not log:
            assert not job.advance().done
        engine.cancel_tuning()
    with pytest.raises(RuntimeError, match="device did not drain"):
        if boundary == "suspended":
            job.close()
        else:
            while not job.advance().done:
                pass
    job.close()
    engine.close()
    assert log[log.index("drain") :] == ["drain"]
    # The deterministic race retires losers before the champion's final drain.
    if boundary == "race":
        refs = [refs[1]]
    del engine, job, req
    assert_held(refs)


def test_close_unwinds_suspended_gate_before_device_drain(tmp_path, monkeypatch):
    from b12x.preparation import _measurement

    log = []
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(lifecycle, "_ADVANCE_SECONDS", 0)

    def gated(*args, **kwargs):
        log.append("held")
        try:
            yield
        finally:
            log.append("released")

    monkeypatch.setattr(_measurement, "measure_race_steps", gated)
    engine = session(tmp_path)
    engine._synchronize = lambda: log.append("drain")
    req = request(
        name="gated",
        tuning=contract(),
        benchmark=lambda state: PreparedCall(
            run=lambda: state.value,
            close=lambda: log.append("dispose"),
        ),
    )
    job = engine.begin((req,))
    while "held" not in log:
        assert not job.advance().done
    engine.close()
    assert log.index("released") < log.index("drain") < log.index("dispose")
    assert log.count("dispose") == 3


def test_device_drain_blocks_other_session_and_deferred_work(tmp_path, monkeypatch):
    import torch

    log, refs = [], []
    engine = session(tmp_path)
    peer = session(tmp_path)
    req = declaration().request(
        name="deferred",
        prepare_call=lambda state: PreparedCall(
            run=lambda: log.append("prime"), owners=(owner(refs),),
            close=lambda: log.append("dispose"),
        ),
    )
    monkeypatch.setattr(lifecycle, "_ADVANCE_SECONDS", 0)
    job = peer.begin((req,))
    while not log:
        assert not job.advance().done
    monkeypatch.setattr(peer._cache, "flush", lambda: log.append("flush"))
    monkeypatch.setattr(job._program_cache, "clear", lambda: log.append("clear"))

    def fail(ordinal):
        log.append(ordinal)
        raise RuntimeError("deferred CUDA error")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    engine.device = replace(engine.device, ordinal=3)
    with pytest.raises(RuntimeError, match="deferred CUDA error"):
        engine.synchronize()
    with pytest.raises(RuntimeError, match="quarantin"):
        job.advance()
    with pytest.raises(RuntimeError, match="quarantin"):
        peer.reclaim_programs()
    job.close()
    peer.close()
    engine.close()
    assert log == ["prime", 3]
    del engine, peer, req, job
    assert_held(refs)


def test_failed_measurement_gate_keeps_timer_and_event_owners():
    from b12x.preparation._measurement import PreparedRace

    log, refs = [], []

    class Gate:
        def close(self):
            raise RuntimeError("gate drain failed")

    class Timer:
        def __init__(self):
            self.event = owner(refs)

        def close(self):
            self.event = None
            log.append("disposed")

    race = PreparedRace((Timer(),), None, 1, gate=Gate())
    with pytest.raises(RuntimeError, match="gate drain failed"):
        race.close()
    race.close()
    assert not log
    del race
    assert_held(refs)


def test_nested_drain_failure_stops_other_closers(tmp_path, monkeypatch):
    log = []
    engine = session(tmp_path)
    a = request(name="a", close=engine.synchronize)
    b = request(name="b", close=lambda: log.append("dispose"))
    engine.prepare((a, b))

    def sync():
        if log:
            raise RuntimeError("callback did not drain")
        log.append("drain")

    monkeypatch.setattr(engine, "_synchronize", sync)
    with pytest.raises(RuntimeError, match="callback did not drain"):
        engine.release_many((a.plan, b.plan))
    engine.close()
    assert log == ["drain"]
    assert b.plan.prepared is not None
