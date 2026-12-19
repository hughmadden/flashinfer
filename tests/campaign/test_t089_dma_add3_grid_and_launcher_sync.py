"""T089 / DSF-B089: PCIe DMA add3 streaming defaults, grid cap, per-plan launcher sync.

Raw lead S10-02 (upstream PR #584).  Fork baseline keeps add3 loads/stores
non-streaming, caps DMA_COPY_MAX_GRID at 64, and prepared ``_DmaExecutionState``
run/release paths never re-install their own launchers, so alternating plans
with different copy/stream policy execute whichever launchers were last
installed.  This CPU unit test covers the #584 contract; the GPU .cs/grid
performance check is not runnable on the CPU-only baseline.
"""

from __future__ import annotations

import contextlib
import inspect
from types import SimpleNamespace

import pytest
import torch


def test_t089_dma_add3_defaults_grid_and_launcher_sync(monkeypatch):
    from b12x.comm.pcie import _dma_kernels as dk, _dma_preparation as dma_prep
    from b12x.preparation import FrozenMapping

    failures: list[str] = []

    # 1. Grid cap restored to 128.
    if dk.DMA_COPY_MAX_GRID != 128:
        failures.append(
            f"DMA_COPY_MAX_GRID={dk.DMA_COPY_MAX_GRID}, expected 128"
        )
    if dk._SM_COPY_MAX_GRID != 128:
        failures.append(
            f"_SM_COPY_MAX_GRID={dk._SM_COPY_MAX_GRID}, expected 128"
        )

    # 2. Add3 defaults to streaming .cs loads/stores.
    load_default = getattr(dk, "DEFAULT_ADD3_LOAD_CS", None)
    store_default = getattr(dk, "DEFAULT_ADD3_STORE_CS", None)
    if load_default is not True:
        failures.append(
            f"DEFAULT_ADD3_LOAD_CS={load_default!r}, expected True"
        )
    if store_default is not True:
        failures.append(
            f"DEFAULT_ADD3_STORE_CS={store_default!r}, expected True"
        )
    launch = dk._Add3Launch("bf16")
    if getattr(launch, "_load_cs", None) is not True:
        failures.append(
            f"_Add3Launch('bf16')._load_cs={getattr(launch, '_load_cs', None)!r}, "
            "expected True"
        )
    if getattr(launch, "_store_cs", None) is not True:
        failures.append(
            f"_Add3Launch('bf16')._store_cs={getattr(launch, '_store_cs', None)!r}, "
            "expected True"
        )

    # 3. compile_launchers accepts strict bool add3 flags and rejects non-bools.
    sig = inspect.signature(dk.compile_launchers)
    for name in ("add3_load_cs", "add3_store_cs"):
        param = sig.parameters.get(name)
        if param is None:
            failures.append(f"compile_launchers lacks {name} parameter")
        elif param.default is not True:
            failures.append(
                f"compile_launchers {name} default={param.default!r}, expected True"
            )

    # Patch the compilation helpers so this CPU contract never compiles kernels.
    for attr in list(vars(dk)):
        if attr.startswith("_compiled_"):
            monkeypatch.setattr(
                dk,
                attr,
                lambda *args, _name=attr, **kwargs: (_name, args, tuple(sorted(kwargs.items()))),
            )
    try:
        dk.compile_launchers(
            world_size=3,
            wire_mode="",
            add3_load_cs=True,
            add3_store_cs=True,
        )
    except Exception as exc:
        failures.append(
            f"compile_launchers(add3_load_cs=True, add3_store_cs=True) raised "
            f"{type(exc).__name__}: {exc}"
        )
    for flag_name in ("add3_load_cs", "add3_store_cs"):
        for bad in (None, 0, 1, "0", "false", "true"):
            try:
                dk.compile_launchers(
                    world_size=3,
                    wire_mode="",
                    **{flag_name: bad},
                )
            except TypeError as exc:
                if flag_name not in str(exc):
                    failures.append(
                        f"compile_launchers {flag_name}={bad!r} TypeError does not "
                        f"name the flag: {exc}"
                    )
            except Exception as exc:
                failures.append(
                    f"compile_launchers {flag_name}={bad!r} raised "
                    f"{type(exc).__name__}: {exc}, expected TypeError"
                )
            else:
                failures.append(
                    f"compile_launchers accepted non-bool {flag_name}={bad!r}"
                )

    # 4. query_from_runtime adds default flags and honors explicit False override.
    runtime = SimpleNamespace(
        max_bytes=4096,
        _fp8="",
        _pieces_override=0,
        _a2a_chunks_override=0,
        world_size=3,
        rank=0,
        shard_capacity=2048,
        _flag_slots=272,
        _scratch_slots=4,
        _fp8_stage=None,
        _fp8_stage_stride=0,
    )
    try:
        q_default = dma_prep.query_from_runtime(
            runtime,
            surface="DmaAllReduce.all_reduce",
            call=FrozenMapping({}),
        )
        if q_default.call.get("add3_load_cs") is not True:
            failures.append(
                "query_from_runtime default add3_load_cs="
                f"{q_default.call.get('add3_load_cs')!r}, expected True"
            )
        if q_default.call.get("add3_store_cs") is not True:
            failures.append(
                "query_from_runtime default add3_store_cs="
                f"{q_default.call.get('add3_store_cs')!r}, expected True"
            )
        q_optout = dma_prep.query_from_runtime(
            runtime,
            surface="DmaAllReduce.all_reduce",
            call=FrozenMapping({"add3_load_cs": False, "add3_store_cs": False}),
        )
        if q_optout.call.get("add3_load_cs") is not False:
            failures.append("query_from_runtime did not honor add3_load_cs=False")
        if q_optout.call.get("add3_store_cs") is not False:
            failures.append("query_from_runtime did not honor add3_store_cs=False")
    except Exception as exc:
        failures.append(
            f"query_from_runtime default/override raised {type(exc).__name__}: {exc}"
        )
        q_default = None

    # Strict bool validation at preparation boundary.
    for flag_name in ("add3_load_cs", "add3_store_cs"):
        for bad in (None, 0, 1, "0", "false", "true"):
            try:
                dma_prep.query_from_runtime(
                    runtime,
                    surface="DmaAllReduce.all_reduce",
                    call=FrozenMapping({flag_name: bad}),
                )
            except TypeError as exc:
                if flag_name not in str(exc):
                    failures.append(
                        f"query_from_runtime {flag_name}={bad!r} TypeError does not "
                        f"name the flag: {exc}"
                    )
            except Exception as exc:
                failures.append(
                    f"query_from_runtime {flag_name}={bad!r} raised "
                    f"{type(exc).__name__}: {exc}, expected TypeError"
                )
            else:
                failures.append(
                    f"query_from_runtime accepted non-bool {flag_name}={bad!r}"
                )

    # 5. compile_dma_surface propagates add3 flags from query payload.
    if q_default is not None:
        from b12x.comm.pcie._tuning import TUNING

        seen: list[dict[str, object]] = []
        monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: contextlib.nullcontext())
        monkeypatch.setattr(
            dma_prep,
            "compile_launchers",
            lambda **kwargs: seen.append(kwargs) or kwargs,
        )
        try:
            dma_prep.compile_dma_surface(TUNING.encode_query(q_default), 0)
        except Exception as exc:
            failures.append(
                f"compile_dma_surface(default payload) raised {type(exc).__name__}: {exc}"
            )
        else:
            if not seen:
                failures.append("compile_dma_surface did not call compile_launchers")
            else:
                last = seen[-1]
                if last.get("add3_load_cs") is not True or last.get("add3_store_cs") is not True:
                    failures.append(
                        "compile_dma_surface did not propagate default add3 flags: "
                        f"{last}"
                    )

    # 6. _DmaExecutionState._sync_launchers restores each plan's launchers.
    if not hasattr(dma_prep._DmaExecutionState, "_sync_launchers"):
        failures.append(
            "_DmaExecutionState lacks _sync_launchers(); alternating plans execute "
            "the last installed launcher set"
        )
    else:
        observed: list[tuple[str, object]] = []

        class FakeKernels:
            def __init__(self):
                self._launchers = None

            def install(self, launchers):
                self._launchers = launchers

        class FakeRuntime:
            def __init__(self):
                self._fp8 = ""
                self._kernels = FakeKernels()

            def _rec(self, op):
                observed.append((op, self._kernels._launchers))

            def _run_prepared(self, inp, *, out=None, state=None):
                self._rec("all_reduce")
                return out

            def _run_prepared_reduce_scatter(
                self, inp, *, out=None, state=None, piece_slice=None, p2p_done_event=None
            ):
                self._rec("reduce_scatter")
                return out

            def _run_prepared_all_gather(self, inp, *, out=None, state=None, **kwargs):
                self._rec("all_gather")
                return out

            def _run_prepared_all_gather_to_scratch(self, inp, *, state=None, **kwargs):
                self._rec("all_gather_to_scratch")
                return ()

            def _release_prepared_all_gather_scratch(self, *, state=None):
                self._rec("release_all_gather_scratch")
                return None

            def _run_prepared_all_to_all(self, inp, *, out=None, state=None):
                self._rec("all_to_all")
                return out

        runtime2 = FakeRuntime()
        query = SimpleNamespace(call={"wire_mode": ""})
        launcher_a = object()
        launcher_b = object()
        state_a = dma_prep._DmaExecutionState(query, runtime2, launcher_a)
        state_b = dma_prep._DmaExecutionState(query, runtime2, launcher_b)
        runtime2._kernels._launchers = launcher_b
        state_a.run("in", out="out")
        state_b.run_reduce_scatter("in", out="out")
        state_a.run_all_gather("in", out="out")
        state_b.run_all_to_all("in", out="out")
        state_a.release_all_gather_scratch()
        expected = [
            ("all_reduce", launcher_a),
            ("reduce_scatter", launcher_b),
            ("all_gather", launcher_a),
            ("all_to_all", launcher_b),
            ("release_all_gather_scratch", launcher_a),
        ]
        if observed != expected:
            failures.append(
                "alternating prepared DMA states did not restore their own launchers: "
                f"observed ops={[op for op, _ in observed]}"
            )

    assert not failures, "\n".join(failures)
