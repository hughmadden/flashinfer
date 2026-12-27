"""RoCE preparation compiles the declared dtypes without connecting peers."""

import pytest
import torch

from b12x.comm.roce._preparation import compile_roce
from b12x.comm.roce._oneshot_cute import get_launcher
from b12x.comm.roce._tuning import RoceQuery, TUNING
from b12x.preparation import FrozenMapping
from b12x._lib.compile_pool import CompileJob, describe_compilation, compile_in_process
from b12x._lib.compile_plan import (
    compiled_program_available,
    program_keys,
    load_programs,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
def test_compile_declared_dtypes():
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    query = RoceQuery(
        surface="AllReduce.all_reduce",
        world_size=4,
        rank=0,
        topology="roce_rdma",
        peer_hosts=("rank-0", "rank-1", "rank-2", "rank-3"),
        hca_names=("hca-0", "hca-1"),
        call=FrozenMapping(
            {
                "dtypes": ("float16", "bfloat16", "float32"),
            }
        ),
        setup=FrozenMapping(
            {"threads": 512, "slots": 2, "flag_stride": 16, "hca_count": 2}
        ),
    )
    payload = TUNING.encode_query(query)
    ordinal = torch.cuda.current_device()
    job = CompileJob.create(
        "b12x.comm.roce._preparation:compile_roce", payload, ordinal
    )
    description = describe_compilation(job)
    assert len(description.programs) == 4
    compile_in_process((description,))
    assert all(compiled_program_available(program) for program in description.programs)
    launchers = compile_roce(payload, ordinal)
    assert set(program_keys(launchers)) == set(description.programs)
    load_programs(launchers)
    assert set(launchers) == {*dtypes, "gather"}
    assert all(callable(launcher) for launcher in launchers.values())


def test_declaration_rejects_nonserializable_dtypes():
    import json

    mapping = FrozenMapping({"dtypes": (torch.float16,)})
    with pytest.raises(TypeError, match="not JSON serializable"):
        json.dumps(mapping.to_dict())


def test_materialization_does_not_consume_a_shared_program_dictionary(monkeypatch):
    from types import SimpleNamespace
    from b12x.comm.roce import _preparation as module, roce_oneshot
    from b12x._lib.program_cache import PreparationProgramCache

    class Runtime:
        world_size = 2
        rank = 0
        hca_names = ("hca-0",)
        device = torch.device("cuda:0")

        def _prepare_scratch(self, *, padded_gather):
            assert padded_gather

    monkeypatch.setattr(roce_oneshot, "RoceOneshotAllReduce", Runtime)
    query = RoceQuery(
        surface="AllReduce.all_reduce",
        world_size=2,
        rank=0,
        topology="roce_rdma",
        peer_hosts=("rank-0", "rank-1"),
        hca_names=("hca-0",),
        call=FrozenMapping({"dtypes": ("bfloat16",)}),
        setup=FrozenMapping(
            {"threads": 512, "slots": 2, "flag_stride": 16, "hca_count": 1}
        ),
    )
    programs = {torch.bfloat16: object(), "gather": object()}
    monkeypatch.setattr(module.compile_roce, "_function", lambda *_: programs)
    monkeypatch.setattr(module, "load_programs", lambda value: None)
    runtimes = (Runtime(), Runtime())
    plans = [module.plan(query, runtime=runtime) for runtime in runtimes]
    with PreparationProgramCache().activate():
        states = [plan._materialize(None, SimpleNamespace(ordinal=0)) for plan in plans]
    assert set(programs) == {torch.bfloat16, "gather"}
    assert states[0].gather_launcher is states[1].gather_launcher
    assert states[0].reduce_launchers is not states[1].reduce_launchers
    assert states[0].runtime is runtimes[0] and states[1].runtime is runtimes[1]


def test_unsupported_dtype_fails_alike_whatever_the_spelling():
    """The launcher boundary raises one ValueError for a torch.dtype or a name."""
    with pytest.raises(ValueError, match="unsupported RoCE one-shot dtype"):
        get_launcher(torch.float8_e4m3fn, 2, 0, 32, 4, 4, 1, 0)
    with pytest.raises(ValueError, match="unsupported RoCE one-shot dtype"):
        get_launcher("float8_e4m3fn", 2, 0, 32, 4, 4, 1, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
def test_compile_ring_rs_ag_launchers_for_closed_ring():
    dtypes = (torch.bfloat16, torch.float32)
    query = RoceQuery(
        surface="AllReduce.reduce_scatter",
        world_size=4,
        rank=0,
        topology="roce_rdma",
        peer_hosts=("rank-0", "rank-1", "rank-2", "rank-3"),
        hca_names=("hca-0", "hca-1"),
        call=FrozenMapping({"dtypes": ("bfloat16", "float32")}),
        setup=FrozenMapping(
            {
                "threads": 512,
                "slots": 2,
                "flag_stride": 16,
                "hca_count": 2,
                "pipe_chunks": 64,
                "ring_rs_ag": True,
            }
        ),
    )
    payload = TUNING.encode_query(query)
    ordinal = torch.cuda.current_device()
    job = CompileJob.create(
        "b12x.comm.roce._preparation:compile_roce", payload, ordinal
    )
    description = describe_compilation(job)
    compile_in_process((description,))
    launchers = compile_roce(payload, ordinal)
    for op in ("ring_rs", "ring_ag"):
        for d in dtypes:
            assert (op, d) in launchers
            assert callable(launchers[(op, d)])
    for d in dtypes:
        assert ("ring_rsag", d) not in launchers

    query_rsag = RoceQuery(
        surface="AllReduce.all_reduce",
        world_size=4,
        rank=0,
        topology="roce_rdma",
        peer_hosts=("rank-0", "rank-1", "rank-2", "rank-3"),
        hca_names=("hca-0", "hca-1"),
        call=FrozenMapping({"dtypes": ("bfloat16", "float32")}),
        setup=FrozenMapping(
            {
                "threads": 512,
                "slots": 2,
                "flag_stride": 16,
                "hca_count": 2,
                "pipe_chunks": 64,
                "ring_rs_ag": True,
                "ring_rsag_allreduce": True,
            }
        ),
    )
    payload_rsag = TUNING.encode_query(query_rsag)
    job_rsag = CompileJob.create(
        "b12x.comm.roce._preparation:compile_roce", payload_rsag, ordinal
    )
    compile_in_process((describe_compilation(job_rsag),))
    launchers_rsag = compile_roce(payload_rsag, ordinal)
    for op in ("ring_rs", "ring_ag", "ring_rsag"):
        for d in dtypes:
            assert (op, d) in launchers_rsag
            assert callable(launchers_rsag[(op, d)])


def test_ring_rs_ag_selection_and_geometry_invariance():
    from types import SimpleNamespace
    from b12x.comm.roce.roce_oneshot import (
        DEFAULT_RING_AG_MIN_BYTES,
        DEFAULT_RING_CHUNK_BYTES,
        DEFAULT_RING_RS_MIN_BYTES,
        PACK_BYTES,
        RoceOneshotAllReduce,
    )

    def make_rt(*, ring, ring_open, world_size, pipe_bytes=128 << 20, lanes=4):
        rt = object.__new__(RoceOneshotAllReduce)
        rt.ring = ring
        rt.ring_open = ring_open
        rt.world_size = world_size
        rt.pipe_bytes = pipe_bytes
        rt.lanes = lanes
        rt._layout = SimpleNamespace(max_chunks=64)
        rt.ring_rs_ag = bool(
            ring and not ring_open and world_size >= 3 and pipe_bytes > 0
        )
        rt._ring_rs_min_bytes = DEFAULT_RING_RS_MIN_BYTES
        rt._ring_ag_min_bytes = DEFAULT_RING_AG_MIN_BYTES
        rt._ring_chunk_packs = DEFAULT_RING_CHUNK_BYTES // PACK_BYTES
        return rt

    rt4 = make_rt(ring=True, ring_open=False, world_size=4)
    # RS crossover at 4 MiB; AG wins from 256 KiB up; non-divisible pack counts fall back.
    assert not rt4._uses_ring_rs_ag(DEFAULT_RING_RS_MIN_BYTES - 128, "ring_rs")
    assert rt4._uses_ring_rs_ag(DEFAULT_RING_RS_MIN_BYTES, "ring_rs")
    assert not rt4._uses_ring_rs_ag(DEFAULT_RING_RS_MIN_BYTES + 16, "ring_rs")
    assert not rt4._uses_ring_rs_ag(DEFAULT_RING_AG_MIN_BYTES - 128, "ring_ag")
    assert rt4._uses_ring_rs_ag(DEFAULT_RING_AG_MIN_BYTES, "ring_ag")

    # Geometry invariants across 1 MiB..128 MiB for world_size=3,4,6,8.
    for w in (3, 4, 6, 8):
        rtw = make_rt(ring=True, ring_open=False, world_size=w)
        for mb in (1, 4, 24, 40, 80, 128):
            nbytes = ((mb << 20) // (32 * w)) * (32 * w)
            cp, ch = rtw._ring_pipe_geometry(nbytes)
            half_shard = (nbytes // PACK_BYTES) // (2 * w)
            assert ch >= 1
            assert (w - 1) * ch <= 64
            assert cp * ch >= half_shard

    # Switched mesh (non-ring), open ring, world_size=2, and pipe_bytes=0 stay untouched.
    assert not make_rt(ring=False, ring_open=False, world_size=4)._uses_ring_rs_ag(
        40 << 20, "ring_rs"
    )
    assert not make_rt(ring=True, ring_open=True, world_size=4)._uses_ring_rs_ag(
        40 << 20, "ring_rs"
    )
    assert not make_rt(ring=True, ring_open=False, world_size=2)._uses_ring_rs_ag(
        40 << 20, "ring_rs"
    )
    assert not make_rt(
        ring=True, ring_open=False, world_size=4, pipe_bytes=0
    )._uses_ring_rs_ag(40 << 20, "ring_rs")


def test_ring_rs_ag_fallbacks_gating_and_partial_tail_geometry(monkeypatch):
    import contextlib
    import threading
    from types import SimpleNamespace
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.comm.roce import (
        _allgather_cute,
        _oneshot_cute,
        _preparation as prep,
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _twoshot_cute,
        roce_oneshot,
    )
    from b12x.comm.roce.roce_oneshot import (
        DEFAULT_RING_AG_MIN_BYTES,
        DEFAULT_RING_CHUNK_BYTES,
        DEFAULT_RING_RS_MIN_BYTES,
        PACK_BYTES,
        RoceOneshotAllReduce,
    )

    assert _ring_scatter_gather_cute.KIND_RING_RS == 7
    assert _ring_scatter_gather_cute.KIND_RING_AG == 8
    assert _ring_scatter_gather_cute.KIND_RING_RSAG == 9

    for bad_flag in (1, 0, None, "true"):
        with pytest.raises(TypeError, match="ring_rsag_allreduce must be a boolean"):
            RoceOneshotAllReduce(
                exchange_group=None,
                device="cpu",
                ring=True,
                ring_rsag_allreduce=bad_flag,
            )

    def make_rt(
        *,
        ring=True,
        ring_open=False,
        world_size=4,
        pipe_bytes=128 << 20,
        lanes=4,
        ring_rsag_allreduce=False,
    ):
        rt = object.__new__(RoceOneshotAllReduce)
        rt.ring = ring
        rt.ring_open = ring_open
        rt.world_size = world_size
        rt.rank = 0
        rt.pipe_bytes = pipe_bytes
        rt.max_varlen_bytes = 0
        rt.lanes = lanes
        rt.rail_count = 2
        rt.hca_names = ("hca-0", "hca-1")
        rt._threads = 512
        rt.device = torch.device("cpu")
        rt._lock = threading.Lock()
        rt._layout = SimpleNamespace(
            slots=2,
            flag_stride=16,
            max_chunks=64,
            varlen_max_chunks=0,
        )
        rt.ring_rs_ag = bool(
            ring and not ring_open and world_size >= 3 and pipe_bytes > 0
        )
        rt.ring_rsag_allreduce = bool(ring_rsag_allreduce and rt.ring_rs_ag)
        rt._ring_rs_min_bytes = DEFAULT_RING_RS_MIN_BYTES
        rt._ring_ag_min_bytes = DEFAULT_RING_AG_MIN_BYTES
        rt._ring_chunk_packs = DEFAULT_RING_CHUNK_BYTES // PACK_BYTES
        rt.check_health = lambda: None
        rt._mark_stream = lambda capturing: None
        return rt

    # 1. _launch_twoshot fallback when ring_rsag_allreduce=False vs opt-in True.
    rt = make_rt(ring_rsag_allreduce=False)
    calls = []

    def record_launch(launcher, inp, out, nbytes, capturing, **kwargs):
        calls.append((launcher, nbytes, kwargs))

    rt._launch_pipelined = record_launch
    twoshot_sentinel = object()
    ring_rsag_sentinel = object()
    prepared = SimpleNamespace(
        twoshot_launchers={torch.bfloat16: twoshot_sentinel},
        ring_sg_launchers={("ring_rsag", torch.bfloat16): ring_rsag_sentinel},
    )
    x = torch.full((16,), 2.0, dtype=torch.bfloat16)
    addend = torch.full((16,), 3.0, dtype=torch.bfloat16)
    y = torch.empty((16,), dtype=torch.bfloat16)

    rt._launch_twoshot(x, y, 8 << 20, prepared, False)
    assert calls[-1] == (twoshot_sentinel, 8 << 20, {"addend": None})

    rt._launch_twoshot(x, y, 8 << 20, prepared, False, addend=addend)
    assert calls[-1] == (twoshot_sentinel, 8 << 20, {"addend": addend})

    rt.ring_rsag_allreduce = True
    ring_inputs = []

    def record_launch_with_inp(launcher, inp, out, nbytes, capturing, **kwargs):
        calls.append((launcher, nbytes, kwargs))
        ring_inputs.append(inp)

    rt._launch_pipelined = record_launch_with_inp
    rt._launch_twoshot(x, y, 8 << 20, prepared, False)
    assert calls[-1] == (
        ring_rsag_sentinel,
        8 << 20,
        {"addend": None, "ring_bidir": True},
    )
    assert ring_inputs[-1] is x

    rt._launch_twoshot(x, y, 8 << 20, prepared, False, addend=addend)
    assert calls[-1] == (
        ring_rsag_sentinel,
        8 << 20,
        {"addend": addend, "ring_bidir": True},
    )
    assert ring_inputs[-1] is x

    # Below RS threshold falls back to two-shot even with ring_rsag_allreduce=True.
    rt._launch_twoshot(x, y, 2 << 20, prepared, False, addend=addend)
    assert calls[-1] == (twoshot_sentinel, 2 << 20, {"addend": addend})
    rt._launch_pipelined = record_launch

    # 2. _run_prepared_sharded 2D col_row_bytes dispatch to ring_ag and RS threshold fallback.
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    sg_ag_sentinel = object()
    sg_rs_sentinel = object()
    ring_ag_sentinel = object()
    ring_rs_sentinel = object()
    sharded_prepared = SimpleNamespace(
        scatter_gather_launchers={
            ("gather_shards", torch.bfloat16): sg_ag_sentinel,
            ("reduce_scatter", torch.bfloat16): sg_rs_sentinel,
        },
        ring_sg_launchers={
            ("ring_ag", torch.bfloat16): ring_ag_sentinel,
            ("ring_rs", torch.bfloat16): ring_rs_sentinel,
        },
    )
    shard = torch.empty((128, 256), dtype=torch.bfloat16)
    gathered = torch.empty((512, 256), dtype=torch.bfloat16)
    calls.clear()
    rt._run_prepared_sharded(
        "gather_shards",
        shard,
        (512, 256),
        256 << 10,
        prepared=sharded_prepared,
        out=gathered,
        stream=None,
        col_row_bytes=512,
    )
    assert calls[-1] == (
        ring_ag_sentinel,
        256 << 10,
        {"col_row_packs": 32, "ring_bidir": True},
    )

    rt._run_prepared_sharded(
        "gather_shards",
        shard,
        (512, 256),
        256 << 10,
        prepared=sharded_prepared,
        out=gathered,
        stream=None,
        col_row_bytes=0,
    )
    assert calls[-1] == (
        ring_ag_sentinel,
        256 << 10,
        {"col_row_packs": 0, "ring_bidir": True},
    )

    rt._run_prepared_sharded(
        "reduce_scatter",
        gathered,
        (128, 256),
        2 << 20,
        prepared=sharded_prepared,
        out=shard,
        stream=None,
    )
    assert calls[-1] == (sg_rs_sentinel, 2 << 20, {"col_row_packs": 0})

    rt._run_prepared_sharded(
        "reduce_scatter",
        gathered,
        (128, 256),
        4 << 20,
        prepared=sharded_prepared,
        out=shard,
        stream=None,
    )
    assert calls[-1] == (
        ring_rs_sentinel,
        4 << 20,
        {"col_row_packs": 0, "ring_bidir": True},
    )

    # Closed-ring reduce_scatter with addend fuses addend in-kernel in ring_rs.
    rs_inputs = []

    def record_rs_with_inp(launcher, inp, out, nbytes, capturing, **kwargs):
        calls.append((launcher, nbytes, kwargs))
        rs_inputs.append(inp)

    rt._launch_pipelined = record_rs_with_inp
    gathered_ones = torch.full((512, 256), 2.0, dtype=torch.bfloat16)
    gathered_add = torch.full((512, 256), 3.0, dtype=torch.bfloat16)
    rt._run_prepared_sharded(
        "reduce_scatter",
        gathered_ones,
        (128, 256),
        4 << 20,
        prepared=sharded_prepared,
        out=shard,
        addend=gathered_add,
        stream=None,
    )
    assert calls[-1] == (
        ring_rs_sentinel,
        4 << 20,
        {"col_row_packs": 0, "addend": gathered_add, "ring_bidir": True},
    )
    assert rs_inputs[-1] is gathered_ones
    rt._launch_pipelined = record_launch

    # 3. query_from_runtime / _ring_scatter_gather_operations / compile_roce / _prepare_resources gating.
    assert prep._ring_scatter_gather_operations() == ("ring_rs", "ring_ag")
    assert prep._ring_scatter_gather_operations(include_rsag=True) == (
        "ring_rs",
        "ring_ag",
        "ring_rsag",
    )

    rt_mesh = make_rt(ring=False)
    rt_ring_default = make_rt(ring=True, ring_rsag_allreduce=False)
    rt_ring_rsag = make_rt(ring=True, ring_rsag_allreduce=True)
    peers = ("rank-0", "rank-1", "rank-2", "rank-3")

    q_mesh = prep.query_from_runtime(
        rt_mesh,
        surface="AllReduce.reduce_scatter",
        call={"dtypes": ("bfloat16",)},
        topology="roce_rdma",
        peer_hosts=peers,
    )
    assert "ring_rs_ag" not in q_mesh.setup
    assert "ring_rsag_allreduce" not in q_mesh.setup

    q_default = prep.query_from_runtime(
        rt_ring_default,
        surface="AllReduce.reduce_scatter",
        call={"dtypes": ("bfloat16",)},
        topology="roce_rdma",
        peer_hosts=peers,
    )
    assert q_default.setup["ring2"] is True
    assert q_default.setup["ring_rs_ag"] is True
    assert "ring_rsag_allreduce" not in q_default.setup

    q_rsag = prep.query_from_runtime(
        rt_ring_rsag,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",)},
        topology="roce_rdma",
        peer_hosts=peers,
    )
    assert q_rsag.setup["ring_rs_ag"] is True
    assert q_rsag.setup["ring_rsag_allreduce"] is True

    monkeypatch.setattr(_oneshot_cute, "get_launcher", lambda *a: ("oneshot", a))
    monkeypatch.setattr(roce_oneshot, "get_launcher", lambda *a: ("oneshot", a))
    monkeypatch.setattr(_ring2_cute, "get_launcher", lambda *a: ("ring2", a))
    monkeypatch.setattr(_allgather_cute, "get_launcher", lambda *a: ("gather", a))
    monkeypatch.setattr(_twoshot_cute, "get_launcher", lambda *a: ("twoshot", a))
    monkeypatch.setattr(_scatter_gather_cute, "get_launcher", lambda op, *a: (op, a))
    compiled_ring_ops = []

    def fake_ring_launcher(op, *a):
        compiled_ring_ops.append(op)
        return (op, a)

    monkeypatch.setattr(_ring_scatter_gather_cute, "get_launcher", fake_ring_launcher)

    with PreparationProgramCache().activate():
        p_mesh = compile_roce(TUNING.encode_query(q_mesh), 0)
        assert compiled_ring_ops == []
        assert ("ring_rs", torch.bfloat16) not in p_mesh
        assert ("ring_ag", torch.bfloat16) not in p_mesh
        assert ("ring_rsag", torch.bfloat16) not in p_mesh

        p_default = compile_roce(TUNING.encode_query(q_default), 0)
        assert compiled_ring_ops == ["ring_rs", "ring_ag"]
        assert ("ring_rs", torch.bfloat16) in p_default
        assert ("ring_ag", torch.bfloat16) in p_default
        assert ("ring_rsag", torch.bfloat16) not in p_default

        compiled_ring_ops.clear()
        p_rsag = compile_roce(TUNING.encode_query(q_rsag), 0)
        assert compiled_ring_ops == ["ring_rs", "ring_ag", "ring_rsag"]
        assert ("ring_rs", torch.bfloat16) in p_rsag
        assert ("ring_ag", torch.bfloat16) in p_rsag
        assert ("ring_rsag", torch.bfloat16) in p_rsag

        for rt_case, expected_ops in (
            (rt_ring_default, ["ring_rs", "ring_ag"]),
            (rt_ring_rsag, ["ring_rs", "ring_ag", "ring_rsag"]),
        ):
            compiled_ring_ops.clear()
            rt_case._region = torch.empty((PACK_BYTES,), dtype=torch.uint8)
            rt_case._launcher_key = lambda dtype: ("bfloat16", 4, 0, 512, 2, 16, 2, 0)
            rt_case._twoshot_launcher_key = lambda dtype: (
                "bfloat16",
                4,
                0,
                512,
                16,
                2,
                64,
                0,
            )
            rt_case._gather_launcher_key = lambda: (4, 0, 512, 2, 16, 2, 0)
            rt_case._aligned_scratch = lambda *a: None
            rt_case._gather_scratch = lambda *a: None
            rt_case._prepare_resources((torch.bfloat16,), padded_gather=False)
            assert compiled_ring_ops == expected_ops

        state_default = prep.plan(q_default, runtime=rt_ring_default)._materialize(
            None, SimpleNamespace(ordinal=0)
        )
        assert set(state_default.ring2_launchers) == {torch.bfloat16}
        assert set(state_default.ring_sg_launchers) == {
            ("ring_rs", torch.bfloat16),
            ("ring_ag", torch.bfloat16),
        }
        state_rsag = prep.plan(q_rsag, runtime=rt_ring_rsag)._materialize(
            None, SimpleNamespace(ordinal=0)
        )
        assert set(state_rsag.ring_sg_launchers) == {
            ("ring_rs", torch.bfloat16),
            ("ring_ag", torch.bfloat16),
            ("ring_rsag", torch.bfloat16),
        }

    # 4. _ring_pipe_geometry partial tail chunks across lanes=1..4 and W in (3, 4, 5, 8, 16).
    partial_tail_hits = 0
    for w in (3, 4, 5, 8, 16):
        for lanes in (1, 2, 3, 4):
            rtw = make_rt(ring=True, ring_open=False, world_size=w, lanes=lanes)
            for half_shard in (
                1,
                17,
                1025,
                16385,
                32769,
                65537,
                262145,
                524289,
                1048577,
            ):
                nbytes = half_shard * 2 * w * PACK_BYTES
                cp, ch = rtw._ring_pipe_geometry(nbytes)
                assert cp >= 1
                assert ch >= 1
                assert (w - 1) * ch <= 64
                assert cp * ch >= half_shard
                assert (ch - 1) * cp < half_shard
                if half_shard % cp != 0:
                    partial_tail_hits += 1
    assert partial_tail_hits > 0
