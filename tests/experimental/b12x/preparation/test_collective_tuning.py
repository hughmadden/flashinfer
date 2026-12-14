"""Collective exchanges preserve identical candidate schedules across ranks."""

from dataclasses import replace
from math import prod

import pytest

from b12x.preparation import CollectiveTuningRequirement, FrozenMapping
from b12x.preparation._collective import exchange, _same
from b12x.preparation.types import CollectiveRequirement
from .test_session import request
from .test_race_elimination import _Timer, _race, host_timing
from b12x.preparation._measurement import measure_race_steps


def test_family_benchmark_is_used_by_default_and_caller_can_override():
    req = request(name="source")
    builtin, supplied = lambda state: None, lambda state: state
    plan = replace(req.plan, _benchmark_call=builtin)
    assert (
        plan.request(name="a", prepare_call=req.prepare_call).benchmark_call is builtin
    )
    assert (
        plan.request(
            name="b", prepare_call=req.prepare_call, benchmark_call=supplied
        ).benchmark_call
        is supplied
    )


def test_exchange_preserves_rank_order_and_rejects_different_catalogs():
    requirement = CollectiveRequirement("reduce", (2, 5))
    steps = exchange(requirement, "catalog", candidates=(1, 2))
    local = next(steps)
    assert local == CollectiveTuningRequirement(
        "reduce", (2, 5), "catalog", FrozenMapping({"candidates": (1, 2)})
    )
    with pytest.raises(StopIteration) as result:
        steps.send(
            (local, replace(local, payload=FrozenMapping({"candidates": (1, 3)})))
        )
    with pytest.raises(ValueError, match="candidates"):
        _same(result.value.value, "candidates")


def test_dcp_candidates_coalesce_effective_grids_and_preserve_overrides():
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        TUNING,
    )
    from b12x.preparation import autotune_effort

    native = dict(
        surface="DcpAllToAll.all_gather_heads",
        world_size=4,
        rank=0,
        topology="pcie_ipc",
        call=dict(threads=256, block_limit=16, shape=(1, 4, 512)),
        setup=dict(total_heads=16, threads_override=0, blocks_override=0),
    )
    query = CollectiveQuery(
        operation="all_gather_heads",
        world_size=4,
        rank=0,
        alternatives=FrozenMapping({"dcp": native}),
        default=CollectiveConfig(implementation="dcp", threads=256, blocks=16),
    )
    with autotune_effort("default"):
        values = list(TUNING.iterate(TUNING.configure(query, device=None)))
    assert len(values) == 3
    assert {config.threads for _, config in values} == {128, 256, 512}
    native["setup"].update(threads_override=256, blocks_override=16)
    query = replace(query, alternatives=FrozenMapping({"dcp": native}))
    with autotune_effort("default"):
        values = list(TUNING.iterate(TUNING.configure(query, device=None)))
    assert len(values) == 1
    assert values[0][1] == query.default


def _island_query(
    rank=0,
    *,
    threads=512,
    override=False,
    inplace=False,
    shape=(1024, 7168),
    alignment=256,
):
    from b12x.comm.pcie._collective_tuning import CollectiveConfig, CollectiveQuery
    from b12x.comm.pcie._island_copy import copy_scratch_bytes
    from b12x.comm.pcie._island_rs_cute import HEADER_BYTES, island_rs_peers

    native = dict(
        surface="PCIeIslandRSAllReduce.all_reduce",
        world_size=16,
        rank=rank,
        topology="pcie_ipc",
        call=dict(
            threads=threads,
            blocks=64,
            active_blocks=16,
            inplace=inplace,
            inp=dict(
                shape=shape,
                stride=tuple(prod(shape[index + 1 :]) for index in range(len(shape))),
                dtype="torch.bfloat16",
                alignment=alignment,
            ),
        ),
        setup=dict(
            peer_ranks=island_rs_peers(rank, 16),
            threads_override=override,
            slab_bytes=HEADER_BYTES
            + 72 * (1024 * 7168 // 8)
            + copy_scratch_bytes(1024 * 7168 // 8),
        ),
    )
    return CollectiveQuery(
        operation="all_reduce",
        world_size=16,
        rank=rank,
        alternatives=FrozenMapping({"island_rs": native}),
        inplace=inplace,
        default=CollectiveConfig(
            implementation="island_rs", threads=threads, blocks=64, active_blocks=16
        ),
    )


def test_island_tunes_threads_and_participation_on_a_fixed_grid():
    from b12x.comm.pcie._collective_tuning import TUNING, _bucket
    from b12x.preparation import autotune_effort

    query = _island_query()
    with autotune_effort("default"):
        configs = [
            config for _, config in TUNING.iterate(TUNING.configure(query, device=None))
        ]
    assert {config.threads for config in configs} == {128, 256, 512, 768, 1024}
    assert {config.submode for config in configs} == {""}
    assert {config.blocks for config in configs} == {64}
    assert {config.active_blocks for config in configs} == {1, 2, 4, 8, 16, 32, 64}
    bucket = _bucket(query)
    assert bucket.limit == 8
    with autotune_effort("off"):
        configs = [
            config for _, config in TUNING.iterate(TUNING.configure(query, device=None))
        ]
    assert configs == [query.default]


def test_island_buckets_share_bytes_across_contiguous_shapes_and_ranks():
    from b12x.comm.pcie._collective_tuning import _bucket

    first = _bucket(_island_query(shape=(1024, 7168)))
    assert first.identity == _bucket(_island_query(shape=(2048, 3584))).identity
    assert first.identity == _bucket(_island_query(rank=9)).identity
    assert first.identity == _bucket(_island_query(shape=(896, 7168))).identity
    assert first.identity == _bucket(_island_query(shape=(768, 7168))).identity
    assert first.grid != _bucket(_island_query(shape=(896, 7168))).grid
    assert first.grid == _bucket(_island_query(shape=(2048, 3584))).grid
    assert first.size_bytes == 14 << 20
    assert first.grid.upper_bytes == 14 << 20
    assert first.grid.band == 11
    small = _bucket(_island_query(shape=(39, 7168)))
    assert small.grid == _bucket(_island_query(shape=(40, 7168))).grid
    assert small.grid != _bucket(_island_query(shape=(44, 7168))).grid
    assert first.identity != _bucket(_island_query(inplace=True)).identity
    assert first.identity != _bucket(_island_query(alignment=128)).identity


@pytest.mark.parametrize(
    ("section", "field", "value"),
    (
        ("call", "blocks", 32),
        ("call", "wait_nanosleep_cycles", 8),
        (
            "call",
            "output",
            {
                "shape": (1024, 7168),
                "stride": (7168, 1),
                "dtype": "torch.bfloat16",
                "alignment": 256,
            },
        ),
        ("setup", "max_elements", 8388608),
        ("setup", "quarter_capacity", 1048576),
        ("setup", "slab_bytes", 104857600),
        ("setup", "stage_offset", 262144),
        ("setup", "part_offset", 524288),
        ("setup", "final_offset", 1048576),
        ("setup", "active_blocks_override", True),
    ),
)
def test_island_buckets_preserve_storage_and_launch_contract(section, field, value):
    from b12x.comm.pcie._collective_tuning import _bucket

    query = _island_query()
    payload = query.alternatives["island_rs"].to_dict()
    payload[section][field] = value
    changed = replace(query, alternatives=FrozenMapping({"island_rs": payload}))
    assert _bucket(query).identity != _bucket(changed).identity


def test_island_bucket_ignores_only_unpinned_participation_default():
    from b12x.comm.pcie._collective_tuning import _bucket

    query = _island_query()
    payload = query.alternatives["island_rs"].to_dict()
    payload["call"]["active_blocks"] = 8
    changed = replace(query, alternatives=FrozenMapping({"island_rs": payload}))
    assert _bucket(query).identity == _bucket(changed).identity
    payload["setup"]["active_blocks_override"] = True
    pinned = replace(query, alternatives=FrozenMapping({"island_rs": payload}))
    payload["call"]["active_blocks"] = 16
    other = replace(query, alternatives=FrozenMapping({"island_rs": payload}))
    assert _bucket(pinned).identity != _bucket(other).identity


def test_island_bucket_does_not_flatten_strided_inputs():
    from b12x.comm.pcie._collective_tuning import _bucket

    query = _island_query()
    payload = query.alternatives["island_rs"].to_dict()
    payload["call"]["inp"]["stride"] = (7169, 1)
    changed = replace(query, alternatives=FrozenMapping({"island_rs": payload}))
    assert _bucket(changed) is None


def test_island_explicit_thread_setting_remains_fixed():
    from b12x.comm.pcie._collective_tuning import TUNING
    from b12x.preparation import autotune_effort

    query = _island_query(threads=160, override=True)
    with autotune_effort("default"):
        configs = [
            config for _, config in TUNING.iterate(TUNING.configure(query, device=None))
        ]
    assert configs == [query.default]


@pytest.mark.parametrize("active", (0, 65, True))
def test_island_rejects_invalid_participation(active):
    from b12x.comm.pcie._tuning import PcieQuery, TUNING as NATIVE

    payload = _island_query().alternatives["island_rs"].to_dict()
    payload["call"]["active_blocks"] = active
    with pytest.raises(ValueError, match="participation"):
        NATIVE.validate_query(PcieQuery(**payload), None)


def test_island_explicit_grid_preserves_participation():
    from b12x.comm.pcie._collective_tuning import TUNING
    from b12x.preparation import autotune_effort

    query = _island_query()
    payload = query.alternatives["island_rs"].to_dict()
    payload["setup"]["blocks_override"] = True
    query = replace(query, alternatives=FrozenMapping({"island_rs": payload}))
    with autotune_effort("default"):
        configs = [c for _, c in TUNING.iterate(TUNING.configure(query, device=None))]
    assert {c.active_blocks for c in configs} == {16}
    assert {c.blocks for c in configs} == {64}
    assert len(configs) == 5


def test_island_non_power_of_two_participation_is_legal():
    from b12x.comm.pcie._collective_tuning import TUNING

    query = _island_query()
    TUNING.validate_config(query, replace(query.default, active_blocks=3), None)


def test_island_native_override_preserves_fixed_declaration():
    import torch
    from b12x.comm.pcie._preparation import plan
    from b12x.comm.pcie._tuning import PcieQuery, TUNING as NATIVE
    from b12x.comm.pcie._collective_tuning import TUNING as COLLECTIVE
    from b12x.comm.pcie.pcie_island_rs import PCIeIslandRSAllReduce
    from b12x.preparation import BackendConfig, ParameterBinding, autotune_effort

    # Declaration only: no allocator, process group, or CUDA context is needed.
    owner = object.__new__(PCIeIslandRSAllReduce)
    owner.device, owner.rank, owner.world_size = torch.device("cuda", 0), 0, 16
    owner.blocks = 64
    native = PcieQuery(**_island_query().alternatives["island_rs"])
    prepared = plan(native, runtime=owner)
    assert prepared.contract is COLLECTIVE
    assert set(prepared.query.alternatives) == {
        "island_rs",
        "island_rsag",
        "island_push",
        "island_push_rsag",
        "island_hybrid_rsag",
    }
    assert (
        prepared.query.alternatives["island_rsag"]["call"]["cross_island_rsag"] is True
    )
    assert (
        next(k for k in COLLECTIVE.knobs if k.name == "implementation").binding
        is ParameterBinding.COMPILE
    )
    with autotune_effort("default"):
        configs = [
            c
            for _, c in COLLECTIVE.iterate(
                COLLECTIVE.configure(prepared.query, device=None)
            )
        ]
    assert len(configs) == 175
    assert {c.submode for c in configs} == {""}
    fixed = plan(native, runtime=owner, override=BackendConfig(backend="native"))
    assert fixed.contract is NATIVE


def test_island_rank_signature_preserves_topology_and_aliasing():
    from b12x.comm.pcie._collective_tuning import TUNING, _collective_signature

    queries = [_island_query(rank) for rank in range(16)]
    for query in queries:
        TUNING.validate_query(query, None)
        assert _collective_signature(query) == _collective_signature(queries[0])
    assert _collective_signature(_island_query(inplace=True)) != _collective_signature(
        queries[0]
    )
    native = queries[1].alternatives["island_rs"].to_dict()
    native["setup"]["peer_ranks"] = queries[0].alternatives["island_rs"]["setup"][
        "peer_ranks"
    ]
    invalid = replace(queries[1], alternatives=FrozenMapping({"island_rs": native}))
    with pytest.raises(ValueError, match="peers differ"):
        TUNING.validate_query(invalid, None)


@pytest.mark.parametrize("shape", [(3, 1536), (513, 2560), (8,)])
@pytest.mark.parametrize("world", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("dtype", ("bfloat16", "float16"))
def test_plain_catalog_uses_storage_bounds_instead_of_shape_policy(shape, world, dtype):
    from math import prod
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        TUNING,
        oneshot_alternatives,
    )
    from b12x.comm.pcie._tuning import PcieQuery, TUNING as NATIVE
    from b12x.preparation import autotune_effort

    packs = prod(shape) // 8
    capacity = max(packs, 64)
    native = PcieQuery(
        surface="OneshotAllReduce.all_reduce",
        world_size=world,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                dtype=dtype,
                transport="pull",
                threads=256,
                blocks=8,
                eager_threads=256,
                eager_blocks=8,
                stage_input=True,
                size_packs=packs,
                remote_push_region_packs=capacity,
                payload_ready_region_packs=(1 + 2 * (world - 1)) * capacity,
            )
        ),
        setup=FrozenMapping(
            dict(
                shape=shape,
                variants=((False, 0), (True, 0), (True, 1)),
                eager_buffer_bytes=capacity * 16,
                eager_storage_shards=1 + 2 * (world - 1) + world,
            )
        ),
    )
    alternatives = oneshot_alternatives(native, object())
    expected = {"pull", "remote_push_ll", "remote_push_simple"}
    if world == 2:
        expected |= {"tp2_remote_push", "tp2_remote_push_simple"}
    if dtype == "bfloat16":
        expected |= {"remote_push_full", "remote_push_rsag"}
        if world == 8:
            expected |= {
                "tp8_island2_oneshot",
                "tp8_island2_rsag",
                "tp8_topo224_rsag",
            }
    assert set(alternatives) == expected
    query = CollectiveQuery(
        operation="all_reduce",
        world_size=world,
        rank=0,
        alternatives=FrozenMapping(
            {k: NATIVE.encode_query(v[0]) for k, v in alternatives.items()}
        ),
        default=CollectiveConfig(
            implementation="remote_push_ll", threads=128, blocks=36
        ),
    )
    with autotune_effort("default"):
        configs = [
            config for _, config in TUNING.iterate(TUNING.configure(query, device=None))
        ]
    assert {config.implementation for config in configs} == set(alternatives)
    assert all(1 <= config.blocks <= 36 for config in configs)
    assert (
        CollectiveConfig(implementation="remote_push_ll", threads=128, blocks=36)
        in configs
    )
    with pytest.raises(ValueError, match="parameter space"):
        TUNING.validate_config(
            query, CollectiveConfig(implementation="pull", threads=128, blocks=37), None
        )
    small = replace(
        native,
        call=FrozenMapping(
            {**native.call, "size_packs": 1, "remote_push_region_packs": 1}
        ),
        setup=FrozenMapping({**native.setup, "shape": (8,), "eager_buffer_bytes": 16}),
    )
    small_expected = {"pull", "remote_push_ll"}
    if world == 2:
        small_expected.add("tp2_remote_push")
    assert set(oneshot_alternatives(small, object())) == small_expected
    absent = replace(
        native, setup=FrozenMapping({**native.setup, "eager_storage_shards": 1})
    )
    assert set(oneshot_alternatives(absent, object())) == {"pull"}

    for default in {config.implementation: config for config in configs}.values():
        other = replace(query, default=default)
        with autotune_effort("default"):
            measured = {
                config
                for _, config in TUNING.iterate(TUNING.configure(other, device=None))
            }
        assert measured == set(configs)

    for world_size, rank in ((world, -1), (world, world), (5, 0)):
        with pytest.raises(ValueError, match="world size and rank"):
            TUNING.validate_query(
                replace(query, world_size=world_size, rank=rank), None
            )


@pytest.mark.parametrize(
    ("setup_flag", "reject_legacy"),
    [
        ({}, False),
        ({"sm89_w11b": True}, True),
        ({"sm89_w13c_oneshot": True}, True),
    ],
)
def test_sm89_tp8_setup_gates_hier4x2_sentinel_rsag_alternative(
    setup_flag, reject_legacy
):
    from b12x.comm.pcie._collective_tuning import oneshot_alternatives
    from b12x.comm.pcie._tuning import PcieQuery

    packs = 192
    capacity = 192
    world = 8
    native = PcieQuery(
        surface="OneshotAllReduce.all_reduce",
        world_size=world,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                dtype="bfloat16",
                transport="pull",
                threads=256,
                blocks=8,
                eager_threads=256,
                eager_blocks=8,
                stage_input=True,
                size_packs=packs,
                remote_push_region_packs=capacity,
                payload_ready_region_packs=(1 + 2 * (world - 1)) * capacity,
            )
        ),
        setup=FrozenMapping(
            dict(
                shape=(3, 512),
                variants=((False, 0), (True, 0), (True, 1)),
                eager_buffer_bytes=capacity * 16,
                eager_storage_shards=1 + 2 * (world - 1) + world,
                **setup_flag,
            )
        ),
    )
    for trimmed in (False, True):
        candidate = replace(
            native, call=FrozenMapping({**native.call, "has_live_rows": trimmed})
        )
        if reject_legacy:
            # A legacy opt-in must not resurrect the unqualified protocol.
            with pytest.raises(ValueError, match="unqualified PCIe 4\\+4"):
                oneshot_alternatives(candidate, object())
        else:
            assert "hier4x2_sentinel_rsag" not in oneshot_alternatives(
                candidate, object()
            )


def test_collective_signature_distinguishes_shapes_but_not_rank_ordinals():
    from b12x.comm.pcie._collective_tuning import (
        CollectiveConfig,
        CollectiveQuery,
        _collective_signature,
    )

    def query(rank, rows):
        return CollectiveQuery(
            operation="all_reduce",
            world_size=4,
            rank=rank,
            default=CollectiveConfig(implementation="pull", threads=256, blocks=16),
            alternatives=FrozenMapping(
                {
                    "pull": dict(
                        rank=rank,
                        world_size=4,
                        call=dict(shape=(rows, 5120), dtype="bf16", device_index=rank),
                        setup=dict(device_index=rank),
                    )
                }
            ),
        )

    assert _collective_signature(query(0, 8)) == _collective_signature(query(3, 8))
    assert _collective_signature(query(0, 8)) != _collective_signature(query(0, 16))


def test_collective_samples_control_repetitions_and_elimination(
    host_timing, monkeypatch
):
    from b12x.preparation import _measurement

    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 64)
    schedules, counts = [], []
    for rank in range(2):
        timers = (_Timer(1 if rank == 0 else 8), _Timer(4 if rank == 0 else 2))
        schedule = []

        def reduce(indices, turn, repetition, samples):
            schedule.append((indices, turn, repetition))
            yield "exchange"
            return tuple((8.0 if index == 0 else 4.0,) for index in indices)

        prepared = _race(timers)
        steps = measure_race_steps(
            prepared, device_ordinal=0, rounds=7, eliminate=True, sample_exchange=reduce
        )
        while True:
            try:
                next(steps)
            except StopIteration as result:
                assert result.value.latencies_us == (8.0, 4.0)
                break
        schedules.append(schedule)
        counts.append(tuple(timer.replays for timer in timers))
    assert schedules[0] == schedules[1]
    assert counts[0] == counts[1] == (8, 48)


@pytest.mark.parametrize("rounds", (1, 2, 3))
def test_collective_low_round_budgets_keep_equal_coverage(host_timing, rounds):
    from b12x.preparation import _measurement

    timers = (_Timer(8.0), _Timer(4.0))
    observed = []

    def exchange(indices, turn, repetition, samples):
        observed.append((indices, turn))
        yield "exchange"
        return samples

    result = _measurement._consume(
        measure_race_steps(
            _race(timers),
            device_ordinal=0,
            rounds=rounds,
            eliminate=True,
            sample_exchange=exchange,
        )
    )

    assert result.latencies_us == (8.0, 4.0)
    assert tuple(timer.replays for timer in timers) == (rounds, rounds)
    assert {turn for _, turn in observed} == set(range(rounds))
    assert all(set(indices) == {0, 1} for indices, _ in observed)


def _adaptive_measure(timers, sample_exchange=None, *, rounds=15):
    def identity(indices, turn, repetition, samples):
        yield
        return samples

    prepared = _race(timers)
    steps = measure_race_steps(
        prepared,
        device_ordinal=0,
        rounds=rounds,
        eliminate=True,
        adaptive_collective_pair=True,
        adaptive_repeats=False,
        sample_exchange=sample_exchange or identity,
    )
    while True:
        try:
            next(steps)
        except StopIteration as result:
            return prepared, result.value


@pytest.mark.parametrize("difference", (-2.0, 2.0))
def test_adaptive_collective_clear_pair_stops_after_three_rounds(
    host_timing, difference
):
    timers = (_Timer(10.0), _Timer(10.0 + difference))
    prepared, result = _adaptive_measure(timers)
    assert prepared.completed_rounds == 3
    assert tuple(timer.replays for timer in timers) == (3, 3)
    assert result.latencies_us == (10.0, 10.0 + difference)


def test_adaptive_collective_noisy_pair_collects_more_rounds(host_timing):
    timers = (_Timer(10.0), _Timer(9.0, 11.0, 10.0, *([11.0] * 12)))
    prepared, result = _adaptive_measure(timers)
    assert 3 < prepared.completed_rounds <= 15
    assert timers[0].replays == timers[1].replays == prepared.completed_rounds
    assert result.latencies_us == (10.0, 11.0)


def test_adaptive_collective_exact_tie_reaches_bound(host_timing):
    timers = (_Timer(10.0), _Timer(10.0))
    prepared, result = _adaptive_measure(timers)
    assert prepared.completed_rounds == prepared.planned_rounds == 15
    assert tuple(timer.replays for timer in timers) == (15, 15)
    assert result.latencies_us == (10.0, 10.0)


def test_adaptive_collective_mean_cannot_override_opposite_median():
    from b12x.preparation._measurement import _collective_pair_separated

    first = [100.0 * (index + 1) for index in range(15)]
    second = [value + 10 for value in first]
    second[7] = first[7] - 20
    assert sum(second) > sum(first)
    assert sorted(second)[7] < sorted(first)[7]
    assert not _collective_pair_separated((first, second))


def test_adaptive_collective_rank_reduction_controls_shared_stopping(host_timing):
    schedules = []
    for rank in range(2):
        schedule = []

        def reduce(indices, turn, repetition, samples):
            schedule.append((indices, turn, repetition))
            yield
            return tuple(
                (10.0 if index == 0 else (9.0, 11.0, 10.0)[turn % 3],)
                for index in indices
            )

        prepared, _ = _adaptive_measure(
            (_Timer(1.0 + rank * 50), _Timer(20.0 - rank * 10)), reduce
        )
        assert prepared.completed_rounds == 15
        schedules.append(schedule)
    assert schedules[0] == schedules[1]


@pytest.mark.parametrize("failure", ("cancel", "close"))
def test_adaptive_collective_extended_race_closes_resources(
    host_timing, monkeypatch, failure
):
    from contextlib import nullcontext
    from threading import Event
    from types import SimpleNamespace
    from b12x.preparation import _measurement
    from b12x.preparation._collective import _Cancelled
    from b12x.preparation.session import PreparationJob

    closed = []
    timers = (_Timer(10.0), _Timer(10.0))
    for index, timer in enumerate(timers):
        timer.close = lambda index=index: closed.append(index)
    prepared = _race(timers)

    def prepare(*args, **kwargs):
        return prepared
        yield

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    job = PreparationJob.__new__(PreparationJob)
    job.session = SimpleNamespace(
        device=SimpleNamespace(ordinal=0),
        samples=2,
        rounds=15,
        cache_policy="cold",
        _stop=Event(),
        _pool=None,
    )
    job._race_eviction = object()
    job._timing = SimpleNamespace(span=lambda name: nullcontext())

    def exchange(indices, turn, repetition, samples):
        if failure == "cancel" and turn == 3:
            raise _Cancelled
        yield
        return samples

    steps = job._measure(
        [SimpleNamespace(call=timer.call) for timer in timers],
        champion=True,
        adaptive_collective_pair=True,
        sample_exchange=exchange,
    )
    if failure == "cancel":
        with pytest.raises(_Cancelled):
            while True:
                next(steps)
    else:
        while prepared.completed_rounds < 3:
            next(steps)
        steps.close()
    assert prepared._closed
    assert sorted(closed) == [0, 1]


@pytest.mark.parametrize("rounds", (1, 2, 4, 7, 20))
def test_adaptive_collective_explicit_round_limit(host_timing, rounds):
    timers = (_Timer(10.0), _Timer(10.0))
    prepared, _ = _adaptive_measure(timers, rounds=rounds)
    assert prepared.completed_rounds == min(rounds, 15)
    assert tuple(timer.replays for timer in timers) == (min(rounds, 15),) * 2


@pytest.mark.parametrize("cached", [(), (3,), (3, 5, 7)])
def test_preparation_progress_counts_collective_and_local_measurements(
    tmp_path, monkeypatch, cached
):
    from b12x.preparation import PreparedCall
    from b12x.preparation import _collective
    from .test_defaults import Query, contract
    from .test_session import _deterministic_timer, session

    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        _collective, "capture_benchmark_call", lambda call, **kwargs: call
    )

    def requests(rows):
        items = []
        for row in rows:
            tuning = contract(values=(1, 2, 4))
            collective = None
            if row != 7:
                tuning = replace(tuning, collective_signature=lambda query: query.rows)
                collective = CollectiveRequirement(f"group/{row}", (0, 1))
            item = request(
                name=f"rows-{row}",
                tuning=tuning,
                collective=collective,
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
            )
            items.append(replace(item, plan=replace(item.plan, query=Query(row))))
        return tuple(items)

    def coordinate(progress):
        if progress.ready_collective_tuning is not None:
            exchange = progress.ready_collective_tuning
            return (exchange, exchange)
        if progress.ready_collectives:
            return progress.ready_collectives[0].key
        return None

    if cached:
        with session(tmp_path) as engine:
            engine.prepare(requests(cached), coordinator=coordinate)
    snapshots = []
    with session(tmp_path) as engine:
        result = engine.prepare(
            requests((3, 5, 7)), coordinator=coordinate, progress=snapshots.append
        )
        expected = 3 * (3 - len(cached))
        assert result.benchmarked_candidates == expected
        assert result.cache_hits == len(cached)
        assert result.restored_candidates == 0
        for row in (3, 5, 7):
            assert result.selections[f"rows-{row}"].source == (
                "cached" if row in cached else "tuned"
            )
        final = snapshots[-1]
        assert final.completed_candidates == final.total_candidates == expected
        assert all(
            snapshot.completed_candidates <= snapshot.total_candidates
            for snapshot in snapshots
            if snapshot.total_candidates is not None
        )


def test_cancelled_collective_progress_retains_completed_measurements(
    tmp_path, monkeypatch
):
    from b12x.preparation import PreparedCall
    from b12x.preparation import _collective
    from .test_defaults import contract
    from .test_session import _deterministic_timer, session

    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        _collective, "capture_benchmark_call", lambda call, **kwargs: call
    )
    item = request(
        name="partial",
        tuning=replace(contract(), collective_signature=lambda query: query.rows),
        collective=CollectiveRequirement("group/partial", (0, 1)),
        benchmark=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )

    def coordinate(progress):
        exchange = progress.ready_collective_tuning
        if exchange is not None:
            if exchange.step == "bound/1":
                exchange = replace(
                    exchange,
                    payload=FrozenMapping({**exchange.payload, "cancel": True}),
                )
            return (exchange, exchange)
        if progress.ready_collectives:
            return progress.ready_collectives[0].key
        return None

    snapshots = []
    with session(tmp_path) as engine:
        result = engine.prepare(
            (item,), coordinator=coordinate, progress=snapshots.append
        )
        assert result.selections["partial"].source == "default"
        assert result.benchmarked_candidates == 1
        assert snapshots[-1].completed_candidates == snapshots[-1].total_candidates == 1


@pytest.mark.parametrize(
    "transport,expected_fused",
    [
        ("remote_push_full", "remote_push_full"),
        ("remote_push_rsag", "remote_push_rsag"),
        ("tp8_island2_oneshot", "remote_push_full"),
        ("tp8_island2_rsag", "remote_push_rsag"),
        ("tp8_topo224_rsag", "remote_push_rsag"),
    ],
)
def test_tp8_ro_prepared_rows_accepts_tp8_payload_ready_transports(
    transport, expected_fused
):
    from types import SimpleNamespace

    from b12x.comm.pcie.island_row import TP8RoRowReduction, prepared_rows
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
    from b12x.preparation import DeviceIdentity

    owner = object.__new__(PCIeOneshotAllReduce)
    owner.world_size = 8
    owner._ptr = 1
    owner._ext = SimpleNamespace(
        _state=lambda _ptr: SimpleNamespace(
            eager_tables=(0x1000,),
            eager_buffer_bytes=65536,
            plain_payload_ready_region_packs=128,
            sharded_eager_storage=True,
            transport_policy=(0, 0, 0),
        )
    )
    state = SimpleNamespace(
        runtime=owner,
        query=SimpleNamespace(
            call={
                "transport": transport,
                "payload_ready_region_packs": 128,
                "blocks": 16,
                "threads": 256,
            },
            setup={
                "dtype": "bfloat16",
                "shape": (4, 7168),
                "stride": (7168, 1),
            },
        ),
    )
    identity = DeviceIdentity("nvidia", (12, 0), 188, "test device")
    plan = SimpleNamespace(
        prepared=SimpleNamespace(
            device=SimpleNamespace(identity=identity),
            state=state,
        )
    )
    layout = prepared_rows(plan, rows=4, width=7168, threads=256)
    assert isinstance(layout, TP8RoRowReduction)
    assert layout.transport == expected_fused
    assert layout.plain_region_packs == 128
    assert layout.plain_capacity_packs == 4096
