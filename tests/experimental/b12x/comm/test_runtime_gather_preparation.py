"""Selected gather plans validate exact layouts and channel-owned receive storage."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.comm.pcie._gather_preparation import plan, selected_gather_profile
from b12x.comm.pcie._tuning import PcieQuery, TUNING
from b12x.preparation import FrozenMapping


def query():
    return PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=4,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                shape=(64, 1, 64),
                stride=(64, 64, 1),
                out_shape=(64, 4, 64),
                out_stride=(256, 64, 1),
                dtype="torch.bfloat16",
                threads=128,
                block_limit=8,
                active_blocks=8,
                submode="barrier",
                gather_transport="selected_ring",
                disjoint_output=True,
                pack_aligned=True,
            )
        ),
        setup=FrozenMapping(
            dict(
                max_batch_size=256,
                total_heads=4,
                query_head_dim=64,
                exchange_chunks=64,
                exchange_offset=131072,
                slot_bytes=262144,
                exchange_counter_offset=524288,
            )
        ),
    )


def runtime_for_query(q):
    import torch

    return SimpleNamespace(
        device=torch.device("cpu"),
        rank=q.rank,
        world_size=q.world_size,
        max_batch_size=q.setup["max_batch_size"],
        total_heads=q.setup["total_heads"],
        query_head_dim=q.setup["query_head_dim"],
        _slot_bytes=q.setup["slot_bytes"],
        _exchange_chunks=q.setup["exchange_chunks"],
        _exchange_offset=q.setup["exchange_offset"],
        _exchange_counter_offset=q.setup["exchange_counter_offset"],
        _owned_buffers=(),
    )


@pytest.mark.parametrize(
    "operation, alternative",
    [("all_gather_heads", "dcp_ring"), ("lse_reduce_scatter", "dcp_pairwise")],
)
def test_tp4_transport_race_retains_direct_candidate_and_default(
    operation, alternative
):
    from b12x.comm.pcie._preparation import plan as collective_plan
    from b12x.preparation import DeviceIdentity, autotune_effort

    q = query()
    q = replace(
        q,
        surface=f"DcpAllToAll.{operation}",
        call=FrozenMapping(
            dict(q.call, gather_transport="barrier", submode="", active_blocks=0)
        ),
        setup=FrozenMapping(dict(q.setup, threads_override=0, blocks_override=0)),
    )
    prepared = collective_plan(q, runtime=runtime_for_query(q))
    assert prepared.contract.collective_bucket(prepared.query) is None
    expected = {"dcp", alternative}
    if operation == "all_gather_heads":
        expected.update({"dcp_recursive_pix_last", "dcp_switch_push"})
    assert set(prepared.query.alternatives) == expected
    assert prepared.query.default.implementation == "dcp"
    device = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    with autotune_effort("default"):
        configs = [
            config
            for _, config in prepared.contract.iterate(
                prepared.contract.configure(prepared.query, device=device)
            )
        ]
    assert {config.implementation for config in configs} == expected
    assert {c.threads for c in configs if c.implementation == alternative} == (
        {128, 512} if alternative == "dcp_ring" else {128}
    )
    with autotune_effort("off"):
        configured = prepared.contract.configure(prepared.query, device=device)
    assert configured.default == prepared.query.default


@pytest.mark.parametrize(
    "changes",
    [
        {"shape": (64, 64)},
        {"shape": (0, 1, 64)},
        {"dtype": "torch.float32"},
        {"out_stride": (256, 1, 4)},
        {"pack_aligned": False},
        {"disjoint_output": False},
        {"active_blocks": 33},
        {"submode": "pull"},
        {"threads": 96},
        {"shape": (512, 1, 64)},
        {"shape": (64, 2, 64)},
    ],
)
def test_selected_gather_rejects_incompatible_call(changes):
    q = query()
    with pytest.raises(ValueError):
        TUNING.validate_query(
            replace(q, call=FrozenMapping(dict(q.call, **changes))), None
        )


def test_selected_gather_requires_matching_receive_owner():
    q = query()
    TUNING.validate_query(q, None)
    runtime = runtime_for_query(q)
    runtime._exchange_chunks = 32
    with pytest.raises(ValueError, match="exchange_chunks differs"):
        plan(q, runtime=runtime, invocation=FrozenMapping(), override=None)


@pytest.mark.parametrize("world", [2, 4, 8, 9, 10, 12, 16])
@pytest.mark.parametrize("threads", [32, 64, 128, 256, 512])
@pytest.mark.parametrize(
    "transport", ["selected_phased_barrier", "selected_phased_push"]
)
def test_phased_gather_requires_a_complete_cluster(world, threads, transport):
    q = query()
    q = replace(
        q,
        world_size=world,
        setup=FrozenMapping(dict(q.setup, total_heads=world)),
        call=FrozenMapping(
            dict(
                q.call,
                threads=threads,
                block_limit=8,
                active_blocks=8,
                out_shape=(64, world, 64),
                out_stride=(world * 64, 64, 1),
                gather_transport=transport,
            )
        ),
    )
    TUNING.validate_query(q, None)
    assert selected_gather_profile(transport, 8, "barrier", 8) == 8
    for blocks, active in ((8, 1), (8, 4), (16, 8), (64, 8), (7, 7), (8, 9)):
        with pytest.raises(ValueError):
            TUNING.validate_query(
                replace(
                    q,
                    call=FrozenMapping(
                        dict(q.call, block_limit=blocks, active_blocks=active)
                    ),
                ),
                None,
            )


@pytest.mark.parametrize("origin", [0, 1])
@pytest.mark.parametrize("entered", [False, True])
@pytest.mark.parametrize(
    "transport",
    [
        "selected_ring",
        "selected_recursive",
        "selected_recursive_ready",
        "selected_phased_barrier",
        "selected_phased_push",
    ],
)
def test_selected_calls_preserve_the_channel_bank_origin(origin, entered, transport):
    import torch
    from b12x.comm.pcie._gather_preparation import SelectedGatherState

    runtime = SimpleNamespace(
        _device_slot_selection=entered,
        _next_slot=1 - origin if entered else origin,
        _graph_base_slot=origin if entered else 0,
        _staging_ptrs=((0x10000, 0x20000), (0x11000, 0x21000)),
        _signal_ptrs=(0x30000, 0x40000),
        _slot_bytes=4096,
        _exchange_offset=1024,
        _exchange_counter_offset=8192,
    )
    source = torch.zeros((1, 1, 64), dtype=torch.bfloat16)
    output = torch.empty((1, 2, 64), dtype=source.dtype)
    q = replace(
        query(),
        call=FrozenMapping(
            dict(
                query().call,
                shape=tuple(source.shape),
                dtype=str(source.dtype),
                gather_transport=transport,
            )
        ),
    )
    launches = []
    state = SelectedGatherState(
        q,
        runtime,
        lambda *args: launches.append(args),
        torch.zeros(1, dtype=torch.uint32),
    )
    state.run_selected(source, output)
    runtime._next_slot ^= 1
    state.run_selected(source, output)
    bank = origin
    assert len(launches) == 2
    for args in launches:
        assert args[3] == runtime._staging_ptrs[bank]
        assert args[6] == (4096 if bank == 0 else -4096)
        assert args[7:] == (1024, 8192)
    assert runtime._device_slot_selection and runtime._graph_base_slot == origin


@pytest.mark.parametrize(
    "transport", ["selected_ring", "selected_recursive", "selected_recursive_ready"]
)
def test_pairwise_gather_requires_its_explicit_geometry(transport):
    q = query()
    q = replace(
        q,
        world_size=16,
        setup=FrozenMapping(dict(q.setup, total_heads=16)),
        call=FrozenMapping(
            dict(
                q.call,
                gather_transport=transport,
                threads=128,
                block_limit=8,
                active_blocks=8,
                out_shape=(64, 16, 64),
                out_stride=(1024, 64, 1),
            )
        ),
    )
    TUNING.validate_query(q, None)
    assert selected_gather_profile(transport, 8, "barrier", 8) == 8
    for change in (
        {"threads": 32},
        {"threads": 256 if transport == "selected_ring" else 512},
        {"active_blocks": 7},
        {"block_limit": 16},
        {"submode": "word_exchange"},
    ):
        with pytest.raises(ValueError):
            TUNING.validate_query(
                replace(q, call=FrozenMapping(dict(q.call, **change))), None
            )
    for world in (2, 4, 8, 12):
        candidate = replace(q, world_size=world)
        if transport == "selected_ring" and world in (4, 8):
            candidate = replace(
                candidate,
                setup=FrozenMapping(dict(q.setup, total_heads=world)),
                call=FrozenMapping(
                    dict(
                        candidate.call,
                        out_shape=(64, world, 64),
                        out_stride=(world * 64, 64, 1),
                    )
                ),
            )
            TUNING.validate_query(candidate, None)
            TUNING.validate_query(
                replace(
                    candidate, call=FrozenMapping(dict(candidate.call, threads=512))
                ),
                None,
            )
        else:
            with pytest.raises(ValueError):
                TUNING.validate_query(candidate, None)


def varlen_query():
    return PcieQuery(
        surface="DcpAllToAll.all_gather_varlen",
        world_size=4,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(dict(capacity=131072, bank_bytes=16384)),
        setup=FrozenMapping(
            dict(slot_bytes=32768, exchange_chunks=1, exchange_offset=16640)
        ),
    )


@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_varlen_gather_admits_qualified_worlds(world):
    q = replace(varlen_query(), world_size=world)
    if world in (2, 4):
        TUNING.validate_query(q, None)
    else:
        with pytest.raises(ValueError, match="supports world sizes"):
            TUNING.validate_query(q, None)


@pytest.mark.parametrize("bank", [0, 16383, 32768, 49152])
def test_varlen_gather_rejects_incomplete_or_overlapping_bank(bank):
    q = varlen_query()
    with pytest.raises(ValueError, match="complete CTA bank"):
        TUNING.validate_query(
            replace(q, call=FrozenMapping(dict(q.call, bank_bytes=bank))), None
        )


@pytest.mark.parametrize("field", ["slot_bytes", "exchange_chunks", "exchange_offset"])
def test_varlen_gather_requires_matching_receive_owner(field):
    from b12x.comm.pcie._gather_preparation import varlen_plan

    q = varlen_query()
    runtime = SimpleNamespace(**{"_" + key: value for key, value in q.setup.items()})
    setattr(runtime, "_" + field, q.setup[field] + 1)
    with pytest.raises(ValueError, match=field + " differs"):
        varlen_plan(q, runtime=runtime, invocation=FrozenMapping(), override=None)


def test_varlen_gather_requires_own_output_row(monkeypatch):
    from contextlib import nullcontext
    import torch
    from b12x.comm.pcie import pcie_dcp_a2a as module

    owner = object.__new__(module.PCIeDCPA2A)
    owner.device, owner.rank, owner._closed = torch.device("cpu"), 0, False
    from b12x.comm.pcie._gather_preparation import VarlenGatherState

    owner.world_size = 4
    state = VarlenGatherState(None, owner, None)
    monkeypatch.setattr(module, "require_prepared", lambda *args: state)
    monkeypatch.setattr(module, "_device_guard", lambda device: nullcontext())
    out = torch.zeros((4, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="in-place output row"):
        owner.all_gather_varlen(
            out[0].clone(), torch.zeros(4, dtype=torch.int64), out=out, plan=None
        )
    with pytest.raises(ValueError, match="contiguous CUDA byte rows"):
        owner.all_gather_varlen(
            out[0], torch.zeros(4, dtype=torch.int64), out=out[0], plan=None
        )
    from b12x.comm.pcie._gather_preparation import SelectedGatherState

    head_state = SelectedGatherState(None, owner, None, None)
    monkeypatch.setattr(module, "require_prepared", lambda *args: head_state)
    with pytest.raises(
        ValueError, match="variable gather plan belongs to another channel"
    ):
        owner.all_gather_varlen(
            out[0], torch.zeros(4, dtype=torch.int64), out=out, plan=None
        )
    owner._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        owner.all_gather_varlen(
            out[0], torch.zeros(4, dtype=torch.int64), out=out, plan=None
        )


@pytest.mark.parametrize(
    "surface", ["PCIeTwoShotBF16.all_reduce", "DcpAllToAll.lse_reduce_scatter"]
)
@pytest.mark.parametrize(
    "changes", [{"world_size": 2}, {"world_size": 8}, {"threads": 256}]
)
def test_pairwise_requires_tp4_cluster_geometry(surface, changes):
    call = dict(
        threads=128,
        block_limit=8,
        transport="push",
        payload_schedule="pairwise",
    )
    world = changes.get("world_size", 4)
    if "threads" in changes:
        call["threads"] = changes["threads"]
    q = PcieQuery(
        surface=surface,
        world_size=world,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(call),
        setup=FrozenMapping(),
    )
    with pytest.raises(ValueError, match="pairwise"):
        TUNING.validate_query(q, None)


@pytest.mark.parametrize(
    "kib,world,ada,flags,expected",
    [
        (16, 8, True, {}, (256, 1)),
        (32, 8, True, {}, (256, 2)),
        (64, 8, True, {}, (512, 4)),
        (128, 8, True, {}, (512, 16)),
        (2048, 8, True, {}, (512, 16)),
        (128, 8, False, {}, (256, 16)),
        (128, 4, True, {}, (256, 16)),
        (128, 8, True, {"has_gate": True}, (256, 1)),
        (128, 8, True, {"threads": 128}, (128, 1)),
        (128, 8, True, {"block_limit": 7}, (256, 7)),
        (128, 8, True, {"gather_pull": True}, (256, 1)),
        (128, 8, True, {"rank_major_out": True}, (256, 1)),
    ],
)
def test_ada_head_gather_defaults_follow_payload(monkeypatch, kib, world, ada, flags, expected):
    import torch
    from b12x._lib import gating
    from b12x.comm.pcie import _dcp_preparation

    monkeypatch.setattr(gating, "is_sm89", lambda device: ada)
    owner = SimpleNamespace(
        world_size=world, rank=0, device=torch.device("cpu"), max_batch_size=128,
        heads_per_rank=1, total_heads=world, head_dim=8192, query_head_dim=8192,
        _signal_ptrs=(0,) * world, _threads_override=0, _block_limit_override=0,
        _slot_bytes=1 << 24,
        _resolve_launch_config=lambda **kw: (kw["threads"], kw["block_limit"]),
    )
    src = torch.empty((kib // 16, 1, 8192), dtype=torch.bfloat16)
    plan = _dcp_preparation.query_from_runtime(
        owner, surface="DcpAllToAll.all_gather_heads", call={"local_input": src, **flags}
    )
    assert (plan.call["threads"], plan.call["block_limit"]) == expected
