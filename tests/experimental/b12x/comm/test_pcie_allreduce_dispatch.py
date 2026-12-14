"""Output compatibility and coordinated setup for the PCIe dispatcher."""

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import pcie_allreduce as dispatch
from b12x.comm.pcie import pcie_oneshot as oneshot
from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16


@pytest.mark.parametrize(
    "nbytes, expected",
    (
        (16, "remote_push_full"),
        (24576, "remote_push_full"),
        (24592, "remote_push_rsag"),
        (655360, "remote_push_rsag"),
        (2097168, "remote_push_rsag"),
    ),
)
def test_payload_ready_graph_plan_requires_owned_incoming_storage(nbytes, expected):
    native = SimpleNamespace(
        world_size=4,
        eager_tables=(256, 512),
        eager_buffer_bytes=4 << 20,
        plain_payload_ready_region_packs=4 * (4 << 20) // 16,
        transport_policy=(False, True, True, True, True),
    )
    inp = torch.empty(nbytes // 2, dtype=torch.bfloat16)
    config = oneshot._CuTeOneshotBackend._plain_launch_config
    expected_threads = 512 if nbytes >= (1 << 20) else 256
    assert config(native, inp, graph_channel=True) == (expected, expected_threads, 16)
    assert config(native, inp, graph_channel=False)[0] == "pull"
    assert config(native, inp.to(torch.float16), graph_channel=True)[0] == "pull"
    native.plain_payload_ready_region_packs = 0
    assert config(native, inp, graph_channel=True)[0] == "pull"


def _runtime():
    runtime = object.__new__(PCIeTwoShotBF16)
    runtime.device = torch.device("cpu")
    runtime.world_size = 4
    runtime.row_elems = 8
    runtime.max_rows = (2 << 20) // 16
    runtime._closed = False
    return runtime


@pytest.mark.parametrize(
    "nbytes",
    (
        65536 - 64,
        65536,
        65536 + 64,
        640 << 10,
        (640 << 10) + 64,
        2 << 20,
        (2 << 20) + 64,
    ),
)
@pytest.mark.parametrize("payload_ready", (False, True))
def test_output_aware_twoshot_size_band(nbytes, payload_ready):
    primary = SimpleNamespace(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        max_size=(2 << 20) + 64,
        _sentinel_supported=payload_ready,
        _transport_policy=(False, True, True, True, True),
    )
    manager = dispatch.PCIeAllReduce(
        primary, "oneshot", bf16_twoshot=_runtime(), algorithm_override="auto"
    )
    inp = torch.empty(nbytes // 2, dtype=torch.bfloat16)
    out = torch.empty_like(inp)
    from b12x.comm.pcie._allreduce_policy import (
        BF16_TWOSHOT_MAX_BYTES,
        BF16_TWOSHOT_MIN_BYTES,
        TP4_RSAG_MAX_BYTES,
    )

    expected = (
        nbytes > TP4_RSAG_MAX_BYTES
        if payload_ready
        else nbytes >= BF16_TWOSHOT_MIN_BYTES
    ) and nbytes <= BF16_TWOSHOT_MAX_BYTES
    assert manager._use_bf16_twoshot(inp, out) == expected
    assert manager._use_bf16_twoshot(inp, None) == expected
    assert not manager._use_bf16_twoshot(inp, inp)


def test_twoshot_rejects_partially_overlapping_output():
    primary = SimpleNamespace(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        max_size=2 << 20,
        _sentinel_supported=False,
        _transport_policy=(False, True, True, True, True),
    )
    manager = dispatch.PCIeAllReduce(
        primary, "oneshot", bf16_twoshot=_runtime(), algorithm_override="auto"
    )
    storage = torch.empty(32768 + 8, dtype=torch.bfloat16)
    assert not manager._use_bf16_twoshot(storage[:-8], storage[8:])
    assert not manager._use_bf16_twoshot(
        storage[:-8], torch.empty(128, 256, dtype=torch.bfloat16)
    )
    assert not manager._use_bf16_twoshot(
        storage[:-8], torch.empty(32768, dtype=torch.float16)
    )


@pytest.mark.parametrize("failure", ("local", "peer", "construction"))
def test_setup_failure_closes_existing_runtime(monkeypatch, failure):
    closed = []
    runtime = SimpleNamespace(
        device=torch.device("cuda:0"), close=lambda: closed.append(True)
    )
    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 4)
    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool,
        "from_exchange_group",
        lambda **kwargs: runtime,
    )
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
    )

    def visible_sms(device):
        if failure == "local":
            raise RuntimeError("injected capability failure")
        return 64

    monkeypatch.setattr(dispatch, "get_visible_sm_count", visible_sms)

    def exchange(local_error, **kwargs):
        if failure == "local":
            assert str(local_error) == "injected capability failure"
            return ((str(local_error),), (), (), ())
        assert local_error is None
        return (
            ((), ("injected peer capability failure",), (), ())
            if failure == "peer"
            else ((),) * 4
        )

    monkeypatch.setattr(oneshot, "_exchange_setup_failures", exchange)

    def gather(count, group):
        assert failure == "construction", (
            "SM exchange must follow successful capability setup"
        )
        return [count] * 4

    monkeypatch.setattr(dispatch, "_broadcast_gather_object", gather)

    def construct(**kwargs):
        raise RuntimeError("injected construction failure")

    monkeypatch.setattr(dispatch.PCIeTwoShotBF16, "from_exchange_group", construct)
    with pytest.raises(RuntimeError, match="injected"):
        dispatch.PCIeAllReduce.from_exchange_group(
            exchange_group=object(), device="cuda:0", single_channel=True
        )
    assert closed == [True]


@pytest.mark.parametrize(
    "counts, expected", (([64] * 4, True), ([64, 63, 64, 64], False))
)
def test_capability_requires_resident_grid_on_every_rank(monkeypatch, counts, expected):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=64),
    )
    monkeypatch.setattr(
        oneshot, "_exchange_setup_failures", lambda *args, **kwargs: ((),) * 4
    )
    monkeypatch.setattr(dispatch, "_broadcast_gather_object", lambda *args: counts)
    assert (
        dispatch._bf16_twoshot_supported(
            exchange_group=object(), device="cuda:0", world_size=4
        )
        == expected
    )


@pytest.mark.parametrize("world", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("capacity", (16, 65552, (2 << 20) + 16))
def test_direct_manager_provisions_twoshot_for_full_capacity(
    monkeypatch, world, capacity
):
    runtime = SimpleNamespace(rank=0, world_size=world, device=torch.device("cpu"))
    provisioned = []
    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool,
        "from_exchange_group",
        lambda **kwargs: runtime,
    )
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
    )
    monkeypatch.setattr(dispatch, "_bf16_twoshot_supported", lambda **kwargs: True)

    def construct(**kwargs):
        provisioned.append(kwargs)
        return object()

    monkeypatch.setattr(dispatch.PCIeTwoShotBF16, "from_exchange_group", construct)
    manager = dispatch.PCIeAllReduce.from_exchange_group(
        exchange_group=object(),
        device="cpu",
        single_channel=True,
        max_size=capacity,
        eager_buffer_bytes=capacity,
    )
    assert manager.algorithm == "oneshot"
    assert provisioned[0]["max_rows"] == (capacity + 15) // 16
    assert provisioned[0]["row_elems"] == 8


@pytest.mark.parametrize("world", (2, 3, 6, 8))
def test_provisioning_preserves_disabled_tuning_default(world):
    primary = SimpleNamespace(rank=0, world_size=world, device=torch.device("cpu"))
    manager = dispatch.PCIeAllReduce(
        primary, "oneshot", bf16_twoshot=object(), algorithm_override="auto"
    )
    assert not manager._use_bf16_twoshot(torch.empty(1, dtype=torch.bfloat16), None)


@pytest.mark.parametrize("failure", (None, "mapping", "unrelated", "cleanup"))
def test_tp10_auto_uses_actual_mapping_verdict(monkeypatch, failure):
    calls = []
    direct = SimpleNamespace(rank=0, world_size=10, device=torch.device("cpu"))
    hierarchical = SimpleNamespace(rank=0, world_size=10, device=torch.device("cpu"))
    error = (
        dispatch.DirectMappingUnavailable("peer mappings unavailable")
        if failure == "mapping"
        else RuntimeError("retained cleanup" if failure == "cleanup" else "unrelated")
    )
    if failure == "cleanup":
        error.retryable_setup = object()

    def construct(**kwargs):
        calls.append("direct")
        if failure:
            raise error
        return direct

    def hierarchy(**kwargs):
        calls.append("hierarchical")
        return hierarchical

    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 10)
    monkeypatch.setattr(dispatch, "_algorithm_override", lambda: "auto")
    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool, "from_exchange_group", construct
    )
    monkeypatch.setattr(dispatch, "PCIeHierarchicalAllReduce", hierarchy)
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
    )
    monkeypatch.setattr(dispatch, "_bf16_twoshot_supported", lambda **kwargs: False)
    if failure in ("unrelated", "cleanup"):
        with pytest.raises(RuntimeError) as caught:
            dispatch.PCIeAllReduce.from_exchange_group(
                exchange_group=object(), device="cpu", single_channel=True
            )
        assert caught.value is error
        assert calls == ["direct"]
    else:
        manager = dispatch.PCIeAllReduce.from_exchange_group(
            exchange_group=object(), device="cpu", single_channel=True
        )
        assert manager._runtime is (hierarchical if failure else direct)
        assert manager.algorithm == ("hierarchical" if failure else "oneshot")
        assert calls == (["direct", "hierarchical"] if failure else ["direct"])


@pytest.mark.parametrize(
    "override, single_channel",
    (("hierarchical", True), ("island_rs", True), ("auto", False)),
)
def test_tp10_unqualified_declarations_preserve_hierarchy(
    monkeypatch, override, single_channel
):
    runtime = SimpleNamespace(rank=0, world_size=10, device=torch.device("cpu"))
    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 10)
    monkeypatch.setattr(dispatch, "_algorithm_override", lambda: override)
    monkeypatch.setattr(dispatch, "PCIeHierarchicalAllReduce", lambda **kwargs: runtime)
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
    )

    def unexpected(**kwargs):
        pytest.fail("direct provisioning must not run")

    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool, "from_exchange_group", unexpected
    )
    manager = dispatch.PCIeAllReduce.from_exchange_group(
        exchange_group=object(), device="cpu", single_channel=single_channel
    )
    assert manager._runtime is runtime
    assert manager.algorithm == "hierarchical"


def _oneshot_plan_runtime(world):
    native = SimpleNamespace(
        eager_buffer_bytes=16384, transport_policy=(False, False, True, True, False)
    )
    runtime = SimpleNamespace(
        rank=0,
        world_size=world,
        device=torch.device("cpu"),
        single_channel=True,
        rank_data=torch.empty(128, dtype=torch.uint8),
        _ptr=1,
        _ext=SimpleNamespace(_state=lambda ptr: native, meta_size=lambda: 256),
        _sentinel_supported=True,
        _owned_buffers=[object()],
    )
    runtime._prepared_channel_for_stream = lambda stream, channel: runtime
    return runtime


@pytest.mark.parametrize("world", (2, 4))
def test_public_plan_exposes_static_transports(monkeypatch, world):
    from b12x.comm.pcie import _oneshot_preparation, _preparation
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.preparation import FrozenMapping, autotune_effort

    runtime = _oneshot_plan_runtime(world)
    rank_bytes, slab_bytes, slabs = _oneshot_preparation._owned_resident_layout(
        runtime, _oneshot_preparation._state(runtime)
    )
    manager = dispatch.PCIeAllReduce(runtime, "oneshot")
    query = PcieQuery(
        surface="OneshotAllReduce.all_reduce",
        world_size=world,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                transport="pull",
                dtype="bfloat16",
                threads=256,
                blocks=4,
                eager_threads=256,
                eager_blocks=4,
                size_packs=32,
                stage_input=True,
                remote_push_region_packs=1024,
                payload_ready_region_packs=(1 + 2 * (world - 1)) * 1024,
            )
        ),
        setup=FrozenMapping(
            dict(
                eager_buffer_bytes=16384,
                eager_storage_shards=1 + 2 * (world - 1) + world,
                variants=((False, 0), (True, 0), (True, 1)),
                rank_data_nbytes=rank_bytes,
                owned_slab_nbytes=slab_bytes,
                owned_slab_count=slabs,
            )
        ),
    )
    monkeypatch.setattr(_preparation, "query_from_runtime", lambda *a, **k: query)
    plan = manager.plan(torch.empty(256, dtype=torch.bfloat16))
    expected = {
        "pull",
        "remote_push_ll",
        "remote_push_simple",
        "remote_push_full",
        "remote_push_rsag",
    }
    if world == 2:
        expected |= {"tp2_remote_push", "tp2_remote_push_simple"}
    assert set(plan.query.alternatives) == expected
    assert plan.query.default.implementation == "pull"
    with autotune_effort("default"):
        configs = tuple(
            config
            for _, config in plan.contract.iterate(
                plan.contract.configure(plan.query, device=None)
            )
        )
    assert {config.implementation for config in configs} == expected
    assert len(configs) > len(expected)


@pytest.mark.parametrize("cc,sms", [((12, 0), 148), ((12, 1), 148), ((12, 0), 32)])
@pytest.mark.parametrize("transport", ["pull", "push"])
@pytest.mark.parametrize("prefer_twoshot", [False, True])
def test_tp4_plan_only_offers_pairwise_for_push(
    monkeypatch, transport, prefer_twoshot, cc, sms
):
    from b12x.comm.pcie import _preparation, _collective_tuning
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping, autotune_effort

    device = DeviceIdentity("nvidia", cc, sms, "synthetic device")
    monkeypatch.setattr(
        dispatch, "detect_device", lambda d: SimpleNamespace(identity=device)
    )
    runtime = _oneshot_plan_runtime(4)
    twoshot = SimpleNamespace(
        accepts=lambda inp: True, rank=0, world_size=4, device=runtime.device
    )
    manager = dispatch.PCIeAllReduce(runtime, "oneshot", bf16_twoshot=twoshot)
    monkeypatch.setattr(manager, "_use_bf16_twoshot", lambda *args: prefer_twoshot)

    def query(owner, *, surface, call):
        shape = tuple(call["inp"].shape)
        if owner is twoshot:
            setup = dict(slab_nbytes=16384, push_shard_nbytes=512)
        else:
            setup = dict(shape=shape)
        return PcieQuery(
            surface=surface,
            world_size=4,
            rank=0,
            topology="pcie_ipc",
            call=FrozenMapping(
                dict(
                    transport=transport if owner is twoshot else "pull",
                    stage_input=True,
                    threads=128,
                    blocks=8,
                    block_limit=8,
                    dtype="bfloat16",
                    shape=shape,
                    row_elems=4096,
                    size_packs=call["inp"].numel() // 8,
                )
            ),
            setup=FrozenMapping(setup),
        )

    monkeypatch.setattr(_preparation, "query_from_runtime", query)
    monkeypatch.setattr(
        _collective_tuning, "oneshot_alternatives", lambda q, r: {"pull": (q, r)}
    )
    plan = manager.plan(torch.empty(256, dtype=torch.bfloat16))
    admitted = transport == "push" and cc == (12, 0) and sms >= 64
    assert ("twoshot_pairwise" in plan.query.alternatives) == admitted
    assert "twoshot" in plan.query.alternatives
    assert "pull" in plan.query.alternatives
    bucket = plan.contract.collective_bucket(plan.query)
    assert bucket.size_bytes == 512
    assert bucket.grid.upper_bytes == 512
    assert set(bucket.identity["alternatives"]) == set(plan.query.alternatives)
    larger = manager.plan(torch.empty(512, dtype=torch.bfloat16))
    larger_bucket = larger.contract.collective_bucket(larger.query)
    assert larger_bucket.size_bytes == 1024
    assert larger_bucket.identity == bucket.identity
    expected = "twoshot" if prefer_twoshot else "pull"
    assert plan.query.default.implementation == expected
    with autotune_effort("default"):
        configs = [
            c
            for _, c in plan.contract.iterate(
                plan.contract.configure(plan.query, device=device)
            )
        ]
    assert {c.implementation for c in configs} == set(plan.query.alternatives)
    with autotune_effort("off"):
        configured = plan.contract.configure(plan.query, device=device)
    assert configured.default.implementation == expected


@pytest.mark.parametrize("attach_island", (True, False))
def test_tp16_island_rs_caps_hierarchical_slab(monkeypatch, attach_island):
    seen = {}
    island_closed = []
    island = (
        SimpleNamespace(
            rank=0,
            world_size=16,
            device=torch.device("cpu"),
            close=lambda: island_closed.append(True),
        )
        if attach_island
        else None
    )

    def hierarchy(**kwargs):
        seen["max_elements"] = kwargs["max_elements"]
        return SimpleNamespace(rank=0, world_size=16, device=torch.device("cpu"))

    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 16)
    monkeypatch.setattr(dispatch, "_algorithm_override", lambda: "island_rs")
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: island
    )
    monkeypatch.setattr(dispatch, "PCIeHierarchicalAllReduce", hierarchy)
    max_size = 28 << 20
    manager = dispatch.PCIeAllReduce.from_exchange_group(
        exchange_group=object(), device="cpu", max_size=max_size
    )
    expected = dispatch.ISLAND_RS_MAX_BYTES // 2 if attach_island else max_size // 2
    assert seen["max_elements"] == expected
    assert manager._island_rs is island
    assert island_closed == []


def test_tp16_hierarchical_failure_closes_attached_island(monkeypatch):
    island_closed = []
    island = SimpleNamespace(
        rank=0,
        world_size=16,
        device=torch.device("cpu"),
        close=lambda: island_closed.append(True),
    )

    def fail_hierarchy(**kwargs):
        raise RuntimeError("injected hierarchical failure")

    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 16)
    monkeypatch.setattr(dispatch, "_algorithm_override", lambda: "island_rs")
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: island
    )
    monkeypatch.setattr(dispatch, "PCIeHierarchicalAllReduce", fail_hierarchy)
    with pytest.raises(RuntimeError, match="injected hierarchical failure"):
        dispatch.PCIeAllReduce.from_exchange_group(
            exchange_group=object(), device="cpu", max_size=28 << 20
        )
    assert island_closed == [True]


def test_tp3_bf16_twoshot_size_band_inplace_and_env_toggle(monkeypatch):
    twoshot = object.__new__(PCIeTwoShotBF16)
    twoshot.device = torch.device("cpu")
    twoshot.world_size = 3
    twoshot.row_elems = 8
    twoshot.max_rows = (4 << 20) // 16
    twoshot._closed = False

    primary = SimpleNamespace(
        rank=0,
        world_size=3,
        device=torch.device("cpu"),
        max_size=8 << 20,
        _sentinel_supported=False,
        _transport_policy=(False, True, True, True, True),
    )
    manager = dispatch.PCIeAllReduce(
        primary, "oneshot", bf16_twoshot=twoshot, algorithm_override="auto"
    )

    monkeypatch.delenv("B12X_PCIE_BF16_TWOSHOT_TP3", raising=False)
    for nbytes, expected in (
        ((256 << 10) - 64, False),
        (256 << 10, True),
        (2 << 20, True),
        (4 << 20, True),
        ((4 << 20) + 64, False),
    ):
        inp = torch.empty(nbytes // 2, dtype=torch.bfloat16)
        out = torch.empty_like(inp)
        assert manager._use_bf16_twoshot(inp, out) == expected
        assert manager._use_bf16_twoshot(inp, None) == expected
        assert manager._use_bf16_twoshot(inp, inp) == expected

    storage = torch.empty((256 << 10) // 2 + 8, dtype=torch.bfloat16)
    assert not manager._use_bf16_twoshot(storage[:-8], storage[8:])

    monkeypatch.setenv("B12X_PCIE_BF16_TWOSHOT_TP3", "0")
    inp = torch.empty((256 << 10) // 2, dtype=torch.bfloat16)
    assert not manager._use_bf16_twoshot(inp, None)

    monkeypatch.setenv("B12X_PCIE_BF16_TWOSHOT_TP3", "bogus")
    with pytest.raises(ValueError, match="B12X_PCIE_BF16_TWOSHOT_TP3"):
        manager._use_bf16_twoshot(inp, None)


def test_tp3_twoshot_capacity_capped_at_4mib(monkeypatch):
    seen = {}
    runtime = SimpleNamespace(
        rank=0,
        world_size=3,
        max_size=8 << 20,
        device=torch.device("cpu"),
        close=lambda: None,
    )
    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group: 3)
    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool,
        "from_exchange_group",
        lambda **kwargs: runtime,
    )
    monkeypatch.setattr(
        dispatch.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
    )
    monkeypatch.setattr(dispatch, "_bf16_twoshot_supported", lambda **kwargs: True)

    def make_twoshot(**kwargs):
        seen["max_rows"] = kwargs["max_rows"]
        seen["row_elems"] = kwargs["row_elems"]
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(dispatch.PCIeTwoShotBF16, "from_exchange_group", make_twoshot)
    dispatch.PCIeAllReduce.from_exchange_group(
        exchange_group=object(),
        device="cpu",
        max_size=8 << 20,
        single_channel=True,
    )
    assert seen == {"max_rows": (4 << 20) // 16, "row_elems": 8}



def test_socket_pairs_override_routes_aligned_bf16_and_falls_back_for_small_signal_packs():
    class _FakeNative(oneshot._CuTeOneshotBackend):
        world_size = 8
        rank = 0
        device = torch.device("cpu")
        eager_tables = (256, 512)
        eager_buffer_bytes = 4 << 20
        rank_data = torch.empty(4096, dtype=torch.uint8)
        plain_remote_push_region_packs = 0
        plain_payload_ready_region_packs = 0
        socket_pairs_region_packs = (4 << 20) // 16
        transport_policy = (False, False, False, False, False)

        @staticmethod
        def _state(_ptr):
            return _FakeNative

        @staticmethod
        def _device_index(device):
            return 0 if device.index is None else int(device.index)

    native = _FakeNative
    primary = SimpleNamespace(
        rank=0,
        world_size=8,
        device=torch.device("cpu"),
        single_channel=True,
        exchange_group=object(),
        max_size=4 << 20,
        eager_buffer_bytes=4 << 20,
        _ptr=1,
        _ext=native,
        _sharded_eager_storage=False,
        _sentinel_supported=False,
        _transport_policy=native.transport_policy,
        _stream_affine=False,
        _prepared_channel_for_stream=lambda stream, channel_id=None: primary,
        _owner_stream_key=None,
        should_allreduce=lambda _inp: True,
        rank_data=native.rank_data,
        rank_data_bytes=native.rank_data.numel(),
        _signal_ptrs=(128,) * 8,
        _ipc=None,
        _owned_buffers=(),
    )
    manager = dispatch.PCIeAllReduce(
        primary, "oneshot", algorithm_override="socket_pairs"
    )
    def _aligned_bf16(*shape):
        n = 1
        for d in shape:
            n *= d
        buf = torch.empty(n + 8, dtype=torch.bfloat16)
        off = (-buf.data_ptr() % 16) // 2
        return buf[off : off + n].view(*shape)

    aligned = _aligned_bf16(256, 64)
    signal_1x8 = _aligned_bf16(1, 8)
    out_aligned = _aligned_bf16(256, 64)
    out_signal = _aligned_bf16(1, 8)

    plan_aligned = manager.plan(aligned, out=out_aligned)
    assert plan_aligned.query.call.get("socket_pairs") is True
    plan_signal = manager.plan(signal_1x8, out=out_signal)
    assert hasattr(plan_signal.query, "alternatives")
    assert "socket_pairs" not in plan_signal.query.alternatives
    assert not (
        hasattr(plan_signal.query, "call") and plan_signal.query.call.get("socket_pairs")
    )


def test_socket_pairs_and_oneshot_pull_use_disjoint_signals_payloads_and_alternate(
    monkeypatch: pytest.MonkeyPatch,
):
    from pathlib import Path
    import re
    from b12x.comm.pcie import _oneshot_cute as cute_oneshot
    from b12x.comm.pcie import _oneshot_preparation as prep_mod
    from b12x.comm.pcie import _socket_pairs as sp

    # 1) Disjoint signal bank bounds between CuTe oneshot [0, 150_528) and socket_pairs [150_528, 159_744).
    assert cute_oneshot._RMS_PARTIAL_OFFSET < sp.SIGNAL_OFFSET_BYTES
    assert oneshot._ONESHOT_SIGNAL_BYTES == sp.SIGNAL_OFFSET_BYTES == 150_528
    assert oneshot._SOCKET_PAIRS_SIGNAL_OFFSET == sp.SIGNAL_OFFSET_BYTES
    assert oneshot._CuTeOneshotBackend.meta_size() == oneshot._SIGNAL_BYTES == sp.SIGNAL_BYTES == 159_744
    cu_src = Path(sp.__file__).with_suffix(".cu").read_text()
    word_off_match = re.search(r"kSignalWordOffset\s*=\s*(\d+)\s*/\s*sizeof\(Word\)", cu_src)
    assert word_off_match is not None and int(word_off_match.group(1)) == sp.SIGNAL_OFFSET_BYTES
    assert "flag_bank(flags," in cu_src

    # 2) PCIeAllReduce buffer sizing & _owned_resident_layout reserve +1 disjoint TP8 shard.
    class _StubGroup:
        pass

    captured_pool_kwargs: list[dict] = []
    monkeypatch.setattr(dispatch.dist, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(dispatch.torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    fake_runtime = SimpleNamespace(
        rank=0,
        world_size=8,
        device=torch.device("cpu"),
        close=lambda: None,
    )
    monkeypatch.setattr(
        dispatch.PCIeOneshotAllReducePool,
        "from_exchange_group",
        classmethod(
            lambda cls, **kwargs: (captured_pool_kwargs.append(kwargs) or fake_runtime)
        ),
    )
    monkeypatch.setattr(
        dispatch.PCIeAllReduce,
        "_maybe_island_rs",
        classmethod(lambda cls, **_kw: None),
    )
    monkeypatch.setattr(dispatch, "_bf16_twoshot_supported", lambda **_kw: False)
    dispatch.PCIeAllReduce.from_exchange_group(
        exchange_group=_StubGroup(),
        device="cpu",
        eager_buffer_bytes=4 << 20,
        max_size=4 << 20,
        single_channel=True,
        algorithm_override="socket_pairs",
    )
    assert captured_pool_kwargs and captured_pool_kwargs[0]["socket_pairs_shard"] is True

    policy = (False, False, True, True, True)
    base_shards_with_sp = oneshot._eager_storage_shards(
        8, policy, sentinel=True, socket_pairs=True
    )
    assert base_shards_with_sp == oneshot._eager_storage_shards(8, policy, sentinel=True) + 1
    capacity = 4 << 20
    eager0_base = 0x1000000
    eager1_base = 0x9000000
    slab_bytes = base_shards_with_sp * capacity
    owned = (
        SimpleNamespace(local_ptr=eager0_base, nbytes=slab_bytes),
        SimpleNamespace(local_ptr=eager1_base, nbytes=slab_bytes),
    )
    rank_data = torch.empty(4096, dtype=torch.uint8)
    ext = oneshot._CuTeOneshotBackend()
    state_holder: dict[str, object] = {}

    class _CpuExt(oneshot._CuTeOneshotBackend):
        def init_custom_ar(self, signal_ptrs, rdata, rank):
            st = oneshot._CuTeOneshotState(
                rank=0,
                world_size=8,
                signal_ptrs=tuple(signal_ptrs),
                rank_data=rdata,
                signal_table_address=0x2000,
                next_table_offset=128,
                registered_tables={},
            )
            state_holder["state"] = st
            self._states[1] = st
            return 1

        def register_pcie_buffers(self, handle, ptrs0, ptrs1, eager_bytes=None, pol=None):
            st = state_holder["state"]
            st.eager_tables = (0x3000, 0x3080)
            st.eager_ptrs = (tuple(ptrs0), tuple(ptrs1))
            st.eager_buffer_bytes = eager_bytes
            st.transport_policy = pol
            st.sharded_eager_storage = True
            if pol and pol[2] and eager_bytes:
                st.plain_remote_push_region_packs = 8 * eager_bytes // 16
            return None

    cpu_ext = _CpuExt()
    runtime = object.__new__(oneshot.PCIeOneshotAllReduce)
    runtime._initialize_prepared_state(
        rank=0,
        world_size=8,
        device=torch.device("cpu"),
        signal_ptrs=[0x50000 + i * sp.SIGNAL_BYTES for i in range(8)],
        eager_buffer_ptrs0=[eager0_base + i * 0x100 for i in range(8)],
        eager_buffer_ptrs1=[eager1_base + i * 0x100 for i in range(8)],
        eager_buffer_bytes=capacity,
        transport_policy=policy,
        exchange_group=None,
        ipc=None,
        owned_buffers=owned,
        max_size=capacity,
        rank_data_bytes=4096,
        ext_module=cpu_ext,
        stream_affine=False,
        sentinel_supported=True,
        socket_pairs_shard=True,
    )
    runtime._closed = True
    runtime.rank_data = rank_data
    runtime._ptr = cpu_ext.init_custom_ar(runtime._signal_ptrs, rank_data, 0)
    runtime._ext.register_pcie_buffers(
        runtime._ptr,
        list(runtime._pending_eager_ptrs[0]),
        list(runtime._pending_eager_ptrs[1]),
        capacity,
        policy,
    )
    # Exercise _initialize_native_runtime's shard sizing verification directly.
    runtime._owned_buffers = owned
    with monkeypatch.context() as mp:
        mp.setattr(
            oneshot.torch,
            "empty",
            lambda n, dtype=torch.uint8, device=None: rank_data,
        )
        assert runtime._initialize_native_runtime() is None
    st = cpu_ext._state(runtime._ptr)
    expected_sp_shard = oneshot._eager_storage_shards(8, policy, sentinel=True)
    assert st.socket_pairs_region_packs == expected_sp_shard * (capacity // 16)
    assert st.socket_pairs_shard_reserved is True
    _rdata_sz, slab_sz, n_owned = prep_mod._owned_resident_layout(runtime, st)
    assert n_owned == 2
    assert slab_sz >= sp.SIGNAL_BYTES + 2 * base_shards_with_sp * capacity

    # 3) Plan & run alternating 4-pack (socket_pairs) and 1-pack (pull) reductions on same TP8 channel.
    runtime.single_channel = True
    runtime._prepared_channel_for_stream = lambda _s, _cid=None: runtime
    runtime._owner_stream_key = None
    runtime.should_allreduce = lambda _inp: True
    manager = dispatch.PCIeAllReduce(runtime, "oneshot", algorithm_override="socket_pairs")

    def _aligned_bf16(*shape):
        n = 1
        for d in shape:
            n *= d
        buf = torch.empty(n + 8, dtype=torch.bfloat16)
        off = (-buf.data_ptr() % 16) // 2
        return buf[off : off + n].view(*shape)

    t4 = _aligned_bf16(256, 64)
    o4 = _aligned_bf16(256, 64)
    t1 = _aligned_bf16(1, 8)
    o1 = _aligned_bf16(1, 8)
    monkeypatch.setattr(
        oneshot._CuTeOneshotBackend, "_device_index", staticmethod(lambda _d: 0)
    )
    p4 = manager.plan(t4, out=o4)
    p1 = manager.plan(t1, out=o1)
    assert p4.query.call.get("socket_pairs") is True
    assert "socket_pairs" not in p1.query.alternatives
    assert "pull" in p1.query.alternatives
    p1_pull_entry = p1.query.alternatives["pull"]
    assert p1_pull_entry["call"]["transport"] == "pull"
    p1_pull_query = SimpleNamespace(call=p1_pull_entry["call"], setup=p1_pull_entry["setup"])

    from contextlib import nullcontext

    launch_trace: list[tuple[str, int, int, int]] = []
    monkeypatch.setattr(oneshot, "_enable_device_slot_selection", lambda _st, capturing=False: None)
    monkeypatch.setattr(oneshot.torch.cuda, "device", lambda _d: nullcontext())
    st.plain_graph_plans[cpu_ext._plain_graph_plan_key(t4, has_live_rows=False)] = cpu_ext._plain_graph_plan(st, t4)
    st.plain_graph_plans[cpu_ext._plain_graph_plan_key(t1, has_live_rows=False)] = cpu_ext._plain_graph_plan(st, t1)

    sp_launchers = {(False, 0): lambda table, sig, src, add, out, sz, cap, poff: launch_trace.append(("socket_pairs", table, sig, poff))}
    pull_launchers = {(False, 0): lambda table, sig, src, out, sz, reg, cap, *rest: launch_trace.append(("pull", table, sig, reg))}
    for _round in range(2):
        runtime._run_prepared_plain(t4, o4, p4.query, sp_launchers)
        runtime._run_prepared_plain(t1, o1, p1_pull_query, pull_launchers)

    assert len(launch_trace) == 4
    assert launch_trace[0][0] == "socket_pairs" and launch_trace[0][3] == st.socket_pairs_region_packs > 0
    assert launch_trace[1][0] == "pull" and launch_trace[1][1] == st.eager_tables[0]
    assert launch_trace[2][0] == "socket_pairs" and launch_trace[2][3] == st.socket_pairs_region_packs
    assert launch_trace[3][0] == "pull" and launch_trace[3][1] == st.eager_tables[1]

    # 4) Without a disjoint shard (socket_pairs_region_packs == 0), dispatcher avoids aliasing shard 0.
    st.socket_pairs_region_packs = 0
    p4_no_shard = manager.plan(t4, out=o4)
    assert not (hasattr(p4_no_shard.query, "call") and p4_no_shard.query.call.get("socket_pairs"))


def test_unreserved_tp8_pool_with_tagged_shards_leaves_socket_pairs_disabled(monkeypatch):
    """R01: an unreserved TP8 pool with tagged_shards>=1 (remote_push_ll enabled) must leave
    socket_pairs_region_packs == 0 rather than aliasing tagged storage, falling back to pull."""
    from types import SimpleNamespace
    import b12x.comm.pcie._socket_pairs as sp
    import b12x.comm.pcie.pcie_oneshot as oneshot

    policy = (False, False, True, True, True)
    unreserved_shards = oneshot._eager_storage_shards(
        8, policy, sentinel=True, socket_pairs=False
    )
    tagged_shards = 2 * (8 - 1)
    assert tagged_shards >= 1
    capacity = 4 << 20
    eager0_base = 0x2000000
    eager1_base = 0xB000000
    slab_bytes = unreserved_shards * capacity
    owned = (
        SimpleNamespace(local_ptr=eager0_base, nbytes=slab_bytes),
        SimpleNamespace(local_ptr=eager1_base, nbytes=slab_bytes),
    )
    rank_data = torch.empty(4096, dtype=torch.uint8)
    state_holder: dict[str, object] = {}

    class _CpuExt(oneshot._CuTeOneshotBackend):
        def init_custom_ar(self, signal_ptrs, rdata, rank):
            st = oneshot._CuTeOneshotState(
                rank=0,
                world_size=8,
                signal_ptrs=tuple(signal_ptrs),
                rank_data=rdata,
                signal_table_address=0x2000,
                next_table_offset=128,
                registered_tables={},
            )
            state_holder["state"] = st
            self._states[1] = st
            return 1

        def register_pcie_buffers(self, handle, ptrs0, ptrs1, eager_bytes=None, pol=None):
            st = state_holder["state"]
            st.eager_tables = (0x3000, 0x3080)
            st.eager_ptrs = (tuple(ptrs0), tuple(ptrs1))
            st.eager_buffer_bytes = eager_bytes
            st.transport_policy = pol
            st.sharded_eager_storage = True
            if pol and pol[2] and eager_bytes:
                st.plain_remote_push_region_packs = 8 * eager_bytes // 16
            return None

    cpu_ext = _CpuExt()
    pool = oneshot.PCIeOneshotAllReducePool(
        rank=0,
        world_size=8,
        device="cpu",
        eager_buffer_bytes=capacity,
        max_size=capacity,
        rank_data_bytes=4096,
        ext_module=cpu_ext,
        single_channel=True,
        channel_factory=lambda _cid=None: runtime,
        socket_pairs_shard=False,
    )
    assert pool._socket_pairs_shard is False
    assert pool._eager_storage_shards == oneshot._eager_storage_shards(
        8, pool._transport_policy, sentinel=pool._sentinel_supported, socket_pairs=False
    )

    runtime = object.__new__(oneshot.PCIeOneshotAllReduce)
    runtime._initialize_prepared_state(
        rank=0,
        world_size=8,
        device=torch.device("cpu"),
        signal_ptrs=[0x50000 + i * sp.SIGNAL_BYTES for i in range(8)],
        eager_buffer_ptrs0=[eager0_base + i * 0x100 for i in range(8)],
        eager_buffer_ptrs1=[eager1_base + i * 0x100 for i in range(8)],
        eager_buffer_bytes=capacity,
        transport_policy=policy,
        exchange_group=None,
        ipc=None,
        owned_buffers=owned,
        max_size=capacity,
        rank_data_bytes=4096,
        ext_module=cpu_ext,
        stream_affine=False,
        sentinel_supported=True,
        socket_pairs_shard=False,
    )
    runtime._closed = True
    runtime.rank_data = rank_data
    runtime._owned_buffers = owned
    with monkeypatch.context() as mp:
        mp.setattr(
            oneshot.torch,
            "empty",
            lambda n, dtype=torch.uint8, device=None: rank_data,
        )
        assert runtime._initialize_native_runtime() is None

    st = cpu_ext._state(runtime._ptr)
    assert st.socket_pairs_region_packs == 0
    assert st.socket_pairs_shard_reserved is False

    runtime.single_channel = True
    runtime._prepared_channel_for_stream = lambda _s, _cid=None: runtime
    runtime._owner_stream_key = None
    runtime.should_allreduce = lambda _inp: True
    monkeypatch.setattr(
        oneshot._CuTeOneshotBackend, "_device_index", staticmethod(lambda _d: 0)
    )
    manager = dispatch.PCIeAllReduce(runtime, "oneshot", algorithm_override="socket_pairs")
    buf = torch.empty(256 * 64 + 8, dtype=torch.bfloat16)
    off = (-buf.data_ptr() % 16) // 2
    t4 = buf[off : off + 256 * 64].view(256, 64)
    o4 = torch.empty_like(t4)
    plan = manager.plan(t4, out=o4)
    assert not (hasattr(plan.query, "call") and plan.query.call.get("socket_pairs"))
    assert "socket_pairs" not in plan.query.alternatives
    assert "pull" in plan.query.alternatives
    assert "remote_push_ll" in plan.query.alternatives
    assert plan.query.alternatives["pull"]["call"]["transport"] == "pull"
