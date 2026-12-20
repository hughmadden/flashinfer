"""Packed payload-ready collectives across shared-channel graph transitions."""

import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest


def _worker(rank, world, directory, dtype_name, profile):
    import gc

    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / "group").as_uri(),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    try:
        if profile == "precise":
            for bias in (0, 1):
                _exercise_precision(rank, world, device, bias)
        else:
            _exercise_collectives(rank, world, device, dtype_name, profile)
    finally:
        # Closed plans and channels retain Gloo; release them before Python finalization.
        gc.collect()
        dist.destroy_process_group()
        gc.collect()


def _exercise_precision(rank, world, device, bias):
    import torch
    import torch.distributed as dist

    from b12x.comm.pcie import _oneshot_preparation as one
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool
    from b12x.preparation import CollectiveRequirement, PreparationSession

    # Cancellation across the socket boundary, both zero signs, a tie on the
    # local pre-add, tiny values, and an outlier sensitive to summation order.
    values = torch.zeros(world, 8, dtype=torch.bfloat16)
    values[0, 0], values[1, 0], values[world // 2, 0] = 1, 1 / 256, -1
    values[:, 1] = -0.0
    values[0, 2:4], values[1, 2:4] = 1, -1
    values[1, 4] = 2**-120
    values[0, 5], values[1, 5], values[2, 5] = 2**26, 1, -(2**26)
    values[:, 6] = torch.arange(world) + 1
    extra = torch.zeros_like(values)
    extra[0, 3], extra[-1, 7] = 1 / 256, -0.5
    capacity = 128 * 5120 * 2
    manager = PCIeOneshotAllReducePool.from_exchange_group(
        exchange_group=dist.group.WORLD,
        device=device,
        single_channel=True,
        max_size=capacity,
        eager_buffer_bytes=capacity,
    )
    manager.prepare_channels(("precision",))
    target = manager._prepared_channel_for_stream(None, None)
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    cases = []
    try:
        for rows, trimmed, preadd in (
            (1, False, False),
            (4, True, False),
            (32, False, True),
            (128, True, True),
        ):
            operands = (values.float() + extra.float()).bfloat16() if preadd else values
            total = torch.zeros(8)
            for operand in operands:
                total.add_(operand.float())
            expected = total.bfloat16().repeat(rows, 640)
            assert expected[0, 0].item() == 1 / 256 and expected[0, 3].item() == 0
            source = values[rank].repeat(rows, 640).to(device)
            out = torch.empty_like(source)
            addend = extra[rank].repeat(rows, 640).to(device) if preadd else None
            live = (
                torch.tensor([rows], device=device, dtype=torch.int32)
                if trimmed
                else None
            )
            args = dict(inp=source, out=out, addend=addend, live_rows=live)
            query = one.query_from_runtime(
                target,
                surface="OneshotAllReduce.all_reduce",
                call=dict(
                    inp=source, out=out, has_addend=preadd, has_live_rows=trimmed
                ),
            )
            assert query.call["eager_transport"] == "pull"
            if world == 8:
                assert query.call["transport"] == "pull"
            else:
                assert query.call["transport"] == (
                    "remote_push_full" if rows == 1 else "remote_push_rsag"
                )
            plan = one.plan(query, runtime=target)
            name = f"precision-{rows}-{bias}"
            session.prepare(
                (
                    plan.request(
                        name=name,
                        collective=CollectiveRequirement(name, tuple(range(world))),
                        prepare_call=lambda state, args=args: one._prepare_plain_call(
                            state, **args
                        ),
                    ),
                ),
                coordinator=lambda progress: (
                    progress.ready_collectives[0].key
                    if progress.ready_collectives
                    else None
                ),
            )
            target.all_reduce(plan=plan, **args)
            assert torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))
            cases.append((plan, args, expected, torch.cuda.CUDAGraph()))

        native = target._ext._state(target._ptr)
        assert not native.device_slot_selection
        if native.eager_slot % 2 != bias:
            target.all_reduce(plan=cases[0][0], **cases[0][1])
        for plan, args, _, graph in cases:
            dist.barrier()
            with session.capture(), manager.capture(), torch.cuda.graph(graph):
                target.all_reduce(plan=plan, **args)
        assert native.slot_bias == bias
        session.freeze()
        # Queue all graphs before inspecting any result, including delayed
        # receivers and zero -> full -> short dynamic row changes.
        checks = []
        for step, count in enumerate((0, 128, 3, 4, 32, 64, 65, 128)):
            for _, args, expected, graph in cases:
                live, out = args["live_rows"], args["out"]
                active = len(out) if live is None else min(count, len(out))
                if live is not None:
                    live.fill_(active)
                out.fill_(-42)
                args["inp"][:, 6::8].fill_(rank + step)
                if rank == step % world:
                    torch.cuda._sleep(100000)
                graph.replay()
                checks.append((out.clone(), expected, active, step))
        torch.cuda.synchronize()
        for result, expected, active, step in checks:
            reference = expected.clone()
            reference[:, 6::8] = sum(range(world)) + world * step
            reference[active:] = -42
            assert torch.equal(
                result.cpu().view(torch.int16), reference.view(torch.int16)
            )
    finally:
        for *_, graph in cases:
            graph.reset()
        session.close()
        manager.close()


def _exercise_collectives(rank, world, device, dtype_name, profile):
    import torch
    import torch.distributed as dist

    from b12x.comm.pcie import _oneshot_preparation as one
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool
    from b12x.preparation import (
        CollectiveRequirement,
        FrozenMapping,
        PreparationSession,
    )

    dtype = getattr(torch, dtype_name)
    pack_counts = sorted({1, world - 1, world, world + 1, 2 * world + 3})
    capacity = max(pack_counts) * 16
    manager = PCIeOneshotAllReducePool.from_exchange_group(
        exchange_group=dist.group.WORLD,
        device=device,
        single_channel=True,
        max_size=capacity,
        eager_buffer_bytes=capacity,
    )
    manager.prepare_channels(("payload-transition",))
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    target = manager._prepared_channel_for_stream(None, None)
    cases = []
    try:
        for packs in pack_counts:
            for alias in (False, True):
                source = torch.full((packs * 8,), rank + 1, device=device, dtype=dtype)
                out = source if alias else torch.empty_like(source)
                transports = ("pull", "remote_push_full", "remote_push_rsag")
                if world == 8:
                    transports += (
                        "tp8_island2_oneshot",
                        "tp8_island2_rsag",
                        "tp8_topo224_rsag",
                    )
                for transport in transports:
                    query = one.query_from_runtime(
                        target,
                        surface="OneshotAllReduce.all_reduce",
                        call={"inp": source, "out": out},
                    )
                    if world == 8 and torch.cuda.get_device_capability(device) == (
                        8,
                        9,
                    ):
                        assert query.call["payload_ready_region_packs"] == 0
                        if transport != "pull":
                            with pytest.raises(
                                ValueError, match="requires precise pull"
                            ):
                                one.plan(
                                    replace(
                                        query,
                                        call=FrozenMapping(
                                            {**query.call, "transport": transport}
                                        ),
                                    ),
                                    runtime=target,
                                )
                            continue
                    elif transport != "pull":
                        assert query.call["payload_ready_region_packs"] > 0
                    call = {
                        **query.call,
                        "transport": transport,
                        "threads": 128,
                        "blocks": 4,
                    }
                    query = replace(query, call=FrozenMapping(call))
                    plan = one.plan(query, runtime=target)
                    name = f"{transport}-{packs}-{alias}"
                    session.prepare(
                        (
                            plan.request(
                                name=name,
                                collective=CollectiveRequirement(
                                    name, tuple(range(world))
                                ),
                                prepare_call=lambda state,
                                source=source,
                                out=out: one._prepare_plain_call(
                                    state, inp=source, out=out
                                ),
                            ),
                        ),
                        coordinator=lambda progress: progress.ready_collectives[0].key
                        if progress.ready_collectives
                        else None,
                    )
                    graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with session.capture(), manager.capture(), torch.cuda.graph(graph):
                        target.all_reduce(source, out=out, plan=plan)
                    cases.append((graph, source, out, alias))
        session.freeze()
        # Reverse shape and protocol order so consumed records cannot remain live.
        for step in range(4):
            sequence = cases if step % 2 == 0 else reversed(cases)
            for graph, source, out, alias in sequence:
                operands = (
                    torch.arange(world * source.numel()).reshape(world, -1) % 7 - 3
                )
                operands = operands.to(dtype)
                if profile == "positive":
                    operands = operands.abs() + 1
                elif step == 1:
                    operands.zero_()
                elif step == 2:
                    operands[:, 0] = float("inf")
                    operands[0, 1] = float("nan")
                expected = operands.float().sum(dim=0).to(dtype)
                for replay in range(3):
                    source.copy_(operands[rank])
                    if not alias:
                        out.fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier()
                    before = torch.cuda.memory_stats()
                    graph.replay()
                    torch.cuda.synchronize()
                    after = torch.cuda.memory_stats()
                    for counter in (
                        "allocation.all.allocated",
                        "allocation.all.freed",
                        "segment.all.allocated",
                        "segment.all.freed",
                    ):
                        assert before[counter] == after[counter]
                    torch.testing.assert_close(
                        out.cpu(), expected, rtol=0, atol=0, equal_nan=True
                    )
                    if not alias:
                        torch.testing.assert_close(
                            source.cpu(), operands[rank], rtol=0, atol=0, equal_nan=True
                        )
    finally:
        for graph, *_ in cases:
            graph.reset()
        session.close()
        manager.close()


@pytest.mark.skipif(
    os.environ.get("B12X_RUN_PAYLOAD_READY_TEST") != "1",
    reason="requires an assigned peer-accessible GPU group",
)
@pytest.mark.parametrize("world", (4, 8))
def test_precise_bf16_rank_bits_with_skew(world, tmp_path):
    import time
    import torch
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip("insufficient assigned GPUs")
    if world == 8 and any(
        torch.cuda.get_device_capability(i) != (8, 9) for i in range(world)
    ):
        pytest.skip("TP8 pull gate requires the SM89 group")
    workers = mp.spawn(
        _worker,
        args=(world, str(tmp_path), "bfloat16", "precise"),
        nprocs=world,
        join=False,
    )
    deadline = time.monotonic() + 600
    try:
        while not workers.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("PCIe precise replay watchdog expired")
    finally:
        for process in workers.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=10)


@pytest.mark.skipif(
    os.environ.get("B12X_RUN_PAYLOAD_READY_TEST") != "1",
    reason="requires an assigned peer-accessible GPU group",
)
@pytest.mark.parametrize("world", (2, 3, 4, 6, 8, 10))
@pytest.mark.parametrize("dtype_name", ("bfloat16",))
@pytest.mark.parametrize("profile", ("positive", "special"))
def test_payload_ready_graph_transitions(world, dtype_name, profile, tmp_path):
    import torch
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip("insufficient assigned GPUs")
    mp.spawn(
        _worker,
        args=(world, str(tmp_path), dtype_name, profile),
        nprocs=world,
        join=True,
    )
