from __future__ import annotations

import ctypes
import os
import socket
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import runtime as cudart
from b12x.comm.pcie._oneshot_preparation import (
    _prepare_fused_call,
    plan as oneshot_plan,
    query_from_runtime,
)
from b12x.preparation import CollectiveRequirement, PreparationSession
from b12x.preparation.types import require_prepared

from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool
from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import _lamport_epochs


_requires_rms_gpu = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_RMS_TEST") != "1",
    reason=(
        "set B12X_RUN_PCIE_ONESHOT_RMS_TEST=1 to run PCIe oneshot fused "
        "RMSNorm GPU tests"
    ),
)
TEST_TIMEOUT_SECONDS = float(os.getenv("B12X_PCIE_ONESHOT_RMS_TIMEOUT_SECONDS", "300"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _reference(
    inp: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    reduced = inp.clone()
    dist.all_reduce(reduced)
    residual_out = reduced + residual
    variance = residual_out.float().square().mean(dim=-1, keepdim=True)
    out = residual_out.float() * torch.rsqrt(variance + epsilon)
    out = (out * weight.float()).to(inp.dtype)
    return out, residual_out


def _make_inputs(
    rows: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
    rank: int,
    iteration: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = torch.arange(rows * hidden_size, device=device, dtype=torch.float32)
    values = values.reshape(rows, hidden_size)
    inp = (torch.sin(values * 0.013 + rank * 0.17 + iteration * 0.11) * 0.25).to(dtype)
    residual = (torch.cos(values * 0.007 + rank * 0.03 + iteration * 0.19) * 0.5).to(
        dtype
    )
    weight = torch.linspace(0.5, 1.5, hidden_size, device=device, dtype=dtype)
    return inp, residual, weight


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _fused_query(plan, channel):
    state = require_prepared(plan, "comm.pcie", channel.device)
    assert state.runtime is channel
    return state.query


def _local_eager_words(pool, channel, stream, query) -> tuple[int, int]:
    """Probe the materialized worker, not the environment's preferred mode."""
    capacity = pool.eager_buffer_bytes
    assert capacity == channel.eager_buffer_bytes
    mode = query.call["mode"]
    if (
        pool.world_size == 8
        and pool._eager_storage_shards == 1
        and mode != "stage_pull"
    ):
        raise ValueError(f"{mode} invalid for a single-shard TP8 eager slot")
    if mode == "stage_tp8_owner":
        offsets = [(0 if channel.rank < 4 else 4) * capacity]
    elif mode in ("stage_push", "stage_remote_push"):
        offsets = [((channel.rank + 1) % pool.world_size) * capacity]
    elif mode == "stage_pull":
        offsets = [0]
    elif mode == "stage_bf16_sentinel":
        region = int(query.call["payload_ready_region_packs"])
        assert (
            region == channel._ext._state(channel._ptr).plain_payload_ready_region_packs
        )
        offsets = [0] + [region * 16 + src * capacity for src in range(pool.world_size)]
    else:
        raise ValueError(f"unexpected staged RMS mode: {mode}")

    # Check the entire read set against each physical slot before the first copy.
    limit = capacity * pool._eager_storage_shards
    size = ctypes.sizeof(ctypes.c_uint64)
    if any(offset < 0 or offset + size > limit for offset in offsets):
        raise ValueError(f"{mode} probe exceeds {limit}-byte eager slot: {offsets}")
    words = [(ctypes.c_uint64(), ctypes.c_uint64()) for _ in offsets]
    for offset, pair in zip(offsets, words, strict=True):
        for word, slot_ptrs in zip(pair, channel._eager_ptrs, strict=True):
            channel._ipc.cudaMemcpyAsync(
                ctypes.addressof(word),
                slot_ptrs[channel.rank] + offset,
                size,
                int(stream.cuda_stream),
            )
    stream.synchronize()
    assert all(word.value == 0 for pair in words[1:] for word in pair)
    return words[0][0].value, words[0][1].value


def _dim3_tuple(value) -> tuple[int, int, int]:
    return int(value.x), int(value.y), int(value.z)


def _cuda_graph_kernel_chain(
    graph: torch.cuda.CUDAGraph,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    graph_handle = graph.raw_cuda_graph()
    result, _, num_nodes = cudart.cudaGraphGetNodes(graph_handle)
    assert result == cudart.cudaError_t.cudaSuccess
    result, nodes, returned_nodes = cudart.cudaGraphGetNodes(
        graph_handle,
        num_nodes,
    )
    assert result == cudart.cudaError_t.cudaSuccess
    assert returned_nodes == num_nodes
    kernel_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel
    kernel_nodes = []
    for node in nodes[:num_nodes]:
        result, node_type = cudart.cudaGraphNodeGetType(node)
        assert result == cudart.cudaError_t.cudaSuccess
        if node_type == kernel_type:
            kernel_nodes.append(node)
    assert len(kernel_nodes) == 1, (
        "CuTe staged fused capture must fold device slot selection into its "
        f"worker, found {len(kernel_nodes)} kernel nodes"
    )

    def geometry(node) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        result, params = cudart.cudaGraphKernelNodeGetParams(node)
        if result != cudart.cudaError_t.cudaSuccess and hasattr(
            cudart, "cudaGraphNodeGetParams"
        ):
            fallback_result, node_params = cudart.cudaGraphNodeGetParams(node)
            assert fallback_result == cudart.cudaError_t.cudaSuccess
            result, params = fallback_result, node_params.kernel
        assert result == cudart.cudaError_t.cudaSuccess
        return _dim3_tuple(params.gridDim), _dim3_tuple(params.blockDim)

    worker = geometry(kernel_nodes[0])
    assert worker[0][0] > 1
    assert worker[1][0] >= 64
    return worker


def _prepare_fused_execution(
    channel,
    inp,
    residual,
    weight,
    epsilon,
    *,
    name,
    output_dtype=None,
    zero_centered=False,
    reduction_dtype=None,
):
    """Build the real collective preparation request used by oneshot tests."""
    out = torch.empty_like(inp, dtype=output_dtype or inp.dtype)
    query = query_from_runtime(
        channel,
        surface="OneshotAllReducePool.all_reduce_fused_add_rms_norm",
        call={
            "inp": inp,
            "residual": residual,
            "weight": weight,
            "out": out,
            "zero_centered": zero_centered,
            "reduction_dtype": reduction_dtype,
        },
    )
    declaration = oneshot_plan(query, runtime=channel)
    ranks = tuple(range(dist.get_world_size()))
    collective = CollectiveRequirement(key=name, ranks=ranks)
    original_residual = residual.clone()
    request = declaration.request(
        name=name,
        collective=collective,
        prepare_call=lambda state: _prepare_fused_call(
            state,
            inp=inp,
            residual=residual,
            weight=weight,
            out=out,
            residual_out=residual,
            epsilon=epsilon,
            reset=lambda: residual.copy_(original_residual),
        ),
    )
    session = PreparationSession(device=channel.device, autotune=False)
    result = session.prepare(
        (request,),
        coordinator=lambda progress: collective.key
        if progress.ready_collectives
        else None,
    )
    residual.copy_(original_residual)
    return session, result, declaration, out


def _run_mixed_graphs(pool, device, rank):
    """Alternate mixed-precision graphs on one IPC channel with in-place residuals."""
    epsilon, hidden = 1e-6, 4096
    channel_id = "graph:mixed-rmsnorm"
    pool.prepare_channels((channel_id,))
    cases = (
        (torch.float32, torch.float32, torch.bfloat16, True, None),
        (torch.float32, torch.float32, torch.bfloat16, True, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, True, None),
        (torch.float16, torch.float32, torch.float16, False, None),
    )
    graphs, resources, failures = [], [], []
    try:
        for case, (dtype, weight_dtype, output_dtype, centered, rounding) in enumerate(
            cases
        ):
            for rows in (1, 4, 7, 36, 48, 49):
                inp, residual, weight = _make_inputs(rows, hidden, dtype, device, rank)
                residual = residual.float()
                weight = weight.to(weight_dtype)
                options = {"zero_centered": centered, "reduction_dtype": rounding}
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with pool.capture(channel_id=channel_id) as channel:
                    session, result, plan, out = _prepare_fused_execution(
                        channel,
                        inp,
                        residual,
                        weight,
                        epsilon,
                        name=f"mixed-rmsnorm:{case}:{rows}",
                        output_dtype=output_dtype,
                        **options,
                    )
                    resources.append((session, result))
                    with torch.cuda.graph(graph):
                        pool.all_reduce_fused_add_rms_norm(
                            inp,
                            residual,
                            weight,
                            epsilon,
                            plan=plan,
                            out=out,
                            residual_out=residual,
                            channel_id=channel_id,
                            **options,
                        )
                _cuda_graph_kernel_chain(graph)
                graphs.append((graph, inp, residual, weight, out, centered, rounding))

        for iteration in range(3):
            for graph, inp, residual, weight, out, centered, rounding in reversed(
                graphs
            ):
                next_input, next_residual, _ = _make_inputs(
                    inp.shape[0],
                    hidden,
                    inp.dtype,
                    device,
                    rank,
                    iteration=iteration + 17,
                )
                inp.copy_(next_input)
                residual.copy_(next_residual)
                out.fill_(float("nan"))
                reduced = inp.to(torch.float32, copy=True)
                dist.all_reduce(reduced)
                residual_bounds = None
                if rounding is not None:
                    reduced = reduced.to(rounding).float()
                    sums = torch.stack((inp.double(), inp.double().abs()))
                    dist.all_reduce(sums)
                    steps = dist.get_world_size() - 1
                    unit_roundoff = torch.finfo(torch.float32).eps / 2
                    error = sums[1] * (
                        steps * unit_roundoff / (1 - steps * unit_roundoff)
                    )
                    # Reduction orders can straddle a BF16 rounding midpoint.
                    residual_bounds = tuple(
                        residual + value.to(rounding).float()
                        for value in (sums[0] - error, sums[0] + error)
                    )
                expected_residual = residual + reduced
                expected = expected_residual * torch.rsqrt(
                    expected_residual.square().mean(-1, keepdim=True) + epsilon
                )
                expected = (expected * (weight.float() + int(centered))).to(out.dtype)
                allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                try:
                    assert (
                        torch.cuda.memory_stats(device)["allocation.all.allocated"]
                        == allocated
                    )
                    torch.testing.assert_close(
                        residual,
                        expected_residual
                        if residual_bounds is None
                        else residual.clamp(*residual_bounds),
                        rtol=2e-5,
                        atol=2e-5,
                    )
                    torch.testing.assert_close(out, expected, rtol=8e-3, atol=8e-3)
                except AssertionError as exc:
                    failures.append(
                        f"{inp.dtype}, rows={inp.shape[0]}, rounding={rounding}: {exc}"
                    )
        assert not failures, "\n".join(failures)
    finally:
        for graph, *_ in graphs:
            graph.reset()
        for session, result in resources:
            result.close()
            session.close()


def _run_stored_residual_normalization(pool, device, rank):
    """Normalization consumes the rounded residual stored for the next layer."""
    channel_id = "graph:stored-residual"
    pool.prepare_channels((channel_id,))
    for rows in (1, 7, 36):
        for dtype in (torch.bfloat16, torch.float32):
            source = torch.zeros((rows, 6144), device=device, dtype=dtype)
            residual = torch.zeros_like(source, dtype=torch.bfloat16)
            weight = torch.linspace(
                -0.5, 0.5, 6144, device=device, dtype=torch.bfloat16
            )
            graph = torch.cuda.CUDAGraph()
            with pool.capture(channel_id=channel_id) as channel:
                session, result, plan, output = _prepare_fused_execution(
                    channel,
                    source,
                    residual,
                    weight,
                    1e-6,
                    name=f"stored-residual:{rows}:{dtype}",
                    output_dtype=torch.bfloat16,
                    zero_centered=True,
                    reduction_dtype=torch.bfloat16,
                )
                with torch.cuda.graph(graph):
                    pool.all_reduce_fused_add_rms_norm(
                        source,
                        residual,
                        weight,
                        1e-6,
                        plan=plan,
                        out=output,
                        residual_out=residual,
                        channel_id=channel_id,
                        zero_centered=True,
                        reduction_dtype=torch.bfloat16,
                    )
            try:
                columns = torch.arange(source.numel(), device=device).reshape(
                    source.shape
                )
                initial = ((columns % 5).float() / 8 + 1).bfloat16()
                source.copy_(
                    torch.where(columns % 2 == 0, 1 / 256, -1 / 256)
                    if rank == 0
                    else torch.zeros_like(source)
                )
                residual.copy_(initial)
                reduced = source.to(torch.float32, copy=True)
                dist.all_reduce(reduced)
                expected_residual = (
                    initial.float() + reduced.bfloat16().float()
                ).bfloat16()
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    residual,
                    expected_residual,
                    rtol=0,
                    atol=0,
                    msg=lambda message: f"{dtype}, rows={rows}: {message}",
                )
                actual = output.clone()
                source.zero_()
                residual.copy_(expected_residual)
                allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == allocated
                )
                torch.testing.assert_close(output, actual, rtol=0, atol=0)
            finally:
                graph.reset()
                result.close()
                session.close()


def _run_eager(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
) -> None:
    epsilon = 1e-6
    cases = [
        (dtype, rows, hidden_size)
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
        for rows, hidden_size in (
            (1, 6144),
            (1, 8192),
            (2, 4096),
            (4, 4096),
            (8, 4096),
            (2, 6144),
            (3, 6144),
            (4, 6144),
            (5, 6144),
            (6, 6144),
            (8, 6144),
            (3, 128),
        )
        if rows * hidden_size * dtype.itemsize <= 128 * 1024
    ]
    if os.getenv("B12X_PCIE_ONESHOT_RMS_TOPOLOGY_ONLY", "0") not in ("", "0"):
        hidden_size = 4096 if dist.get_world_size() == 2 else 6144
        cases = [(torch.bfloat16, rows, hidden_size) for rows in (1, 2, 4, 8)]

    for dtype, rows, hidden_size in cases:
        inp, residual, weight = _make_inputs(
            rows,
            hidden_size,
            dtype,
            device,
            rank,
        )
        expected_out, expected_residual = _reference(
            inp,
            residual,
            weight,
            epsilon,
        )
        torch.cuda.synchronize(device)
        wrong_device = (rank + 1) % dist.get_world_size()
        exercise_device_guard = (
            dtype == torch.float16 and rows == 1 and hidden_size == 6144
        )
        if exercise_device_guard:
            torch.cuda.set_device(wrong_device)
        channel = pool.for_stream(channel_id="eager:fused-rmsnorm")
        session, result, plan, out = _prepare_fused_execution(
            channel,
            inp,
            residual,
            weight,
            epsilon,
            name=f"eager:fused-rmsnorm:{dtype}:{rows}:{hidden_size}",
        )
        residual_out = residual
        out, residual_out = pool.all_reduce_fused_add_rms_norm(
            inp,
            residual,
            weight,
            epsilon,
            plan=plan,
            out=out,
            residual_out=residual_out,
            channel_id="eager:fused-rmsnorm",
        )
        result.close()
        session.close()
        if exercise_device_guard:
            assert torch.cuda.current_device() == wrong_device
            torch.cuda.set_device(rank)
        torch.cuda.synchronize(device)
        _assert_close(out, expected_out, dtype)
        _assert_close(residual_out, expected_residual, dtype)


def _run_graph(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
) -> None:
    rows = int(os.getenv("B12X_PCIE_ONESHOT_RMS_GRAPH_ROWS", "4"))
    hidden_size = int(os.getenv("B12X_PCIE_ONESHOT_RMS_GRAPH_HIDDEN", "6144"))
    epsilon = 1e-6
    dtype = torch.bfloat16
    inp, residual, weight = _make_inputs(
        rows,
        hidden_size,
        dtype,
        device,
        rank,
    )
    out = torch.empty_like(inp)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with pool.capture(channel_id="graph:fused-rmsnorm") as channel:
        session, result, plan, out = _prepare_fused_execution(
            channel,
            inp,
            residual,
            weight,
            epsilon,
            name="graph:fused-rmsnorm",
        )
        with torch.cuda.graph(graph):
            pool.all_reduce_fused_add_rms_norm(
                inp,
                residual,
                weight,
                epsilon,
                plan=plan,
                out=out,
                residual_out=residual,
                channel_id="graph:fused-rmsnorm",
            )
    # CuTe folds device-side slot selection into the worker, so staged capture
    # preserves the one-kernel production topology.
    _cuda_graph_kernel_chain(graph)
    stream = torch.cuda.current_stream(device)
    query = _fused_query(plan, channel)
    snapshots = [_local_eager_words(pool, channel, stream, query)]
    payload_ready = query.call["mode"] == "stage_bf16_sentinel"
    if payload_ready:
        epochs = _lamport_epochs(channel, stream)

    for iteration in range(3):
        next_inp, next_residual, _ = _make_inputs(
            rows,
            hidden_size,
            dtype,
            device,
            rank,
            iteration=iteration + 1,
        )
        inp.copy_(next_inp)
        residual.copy_(next_residual)
        expected_out, expected_residual = _reference(
            inp,
            residual,
            weight,
            epsilon,
        )
        graph.replay()
        torch.cuda.synchronize(device)
        _assert_close(out, expected_out, dtype)
        _assert_close(residual, expected_residual, dtype)
        snapshots.append(_local_eager_words(pool, channel, stream, query))
        if payload_ready:
            epochs = _lamport_epochs(channel, stream, epochs)

    changed_slots = [
        {
            slot
            for slot, (before, after) in enumerate(
                zip(snapshots[index], snapshots[index + 1], strict=True)
            )
            if before != after
        }
        for index in range(3)
    ]
    if payload_ready:
        assert snapshots == [snapshots[0]] * 4
    else:
        assert all(len(changed) == 1 for changed in changed_slots)
        assert all(
            changed_slots[index] != changed_slots[index + 1]
            for index in range(len(changed_slots) - 1)
        )
    result.close()
    session.close()


def _tp8_transition_modes(pool):
    # SM89 provisions pull only, even when the environment omits the override.
    push, _, _, _, owner = pool._transport_policy
    fallback = "stage_push" if push else "stage_pull"
    return [fallback, "stage_tp8_owner" if owner else fallback]


def _run_tp8_graph_mode_transition(
    pool: PCIeOneshotAllReducePool,
    device: torch.device,
    rank: int,
) -> None:
    """Replay C1 and C4 on one channel using its provisioned transports."""

    if pool.world_size != 8:
        return

    hidden_size = 6144
    epsilon = 1e-6
    dtype = torch.bfloat16
    stream = torch.cuda.Stream(device=device)
    channel_id = "graph:fused-transition"
    channel = pool.for_stream(stream, channel_id=channel_id)

    calls = []
    resources = []
    modes = []
    for rows, iteration in ((1, 41), (4, 43)):
        inp, residual, weight = _make_inputs(
            rows,
            hidden_size,
            dtype,
            device,
            rank,
            iteration=iteration,
        )
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            session, result, plan, out = _prepare_fused_execution(
                channel,
                inp,
                residual,
                weight,
                epsilon,
                name=f"transition:{rows}",
            )
        modes.append(_fused_query(plan, channel).call["mode"])
        resources.append((session, result))
        calls.append((inp, residual, weight, out, plan))
    assert modes == _tp8_transition_modes(pool)
    if torch.cuda.get_device_capability(device) == (8, 9):
        assert modes == ["stage_pull", "stage_pull"]

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with (
        pool.capture(stream=stream, channel_id=channel_id),
        torch.cuda.graph(graph, stream=stream),
    ):
        for inp, residual, weight, out, plan in calls:
            pool.all_reduce_fused_add_rms_norm(
                inp,
                residual,
                weight,
                epsilon,
                plan=plan,
                out=out,
                residual_out=residual,
                stream=stream,
                channel_id=channel_id,
            )

    for replay in range(3):
        expected = []
        for rows, (inp, residual, weight, _out, _plan) in zip(
            (1, 4), calls, strict=True
        ):
            next_inp, next_residual, _ = _make_inputs(
                rows,
                hidden_size,
                dtype,
                device,
                rank,
                iteration=47 + replay,
            )
            inp.copy_(next_inp)
            residual.copy_(next_residual)
            expected.append(_reference(inp, residual, weight, epsilon))

        graph.replay()
        stream.synchronize()
        for (_inp, residual, _weight, out, _plan), (
            expected_out,
            expected_residual,
        ) in zip(calls, expected, strict=True):
            _assert_close(out, expected_out, dtype)
            _assert_close(residual, expected_residual, dtype)
    graph.reset()
    for session, result in resources:
        result.close()
        session.close()


def _worker(rank: int, world_size: int, port: int, mixed: bool) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=TEST_TIMEOUT_SECONDS),
    )
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=(1024 if mixed else 128) * 1024,
        max_size=(1024 if mixed else 128) * 1024,
        single_channel=mixed,
        max_concurrent_channels=2,
    )
    try:
        if mixed:
            _run_mixed_graphs(pool, device, rank)
            _run_stored_residual_normalization(pool, device, rank)
            return
        pool.prepare_channels(
            (
                "eager:fused-rmsnorm",
                "graph:fused-rmsnorm",
                "graph:fused-transition",
            )
        )
        pool.for_stream(channel_id="eager:fused-rmsnorm")
        _run_eager(pool, device, rank)
        dist.barrier()
        _run_graph(pool, device, rank)
        dist.barrier()
        _run_tp8_graph_mode_transition(pool, device, rank)
        torch.cuda.synchronize(device)
    finally:
        pool.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("rank", range(8))
def test_tp8_ada_probe_uses_materialized_pull(rank):
    from unittest.mock import Mock, patch

    pool = Mock(
        world_size=8,
        eager_buffer_bytes=131072,
        _eager_storage_shards=1,
        _transport_policy=(False,) * 5,
    )
    channel = Mock(
        rank=rank,
        eager_buffer_bytes=pool.eager_buffer_bytes,
        _eager_ptrs=((1024,) * 8, (132096,) * 8),
    )
    plan = Mock(query=Mock(call={"mode": "stage_tp8_owner"}))
    native = Mock(runtime=channel, query=Mock(call={"mode": "stage_pull"}))
    with patch(f"{__name__}.require_prepared", return_value=native):
        query = _fused_query(plan, channel)
    assert _tp8_transition_modes(pool) == ["stage_pull", "stage_pull"]
    _local_eager_words(pool, channel, Mock(cuda_stream=0), query)
    copies = channel._ipc.cudaMemcpyAsync.call_args_list
    assert [call.args[1:] for call in copies] == [(1024, 8, 0), (132096, 8, 0)]

    # Owner mode is still exercised when provisioned, including ranks 4-7.
    pool._transport_policy = (False,) * 4 + (True,)
    pool._eager_storage_shards = 8
    assert _tp8_transition_modes(pool) == ["stage_pull", "stage_tp8_owner"]
    channel._eager_ptrs = ((1024,) * 8, (1049600,) * 8)
    _local_eager_words(pool, channel, Mock(cuda_stream=0), plan.query)
    offset = (rank // 4) * 4 * pool.eager_buffer_bytes
    assert [call.args[1] for call in copies[2:]] == [1024 + offset, 1049600 + offset]


@pytest.mark.parametrize(
    "mode,world,shards,capacity,region",
    [
        ("stage_tp8_owner", 8, 1, 131072, 0),  # stale island owner on Ada
        ("stage_pull", 8, 1, 7, 0),  # final byte outside slot
        ("stage_bf16_sentinel", 4, 7, 16, 4),  # only last incoming shard missing
        ("stage_bf16_sentinel", 4, 8, 16, -1),
    ],
)
def test_eager_probe_rejects_bad_offsets_before_copy(
    mode, world, shards, capacity, region
):
    from unittest.mock import Mock

    pool = Mock(
        world_size=world, eager_buffer_bytes=capacity, _eager_storage_shards=shards
    )
    channel = Mock(
        rank=world - 1,
        eager_buffer_bytes=capacity,
        _eager_ptrs=((1024,) * world, (1024 + capacity * shards,) * world),
    )
    channel._ext._state.return_value.plain_payload_ready_region_packs = region
    query = Mock(call={"mode": mode, "payload_ready_region_packs": region})
    with pytest.raises(ValueError, match="eager slot"):
        _local_eager_words(pool, channel, Mock(cuda_stream=0), query)
    channel._ipc.cudaMemcpyAsync.assert_not_called()


@_requires_rms_gpu
@pytest.mark.parametrize("mixed", [False, True], ids=["same-dtype", "fp32-residual"])
def test_pcie_oneshot_fused_add_rms_norm_eager_and_graph(mixed) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    world_size = int(os.getenv("B12X_PCIE_ONESHOT_RMS_WORLD_SIZE", "2"))
    if world_size not in (2, 3, 4, 6, 8, 10):
        pytest.skip("PCIe oneshot only supports world sizes 2, 4, 6, 8, and 10")
    if torch.cuda.device_count() < world_size:
        pytest.skip(
            f"need {world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    context = mp.spawn(
        _worker,
        args=(world_size, _free_port(), mixed),
        nprocs=world_size,
        join=False,
    )
    _join_oneshot_workers(context, "fused RMSNorm")


def _join_oneshot_workers(context, operation):
    deadline = time.monotonic() + TEST_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if context.join(timeout=min(1.0, remaining), grace_period=5):
            return
    for process in context.processes:
        if process.is_alive():
            process.terminate()
    for process in context.processes:
        process.join(timeout=5)
    for process in context.processes:
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
    pytest.fail(
        f"PCIe oneshot {operation} test exceeded "
        f"{TEST_TIMEOUT_SECONDS:.0f}s; probable collective deadlock"
    )
