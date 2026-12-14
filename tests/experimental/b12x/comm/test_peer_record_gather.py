"""Byte-exact peer storage reads with masked metadata and graph replay."""

import pytest
import torch

from b12x.comm import peer_record_gather
from b12x.comm.peer_record_gather._preparation import _validate
from b12x.preparation import PreparationSession, PreparedCall


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": 0},
        {"topk": -1},
        {"world_size": 0},
        {"peer_records": 0},
        {"record_bytes": 0},
        {"rows": 2**30},
        {"peer_records": 2**31},
        {"record_bytes": 1.5},
    ],
)
def test_query_rejects_invalid_extents(kwargs):
    options = dict(rows=2, topk=8, world_size=4, peer_records=17, record_bytes=576)
    options.update(kwargs)
    with pytest.raises(ValueError):
        peer_record_gather.PeerRecordGatherQuery(**options)


def _cpu_inputs():
    return [
        torch.empty(4, dtype=torch.int64),
        torch.empty(2, 8, dtype=torch.int32),
        torch.empty(2, 8, dtype=torch.int32),
        torch.empty(2, dtype=torch.int32),
        torch.empty(2, 8, 576, dtype=torch.uint8),
    ]


@pytest.mark.parametrize("index", range(5))
def test_tensor_contract_rejects_dtype_and_shape(index):
    q = peer_record_gather.PeerRecordGatherQuery(
        rows=2, topk=8, world_size=4, peer_records=17
    )
    values = _cpu_inputs()
    _validate(q, torch.device("cpu"), *values)
    values[index] = values[index].to(torch.float32)
    with pytest.raises(TypeError, match="dtype"):
        _validate(q, torch.device("cpu"), *values)
    values = _cpu_inputs()
    values[index] = values[index][:1]
    with pytest.raises(ValueError, match="shape"):
        _validate(q, torch.device("cpu"), *values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "output_dtype", [torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2]
)
@pytest.mark.parametrize("compile_workers", [0, 2])
def test_exact_records_invalid_tails_and_graph_replay(output_dtype, compile_workers):
    device = torch.device("cuda", 0)
    q = peer_record_gather.PeerRecordGatherQuery(
        rows=3, topk=8, world_size=4, peer_records=17
    )
    storage = torch.randint(
        0, 256, (2, q.peer_records, q.record_bytes), device=device, dtype=torch.uint8
    )
    bases = torch.tensor(
        [storage[0].data_ptr(), storage[1].data_ptr(), 0, 1],
        dtype=torch.int64,
        device=device,
    )
    owners = torch.tensor(
        [[0, 1, -1, 4, 0, 1, 2, 3], [3] * 8, [1, 0, 1, 0, 1, 0, 1, 0]],
        device=device,
        dtype=torch.int32,
    )
    slots = torch.tensor(
        [[0, 16, 0, 0, -1, 17, 1, -1], [0] * 8, list(range(8))],
        device=device,
        dtype=torch.int32,
    )
    counts = torch.tensor([8, 0, 3], device=device, dtype=torch.int32)
    out = torch.empty(
        (q.rows, q.topk, q.record_bytes), dtype=output_dtype, device=device
    )
    p = peer_record_gather.plan(q, device=device)
    graph = torch.cuda.CUDAGraph()
    with PreparationSession(
        device=device, autotune=False, compile_workers=compile_workers
    ) as session:
        session.prepare(
            (
                p.request(
                    name="peer_records",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(bases, owners, slots, counts, out),
                        owners=(storage, bases, owners, slots, counts, out),
                    ),
                ),
            )
        )
        forward = torch.compile(
            peer_record_gather.bind(p).run, fullgraph=True, dynamic=False
        )
        forward(bases, owners, slots, counts, out)
        with session.capture(), torch.cuda.graph(graph):
            forward(bases, owners, slots, counts, out)
        session.freeze()
        try:
            for live in (3, 8, -1):
                counts[2] = live
                storage.bitwise_xor_(37)
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == before
                )
                expected = torch.zeros(
                    (q.rows, q.topk, q.record_bytes), dtype=torch.uint8
                )
                expected[0, 0] = storage[0, 0].cpu()
                expected[0, 1] = storage[1, 16].cpu()
                for column in range(max(0, live)):
                    expected[2, column] = storage[1 - column % 2, column].cpu()
                assert torch.equal(out.view(torch.uint8).cpu(), expected)
        finally:
            graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_128_rows_2048_records_16_peers_graph_replay():
    device = torch.device("cuda", 0)
    q = peer_record_gather.PeerRecordGatherQuery(
        rows=128,
        topk=2048,
        world_size=16,
        peer_records=32,
    )
    storage = torch.randint(
        0,
        256,
        (q.world_size, q.peer_records, q.record_bytes),
        device=device,
        dtype=torch.uint8,
    )
    bases = torch.tensor(
        [storage[rank].data_ptr() for rank in range(q.world_size)],
        dtype=torch.uint64,
        device=device,
    )
    owners = (
        torch.arange(q.rows * q.topk, dtype=torch.int32, device=device).reshape(
            q.rows, q.topk
        )
        % q.world_size
    )
    slots = (
        torch.arange(q.rows * q.topk, dtype=torch.int32, device=device).reshape(
            q.rows, q.topk
        )
        % q.peer_records
    )
    counts = torch.full((q.rows,), q.topk, dtype=torch.int32, device=device)
    counts[::3] = 0
    counts[1::3] = 17
    out = torch.empty(
        (q.rows, q.topk, q.record_bytes),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    p = peer_record_gather.plan(q, device=device)
    graph = torch.cuda.CUDAGraph()
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p.request(
                    name="peer_records",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(bases, owners, slots, counts, out),
                        owners=(storage, bases, owners, slots, counts, out),
                    ),
                ),
            )
        )
        with session.capture(), torch.cuda.graph(graph):
            peer_record_gather.gather(p, bases, owners, slots, counts, out)
        session.freeze()
        try:
            storage.bitwise_xor_(123)
            torch.cuda.synchronize(device)
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            expected = storage[owners.long(), slots.long()]
            expected[
                torch.arange(q.topk, device=device)[None, :] >= counts[:, None]
            ] = 0
            assert torch.equal(out.view(torch.uint8), expected)
        finally:
            graph.reset()


def test_posted_kernels_compile_sm89_zero_spills():
    """Verify posted_kernels.cu compiles cleanly for SM89 with zero stack/register spills."""
    import re
    import shutil
    import subprocess
    from pathlib import Path

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not present on PATH")
    cu = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/comm/peer_record_gather/posted_kernels.cu"
    )
    assert cu.is_file()
    res = subprocess.run(
        [nvcc, "-O3", "-arch=sm_89", "--cubin", "--ptxas-options=-v", str(cu), "-o", "/tmp/test_posted_sm89.cubin"],
        capture_output=True,
        text=True,
        check=True,
    )
    info = res.stderr + "\n" + res.stdout
    stack_matches = re.findall(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", info)
    assert len(stack_matches) == 13
    for stack, st, ld in stack_matches:
        assert (int(stack), int(st), int(ld)) == (0, 0, 0)


def test_posted_layout_twin_schedule_and_dedup_cpu_contract():
    layout = peer_record_gather.build_published_layout(128, 2048, 8)
    assert layout.total_bytes < 25 * (1 << 20)
    twin, _ = peer_record_gather.twin_link_schedule(8)
    assert peer_record_gather.sm89_slow_links_avoided(twin)

    state = peer_record_gather.DedupSliceState(capacity=327_680, world=8, max_tokens=400_000)
    tokens = torch.arange(2048, dtype=torch.int32).view(2, 1024) + 330_000
    counts = torch.full((2,), 1024, dtype=torch.int32)
    res = peer_record_gather.deduplicate_slice_tokens_reference(state, tokens, counts, end=340_000, first=True)
    assert res.prefix_mode is False
    assert res.new_unique_tokens.numel() == 2048
    assert res.owner_offsets[-1].item() == 2048

    # Second slice reusing all tokens should trigger zero additional unique records
    res2 = peer_record_gather.deduplicate_slice_tokens_reference(state, tokens, counts, end=340_000, first=False)
    assert res2.new_unique_tokens.numel() == 0
    assert torch.equal(res2.remapped_pages, res.remapped_pages)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_posted_candidate_exchange_and_dedup_stage_single_rank_cuda_parity():
    """Single-rank (world=1) GPU functional + CUDA-graph replay parity for Phase 3A."""
    device = torch.device("cuda", 0)
    rows, topk, world = 32, 256, 1
    layout = peer_record_gather.build_published_layout(rows, topk, world)
    pages = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=device)
    peer_bases = torch.tensor([pages.data_ptr()], dtype=torch.int64, device=device)

    torch.manual_seed(42)
    packed = torch.empty((rows, topk, 2), dtype=torch.float32, device=device)
    scores = torch.randn((rows, topk), dtype=torch.float32, device=device)
    scores[3, :10] = 5.0
    scores[4, :] = -0.0
    scores[4, 1::2] = 0.0
    scores[5, 0] = float("nan")
    packed[..., 0] = scores
    packed.view(torch.int32)[..., 1] = torch.arange(topk, dtype=torch.int32, device=device).expand(rows, -1)
    packed.view(torch.int32)[7, 100:] = -1
    packed[7, 100:, 0] = -float("inf")
    active = torch.ones(rows, dtype=torch.bool, device=device)
    active[0] = False

    out = torch.empty((rows, topk), dtype=torch.int32, device=device)
    peer_record_gather.prepare_posted_kernels(device)
    peer_record_gather.published_candidate_exchange(packed, active, peer_bases, out, rank=0, layout=layout)
    torch.cuda.synchronize(device)
    expected = peer_record_gather.ordered_topk_reference(packed.unsqueeze(0), active, topk=topk)
    assert torch.equal(out.cpu(), expected)

    # Dedup stage parity across <=capacity prefix and >capacity cliff inside CUDA graph
    capacity, max_tokens, page_size, record_bytes = 4096, 10_000, 128, 576
    kv_cache = torch.randint(-120, 120, (max_tokens // page_size + 1, page_size, record_bytes), dtype=torch.int8, device=device).view(torch.float8_e4m3fn)
    table = torch.arange(max_tokens // page_size + 1, dtype=torch.int32, device=device)
    slab = torch.empty((capacity, record_bytes), dtype=torch.float8_e4m3fn, device=device)
    out_pages = torch.empty((rows, topk), dtype=torch.int32, device=device)
    tokens = (torch.arange(rows * topk, dtype=torch.int32, device=device) % 4500).view(rows, topk)
    counts = torch.full((rows,), topk, dtype=torch.int32, device=device)
    end_t = torch.tensor([6000], dtype=torch.int64, device=device)

    ctrl = torch.zeros(64, dtype=torch.int32, device=device)
    cmap = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    wpos = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    bcnt = torch.zeros((rows * topk + 511) // 512, dtype=torch.int32, device=device)
    bow = torch.zeros(((rows * topk + 511) // 512) * world, dtype=torch.int32, device=device)
    newt = torch.zeros(rows * topk, dtype=torch.int32, device=device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        peer_record_gather.posted_dedup_stage_records(
            kv_cache, table, tokens, counts, end_t, slab, out_pages, peer_bases,
            dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
            block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
            rank=0, layout=layout, page_size=page_size, capacity=capacity, first=True,
        )
    graph.replay()
    torch.cuda.synchronize(device)
    flat_cache = kv_cache.view(-1, record_bytes).cpu().view(torch.uint8)
    mask = (torch.arange(topk)[None, :] < counts.cpu()[:, None]) & (tokens.cpu() >= 0)
    assert torch.equal(slab.cpu().view(torch.uint8)[out_pages.cpu()[mask].long()], flat_cache[tokens.cpu()[mask].long()])
    graph.reset()

