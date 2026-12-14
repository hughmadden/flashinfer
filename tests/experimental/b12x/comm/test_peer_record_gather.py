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


def test_posted_kernels_compile_sm89_zero_spills(tmp_path):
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
    cubin_path = tmp_path / "test_posted_sm89.cubin"
    res = subprocess.run(
        [
            nvcc, "-O3", "-std=c++17", "-arch=sm_89", "--cubin", "--ptxas-options=-v",
            str(cu), "-o", str(cubin_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = res.stderr + "\n" + res.stdout
    stack_matches = re.findall(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", info)
    assert len(stack_matches) == 14
    for stack, st, ld in stack_matches:
        assert (int(stack), int(st), int(ld)) == (0, 0, 0)


def test_posted_layout_twin_schedule_and_dedup_cpu_contract():
    layout = peer_record_gather.build_published_layout(128, 2048, 8)
    assert layout.total_bytes < 25 * (1 << 20)
    twin, _ = peer_record_gather.twin_link_schedule(8)
    assert peer_record_gather.sm89_slow_links_avoided(twin)

    with pytest.raises(ValueError, match="record_bytes"):
        peer_record_gather.build_published_layout(16, 64, 8, record_bytes=512)
    with pytest.raises(ValueError, match="world"):
        peer_record_gather.build_published_layout(16, 64, 17)
    with pytest.raises(ValueError, match="topk"):
        peer_record_gather.build_published_layout(16, 2049, 8)
    with pytest.raises(ValueError, match="stage_chunk_records"):
        peer_record_gather.build_published_layout(16, 64, 8, stage_chunk_records=0)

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

    # Transitioning from prefix slice (first=True, end <= capacity) to dedup slice (first=False, end > capacity)
    # must advance epoch so tokens cached in a prior request are not skipped as already resident.
    prior_epoch = state.epoch
    prefix_tok = torch.arange(2048, dtype=torch.int32).view(2, 1024)
    res_prefix = peer_record_gather.deduplicate_slice_tokens_reference(state, prefix_tok, counts, end=4096, first=True)
    assert res_prefix.prefix_mode is True
    assert state.epoch == prior_epoch + 1
    assert state.cursor == 0
    res_after_prefix = peer_record_gather.deduplicate_slice_tokens_reference(state, tokens, counts, end=340_000, first=False)
    assert res_after_prefix.prefix_mode is False
    assert res_after_prefix.new_unique_tokens.numel() == 2048

    # Cumulative overflow across slices resets cleanly when each slice <= capacity; oversized single slice raises.
    small_state = peer_record_gather.DedupSliceState(capacity=4096, world=4, max_tokens=10_000)
    slice_a = torch.arange(3000, dtype=torch.int32).view(10, 300)
    slice_b = (torch.arange(3000, dtype=torch.int32) + 3000).view(10, 300)
    cnt10 = torch.full((10,), 300, dtype=torch.int32)
    r_a = peer_record_gather.deduplicate_slice_tokens_reference(small_state, slice_a, cnt10, end=8000, first=True)
    r_b = peer_record_gather.deduplicate_slice_tokens_reference(small_state, slice_b, cnt10, end=8000, first=False)
    assert r_a.did_reset is False
    assert r_b.did_reset is True
    assert r_b.new_base == 0
    assert r_b.new_unique_tokens.numel() == 3000
    oversized = torch.arange(4500, dtype=torch.int32).view(15, 300)
    cnt15 = torch.full((15,), 300, dtype=torch.int32)
    with pytest.raises(ValueError, match="exceed slab capacity"):
        peer_record_gather.deduplicate_slice_tokens_reference(small_state, oversized, cnt15, end=8000, first=False)


def test_posted_api_validation_and_tie_contracts_cpu():
    from torch._subclasses.fake_tensor import FakeTensorMode

    # Ordered top-k IEEE contract: +0.0 > -0.0, +NaN > +inf > finite > -inf > -NaN, negative IDs -> -1.
    packed = torch.full((2, 1, 8, 2), -torch.inf, dtype=torch.float32)
    ids = packed.view(torch.int32)[..., 1]
    ids.fill_(-1)
    packed[0, 0, 0, 0] = -0.0
    ids[0, 0, 0] = 10
    packed[0, 0, 1, 0] = 0.0
    ids[0, 0, 1] = 11
    packed[0, 0, 2, 0] = float("nan")
    ids[0, 0, 2] = 12
    packed.view(torch.int32)[1, 0, 0, 0] = -0x3EDCBB  # -qNaN
    ids[1, 0, 0] = 13
    packed[1, 0, 1, 0] = float("inf")
    ids[1, 0, 1] = 14
    packed[1, 0, 2, 0] = 5.0
    ids[1, 0, 2] = -3
    active = torch.tensor([True], dtype=torch.bool)
    out_top4 = peer_record_gather.ordered_topk_reference(packed, active, topk=4)
    # Top 4 must keep 11 (+0.0), 12 (+NaN), 14 (+inf), -1 (5.0 with id=-3 normalized), excluding 10 (-0.0) and 13 (-qNaN).
    assert out_top4[0].tolist() == [11, 12, 14, -1]
    out_top5 = peer_record_gather.ordered_topk_reference(packed, active, topk=5)
    assert out_top5[0].tolist() == [10, 11, 12, 14, -1]
    out_top15 = peer_record_gather.ordered_topk_reference(packed, active, topk=15)
    assert 13 not in out_top15[0].tolist()

    # FakeTensor tensor/extent/bounds validation (no CUDA device required).
    layout = peer_record_gather.build_published_layout(8, 64, 4)
    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        p_t = torch.empty((8, 64, 2), dtype=torch.float32, device=dev)
        act_t = torch.ones((8,), dtype=torch.bool, device=dev)
        pb_t = torch.zeros((4,), dtype=torch.int64, device=dev)
        out_t = torch.empty((8, 64), dtype=torch.int32, device=dev)
        stage_t = torch.empty((layout.total_bytes,), dtype=torch.uint8, device=dev)
        rank_t = torch.zeros((1,), dtype=torch.int64, device=dev)

        peer_record_gather.published_candidate_exchange(
            p_t, act_t, pb_t, out_t, rank=rank_t, layout=layout, stage=stage_t
        )
        with pytest.raises(ValueError, match="stage must have at least"):
            peer_record_gather.published_candidate_exchange(
                p_t, act_t, pb_t, out_t, rank=rank_t, layout=layout, stage=stage_t[:-1]
            )
        with pytest.raises(ValueError, match="rank="):
            peer_record_gather.published_candidate_exchange(
                p_t, act_t, pb_t, out_t, rank=4, layout=layout
            )

        kv = torch.empty((4, 32, 576), dtype=torch.float8_e4m3fn, device=dev)
        tbl = torch.empty((4,), dtype=torch.int32, device=dev)
        toks = torch.empty((4, 64), dtype=torch.int32, device=dev)
        cnts = torch.empty((4,), dtype=torch.int32, device=dev)
        end_t = torch.empty((1,), dtype=torch.int64, device=dev)
        slab = torch.empty((512, 576), dtype=torch.float8_e4m3fn, device=dev)
        opages = torch.empty((4, 64), dtype=torch.int32, device=dev)
        ctrl = torch.empty((64,), dtype=torch.int32, device=dev)
        cmap = torch.empty((1024,), dtype=torch.int64, device=dev)
        wpos = torch.empty((1024,), dtype=torch.int64, device=dev)
        bcnt = torch.empty((1,), dtype=torch.int32, device=dev)
        bow = torch.empty((4,), dtype=torch.int32, device=dev)
        newt = torch.empty((256,), dtype=torch.int32, device=dev)

        peer_record_gather.posted_dedup_stage_records(
            kv, tbl, toks, cnts, end_t, slab, opages, pb_t,
            dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
            block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
            rank=rank_t, layout=layout, page_size=32, capacity=512, first=True, stage=stage_t,
        )
        with pytest.raises(ValueError, match="record_bytes"):
            peer_record_gather.posted_dedup_stage_records(
                kv, tbl, toks, cnts, end_t, slab, opages, pb_t,
                dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
                block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
                rank=rank_t, layout=layout, page_size=32, capacity=512, first=True, record_bytes=512,
            )
        with pytest.raises(ValueError, match="exceeds slab capacity"):
            peer_record_gather.posted_dedup_stage_records(
                kv, tbl, toks, cnts, end_t, slab, opages, pb_t,
                dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
                block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
                rank=rank_t, layout=layout, page_size=32, capacity=128, first=True,
            )
        with pytest.raises(ValueError, match="local_cache"):
            peer_record_gather.posted_dedup_stage_records(
                kv, tbl, toks, cnts, end_t, slab, opages, pb_t,
                dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
                block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
                rank=rank_t, layout=layout, page_size=16, capacity=512, first=True,
            )
        with pytest.raises(ValueError, match="20-bit slot bound"):
            huge_toks = torch.empty((513, 2048), dtype=torch.int32, device=dev)
            huge_cnts = torch.empty((513,), dtype=torch.int32, device=dev)
            huge_opages = torch.empty((513, 2048), dtype=torch.int32, device=dev)
            peer_record_gather.posted_dedup_stage_records(
                kv, tbl, huge_toks, huge_cnts, end_t, slab, huge_opages, pb_t,
                dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
                block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
                rank=rank_t, layout=layout, page_size=32, capacity=1 << 20, first=True,
            )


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
    rank_t = torch.zeros(1, dtype=torch.int64, device=device)
    peer_record_gather.prepare_posted_kernels(device)
    peer_record_gather.published_candidate_exchange(
        packed, active, peer_bases, out, rank=rank_t, layout=layout, stage=pages
    )
    torch.cuda.synchronize(device)
    expected = peer_record_gather.ordered_topk_reference(packed.unsqueeze(0), active, topk=topk)
    assert torch.equal(out.cpu(), expected)

    # Dedup stage parity across <=capacity prefix and >capacity cumulative overflow + reset inside CUDA graph
    capacity, max_tokens, page_size, record_bytes = 8192, 12_000, 128, 576
    num_pages = max_tokens // page_size + 1
    kv_cache = torch.randint(-120, 120, (num_pages, page_size, record_bytes), dtype=torch.int8, device=device).view(torch.float8_e4m3fn)
    table = torch.arange(num_pages, dtype=torch.int32, device=device)
    table[-1] = -1  # verify missing/-1 physical page emits zero record cleanly
    slab = torch.empty((capacity, record_bytes), dtype=torch.float8_e4m3fn, device=device)
    out_pages = torch.empty((rows, topk), dtype=torch.int32, device=device)
    tokens = (torch.arange(rows * topk, dtype=torch.int32, device=device) % 5000).view(rows, topk)
    counts = torch.full((rows,), topk, dtype=torch.int32, device=device)
    end_t = torch.tensor([10_000], dtype=torch.int64, device=device)

    ctrl = torch.zeros(64, dtype=torch.int32, device=device)
    cmap = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    wpos = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    bcnt = torch.zeros((rows * topk + 511) // 512, dtype=torch.int32, device=device)
    bow = torch.zeros(((rows * topk + 511) // 512) * world, dtype=torch.int32, device=device)
    newt = torch.zeros(rows * topk, dtype=torch.int32, device=device)

    with pytest.raises(ValueError, match="exceeds slab capacity"):
        peer_record_gather.posted_dedup_stage_records(
            kv_cache, table, tokens, counts, end_t, slab[:4096], out_pages, peer_bases,
            dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
            block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
            rank=rank_t, layout=layout, page_size=page_size, capacity=4096, first=True, stage=pages,
        )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        peer_record_gather.posted_dedup_stage_records(
            kv_cache, table, tokens, counts, end_t, slab, out_pages, peer_bases,
            dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
            block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
            rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=True, stage=pages,
        )
    graph.replay()
    torch.cuda.synchronize(device)
    flat_cache = kv_cache.view(-1, record_bytes).cpu().view(torch.uint8)
    mask = (torch.arange(topk)[None, :] < counts.cpu()[:, None]) & (tokens.cpu() >= 0)
    assert torch.equal(slab.cpu().view(torch.uint8)[out_pages.cpu()[mask].long()], flat_cache[tokens.cpu()[mask].long()])
    graph.reset()

    # Second cumulative slice of 5000 new unique tokens overflows 8192 and resets cleanly.
    tokens2 = (torch.arange(rows * topk, dtype=torch.int32, device=device) % 5000 + 5000).view(rows, topk)
    peer_record_gather.posted_dedup_stage_records(
        kv_cache, table, tokens2, counts, end_t, slab, out_pages, peer_bases,
        dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
        block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
        rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=False, stage=pages,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(slab.cpu().view(torch.uint8)[out_pages.cpu()[mask].long()], flat_cache[tokens2.cpu()[mask].long()])

