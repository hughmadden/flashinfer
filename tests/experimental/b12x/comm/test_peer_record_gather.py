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
    assert res_prefix.restaged is True
    assert state.last_mode == 1
    assert state.staged_prefix_end == 4096
    assert state.epoch == prior_epoch + 1
    assert state.cursor == 0
    # Same prefix end with first=False skips restaging; growing visible prefix restages; returning from dedup restages.
    res_prefix_same = peer_record_gather.deduplicate_slice_tokens_reference(state, prefix_tok, counts, end=4096, first=False)
    assert res_prefix_same.prefix_mode is True and res_prefix_same.restaged is False
    assert state.last_mode == 0 and state.staged_prefix_end == 4096
    res_prefix_grow = peer_record_gather.deduplicate_slice_tokens_reference(state, prefix_tok, counts, end=8192, first=False)
    assert res_prefix_grow.prefix_mode is True and res_prefix_grow.restaged is True
    assert state.last_mode == 1 and state.staged_prefix_end == 8192
    res_after_prefix = peer_record_gather.deduplicate_slice_tokens_reference(state, tokens, counts, end=340_000, first=False)
    assert res_after_prefix.prefix_mode is False
    assert res_after_prefix.new_unique_tokens.numel() == 2048
    assert state.last_mode == 2 and state.staged_prefix_end == 0
    res_return_prefix = peer_record_gather.deduplicate_slice_tokens_reference(state, prefix_tok, counts, end=4096, first=False)
    assert res_return_prefix.prefix_mode is True and res_return_prefix.restaged is True
    assert state.last_mode == 1 and state.staged_prefix_end == 4096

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


def _make_aligned_arena(nbytes: int, *, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
    elem = torch.empty(0, dtype=dtype).element_size()
    elems = (nbytes + elem - 1) // elem
    raw = torch.empty(elems + 64, dtype=dtype)
    off = (-raw.data_ptr() % 64) // elem
    return raw[off : off + elems]


def test_posted_rank_validation_r02_and_cuda_source_contracts():
    """R02/R04/R06: validate scalar rank tensors/subclasses before capture and verify CUDA kernel guards."""
    from pathlib import Path
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.comm.peer_record_gather import _posted

    cpu = torch.device("cpu")
    for bad_rank in (-1, 2, 1 << 32):
        bad_t = torch.tensor([bad_rank], dtype=torch.int64, device=cpu)
        with pytest.raises(ValueError, match="rank="):
            _posted._resolve_rank(bad_t, world=2, device=cpu)
        bad_param = torch.nn.Parameter(bad_t.clone(), requires_grad=False)
        with pytest.raises(ValueError, match="rank="):
            _posted._resolve_rank(bad_param, world=2, device=cpu)

    ok_t = torch.tensor([1], dtype=torch.int64, device=cpu)
    with pytest.raises(ValueError, match="expected_rank"):
        _posted._resolve_rank(ok_t, world=2, device=cpu, expected_rank=0)
    ok_param = torch.nn.Parameter(ok_t.clone(), requires_grad=False)
    resolved_param, resolved_scalar = _posted._resolve_rank(
        ok_param, world=2, device=cpu, expected_rank=1
    )
    assert type(resolved_param) is torch.Tensor
    assert resolved_scalar == 0

    meta_rank = torch.empty((1,), dtype=torch.int64, device="meta")
    assert _posted._resolve_rank(meta_rank, world=2, device=torch.device("meta"))[0] is meta_rank
    with FakeTensorMode():
        fake_rank = torch.empty((1,), dtype=torch.int64, device="cuda:0")
        assert _posted._resolve_rank(
            fake_rank, world=2, device=torch.device("cuda", 0), expected_rank=0
        )[0] is fake_rank

    cu_src = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/comm/peer_record_gather/posted_kernels.cu"
    ).read_text()
    assert "bool resolve_valid_rank(const int64_t* rank_ptr, uint32_t& rank, uint32_t world)" in cu_src.replace("\n", " ") or "resolve_valid_rank(" in cu_src
    assert cu_src.count("!resolve_valid_rank(rank_ptr, rank, world)") == 6
    assert "staged_prefix_end" in cu_src and "last_mode" in cu_src
    assert "uint8_t* d1" in cu_src


def test_posted_overlap_and_alignment_validation_r03_r04():
    """R03/R04: reject overlapping workspaces and misaligned offset views while allowing disjoint arena slices."""
    from b12x.comm.peer_record_gather import _posted

    layout = peer_record_gather.build_published_layout(4, 16, 2)
    arena = _make_aligned_arena(2 << 20)
    cursor = 0

    def alloc_slice(shape, dtype, align=64):
        nonlocal cursor
        cursor = (cursor + align - 1) & ~(align - 1)
        elem = torch.empty(0, dtype=dtype).element_size()
        nbytes = 1
        for d in shape:
            nbytes *= d
        view = arena[cursor : cursor + nbytes * elem].view(dtype).view(*shape)
        cursor += nbytes * elem
        return view

    # Disjoint candidate exchange slices in one shared arena pass.
    packed = alloc_slice((4, 16, 2), torch.float32)
    active = alloc_slice((4,), torch.bool)
    pb = alloc_slice((2,), torch.int64)
    out = alloc_slice((4, 16), torch.int32)
    stage = alloc_slice((layout.total_bytes,), torch.uint8)
    rank_t = alloc_slice((1,), torch.int64)
    rank_t.fill_(0)
    _posted._validate_candidate_exchange(
        packed, active, pb, out, rank=rank_t, layout=layout, stage=stage, expected_rank=0, require_cuda=False
    )

    # Misaligned [1:] float32 slice on packed (data_ptr % 8 == 4) and [1:] stage slice fail.
    bad_packed_raw = torch.empty(4 * 16 * 2 + 1, dtype=torch.float32)
    with pytest.raises(ValueError, match="8-byte aligned"):
        _posted._validate_candidate_exchange(
            bad_packed_raw[1:].view(4, 16, 2), active, pb, out,
            rank=rank_t, layout=layout, stage=stage, require_cuda=False,
        )
    with pytest.raises(ValueError, match="16-byte aligned"):
        _posted._validate_candidate_exchange(
            packed, active, pb, out, rank=rank_t, layout=layout,
            stage=arena[1 : 1 + layout.total_bytes], require_cuda=False,
        )

    # Overlapping candidate output vs stage or output vs packed fails.
    with pytest.raises(ValueError, match="must not overlap"):
        _posted._validate_candidate_exchange(
            packed, active, pb, stage[: 4 * 16 * 4].view(torch.int32).view(4, 16),
            rank=rank_t, layout=layout, stage=stage, require_cuda=False,
        )
    with pytest.raises(ValueError, match="must not overlap"):
        _posted._validate_candidate_exchange(
            packed, active, pb, packed.view(torch.int32).reshape(-1)[: 4 * 16].view(4, 16),
            rank=rank_t, layout=layout, stage=stage, require_cuda=False,
        )
    # Aliasing output against packed slice at identical storage offset fails.
    alias_out = arena[: 4 * 16 * 4].view(torch.int32).view(4, 16)
    with pytest.raises(ValueError, match="must not overlap"):
        _posted._validate_candidate_exchange(
            packed, active, pb, alias_out,
            rank=rank_t, layout=layout, stage=stage, require_cuda=False,
        )

    # Disjoint dedup slices in one shared arena pass.
    page_size, capacity, max_tokens = 4, 64, 128
    kv = alloc_slice((4, page_size, 576), torch.uint8)
    tbl = alloc_slice((4,), torch.int32)
    toks = alloc_slice((4, 16), torch.int32)
    cnts = alloc_slice((4,), torch.int32)
    end_t = alloc_slice((1,), torch.int64)
    slab = alloc_slice((capacity, 576), torch.uint8)
    opages = alloc_slice((4, 16), torch.int32)
    ctrl = alloc_slice((64,), torch.int32)
    cmap = alloc_slice((max_tokens,), torch.int64)
    wpos = alloc_slice((max_tokens,), torch.int64)
    bcnt = alloc_slice((1,), torch.int32)
    bow = alloc_slice((2,), torch.int32)
    newt = alloc_slice((64,), torch.int32)
    kwargs = dict(
        dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
        block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
        rank=rank_t, layout=layout, page_size=page_size, capacity=capacity,
        stage=stage, expected_rank=0, require_cuda=False,
    )
    _posted._validate_dedup_stage(kv, tbl, toks, cnts, end_t, slab, opages, pb, **kwargs)

    # R03: cache_map is winner_pos and partially overlapping views fail.
    with pytest.raises(ValueError, match="must not overlap"):
        _posted._validate_dedup_stage(
            kv, tbl, toks, cnts, end_t, slab, opages, pb,
            **{**kwargs, "winner_pos": cmap},
        )
    cmap_arena = _make_aligned_arena((max_tokens + 4) * 8)
    cmap_a = cmap_arena[: max_tokens * 8].view(torch.int64)
    wpos_partial = cmap_arena[16 : 16 + max_tokens * 8].view(torch.int64)
    with pytest.raises(ValueError, match="must not overlap"):
        _posted._validate_dedup_stage(
            kv, tbl, toks, cnts, end_t, slab, opages, pb,
            **{**kwargs, "cache_map": cmap_a, "winner_pos": wpos_partial},
        )
    # Partially overlapping mutable out_pages and read-only tokens fail.
    toks_raw = _make_aligned_arena(4 * 16 * 4 + 16)
    toks_view = toks_raw[: 4 * 16 * 4].view(torch.int32).view(4, 16)
    opages_overlap = toks_raw[8 : 8 + 4 * 16 * 4].view(torch.int32).view(4, 16)
    with pytest.raises(ValueError, match="must not overlap"):
        _posted._validate_dedup_stage(
            kv, tbl, toks_view, cnts, end_t, slab, opages_overlap, pb, **kwargs
        )
    # Disjoint slices from same pair_arena pass.
    pair_arena = _make_aligned_arena(2 * max_tokens * 8)
    _posted._validate_dedup_stage(
        kv, tbl, toks, cnts, end_t, slab, opages, pb,
        **{
            **kwargs,
            "cache_map": pair_arena[: max_tokens * 8].view(torch.int64),
            "winner_pos": pair_arena[max_tokens * 8 : 2 * max_tokens * 8].view(torch.int64),
        },
    )

    # R04: misaligned [1:] views on record_slab and local_cache and bad page_stride_bytes fail.
    bad_slab = torch.empty(capacity * 576 + 1, dtype=torch.uint8)[1:].view(capacity, 576)
    with pytest.raises(ValueError, match="4-byte aligned"):
        _posted._validate_dedup_stage(kv, tbl, toks, cnts, end_t, bad_slab, opages, pb, **kwargs)
    bad_kv = torch.empty(4 * page_size * 576 + 1, dtype=torch.uint8)[1:].view(4, page_size, 576)
    with pytest.raises(ValueError, match="4-byte aligned"):
        _posted._validate_dedup_stage(bad_kv, tbl, toks, cnts, end_t, slab, opages, pb, **kwargs)
    stride_kv_raw = _make_aligned_arena(4 * (page_size * 576 + 1))
    stride_kv = stride_kv_raw.as_strided((4, page_size, 576), (page_size * 576 + 1, 576, 1))
    with pytest.raises(ValueError, match="page_stride_bytes"):
        _posted._validate_dedup_stage(stride_kv, tbl, toks, cnts, end_t, slab, opages, pb, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_posted_dedup_prefix_growth_and_invalid_rank_replay_cuda():
    """R02/R06 Phase 3A GPU test: growing visible prefix restages poisoned slab; bad replay rank aborts dedup_begin cleanly."""
    device = torch.device("cuda", 0)
    rows, topk, world = 2, 2, 1
    capacity, max_tokens, page_size, record_bytes = 4, 16, 4, 576
    layout = peer_record_gather.build_published_layout(rows, topk, world)
    pages = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=device)
    peer_bases = torch.tensor([pages.data_ptr()], dtype=torch.int64, device=device)
    kv_cache = torch.randint(1, 250, (max_tokens // page_size, page_size, record_bytes), dtype=torch.uint8, device=device)
    table = torch.arange(max_tokens // page_size, dtype=torch.int32, device=device)
    slab = torch.full((capacity, record_bytes), 0xA5, dtype=torch.uint8, device=device)
    out_pages = torch.empty((rows, topk), dtype=torch.int32, device=device)
    counts = torch.full((rows,), topk, dtype=torch.int32, device=device)
    ctrl = torch.zeros(64, dtype=torch.int32, device=device)
    cmap = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    wpos = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    bcnt = torch.zeros(1, dtype=torch.int32, device=device)
    bow = torch.zeros(world, dtype=torch.int32, device=device)
    newt = torch.zeros(rows * topk, dtype=torch.int32, device=device)
    rank_t = torch.zeros(1, dtype=torch.int64, device=device)

    # 1) first=True, end=2 stages slots 0..1; then first=False, end=3 grows prefix & must stage slot 2.
    tok1 = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=device)
    end1 = torch.tensor([2], dtype=torch.int64, device=device)
    peer_record_gather.posted_dedup_stage_records(
        kv_cache, table, tok1, counts, end1, slab, out_pages, peer_bases,
        dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
        block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
        rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=True, stage=pages,
    )
    tok2 = torch.tensor([[2, 1], [0, 2]], dtype=torch.int32, device=device)
    end2 = torch.tensor([3], dtype=torch.int64, device=device)
    peer_record_gather.posted_dedup_stage_records(
        kv_cache, table, tok2, counts, end2, slab, out_pages, peer_bases,
        dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
        block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
        rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=False, stage=pages,
    )
    torch.cuda.synchronize(device)
    flat_kv = kv_cache.view(-1, record_bytes)
    assert torch.equal(slab[2], flat_kv[2])

    # 2) Transition to dedup (end=5 > 4), then return to prefix (first=False, end=2) -> must restage 0..1.
    tok3 = torch.tensor([[3, 4], [4, 3]], dtype=torch.int32, device=device)
    end3 = torch.tensor([5], dtype=torch.int64, device=device)
    peer_record_gather.posted_dedup_stage_records(
        kv_cache, table, tok3, counts, end3, slab, out_pages, peer_bases,
        dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
        block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
        rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=False, stage=pages,
    )
    peer_record_gather.posted_dedup_stage_records(
        kv_cache, table, tok1, counts, end1, slab, out_pages, peer_bases,
        dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
        block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
        rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=False, stage=pages,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(slab[:2], flat_kv[:2])

    # 3) R02 graph replay invalid rank (4294967296) aborts dedup_begin before mutating epoch/cursor/slice_step.
    peer_record_gather.prepare_posted_kernels(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        peer_record_gather.posted_dedup_stage_records(
            kv_cache, table, tok3, counts, end3, slab, out_pages, peer_bases,
            dedup_ctrl=ctrl, cache_map=cmap, winner_pos=wpos,
            block_counts=bcnt, block_owner_counts=bow, new_tokens=newt,
            rank=rank_t, layout=layout, page_size=page_size, capacity=capacity, first=True, stage=pages,
        )
    ctrl_before = ctrl[:14].cpu().clone()
    cmap_before = cmap.cpu().clone()
    rank_t[0] = 1 << 32
    graph.replay()
    torch.cuda.synchronize(device)
    assert ctrl[5].item() == 0  # mode == 0
    assert ctrl[10].item() == 1  # overflow == 1
    assert torch.equal(ctrl[:5].cpu(), ctrl_before[:5])  # epoch, slice_step, cursor unchanged
    assert torch.equal(ctrl[11:14].cpu(), ctrl_before[11:14])  # last_mode, staged_prefix_end unchanged
    assert torch.equal(cmap.cpu(), cmap_before)
    graph.reset()


