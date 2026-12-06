import pytest
import torch

from b12x.moe._fused_sigmoid_router import (
    compile_fused_sigmoid_router,
    fused_router_scratch_shape,
)
from b12x.moe._shared.routing import route_topk
from ..conftest import require_b12x


def _require_cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+ CUDA GPU")


@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8, 16])
@pytest.mark.parametrize("split_k", [4, 8])
def test_fused_sigmoid_router_matches_reference(rows, split_k):
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(100 + rows * 17 + split_k)
    hidden, experts, top_k = 4096, 288, 8
    scale = 2.5

    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.25
    w = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.05
    bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.05

    ref_logits = (x.float() @ w.float().T).contiguous()
    ref_sel = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ref_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    ref_wts = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    route_topk(
        ref_logits,
        ref_sel,
        ref_ids,
        ref_wts,
        renormalize=True,
        score_func="sigmoid",
        correction_bias=bias,
        routed_scaling_factor=scale,
    )

    runner = compile_fused_sigmoid_router(
        device=device,
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        max_rows=rows,
        split_k=split_k,
        has_correction_bias=True,
        renormalize=True,
        routed_scaling_factor=scale,
    )
    sc_n, fl_n = fused_router_scratch_shape(rows, experts, split_k)
    logits = torch.empty((rows, experts), dtype=torch.float32, device=device)
    scratch = torch.empty((sc_n,), dtype=torch.float32, device=device)
    flags = torch.zeros((fl_n,), dtype=torch.uint32, device=device)
    sel = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    wts = torch.empty((rows, top_k), dtype=torch.float32, device=device)

    runner(x, w, bias, logits, scratch, flags, sel, ids, wts)
    torch.cuda.synchronize()

    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(logits, ref_logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sel, ref_sel, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(wts, ref_wts, rtol=1e-4, atol=1e-4)
    assert (flags == 0).all().item()


@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("renormalize", [False, True])
def test_fused_sigmoid_router_options_and_tie_breaking(has_bias, renormalize):
    _require_cuda()
    device = torch.device("cuda:0")
    hidden, experts, top_k, rows = 4096, 288, 8, 4
    scale = 2.5

    # Identical weights across all experts exercise descending-ID tie breaking
    # and -0.0 / +0.0 canonicalization.
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    w = torch.zeros((experts, hidden), dtype=torch.bfloat16, device=device)
    bias = torch.zeros((experts,), dtype=torch.float32, device=device) if has_bias else None

    ref_logits = torch.zeros((rows, experts), dtype=torch.float32, device=device)
    ref_sel = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ref_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    ref_wts = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    route_topk(
        ref_logits,
        ref_sel,
        ref_ids,
        ref_wts,
        renormalize=renormalize,
        score_func="sigmoid",
        correction_bias=bias,
        routed_scaling_factor=scale,
    )

    runner = compile_fused_sigmoid_router(
        device=device,
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        max_rows=rows,
        split_k=8,
        has_correction_bias=has_bias,
        renormalize=renormalize,
        routed_scaling_factor=scale,
    )
    sc_n, fl_n = fused_router_scratch_shape(rows, experts, 8)
    logits = torch.empty((rows, experts), dtype=torch.float32, device=device)
    scratch = torch.empty((sc_n,), dtype=torch.float32, device=device)
    flags = torch.zeros((fl_n,), dtype=torch.uint32, device=device)
    sel = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    wts = torch.empty((rows, top_k), dtype=torch.float32, device=device)

    runner(x, w, bias, logits, scratch, flags, sel, ids, wts)
    torch.cuda.synchronize()

    expected_ties = torch.arange(experts - 1, experts - 1 - top_k, -1, dtype=torch.int32, device=device)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(ids[0], expected_ties)
    torch.testing.assert_close(wts, ref_wts, rtol=1e-5, atol=1e-5)
    assert (flags == 0).all().item()


def test_fused_sigmoid_router_cuda_graph_replay():
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(77)
    hidden, experts, top_k, rows, split_k = 4096, 288, 8, 5, 8
    runner = compile_fused_sigmoid_router(
        device=device,
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        max_rows=rows,
        split_k=split_k,
        has_correction_bias=True,
        renormalize=True,
        routed_scaling_factor=2.5,
    )
    sc_n, fl_n = fused_router_scratch_shape(rows, experts, split_k)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.2
    w = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.03
    bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.02
    logits = torch.empty((rows, experts), dtype=torch.float32, device=device)
    scratch = torch.empty((sc_n,), dtype=torch.float32, device=device)
    flags = torch.zeros((fl_n,), dtype=torch.uint32, device=device)
    sel = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    wts = torch.empty((rows, top_k), dtype=torch.float32, device=device)

    runner(x, w, bias, logits, scratch, flags, sel, ids, wts)
    torch.cuda.synchronize()
    expected_ids = ids.clone()
    expected_wts = wts.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(x, w, bias, logits, scratch, flags, sel, ids, wts)

    for _ in range(50):
        ids.fill_(-1)
        wts.zero_()
        graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(ids, expected_ids)
    assert torch.equal(wts, expected_wts)
    assert (flags == 0).all().item()
