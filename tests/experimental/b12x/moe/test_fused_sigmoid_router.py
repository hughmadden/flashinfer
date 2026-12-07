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


@pytest.mark.parametrize("rows,valid_rows", [(8, 3), (8, 0), (16, 5), (16, 9)])
def test_fused_sigmoid_router_padded_rows_with_nan(rows: int, valid_rows: int) -> None:
    """Verify B-04: num_valid_tokens skips padded hidden rows (even with NaN/Inf) and writes ids=-1, weights=0."""
    _require_cuda()
    device = torch.device("cuda:0")
    torch.manual_seed(303 + rows * 13 + valid_rows)
    hidden, experts, top_k, split_k = 4096, 288, 8, 8
    scale = 2.5

    x_live = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.25
    x_padded = x_live.clone()
    if valid_rows < rows:
        x_padded[valid_rows:] = float("nan")
        if valid_rows + 1 < rows:
            x_padded[valid_rows + 1] = float("inf")
    w = torch.randn((experts, hidden), dtype=torch.bfloat16, device=device) * 0.05
    bias = torch.randn((experts,), dtype=torch.float32, device=device) * 0.05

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
    logits = torch.full((rows, experts), float("nan"), dtype=torch.float32, device=device)
    scratch = torch.empty((sc_n,), dtype=torch.float32, device=device)
    flags = torch.zeros((fl_n,), dtype=torch.uint32, device=device)
    sel = torch.full((rows, top_k), float("nan"), dtype=torch.float32, device=device)
    ids = torch.full((rows, top_k), 999, dtype=torch.int32, device=device)
    wts = torch.full((rows, top_k), float("nan"), dtype=torch.float32, device=device)
    vt = torch.tensor([valid_rows], dtype=torch.int32, device=device)

    runner(x_padded, w, bias, logits, scratch, flags, sel, ids, wts, num_valid_tokens=vt)
    torch.cuda.synchronize()

    assert torch.isfinite(logits).all()
    assert torch.isfinite(sel).all()
    assert torch.isfinite(wts).all()
    assert (flags == 0).all().item()

    if valid_rows > 0:
        ref_logits = (x_live[:valid_rows].float() @ w.float().T).contiguous()
        ref_sel = torch.empty((valid_rows, top_k), dtype=torch.float32, device=device)
        ref_ids = torch.empty((valid_rows, top_k), dtype=torch.int32, device=device)
        ref_wts = torch.empty((valid_rows, top_k), dtype=torch.float32, device=device)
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
        assert torch.equal(ids[:valid_rows], ref_ids)
        torch.testing.assert_close(logits[:valid_rows], ref_logits, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sel[:valid_rows], ref_sel, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(wts[:valid_rows], ref_wts, rtol=1e-4, atol=1e-4)

    if valid_rows < rows:
        assert (ids[valid_rows:] == -1).all().item()
        assert (wts[valid_rows:] == 0.0).all().item()
        assert (sel[valid_rows:] == 0.0).all().item()
        assert (logits[valid_rows:] == 0.0).all().item()


def test_fused_sigmoid_router_cpu_b04_b05_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU-runnable contract check for B-04 (redux side effects, num_valid_tokens) & B-05 (SM120 PDL default)."""
    import inspect
    import b12x.moe._fused_sigmoid_router as router_mod
    import b12x._lib.utils.pdl as pdl_mod

    assert "has_side_effects=True" in inspect.getsource(router_mod._redux_max_u32)
    assert "has_side_effects=True" in inspect.getsource(router_mod._redux_max_s32)
    assert "num_valid_tokens" in inspect.signature(router_mod.FusedTensorCoreSigmoidRouterKernel.__call__).parameters
    assert 'env_var="B12X_FUSED_ROUTER_PDL"' in inspect.getsource(router_mod.compile_fused_sigmoid_router)

    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_FUSED_ROUTER_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert pdl_mod.sm120_consumer_pdl_enabled(0, env_var="B12X_FUSED_ROUTER_PDL", default=True) is True
