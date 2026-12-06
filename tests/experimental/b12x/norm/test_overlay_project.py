# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for prepared per-row low-rank runtime overlay projection."""

import pytest
import torch

from b12x.norm import overlay_project
from b12x.preparation import PreparationSession, PreparedCall


def test_preparation_catalog_resolves_overlay_project_contract():
    from b12x.preparation.catalog import TUNING_COMPONENTS

    registrations = [
        entry
        for entry in TUNING_COMPONENTS
        if entry.op_qualname == "norm.overlay_project"
    ]
    assert len(registrations) == 1
    assert registrations[0].load() is overlay_project.TUNING


@pytest.mark.parametrize("width", [0, -4, 3, True, 2**24 + 4])
def test_query_rejects_unsupported_hidden_size(width):
    with pytest.raises(ValueError, match="multiple of four"):
        overlay_project.OverlayProjectQuery(hidden_size=width)


def test_reference_preserves_stock_rows_and_matches_exact_low_rank_math():
    torch.manual_seed(42)
    hidden, tokens = 5120, 6
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    x_orig = x.clone()
    requests = torch.tensor([0, 1, 0, 2, 1, 3], dtype=torch.int64)
    # Req 0: stock (0.0), Req 1: drowzeys rank-1 (slot 1), Req 2: asymmetric rank-3 (slot 2), Req 3: stock
    overlay_slots = torch.tensor([0.0, 1.0, 2.0, 0.0], dtype=torch.float32)

    max_overlays, num_sites, num_layers = 4, 2, 40
    meta = torch.zeros((max_overlays, num_sites, num_layers, 4), dtype=torch.int32)
    scales = torch.zeros((max_overlays, num_sites, num_layers), dtype=torch.float32)
    pool = torch.zeros((16, hidden), dtype=torch.float32)

    # Slot 1: symmetric rank-1 (drowzeys style, alpha=3.5 on layer 10 site 0, c_off_p1=0)
    r = torch.randn(hidden, dtype=torch.float32)
    r = r / r.norm()
    pool[0] = r
    meta[0, 0, 10] = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
    scales[0, 0, 10] = 3.5

    # Slot 2: asymmetric rank-3 A(B^T y) on layer 10 site 0
    A = torch.randn((3, hidden), dtype=torch.float32) * 0.05
    B = torch.randn((3, hidden), dtype=torch.float32) * 0.05
    pool[1:4] = A
    pool[4:7] = B
    meta[1, 0, 10] = torch.tensor([1, 4, 3, 0], dtype=torch.int32)
    scales[1, 0, 10] = 1.25

    overlay_project.reference_apply(
        x, requests, overlay_slots, meta, scales, pool, site=0, layer=10
    )

    # Stock rows (tokens 0, 2, 5) must be bit-identical
    for idx in (0, 2, 5):
        assert torch.equal(x[idx].view(torch.int16), x_orig[idx].view(torch.int16))

    # Slot 1 rows (tokens 1, 4) match y - 3.5 * r * (r^T y)
    for idx in (1, 4):
        y = x_orig[idx].float()
        expected = (y - 3.5 * (y @ r) * r).to(torch.bfloat16)
        assert torch.equal(x[idx].view(torch.int16), expected.view(torch.int16))

    # Slot 2 row (token 3) matches y - 1.25 * A^T (B y)
    y = x_orig[3].float()
    expected = (y - 1.25 * (A.T @ (B @ y))).to(torch.bfloat16)
    assert torch.equal(x[3].view(torch.int16), expected.view(torch.int16))

    # Unedited layer (layer 9) leaves every row bit-identical
    x_layer9 = x_orig.clone()
    overlay_project.reference_apply(
        x_layer9, requests, overlay_slots, meta, scales, pool, site=0, layer=9
    )
    assert torch.equal(x_layer9.view(torch.int16), x_orig.view(torch.int16))


def test_reference_exact_grimjim_norm_preserving_and_tp_linearity():
    """Prove y' = c * y - alpha * a * (b^T y) matches grimjim norm-preserving W_out @ x
    and commutes linearly across TP rank partials."""
    torch.manual_seed(1017)
    hidden, in_dim, tokens, tp = 256, 128, 4, 4
    W = torch.randn((hidden, in_dim), dtype=torch.float32) * 0.1
    u = torch.randn(hidden, dtype=torch.float32)
    u = u / u.norm()
    alpha = 3.2

    # Reference grimjim norm-preserving biprojection (WARMIND-1017 EXPLAINER.md §1.2)
    d = W.norm(dim=1)
    W_hat = W / d[:, None]
    W_hat_p = W_hat - alpha * torch.outer(u, u @ W_hat)
    n = W_hat_p.norm(dim=1)
    W_out = (d / n)[:, None] * W_hat_p

    # Exact overlay decomposition: c = 1/n, a = (d/n)*u, b = u/d
    c_vec = 1.0 / n
    a_vec = (d / n) * u
    b_vec = u / d

    meta = torch.zeros((1, 2, 4, 4), dtype=torch.int32)
    scales = torch.zeros((1, 2, 4), dtype=torch.float32)
    pool = torch.zeros((4, hidden), dtype=torch.float32)
    pool[0] = a_vec
    pool[1] = b_vec
    pool[2] = c_vec
    meta[0, 0, 1] = torch.tensor([0, 1, 1, 3], dtype=torch.int32)
    scales[0, 0, 1] = alpha

    inp = torch.randn((tokens, in_dim), dtype=torch.float32)
    expected_full = (inp @ W_out.T).to(torch.bfloat16)

    # 1. Full activation overlay
    y_full = (inp @ W.T).to(torch.bfloat16)
    requests = torch.zeros(tokens, dtype=torch.int64)
    overlay_slots = torch.tensor([1.0], dtype=torch.float32)
    overlay_project.reference_apply(
        y_full, requests, overlay_slots, meta, scales, pool, site=0, layer=1
    )
    torch.testing.assert_close(y_full, expected_full, atol=2e-2, rtol=2e-2)

    # 2. TP-sharded partial outputs projected per rank BEFORE AllReduce sum
    shard = in_dim // tp
    partial_sum = torch.zeros((tokens, hidden), dtype=torch.float32)
    for rank in range(tp):
        sl = slice(rank * shard, (rank + 1) * shard)
        y_rank = (inp[:, sl] @ W[:, sl].T).to(torch.bfloat16)
        overlay_project.reference_apply(
            y_rank, requests, overlay_slots, meta, scales, pool, site=0, layer=1
        )
        partial_sum += y_rank.float()
    torch.testing.assert_close(
        partial_sum.to(torch.bfloat16), expected_full, atol=3e-2, rtol=3e-2
    )


def test_reference_4stream_glp_projection():
    torch.manual_seed(7)
    hidden, tokens, streams = 128, 3, 4
    x = torch.randn((tokens, streams, hidden), dtype=torch.bfloat16)
    x_orig = x.clone()
    requests = torch.tensor([0, 1, 0], dtype=torch.int64)
    overlay_slots = torch.tensor([0.0, 1.0], dtype=torch.float32)
    meta = torch.zeros((2, 2, 4, 4), dtype=torch.int32)
    scales = torch.zeros((2, 2, 4), dtype=torch.float32)
    pool = torch.zeros((4, hidden), dtype=torch.float32)
    d = torch.randn(hidden, dtype=torch.float32)
    d = d / d.norm()
    pool[0] = d
    meta[0, 1, 2] = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
    scales[0, 1, 2] = 0.75

    overlay_project.reference_apply(
        x, requests, overlay_slots, meta, scales, pool, site=1, layer=2
    )
    assert torch.equal(x[0].view(torch.int16), x_orig[0].view(torch.int16))
    assert torch.equal(x[2].view(torch.int16), x_orig[2].view(torch.int16))
    for s in range(streams):
        y = x_orig[1, s].float()
        expected = (y - 0.75 * (y @ d) * d).to(torch.bfloat16)
        assert torch.equal(x[1, s].view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("streams", [1, 4])
def test_reference_ignores_padded_and_oob_requests(streams):
    """Padded (-1) and out-of-range request indices must stay bit-identical
    even when overlay_slots[-1] holds an active overlay."""
    torch.manual_seed(123)
    hidden, tokens = 128, 5
    shape = (tokens, hidden) if streams == 1 else (tokens, streams, hidden)
    x = torch.randn(shape, dtype=torch.bfloat16)
    x_orig = x.clone()
    requests = torch.tensor([0, -1, 1, -1, 99], dtype=torch.int64)
    # Slot -1 (index 2) is active (1.0), so Python wrap-around would corrupt padded rows.
    overlay_slots = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)

    meta = torch.zeros((2, 2, 16, 4), dtype=torch.int32)
    scales = torch.zeros((2, 2, 16), dtype=torch.float32)
    pool = torch.zeros((4, hidden), dtype=torch.float32)
    r = torch.randn(hidden, dtype=torch.float32)
    r = r / r.norm()
    pool[0] = r
    meta[0, 0, 10] = torch.tensor([0, 0, 1, 0], dtype=torch.int32)
    scales[0, 0, 10] = 3.5

    overlay_project.reference_apply(
        x, requests, overlay_slots, meta, scales, pool, site=0, layer=10
    )

    # Stock row (0), padded rows (1, 3 -> req_idx=-1), and OOB row (4 -> req_idx=99) are bit-identical.
    for idx in (0, 1, 3, 4):
        assert torch.equal(x[idx].view(torch.int16), x_orig[idx].view(torch.int16))

    # Valid active row (token 2 -> req_idx=1 -> overlay_slots[1] == 1.0) gets projected.
    y = x_orig[2].float()
    expected = (y - 3.5 * ((y @ r).unsqueeze(-1) * r)).to(torch.bfloat16)
    assert torch.equal(x[2].view(torch.int16), expected.view(torch.int16))
    assert not torch.equal(x[2].view(torch.int16), x_orig[2].view(torch.int16))


def test_overlay_project_kernel_signature_and_compile_spec_version(monkeypatch):
    """Verify num_slots bounds-check wiring and KernelCompileSpec version bump."""
    if not overlay_project._HAS_CUTE:
        pytest.skip("cutlass DSL not installed")

    import contextlib
    import inspect

    call_fn = getattr(overlay_project.OverlayRowProject.__call__, "_func", overlay_project.OverlayRowProject.__call__)
    kernel_fn = getattr(overlay_project.OverlayRowProject.kernel, "_func", overlay_project.OverlayRowProject.kernel)
    call_params = list(inspect.signature(call_fn).parameters)[1:]
    kernel_params = list(inspect.signature(kernel_fn).parameters)[1:]
    assert "num_slots" in call_params
    assert "num_slots" in kernel_params
    assert call_params.index("num_slots") == call_params.index("tokens") + 1
    assert call_params.index("site_layer_idx") == call_params.index("num_slots") + 1
    assert kernel_params.index("site_layer_idx") == kernel_params.index("num_slots") + 1

    captured = {}

    def fake_compile_cute(entry, *args, compile_spec=None, **kwargs):
        captured["entry"] = entry
        captured["args"] = args
        captured["compile_spec"] = compile_spec
        return "compiled_stub"

    monkeypatch.setattr(overlay_project, "compile_cute", fake_compile_cute)
    monkeypatch.setattr(overlay_project, "current_cuda_stream", lambda: "stream_stub")
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())

    compile_fn = getattr(overlay_project._compile, "__wrapped__", overlay_project._compile)
    result = compile_fn(128, 1, 8, False, 0)
    assert result == "compiled_stub"
    assert len(captured["args"]) == len(call_params)
    assert captured["compile_spec"].kernel_id == "norm.overlay_project"
    assert captured["compile_spec"].version == 2


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        ((8, 9), True),
        ((12, 0), True),
        ((12, 1), True),
        ((8, 0), False),
        (None, False),
    ],
)
def test_is_supported_accepts_sm89_and_sm120(monkeypatch, cap, expected):
    from b12x._lib import gating

    monkeypatch.setattr(gating, "get_compute_capability", lambda device=None: cap)
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda minimum=gating.MIN_CUTLASS_DSL: True)
    assert overlay_project.is_supported() is expected


def test_fake_tensor_tracing_overlay_project():
    from torch._subclasses.fake_tensor import FakeTensorMode

    q = overlay_project.OverlayProjectQuery(hidden_size=128, streams=1, max_rank=8)
    plan = overlay_project.plan(q, device="cuda:0")
    assert plan.contract is overlay_project.TUNING

    with FakeTensorMode():
        x = torch.empty((5, 128), dtype=torch.bfloat16, device="cuda")
        requests = torch.empty((5,), dtype=torch.int64, device="cuda")
        overlay_slots = torch.zeros((3,), dtype=torch.float32, device="cuda")
        meta = torch.zeros((2, 2, 4, 4), dtype=torch.int32, device="cuda")
        scales = torch.zeros((2, 2, 4), dtype=torch.float32, device="cuda")
        pool = torch.zeros((4, 128), dtype=torch.float32, device="cuda")
        out = overlay_project.run(
            x,
            requests,
            overlay_slots,
            meta,
            scales,
            pool,
            site=0,
            layer=1,
            plan=plan,
        )
        assert out is x
        assert out.shape == (5, 128)


def test_overlay_project_has_zero_op_boundary_violations():
    from pathlib import Path
    import importlib.util

    op_boundary_path = (
        Path(__file__).resolve().parents[1] / "preparation" / "test_op_boundary.py"
    )
    spec = importlib.util.spec_from_file_location("_test_op_boundary", op_boundary_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    overlay_violations = [
        v for v in mod.op_boundary_violations() if "overlay_project" in v
    ]
    assert overlay_violations == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned CUDA GPU")
@pytest.mark.parametrize("streams,single_request", [(1, False), (1, True), (4, False)])
@torch.no_grad()
def test_cuda_graph_matches_reference_and_preserves_stock_bits(streams, single_request):
    torch.cuda.set_device(0)
    rng = torch.Generator(device="cuda").manual_seed(2026)
    tokens, hidden = 8, 5120
    shape = (tokens, hidden) if streams == 1 else (tokens, streams, hidden)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
    requests = torch.tensor([0, 1, 0, 2, 1, 0, 2, 3], device="cuda", dtype=torch.int64)
    overlay_slots = torch.tensor(
        [1.0 if single_request else 0.0, 1.0, 2.0, 0.0],
        device="cuda",
        dtype=torch.float32,
    )
    meta = torch.zeros((4, 2, 40, 4), device="cuda", dtype=torch.int32)
    scales = torch.zeros((4, 2, 40), device="cuda", dtype=torch.float32)
    pool = torch.zeros((16, hidden), device="cuda", dtype=torch.float32)

    r = torch.randn(hidden, device="cuda", dtype=torch.float32, generator=rng)
    r = r / r.norm()
    pool[0] = r
    meta[0, 0, 10] = torch.tensor([0, 0, 1, 0], device="cuda", dtype=torch.int32)
    scales[0, 0, 10] = 3.5

    A = torch.randn((3, hidden), device="cuda", dtype=torch.float32, generator=rng) * 0.05
    B = torch.randn((3, hidden), device="cuda", dtype=torch.float32, generator=rng) * 0.05
    c = 1.0 + torch.randn(hidden, device="cuda", dtype=torch.float32, generator=rng) * 0.05
    pool[1:4] = A
    pool[4:7] = B
    pool[7] = c
    meta[1, 0, 10] = torch.tensor([1, 4, 3, 8], device="cuda", dtype=torch.int32)
    scales[1, 0, 10] = 1.25

    query = overlay_project.query_from_call(
        x, requests, overlay_slots, meta, scales, pool,
        site=0, layer=10, max_rank=16, single_request=single_request,
    )
    plan = overlay_project.plan(query, device=x.device)
    with PreparationSession(device=x.device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="overlay_project",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            x, requests, overlay_slots, meta, scales, pool, site=0, layer=10
                        ),
                        output=x,
                    ),
                ),
            )
        )

        def forward(buf):
            return overlay_project.run(
                buf, requests, overlay_slots, meta, scales, pool, site=0, layer=10, plan=plan
            )

        compiled = torch.compile(forward, fullgraph=True)
        compiled(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled(x)
        session.freeze()

        seed = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        x.copy_(seed)
        expected = seed.clone()
        overlay_project.reference_apply(
            expected, requests, overlay_slots, meta, scales, pool,
            site=0, layer=10, single_request=single_request,
        )
        graph.replay()
        torch.cuda.synchronize()

        if not single_request:
            # Stock rows must be strictly bit-identical
            for idx in (0, 2, 5, 7):
                assert torch.equal(x[idx].view(torch.int16), seed[idx].view(torch.int16))
        torch.testing.assert_close(x, expected, atol=1e-2, rtol=1e-2)
        graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned CUDA GPU")
@torch.no_grad()
def test_cuda_padded_and_oob_requests_leave_padded_rows_bit_identical():
    torch.cuda.set_device(0)
    rng = torch.Generator(device="cuda").manual_seed(2027)
    tokens, hidden = 5, 256
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16, generator=rng)
    x_orig = x.clone()
    requests = torch.tensor([0, -1, 1, -1, 99], device="cuda", dtype=torch.int64)
    overlay_slots = torch.tensor([0.0, 1.0, 1.0], device="cuda", dtype=torch.float32)
    meta = torch.zeros((2, 2, 16, 4), device="cuda", dtype=torch.int32)
    scales = torch.zeros((2, 2, 16), device="cuda", dtype=torch.float32)
    pool = torch.zeros((4, hidden), device="cuda", dtype=torch.float32)
    r = torch.randn(hidden, device="cuda", dtype=torch.float32, generator=rng)
    r = r / r.norm()
    pool[0] = r
    meta[0, 0, 10] = torch.tensor([0, 0, 1, 0], device="cuda", dtype=torch.int32)
    scales[0, 0, 10] = 3.5

    query = overlay_project.query_from_call(
        x, requests, overlay_slots, meta, scales, pool, site=0, layer=10, max_rank=8
    )
    plan = overlay_project.plan(query, device=x.device)
    with PreparationSession(device=x.device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="overlay_project_padded",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            x, requests, overlay_slots, meta, scales, pool, site=0, layer=10
                        ),
                        output=x,
                    ),
                ),
            )
        )
        x.copy_(x_orig)
        expected = x_orig.clone()
        overlay_project.reference_apply(
            expected, requests, overlay_slots, meta, scales, pool, site=0, layer=10
        )
        overlay_project.run(
            x, requests, overlay_slots, meta, scales, pool, site=0, layer=10, plan=plan
        )
        torch.cuda.synchronize()
        for idx in (0, 1, 3, 4):
            assert torch.equal(x[idx].view(torch.int16), x_orig[idx].view(torch.int16))
        torch.testing.assert_close(x[2], expected[2], atol=1e-2, rtol=1e-2)
