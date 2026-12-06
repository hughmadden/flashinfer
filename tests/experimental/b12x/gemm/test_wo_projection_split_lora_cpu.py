"""CPU-only unit tests for opt-in split_lora and run_with_lora_out in b12x.gemm.wo_projection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import (
    MXFP8Rows,
    WOProjectionBinding,
    _materialize_wo_projection_scratch,
)
from b12x.gemm.wo_projection._preparation import _PreparedWO
from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity


SM120 = SimpleNamespace(
    ordinal=0,
    identity=DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120"),
)
SM89 = SimpleNamespace(
    ordinal=0,
    identity=DeviceIdentity("nvidia", (8, 9), 114, "Synthetic SM89"),
)


def _caps(*, max_tokens: int = 4, groups: int = 4, group_width: int = 512, rank: int = 128, hidden: int = 256, device: str = "cuda:0"):
    return wo.Caps(
        device=device,
        max_tokens=max_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )


def test_query_split_lora_defaults_and_validation():
    q_default = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=4,
        groups=4,
        group_width=512,
        rank=128,
        hidden=256,
    )
    assert q_default.split_lora is False
    TUNING.validate_query(q_default, SM120.identity)

    q_enabled = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=4,
        groups=4,
        group_width=512,
        rank=128,
        hidden=256,
        split_lora=True,
    )
    assert q_enabled.split_lora is True
    assert TUNING.encode_query(q_enabled)["split_lora"] is True
    TUNING.validate_query(q_enabled, SM120.identity)
    TUNING.validate_query(q_enabled, SM89.identity)

    for bad in (1, 0, "true", None):
        with pytest.raises(TypeError, match="split_lora"):
            wo.plan(_caps(), invocation={"split_lora": bad})
        bad_q = WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=4,
            groups=4,
            group_width=512,
            rank=128,
            hidden=256,
            split_lora=bad,  # type: ignore[arg-type]
        )
        with pytest.raises(TypeError, match="split_lora"):
            TUNING.validate_query(bad_q, SM120.identity)


def test_plan_split_lora_disables_quantize_c_and_keeps_fused_b_policy():
    # Case 1: SM120 with max_tokens=16 -> fused_b disabled; stock uses quantize_c=True,
    # while split_lora=True must force quantize_c=False so ordinary_a writes BF16 tmp.
    caps_16 = _caps(max_tokens=16, groups=4, group_width=4096, rank=1024, hidden=4096)
    plan_stock = wo.plan(caps_16)
    plan_lora = wo.plan(caps_16, invocation={"split_lora": True})
    assert plan_stock.query.split_lora is False
    assert plan_lora.query.split_lora is True

    cfg_stock = TUNING.default_config(plan_stock.query, SM120.identity)
    cfg_lora = TUNING.default_config(plan_lora.query, SM120.identity)
    stock_a = plan_stock._compile_jobs(cfg_stock, SM120)[0].args[0]
    lora_a = plan_lora._compile_jobs(cfg_lora, SM120)[0].args[0]
    assert stock_a["quantize_c"] is True
    assert lora_a["quantize_c"] is False

    # Case 2: SM120 decode (max_tokens=4, static) -> fused_b stays enabled for split_lora=True,
    # and ordinary_a keeps quantize_c=False.
    caps_4 = _caps(max_tokens=4, groups=4, group_width=4096, rank=1024, hidden=4096)
    plan_lora_sm120 = wo.plan(caps_4, invocation={"split_lora": True})
    cfg_sm120 = TUNING.default_config(plan_lora_sm120.query, SM120.identity)
    jobs_sm120 = plan_lora_sm120._compile_jobs(cfg_sm120, SM120)
    assert jobs_sm120[0].args[0]["quantize_c"] is False
    assert any(
        job.factory.endswith(":_compile_dense_fused_quant_lowering")
        for job in jobs_sm120
    )

    # Case 3: SM89 (max_tokens=4 and max_tokens=16) -> no fused_b (Hopper+ TMA only)
    # and quantize_c forced False for split_lora=True.
    for tokens in (4, 16):
        plan_lora_sm89 = wo.plan(
            _caps(max_tokens=tokens, groups=4, group_width=4096, rank=1024, hidden=4096),
            invocation={"split_lora": True},
        )
        cfg_sm89 = TUNING.default_config(plan_lora_sm89.query, SM89.identity)
        jobs_sm89 = plan_lora_sm89._compile_jobs(cfg_sm89, SM89)
        assert jobs_sm89[0].args[0]["quantize_c"] is False
        assert not any(
            job.factory.endswith(":_compile_dense_fused_quant_lowering")
            for job in jobs_sm89
        )


def _dummy_weights(device, *, groups: int, group_width: int, rank: int, hidden: int, with_scale_rows: bool):
    def make_rows(rows, cols, num_groups):
        values = (
            torch.empty((rows, cols, num_groups), dtype=torch.float8_e4m3fn, device=device)
            if num_groups > 1
            else torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device)
        )
        scale_rows = (
            torch.empty((num_groups, rows, cols // 32), dtype=torch.float8_e8m0fnu, device=device)
            if with_scale_rows
            else None
        )
        scale_mma = torch.empty((32, 4, (rows + 127) // 128, 4, cols // 128, num_groups), dtype=torch.float8_e8m0fnu, device=device)
        return MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma)

    return wo.Weights(
        wo_a=make_rows(rank, group_width, groups),
        wo_b=make_rows(hidden, groups * rank, 1),
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )


@pytest.mark.parametrize("with_scale_rows", [True, False])
def test_fake_tensor_and_torch_export_tracing_wo_projection_with_lora_out(with_scale_rows):
    from torch._subclasses.fake_tensor import FakeTensorMode

    tokens, groups, group_width, rank, hidden = 4, 4, 512, 128, 256
    plan = wo.plan(
        _caps(max_tokens=tokens, groups=groups, group_width=group_width, rank=rank, hidden=hidden),
        invocation={"split_lora": True},
    )

    with FakeTensorMode():
        source = torch.empty((tokens, groups, group_width), dtype=torch.bfloat16, device="cuda")
        wo_a_delta = torch.empty((tokens, groups, rank), dtype=torch.bfloat16, device="cuda")
        weights = _dummy_weights(
            "cuda",
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            with_scale_rows=with_scale_rows,
        )
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        z_out = torch.empty((tokens, groups * rank), dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty((4096,), dtype=torch.uint8, device="cuda")
        ret = wo.run_with_lora_out(
            source,
            wo_a_delta,
            weights,
            out=out,
            z_out=z_out,
            scratch=scratch,
            plan=plan,
        )
        assert isinstance(ret, tuple) and len(ret) == 2
        assert ret[0] is out
        assert ret[1] is z_out

    # Also verify torch.export traces b12x::wo_projection_with_lora_out cleanly on CPU tensors.
    class ExportWrapper(torch.nn.Module):
        def __init__(self, w, p):
            super().__init__()
            self._weights = w
            self._plan = p

        def forward(self, src, delta, o, z, scr):
            return wo.run_with_lora_out(
                src, delta, self._weights, out=o, z_out=z, scratch=scr, plan=self._plan
            )

    cpu_weights = _dummy_weights(
        "cpu",
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        with_scale_rows=with_scale_rows,
    )
    ep = torch.export.export(
        ExportWrapper(cpu_weights, plan),
        (
            torch.empty((tokens, groups, group_width), dtype=torch.bfloat16),
            torch.empty((tokens, groups, rank), dtype=torch.bfloat16),
            torch.empty((tokens, hidden), dtype=torch.bfloat16),
            torch.empty((tokens, groups * rank), dtype=torch.bfloat16),
            torch.empty((4096,), dtype=torch.uint8),
        ),
    )
    op_targets = [
        str(node.target) for node in ep.graph.nodes if node.op == "call_function"
    ]
    assert any("wo_projection_with_lora_out" in target for target in op_targets)


def test_run_with_lora_out_require_disjoint_checks_out_and_z_out():
    tokens, groups, group_width, rank, hidden = 2, 2, 128, 64, 128
    # Note hidden == groups * rank == 128 so out and z_out can alias cleanly.
    plan = wo.plan(
        _caps(max_tokens=tokens, groups=groups, group_width=group_width, rank=rank, hidden=hidden, device="cpu"),
        invocation={"split_lora": True},
    )
    source = torch.empty((tokens, groups, group_width), dtype=torch.bfloat16)
    wo_a_delta = torch.empty((tokens, groups, rank), dtype=torch.bfloat16)
    weights = _dummy_weights(
        "cpu", groups=groups, group_width=group_width, rank=rank, hidden=hidden, with_scale_rows=True
    )
    shared = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    other = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    scratch = torch.empty((4096,), dtype=torch.uint8)

    # out aliasing z_out must fail closed before reaching state lookup
    with pytest.raises(ValueError, match="alias|disjoint|overlap"):
        wo.run_with_lora_out(
            source, wo_a_delta, weights, out=shared, z_out=shared, scratch=scratch, plan=plan
        )

    # z_out aliasing wo_a_delta must fail closed
    with pytest.raises(ValueError, match="alias|disjoint|overlap"):
        wo.run_with_lora_out(
            source,
            wo_a_delta,
            weights,
            out=other,
            z_out=wo_a_delta.view(tokens, groups * rank),
            scratch=scratch,
            plan=plan,
        )

    # out aliasing wo_a_delta must fail closed
    with pytest.raises(ValueError, match="alias|disjoint|overlap"):
        wo.run_with_lora_out(
            source,
            wo_a_delta,
            weights,
            out=wo_a_delta.view(tokens, hidden),
            z_out=other,
            scratch=scratch,
            plan=plan,
        )


def test_prepared_wo_run_with_lora_fail_closed_checks():
    tokens, groups, group_width, rank, hidden = 2, 2, 128, 64, 128
    q_off = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        split_lora=False,
    )
    q_on = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        split_lora=True,
    )
    binding = SimpleNamespace(
        source_tgd=torch.zeros((tokens, groups, group_width), dtype=torch.bfloat16),
        output=torch.zeros((tokens, hidden, 1), dtype=torch.bfloat16),
        return_3d=False,
    )
    delta = torch.zeros((tokens, groups, rank), dtype=torch.bfloat16)
    z_out = torch.zeros((tokens, groups * rank), dtype=torch.bfloat16)

    state_off = _PreparedWO(None, q_off, None, None, None, None)
    with pytest.raises(ValueError, match="split_lora"):
        state_off.run_with_lora(binding, delta, z_out)

    state_on = _PreparedWO(None, q_on, None, None, None, None)
    # Wrong delta shape
    with pytest.raises(ValueError, match="wo_a_delta_tgr"):
        state_on.run_with_lora(binding, torch.zeros((tokens, rank, groups), dtype=torch.bfloat16), z_out)
    # Wrong delta dtype
    with pytest.raises(ValueError, match="wo_a_delta_tgr"):
        state_on.run_with_lora(binding, delta.float(), z_out)
    # Non-contiguous z_out
    with pytest.raises(ValueError, match="z_out"):
        state_on.run_with_lora(
            binding, delta, torch.zeros((groups * rank, tokens), dtype=torch.bfloat16).t()
        )
    # Wrong z_out shape
    with pytest.raises(ValueError, match="z_out"):
        state_on.run_with_lora(binding, delta, torch.zeros((tokens, groups, rank), dtype=torch.bfloat16))
    # Defense-in-depth: ordinary_a with quantize_c=True rejected
    bad_ordinary_a = SimpleNamespace(lowering=SimpleNamespace(quantize_c=True))
    state_bad_qc = _PreparedWO(None, q_on, bad_ordinary_a, None, None, None)
    with pytest.raises(RuntimeError, match="quantize_c"):
        state_bad_qc.run_with_lora(binding, delta, z_out)


@pytest.mark.parametrize("return_3d", [False, True])
@pytest.mark.parametrize("non_contig_delta", [False, True])
@pytest.mark.parametrize("linear_scales", [False, True])
def test_prepared_wo_run_with_lora_a16_backend_layout_and_math(
    return_3d, non_contig_delta, linear_scales
):
    torch.manual_seed(11)
    tokens, groups, group_width, rank, hidden = 3, 4, 128, 32, 64
    width = groups * rank
    query = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        return_3d=return_3d,
        split_lora=True,
    )
    base_tgr = torch.randn((tokens, groups, rank), dtype=torch.bfloat16)
    delta_tgr = torch.randn((tokens, groups, rank), dtype=torch.bfloat16)
    delta_arg = (
        delta_tgr.permute(1, 0, 2).contiguous().permute(1, 0, 2)
        if non_contig_delta
        else delta_tgr
    )
    assert (not delta_arg.is_contiguous()) if non_contig_delta else delta_arg.is_contiguous()
    w_b = torch.randn((hidden, width), dtype=torch.bfloat16) * 0.1

    seen_kwargs = {}

    def mock_a16_wo_a(src, pos, cs, wa, sa, tmp, splitk, flags, stream_int, **kwargs):
        del src, pos, cs, wa, sa, splitk, flags, stream_int
        seen_kwargs["a"] = kwargs
        # a16_wo_a writes group-major [tokens, groups * rank] into tmp
        assert tmp.shape == (tokens, width)
        tmp.copy_(base_tgr.reshape(tokens, width))

    def mock_a16_wo_b(tmp, wb, sb, out_2d, _s, _f, stream_int, **kwargs):
        del wb, sb, _s, _f, stream_int
        seen_kwargs["b"] = kwargs
        assert tmp.shape == (tokens, width)
        out_2d.copy_((tmp.float() @ w_b.float().T).to(torch.bfloat16))

    scale_shape = (groups, rank, group_width // 32) if linear_scales else (32, 4, 1, 4, 1, groups)
    weights = SimpleNamespace(
        wo_a=SimpleNamespace(values=torch.empty(1), scale_mma=torch.empty(scale_shape)),
        wo_b=SimpleNamespace(values=w_b, scale_mma=torch.empty(scale_shape)),
        groups=groups,
        rank=rank,
        hidden=hidden,
    )
    out_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    binding = WOProjectionBinding(
        source_tgd=torch.zeros((tokens, groups, group_width), dtype=torch.bfloat16),
        weights=weights,
        x_q=None,
        tmp=torch.zeros((tokens, width), dtype=torch.bfloat16),
        tmp_q=None,
        output=out_buf.as_strided((tokens, hidden, 1), (hidden, 1, tokens * hidden)),
        return_3d=return_3d,
    )
    z_out = torch.empty((tokens, width), dtype=torch.bfloat16)
    state = _PreparedWO(
        None,
        query,
        None,
        None,
        None,
        None,
        a16_wo_a=mock_a16_wo_a,
        a16_wo_b=mock_a16_wo_b,
        a16_split_k=1,
    )

    ret = state.run_with_lora(binding, delta_arg, z_out)
    expected_z = (base_tgr + delta_tgr).reshape(tokens, width)
    expected_out = (expected_z.float() @ w_b.float().T).to(torch.bfloat16)

    assert torch.equal(z_out.view(torch.int16), expected_z.view(torch.int16))
    assert ret.shape == ((tokens, hidden, 1) if return_3d else (tokens, hidden))
    torch.testing.assert_close(out_buf, expected_out, atol=0, rtol=0)
    if linear_scales:
        assert seen_kwargs["a"] == {"linear_scales": True}
        assert seen_kwargs["b"] == {"linear_scales": True}
    else:
        assert seen_kwargs["a"] == {}
        assert seen_kwargs["b"] == {}


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("use_fused_b", [False, True])
@pytest.mark.parametrize("return_3d", [False, True])
def test_prepared_wo_run_with_lora_ordinary_backend_layout_and_math(
    groups, use_fused_b, return_3d
):
    torch.manual_seed(29)
    tokens, group_width, rank, hidden = 5, 128, 128 // groups, 64
    width = groups * rank
    caps = _caps(
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        device="cpu",
    )
    scratch_state = _materialize_wo_projection_scratch(caps, config=WoProjectionConfig())
    scratch = tuple(
        torch.zeros(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in scratch_state.scratch_specs()
    )
    views = scratch_state._views_from_scratch(scratch=scratch, tokens=tokens)
    # Verify real scratch tmp layout is [tokens, rank, groups] with stride (rank, 1, tokens * rank)
    assert views.tmp.shape == (tokens, rank, groups)
    assert views.tmp.stride() == (rank, 1, tokens * rank)

    base_tgr = torch.randn((tokens, groups, rank), dtype=torch.bfloat16)
    delta_tgr = torch.randn((tokens, groups, rank), dtype=torch.bfloat16)
    w_b = torch.randn((hidden, width), dtype=torch.bfloat16) * 0.1

    calls = []
    captured_quant_b_input = {}

    class MockQuantizers:
        def quantize_a(self, source_tgd, x_q):
            calls.append("quantize_a")

        def quantize_b(self, tmp_trg, tmp_q):
            calls.append("quantize_b")
            assert tmp_trg.shape == (tokens, rank, groups)
            # Reconstruct group-major [tokens, groups * rank] just like Triton quantize_b does
            captured_quant_b_input["bf16"] = (
                tmp_trg.permute(0, 2, 1).contiguous().view(tokens, width).clone()
            )

    class MockOrdinaryA:
        lowering = SimpleNamespace(quantize_c=False, b_tile_major=False)

        def run(self, lhs, rhs, *, out, alpha, stream, rhs_values_tiled, quantized_c):
            del lhs, rhs, alpha, stream, rhs_values_tiled
            calls.append("ordinary_a")
            assert quantized_c is None
            assert out.shape == (tokens, rank, groups)
            # Write base_tgr[t, g, r] into out[t, r, g]
            out.copy_(base_tgr.permute(0, 2, 1))

    class MockOrdinaryB:
        def run(self, lhs, rhs, *, out, alpha, stream):
            del lhs, rhs, alpha, stream
            calls.append("ordinary_b")
            z_gm = captured_quant_b_input["bf16"]
            out[:, :, 0].copy_((z_gm.float() @ w_b.float().T).to(torch.bfloat16))

    class MockFusedB:
        def run(self, source, wb, sb, *, out, stream, rhs_values_tiled):
            del wb, sb, stream, rhs_values_tiled
            calls.append("fused_b")
            if groups == 1:
                assert source.shape == (tokens, rank)
                z_gm = source
            else:
                assert source.shape == (tokens, rank, groups)
                z_gm = source.permute(0, 2, 1).contiguous().view(tokens, width)
            out[:, :, 0].copy_((z_gm.float() @ w_b.float().T).to(torch.bfloat16))

    weights = _dummy_weights(
        "cpu", groups=groups, group_width=group_width, rank=rank, hidden=hidden, with_scale_rows=True
    )
    query = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        return_3d=return_3d,
        split_lora=True,
    )
    binding = WOProjectionBinding(
        source_tgd=torch.zeros((tokens, groups, group_width), dtype=torch.bfloat16),
        weights=weights,
        x_q=views.x_q,
        tmp=views.tmp,
        tmp_q=views.tmp_q,
        output=views.output,
        return_3d=return_3d,
    )
    z_out = torch.empty((tokens, width), dtype=torch.bfloat16)
    state = _PreparedWO(
        scratch_state,
        query,
        MockOrdinaryA(),
        MockOrdinaryB(),
        MockFusedB() if use_fused_b else None,
        MockQuantizers(),
    )

    ret = state.run_with_lora(binding, delta_tgr, z_out)
    expected_z_tgr = base_tgr + delta_tgr
    expected_z_gm = expected_z_tgr.reshape(tokens, width)
    expected_out = (expected_z_gm.float() @ w_b.float().T).to(torch.bfloat16)

    # Check exact bit-level match on z_out [t, g * rank + r]
    assert torch.equal(z_out.view(torch.int16), expected_z_gm.view(torch.int16))
    # Check binding.tmp itself holds post-delta values in [t, r, g] layout
    assert torch.equal(
        binding.tmp.permute(0, 2, 1).contiguous().view(torch.int16),
        expected_z_tgr.view(torch.int16),
    )
    # Check output matches post-delta WO-B
    assert ret.shape == ((tokens, hidden, 1) if return_3d else (tokens, hidden))
    torch.testing.assert_close(views.output[:, :, 0], expected_out, atol=0, rtol=0)
    if use_fused_b:
        assert calls == ["quantize_a", "ordinary_a", "fused_b"]
    else:
        assert calls == ["quantize_a", "ordinary_a", "quantize_b", "ordinary_b"]
