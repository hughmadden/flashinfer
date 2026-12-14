"""Fully bound mHC launches survive compilation and allocation-stable graph replay."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.norm import mhc
from b12x.norm.mhc import _impl
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.mhc import make_inputs, pre_reference

from ..conftest import require_b12x
from ._mhc import bind, prepare


@pytest.mark.parametrize("tokens", [1, 65])
@pytest.mark.parametrize("normalized", [False, True])
@torch.no_grad()
def test_bound_mhc_compiled_graph(tokens, normalized):
    device, hidden = require_b12x(), 4096
    residual, x, fn, scale, bias = make_inputs(
        tokens=tokens, hidden_size=hidden, seed=9420 + tokens, device=device
    )
    options = dict(rms_eps=1e-5, hc_eps=1e-6, sinkhorn_iters=20)
    _, previous_post, previous_comb = pre_reference(
        residual, fn, scale, bias, **options
    )
    if normalized:
        options.update(
            norm_weight=torch.randn(hidden, device=device, dtype=torch.bfloat16),
            norm_eps=1e-5,
        )
    pre_args = (residual, fn, scale, bias)
    post_pre_args = (
        x,
        residual,
        previous_post.contiguous(),
        previous_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    output = torch.empty_like(residual)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        pre_plan = prepare(session, "pre", pre_args, options)
        post_pre_plan = prepare(session, "post_pre", post_pre_args, options)
        pre_binding, post_pre_binding = bind(pre_plan), bind(post_pre_plan)
        post_plan = mhc.plan(
            mhc.Caps(device=device, max_tokens=tokens, hidden_size=hidden),
            invocation={"operation": "post", "output_mode": "provided"},
        )
        session.prepare(
            (
                post_plan.request(
                    name="post",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: _impl._b12x_mhc_post_impl(
                            x,
                            residual,
                            previous_post.contiguous(),
                            previous_comb.contiguous(),
                            out=output,
                            _state=state,
                        )
                    ),
                ),
            )
        )

        def forward():
            mhc.run_pre(*pre_args, **options, binding=pre_binding)
            mhc.run_post_pre(*post_pre_args, **options, binding=post_pre_binding)
            mhc.run_post(
                x,
                post_pre_binding.out,
                pre_binding.post_buffer,
                pre_binding.comb_buffer,
                out=output,
                plan=post_plan,
            )

        traced = make_fx(forward)()
        operations = [
            str(n.target) for n in traced.graph.nodes if n.op == "call_function"
        ]
        assert operations.count("b12x.mhc_bound.default") == 2
        assert "b12x.mhc_post_out.default" in operations
        compiled = torch.compile(forward, fullgraph=True)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        session.freeze()
        actual = [
            *(
                getattr(binding, name)
                for binding in (pre_binding, post_pre_binding)
                for name in ("out", "y", "post_buffer", "comb_buffer")
            ),
            output,
        ]
        for _ in range(3):
            residual.normal_()
            x.normal_()
            _impl._b12x_mhc_pre_impl(
                *pre_args, **options, binding=pre_binding, _state=pre_binding.state
            )
            _impl._b12x_mhc_post_pre_impl(
                *post_pre_args,
                **options,
                binding=post_pre_binding,
                _state=post_pre_binding.state,
            )
            _impl._b12x_mhc_post_impl(
                x,
                post_pre_binding.out,
                pre_binding.post_buffer,
                pre_binding.comb_buffer,
                out=output,
                _state=_impl._prepared_state(post_plan, output_mode="provided"),
            )
            expected = [value.clone() for value in actual]
            for value in actual:
                value.zero_()
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            graph.replay()
            torch.cuda.synchronize()
            after = torch.cuda.memory_stats()
            for key in (
                "allocation.all.allocated",
                "allocation.all.freed",
                "segment.all.allocated",
                "segment.all.freed",
            ):
                assert before[key] == after[key]
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
        graph.reset()


def test_mhc_bound_mxfp8_schema_fake_and_dispatch_cpu(monkeypatch) -> None:
    """Host-only verification of b12x::mhc_bound_mxfp8 custom_op schema, fake impl, and routing."""
    from types import SimpleNamespace

    from b12x.norm.mhc import _ops

    assert mhc.bound_mxfp8_op is _ops._bound_mxfp8
    assert hasattr(torch.ops.b12x, "mhc_bound_mxfp8")
    schema = torch.ops.b12x.mhc_bound_mxfp8.default._schema
    mutable_args = [
        arg.name
        for arg in schema.arguments
        if arg.alias_info and arg.alias_info.is_write
    ]
    assert mutable_args == ["buffers", "fp8_values", "fp8_scale_mma"]

    # Meta / FakeTensor tracing exercises register_fake cleanly on CPU.
    meta_inputs = [
        torch.empty((4, 4, 5120), dtype=torch.bfloat16, device="meta"),
        torch.empty((24, 20480), dtype=torch.float32, device="meta"),
        torch.empty((3,), dtype=torch.float32, device="meta"),
        torch.empty((24,), dtype=torch.float32, device="meta"),
    ]
    meta_buffers = [
        torch.empty((4, 80, 24), dtype=torch.float32, device="meta"),
        torch.empty((4, 5120), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 4), dtype=torch.float32, device="meta"),
        torch.empty((4, 4, 4), dtype=torch.float32, device="meta"),
        torch.empty((4, 4, 5120), dtype=torch.bfloat16, device="meta"),
        torch.empty((4, 4), dtype=torch.float32, device="meta"),
    ]
    meta_norm = torch.empty((5120,), dtype=torch.bfloat16, device="meta")
    meta_pre_mix = torch.empty((4, 4), dtype=torch.float32, device="meta")
    meta_fp8_vals = torch.empty((4, 5120), dtype=torch.float8_e4m3fn, device="meta")
    meta_fp8_smma = torch.empty((40 * 512,), dtype=torch.uint8, device="meta")

    def _trace_call():
        torch.ops.b12x.mhc_bound_mxfp8(
            meta_inputs,
            meta_buffers,
            meta_norm,
            meta_pre_mix,
            None,
            meta_fp8_vals,
            meta_fp8_smma,
            False,
            0.0,
            "pre",
            1234,
            4,
            1e-6,
            1e-6,
            20,
            1e-6,
        )

    traced = make_fx(_trace_call)()
    ops_seen = [str(n.target) for n in traced.graph.nodes if n.op == "call_function"]
    assert ops_seen == ["b12x.mhc_bound_mxfp8.default"]

    # Eager CPU dispatch routing check with stubbed plan/state/_impl.
    fake_plan = SimpleNamespace(handle=42)
    fake_state = SimpleNamespace(tag="stub-state")
    calls: list[tuple[str, tuple, dict]] = []

    monkeypatch.setattr(
        _ops, "plan_from_handle", lambda h: fake_plan if h == 42 else None
    )
    monkeypatch.setattr(_ops, "require_prepared", lambda p, key: fake_state)
    monkeypatch.setattr(
        _impl,
        "_b12x_mhc_pre_impl",
        lambda *args, **kwargs: calls.append(("pre", args, kwargs)),
    )
    monkeypatch.setattr(
        _impl,
        "_b12x_mhc_post_pre_impl",
        lambda *args, **kwargs: calls.append(("post_pre", args, kwargs)),
    )

    cpu_inputs = [torch.zeros((2, 4), dtype=torch.float32) for _ in range(4)]
    cpu_buffers = [torch.zeros((2, 4), dtype=torch.float32) for _ in range(6)]
    cpu_norm = torch.ones((4,), dtype=torch.bfloat16)
    cpu_pre_mix = torch.ones((2, 4), dtype=torch.float32)
    cpu_fp8_vals = torch.zeros((2, 4), dtype=torch.uint8)
    cpu_fp8_smma = torch.zeros((16,), dtype=torch.uint8)

    _ops._bound_mxfp8(
        cpu_inputs,
        cpu_buffers,
        cpu_norm,
        cpu_pre_mix,
        None,
        cpu_fp8_vals,
        cpu_fp8_smma,
        False,
        1e-4,
        "pre",
        42,
        2,
        1e-5,
        1e-6,
        20,
        1e-5,
    )
    _ops._bound_mxfp8(
        cpu_inputs,
        cpu_buffers[:5],
        cpu_norm,
        None,
        None,
        cpu_fp8_vals,
        cpu_fp8_smma,
        True,
        0.0,
        "post_pre",
        42,
        None,
        1e-5,
        1e-6,
        20,
        1e-5,
    )
    assert [c[0] for c in calls] == ["pre", "post_pre"]
    assert calls[0][2]["binding"].pre_out is cpu_buffers[5]
    assert calls[0][2]["fp8_values"] is cpu_fp8_vals
    assert calls[0][2]["fp8_scale_mma"] is cpu_fp8_smma
    assert calls[0][2]["write_bf16"] is False
    assert calls[0][2]["min_amax"] == pytest.approx(1e-4)
    assert calls[1][2]["binding"].pre_out is None
    assert calls[1][2]["write_bf16"] is True

    with pytest.raises(ValueError, match="bound mHC MXFP8 requires pre or post_pre"):
        _ops._bound_mxfp8(
            cpu_inputs,
            cpu_buffers[:5],
            cpu_norm,
            None,
            None,
            cpu_fp8_vals,
            cpu_fp8_smma,
            True,
            0.0,
            "post",
            42,
            None,
            1e-5,
            1e-6,
            20,
            1e-5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [1, 65])
@pytest.mark.parametrize("write_bf16", [True, False])
@torch.no_grad()
def test_bound_mxfp8_op_gpu_parity_and_cuda_graph(
    tokens: int, write_bf16: bool
) -> None:
    """Verify b12x::mhc_bound_mxfp8 fullgraph torch.compile + CUDA graph parity on GPU."""
    device, hidden = require_b12x(), 4096
    residual, x, fn, scale, bias = make_inputs(
        tokens=tokens, hidden_size=hidden, seed=9620 + tokens, device=device
    )
    norm_weight = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    options = dict(
        rms_eps=1e-5,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_weight=norm_weight,
        norm_eps=1e-5,
    )
    _, previous_post, previous_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-5, hc_eps=1e-6, sinkhorn_iters=20
    )
    pre_args = (residual, fn, scale, bias)
    post_pre_args = (
        x,
        residual,
        previous_post.contiguous(),
        previous_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    scale_bytes = ((tokens + 127) // 128) * ((hidden + 127) // 128) * 512
    pre_fp8_vals = torch.empty(
        (tokens, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    pre_fp8_smma = torch.empty((scale_bytes,), dtype=torch.uint8, device=device)
    post_fp8_vals = torch.empty(
        (tokens, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    post_fp8_smma = torch.empty((scale_bytes,), dtype=torch.uint8, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        pre_plan = prepare(session, "pre", pre_args, options)
        post_pre_plan = prepare(session, "post_pre", post_pre_args, options)
        pre_binding, post_pre_binding = bind(pre_plan), bind(post_pre_plan)

        pre_buffers = [
            pre_binding.partials,
            pre_binding.y,
            pre_binding.post_buffer,
            pre_binding.comb_buffer,
            pre_binding.out,
        ]
        post_buffers = [
            post_pre_binding.partials,
            post_pre_binding.y,
            post_pre_binding.post_buffer,
            post_pre_binding.comb_buffer,
            post_pre_binding.out,
        ]

        def forward():
            mhc.bound_mxfp8_op(
                list(pre_args),
                pre_buffers,
                norm_weight,
                None,
                None,
                pre_fp8_vals,
                pre_fp8_smma,
                write_bf16,
                0.0,
                "pre",
                pre_plan.handle,
                tokens,
                1e-5,
                1e-6,
                20,
                1e-5,
            )
            mhc.bound_mxfp8_op(
                list(post_pre_args),
                post_buffers,
                norm_weight,
                None,
                None,
                post_fp8_vals,
                post_fp8_smma,
                write_bf16,
                0.0,
                "post_pre",
                post_pre_plan.handle,
                tokens,
                1e-5,
                1e-6,
                20,
                1e-5,
            )

        traced = make_fx(forward)()
        ops = [str(n.target) for n in traced.graph.nodes if n.op == "call_function"]
        assert ops.count("b12x.mhc_bound_mxfp8.default") == 2

        compiled = torch.compile(forward, fullgraph=True)
        compiled()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        session.freeze()

        watched = [
            pre_binding.out,
            pre_binding.post_buffer,
            pre_binding.comb_buffer,
            pre_fp8_vals.view(torch.uint8),
            pre_fp8_smma,
            post_pre_binding.out,
            post_pre_binding.post_buffer,
            post_pre_binding.comb_buffer,
            post_fp8_vals.view(torch.uint8),
            post_fp8_smma,
        ]
        if write_bf16:
            watched.extend([pre_binding.y, post_pre_binding.y])

        residual.normal_()
        x.normal_()
        for t in watched:
            t.zero_()
        _impl._b12x_mhc_pre_impl(
            *pre_args,
            **options,
            binding=pre_binding,
            _state=pre_binding.state,
            fp8_values=pre_fp8_vals,
            fp8_scale_mma=pre_fp8_smma,
            write_bf16=write_bf16,
            min_amax=0.0,
        )
        _impl._b12x_mhc_post_pre_impl(
            *post_pre_args,
            **options,
            binding=post_pre_binding,
            _state=post_pre_binding.state,
            fp8_values=post_fp8_vals,
            fp8_scale_mma=post_fp8_smma,
            write_bf16=write_bf16,
            min_amax=0.0,
        )
        expected = [t.clone() for t in watched]
        for t in watched:
            t.zero_()
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        for actual, ref in zip(watched, expected, strict=True):
            assert torch.equal(actual, ref)
        graph.reset()
