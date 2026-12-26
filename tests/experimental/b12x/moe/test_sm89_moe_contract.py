"""Storage and pre-repack byte contracts for SM89 expert kernels."""

from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels import w4a8_sm89, w8a8_sm89
from b12x.moe.fused_moe import _impl


@pytest.mark.parametrize("rows", (127, 128, 129, 1024))
@pytest.mark.parametrize("kind", ("w4a8", "w8a8"))
def test_moe_quantization_reserves_every_mma_tile(monkeypatch, rows, kind):
    mod = w4a8_sm89 if kind == "w4a8" else w8a8_sm89
    size = getattr(mod, f"sm89_{kind}_scratch_nbytes")
    launch = getattr(mod, f"launch_sm89_{kind}_moe")
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: None)
    h, topk = 5120, 6
    shape = dict(hidden_size=h, num_experts=256, intermediate_size=288)
    capacity = size(**shape, max_tokens=rows, num_topk=topk)
    without_input = size(
        **shape, max_tokens=rows, num_topk=topk, prequantized_input=True
    )
    tiles = (rows + 127) // 128
    scale_bytes = tiles * 20480
    input_bytes = rows * (h + h // 32) + scale_bytes
    # The two arena totals are independently rounded up to 256 bytes.
    assert abs(capacity - without_input - input_bytes) < 256
    arena = torch.full((input_bytes + 16,), 0xA5, dtype=torch.uint8)

    class Quantized(Exception):
        pass

    def quantize(source, values, scales, mma):
        assert values.numel() == rows * h
        assert scales.numel() == rows * h // 32
        assert mma.numel() == scale_bytes
        assert mma.data_ptr() == arena.data_ptr() + rows * (h + h // 32)
        # Simulate the final 4-byte store of the last logical row.
        row = rows - 1
        offset = (row // 128) * 20480 + 39 * 512 + row % 32 * 16 + row % 128 // 32 * 4
        assert offset + 4 <= mma.numel()
        mma[offset : offset + 4].zero_()
        assert (arena[input_bytes:] == 0xA5).all()
        raise Quantized

    args = dict(
        **shape,
        launches=SimpleNamespace(quantize=quantize),
        scratch=arena,
        a=torch.empty((rows, h), dtype=torch.bfloat16),
        topk_ids=torch.empty((rows, topk), dtype=torch.int32),
        topk_weights=None,
        w13=None,
        w13_scales=None,
        w2=None,
        w2_scales=None,
        alpha1=None,
        alpha2=None,
        output=None,
    )
    if kind == "w8a8":
        args.update(w13_gate_scales=None, a1_gscale=None, a2_gscale=None)
    with pytest.raises(Quantized):
        launch(**args)
    with pytest.raises(ValueError, match="scratch"):
        launch(**(args | {"scratch": arena[: input_bytes - 1]}))


@pytest.mark.parametrize("kind", ("w4a8", "w8a8"))
def test_sm89_mxfp8_sidecars_before_stream_access(monkeypatch, kind):
    mod = w4a8_sm89 if kind == "w4a8" else w8a8_sm89
    launch = getattr(mod, f"launch_sm89_{kind}_moe")

    class StreamRequested(Exception):
        pass

    def stop():
        raise StreamRequested

    monkeypatch.setattr(mod, "current_cuda_stream", stop)
    a = torch.empty((2, 5120), dtype=torch.bfloat16)
    args = dict(
        a=a, hidden_size=5120, intermediate_size=288, num_experts=384,
        topk_ids=torch.empty((2, 6), dtype=torch.int32), topk_weights=None,
        w13=None, w13_scales=None, w2=None, w2_scales=None, alpha1=None,
        alpha2=None, output=None, launches=None, scratch=None,
    )
    if kind == "w8a8":
        args.update(w13_gate_scales=None, a1_gscale=None, a2_gscale=None)
    v = torch.empty_like(a, dtype=torch.uint8)
    s = torch.empty(324, dtype=torch.uint8)[4:].view(2, 160)
    padded = torch.full((2, 164), 0xA5, dtype=torch.uint8)
    padded[1, :160] = 127
    # Flat FC1 addressing reads the first row's padding, not row one's scale.
    assert padded.view(-1)[160] == 0xA5 and padded[1, 0] == 127
    truncated = torch.empty_like(s)
    truncated.untyped_storage().resize_(319)
    for values, scales in (
        (v, padded[:, :160]),
        (v, padded),
        (v, truncated),
        (None, s),
        (v, None),
        (v.t().contiguous(), s),
        (v[:, :1].expand_as(v), s),
        (v.flatten()[:-1], s),
        (v, s.flatten()[:-1]),
        (v.float(), s),
        (v, s.float()),
        (v.to("meta"), s),
        (v, s.to("meta")),
        (torch.empty(v.numel() + 4, dtype=torch.uint8)[4:], s),
        (v, torch.empty(s.numel() + 1, dtype=torch.uint8)[1:]),
    ):
        with pytest.raises(ValueError, match="MXFP8"):
            launch(**args, prequant_a_values=values, prequant_a_scales=scales)
    with pytest.raises(ValueError, match="MXFP8"):
        launch(**args, prequant_a_values=v, prequant_a_scales=s, a_scales=s)
    with pytest.raises(ValueError, match="width"):
        launch(**(args | {"hidden_size": 4096}), prequant_a_values=v, prequant_a_scales=s)
    # An aligned base with extra capacity is legal; a padded row stride is not.
    for values, scales in (
        (v, s),
        (v.flatten(), s.unsqueeze(0)),
        (v, torch.empty(328, dtype=torch.uint8)),
    ):
        with pytest.raises(StreamRequested):
            launch(**args, prequant_a_values=values, prequant_a_scales=scales)


def test_mxfp8_sidecars_checked_at_bind_before_scratch():
    from b12x.moe.fused_moe._preparation import _FusedMoeState

    caps = SimpleNamespace(k=5120, max_tokens=8)
    state = _FusedMoeState(
        None, SimpleNamespace(caps=caps), None, None, None, None, sm89_launches=object()
    )
    a = torch.empty((2, 5120), dtype=torch.bfloat16)
    values = torch.empty_like(a, dtype=torch.uint8)
    scales = torch.empty((2, 164), dtype=torch.uint8)[:, :160]
    for v, s in ((values, None), (None, scales), (values, scales)):
        with pytest.raises(ValueError, match="MXFP8"):
            state.bind(a=a, prequant_a_values=v, prequant_a_scales=s)


def test_mxfp8_sidecars_survive_bound_call_tracing(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx
    from b12x.moe.fused_moe import api

    monkeypatch.setattr(api, "require_prepared", lambda *args: None)

    def forward(a, values, scales):
        return api.run(binding=api.Binding(
            plan=SimpleNamespace(_handle=1), experts=SimpleNamespace(nvfp4_csf=None),
            implementation="micro", state_E=384, weight_E=384, max_rows=12,
            k=5120, n=288, num_topk=6, device=a.device, dtype=a.dtype,
            topk_ids=torch.empty((2, 6), dtype=torch.int32),
            topk_weights=torch.empty((2, 6)), output=torch.empty_like(a),
            compiler_scratch=torch.empty(256, dtype=torch.uint8),
            a=a, prequant_a_values=values, prequant_a_scales=scales,
        ))

    trace = make_fx(forward, tracing_mode="fake")
    a = torch.empty((2, 5120), dtype=torch.bfloat16)
    values = torch.empty_like(a, dtype=torch.uint8)
    graph = trace(a, values, torch.empty((1, 2, 160), dtype=torch.uint8))
    target = torch.ops.b12x.prepared_moe_prequant_out.default
    calls = [n for n in graph.graph.nodes if n.target == target]
    assert len(calls) == 1
    inputs = tuple(n for n in graph.graph.nodes if n.op == "placeholder")
    assert calls[0].args[:3] == inputs
    with pytest.raises(ValueError, match="MXFP8"):
        trace(a, values, torch.empty((2, 164), dtype=torch.uint8)[:, :160])


def test_mxfp8_sidecars_checked_before_native_input_reinterpretation(monkeypatch):
    from b12x.moe.fused_moe import _binding_ops as ops

    bound = []

    def record_run(binding, *, pre_phase2_event):
        assert pre_phase2_event is binding["pre_phase2_event"] is None
        bound.append(binding)

    state = SimpleNamespace(
        scratch=SimpleNamespace(caps=SimpleNamespace(prequantized_input=True)),
        bind=dict,
        run=record_run,
    )
    monkeypatch.setattr(ops, "plan_from_handle", lambda handle: None)
    monkeypatch.setattr(ops, "require_prepared", lambda *args: state)
    a = torch.empty((2, 5120), dtype=torch.bfloat16)
    values = torch.empty((3, 5120), dtype=torch.uint8)
    scales = torch.empty((1, 3, 160), dtype=torch.uint8)

    def invoke(v, s):
        ops.prepared_moe_prequant_out(
            a, v, s, torch.empty((2, 6)), torch.empty((2, 6), dtype=torch.int32),
            torch.empty_like(a), torch.empty(256, dtype=torch.uint8), [], [], 1,
            True, None, None, None, None, None, False, None,
        )

    with pytest.raises(ValueError, match="MXFP8"):
        invoke(values[:2], scales[:, :2].view(4, 80))
    with pytest.raises(ValueError, match="MXFP8"):
        invoke(values[:2].view(torch.int8), scales[:, :2])
    assert not bound
    invoke(values, scales)
    (binding,) = bound
    assert binding["a"].shape == a.shape and binding["a"].dtype == torch.float8_e4m3fn
    assert binding["a_scales"].shape == (2, 160)
    assert binding["a"].data_ptr() == values.data_ptr()
    assert binding["a_scales"].data_ptr() == scales.data_ptr()


def test_compact_mxfp8_sidecars_require_aligned_scales_before_scratch():
    from b12x.moe._shared.kernels.w4a8_compact_micro import launch_w4a8_compact_micro

    a = torch.empty((2, 5120), dtype=torch.bfloat16)
    values = torch.empty_like(a, dtype=torch.uint8)
    scales = torch.empty(324, dtype=torch.uint8)[4:]
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_w4a8_compact_micro(
            a=a, prequant_a_values=values, prequant_a_scales=scales,
            scratch=None, output=None, topk_ids=None, topk_weights=None,
            w13=None, w13_scales=None, w2=None, w2_scales=None, alpha1=None,
            alpha2=None, input_scale=None, down_scale=None, max_tokens=2,
            num_topk=6, swiglu_limit=None, fast_math=True,
        )


@pytest.mark.parametrize("plane", ("w1", "w2"))
@pytest.mark.parametrize("byte", (247, 248, 255))
def test_sm89_w4a8_checks_original_bytes_before_inplace_repack(
    monkeypatch, plane, byte
):
    h, n = 128, 288
    src = {
        "w1": torch.full((2, 2 * n, h // 32), 127, dtype=torch.uint8),
        "w2": torch.full((2, h, n // 32), 127, dtype=torch.uint8),
    }
    src[plane][-1, -1, -1] = byte
    kwargs = dict(
        w1_fp4=torch.zeros((2, 2 * n, h // 2), dtype=torch.uint8),
        w1_blockscale=src["w1"].view(torch.float8_e8m0fnu),
        w1_global_scale=torch.ones(2),
        w2_fp4=torch.zeros((2, h, n // 2), dtype=torch.uint8),
        w2_blockscale=src["w2"],
        w2_global_scale=torch.ones(2),
        activation="silu",
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
    )

    class Repack(Exception):
        pass

    def repack(*args, **kwargs):
        raise Repack

    monkeypatch.setattr(_impl, "_logical_weight_to_w4a8_n64_inplace", repack)
    expected = (
        pytest.raises(Repack)
        if byte <= 247
        else pytest.raises(ValueError, match="247")
    )
    with expected:
        _impl._prepare_w4a8_from_e8m0_source(**kwargs, sm89_unpadded=True)
    assert int(src[plane][-1, -1, -1]) == byte
    with pytest.raises(Repack):
        _impl._prepare_w4a8_from_e8m0_source(**kwargs, n64_repack=True)
