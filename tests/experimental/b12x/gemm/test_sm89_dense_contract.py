"""CPU launch contracts for the SM89 dense FP8 backend."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import cutlass
import pytest
import torch

from b12x import gemm
from b12x._lib import gating, sm80_pipeline, sm89_fp8
from b12x._lib.dense_gemm import compile as compiler
from b12x._lib.dense_gemm import execution, launch, preparation
from b12x.gemm import _preparation, _tuning, wo_projection as wo
from b12x.gemm.blockscaled import _epilogues as epi
from b12x.gemm.wo_projection import _preparation as wp
from b12x.preparation import DeviceIdentity


ADA = DeviceIdentity("nvidia", (8, 9), 114, "SM89")
FP8 = torch.float8_e4m3fn
SF = torch.float8_e8m0fnu


def _query(**kwargs):
    return replace(
        gemm.DenseGemmQuery(
            recipe="mxfp8",
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=8,
            in_features=5120,
            out_features=1792,
            output_mode="provided",
            alpha_mode="unit",
            workspace_form="provided",
            workspace_nbytes=8 * 8 * 1792 * 4,
            allow_bf16_atomic_reduction=False,
        ),
        **kwargs,
    )


def _linear(rows, k, groups=1):
    values = torch.arange(groups * rows * (k // 32)) % 40 + 110
    return values.byte().view(groups, rows, k // 32).view(SF)


def _tiled(rows, k, groups=1):
    return torch.empty(
        (groups, (rows + 127) // 128, (k + 127) // 128, 32, 4, 4), dtype=torch.uint8
    )


def _values(rows, k, groups=1):
    return torch.empty((groups, rows, k), dtype=FP8).permute(1, 2, 0)


@pytest.fixture
def ada(monkeypatch):
    monkeypatch.setattr(sm80_pipeline, "target_arch_major_minor", lambda: (8, 9))
    monkeypatch.setattr(gating, "get_compute_capability", lambda device=None: (8, 9))


@pytest.fixture
def launches(ada, monkeypatch):
    """Keep the real compiler dispatch and tensor API; replace only device work."""
    compiled, calls = [], []

    def compile_gpu(kernel, *args, **kwargs):
        compiled.append(kernel)
        return lambda *args: calls.append(args)

    monkeypatch.setattr(sm89_fp8, "b12x_compile", compile_gpu)
    monkeypatch.setattr(sm89_fp8, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(sm89_fp8, "cuda_stream_from_int_or_current", lambda s: s)
    monkeypatch.setattr(sm89_fp8, "make_ptr", lambda dtype, ptr, *args, **kwargs: ptr)
    monkeypatch.setattr(sm89_fp8, "attach_programs", lambda f, *args: f)
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 9))
    # Keep the CPU call recorder out of the process-global executable cache.
    one = torch.ones(1)
    monkeypatch.setattr(execution, "_cached_alpha_one", lambda dev: one)
    monkeypatch.setattr(compiler, "_cached_alpha_one", lambda dev: one)
    for module in (preparation, execution, launch):
        monkeypatch.setattr(
            module,
            "_get_compiled_dense_gemm",
            compiler._get_compiled_dense_gemm.__wrapped__,
        )
    return compiled, calls


def _compile(**options):
    args = dict(
        n=128, k=5120, l=1, c_l=1, ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU, c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32, mma_tiler_mn=(64, 64), split_k_slices=1,
        sm_count=114, alpha_is_one=True, plain_fp8=False,
        cached_alpha_one_fn=lambda dev: torch.ones(1),
    )
    return sm89_fp8.compile_sm89_mxfp8_dense(**(args | options))


def test_ada_split_candidates_and_explicit_rejections(ada):
    q = _query()
    candidates = [c for _, c in _tuning.TUNING.eligible_plan(q, ADA).candidates]
    assert {c.split_k_slices for c in candidates} == {1, 2, 4}
    for c in candidates:
        p = _preparation._configured_lowering(q, c, ADA)
        assert not p.policy.split_k_atomic_bf16
        assert p.kernel_c_l == p.policy.split_k_slices == c.split_k_slices
    for slices in (5, 8):
        c = replace(candidates[0], split_k_slices=slices)
        with pytest.raises(ValueError, match="split-K"):
            _tuning.validate_config(q, c, ADA)
        with pytest.raises(ValueError, match="split-K"):
            _preparation._configured_lowering(q, c, ADA)
    with pytest.raises(ValueError, match="strided|stride|pitch"):
        _tuning.TUNING.eligible_plan(replace(q, strided_a=True), ADA)


@pytest.mark.parametrize(
    "bad",
    [
        dict(split_k_slices=5),
        dict(split_k_slices=8),
        dict(l=2),
        dict(k=128),
        dict(quantize_c=True),
        dict(has_residual=True),
        dict(rope_dim=64, rope_head_dim=128),
        dict(c_l=1),
        dict(c_dtype=cutlass.BFloat16),
    ],
)
def test_unsupported_split_fails_before_compile(launches, bad):
    compiled, _ = launches
    with pytest.raises(ValueError, match="split-K"):
        _compile(**(dict(c_l=2, split_k_slices=2, c_dtype=cutlass.Float32) | bad))
    assert not compiled


def test_no_private_split_or_streamk_workspace(launches, monkeypatch):
    compiled, calls = launches
    monkeypatch.setenv("B12X_SM89_W13D_SPLITK", "0")
    runner = _compile()
    assert len(compiled) == 1
    args = (
        _values(64, 5120), _values(128, 5120), _linear(64, 5120), _linear(128, 5120)
    )
    out = torch.empty((64, 128, 1), dtype=torch.bfloat16)
    for stream in (None, 7, 9):
        assert runner(*args, out, stream_int=stream, streamk_workspace_gpu=None) is out
    assert [call[-1] for call in calls] == [None, 7, 9]
    with pytest.raises(ValueError, match="Stream-K"):
        runner(*args, out, streamk_workspace_gpu=torch.empty(1))
    with pytest.raises(ValueError):
        runner(_values(64, 5136)[:, :5120], *args[1:], out)
    with pytest.raises(ValueError):
        runner(args[0], args[1], args[2].transpose(1, 2), args[3], out)
    assert len(calls) == 3


def test_w13d_internal_splitk_mode_compile_and_dispatch(launches, monkeypatch):
    compiled, calls = launches

    # Env parsing: auto / 0 / 2 / 4 / invalid.
    monkeypatch.delenv("B12X_SM89_W13D_SPLITK", raising=False)
    assert sm89_fp8.sm89_dense_w13d_splitk_mode() == "auto"
    for raw, expected in (
        ("", "auto"),
        ("auto", "auto"),
        ("1", "auto"),
        ("0", "0"),
        ("off", "0"),
        ("2", "2"),
        ("4", "4"),
    ):
        monkeypatch.setenv("B12X_SM89_W13D_SPLITK", raw)
        assert sm89_fp8.sm89_dense_w13d_splitk_mode() == expected
    monkeypatch.setenv("B12X_SM89_W13D_SPLITK", "8")
    with pytest.raises(ValueError, match="B12X_SM89_W13D_SPLITK"):
        sm89_fp8.sm89_dense_w13d_splitk_mode()
    monkeypatch.delenv("B12X_SM89_W13D_SPLITK", raising=False)

    # _Sm89SplitKReduceKernel validation & key stability.
    red2 = sm89_fp8._Sm89SplitKReduceKernel(2, cutlass.BFloat16)
    red4 = sm89_fp8._Sm89SplitKReduceKernel(4, cutlass.Float16)
    assert red2.key() == ("sm89_splitk_reduce", 2, "BFloat16")
    assert red4.key() == ("sm89_splitk_reduce", 4, "Float16")
    with pytest.raises(ValueError, match="slices"):
        sm89_fp8._Sm89SplitKReduceKernel(3, cutlass.BFloat16)
    with pytest.raises(ValueError, match="BF16 or FP16"):
        sm89_fp8._Sm89SplitKReduceKernel(2, cutlass.Float32)

    # Default auto compiles base + 4-way FP32 split + reduce for small N=128, K=5120.
    attached = []
    monkeypatch.setattr(
        sm89_fp8, "attach_programs", lambda f, *progs: (attached.append(progs), f)[1]
    )
    runner = _compile(n=128, k=5120, mma_tiler_mn=(64, 64))
    assert len(compiled) == 3
    assert len(attached[-1]) == 3
    assert isinstance(compiled[0], sm89_fp8.Sm89Block32Gemm)
    assert compiled[0].slices == 1 and compiled[0].c_dtype == cutlass.BFloat16
    assert isinstance(compiled[1], sm89_fp8.Sm89Block32Gemm)
    assert compiled[1].slices == 4 and compiled[1].c_dtype == cutlass.Float32
    assert isinstance(compiled[2], sm89_fp8._Sm89SplitKReduceKernel)
    assert compiled[2].slices == 4 and compiled[2].c_dtype == cutlass.BFloat16

    # Zero module-global persistent scratch pool (CoreStorage.transient() safety).
    assert not hasattr(sm89_fp8, "_SM89_SPLITK_SCRATCH_POOL")

    # CPU fallback: _alloc_sm89_splitk_scratch returns None on CPU -> single-slice launch.
    args = (
        _values(64, 5120), _values(128, 5120), _linear(64, 5120), _linear(128, 5120)
    )
    out = torch.empty((64, 128, 1), dtype=torch.bfloat16)
    assert runner(*args, out, stream_int=7) is out
    assert len(calls) == 1
    assert calls[0][4] == out.data_ptr()

    # Active internal split-K path: right-sized ephemeral scratch invokes split GEMM + reduce.
    scratch = torch.empty((4 * 64 * 128,), dtype=torch.float32)
    alloc_sizes = []

    def fake_alloc(dev, stream_int, num_floats, c_tensor_gpu):
        alloc_sizes.append((stream_int, num_floats))
        return scratch

    monkeypatch.setattr(sm89_fp8, "_alloc_sm89_splitk_scratch", fake_alloc)
    calls.clear()
    assert runner(*args, out, stream_int=9) is out
    assert alloc_sizes == [(9, 4 * 64 * 128)]
    assert len(calls) == 2
    assert calls[0][4] == scratch.data_ptr()
    assert calls[0][-1] == 9
    assert calls[1][0] == scratch.data_ptr()
    assert calls[1][1] == out.data_ptr()
    assert int(calls[1][2]) == 64 * 128
    assert calls[1][3] == 9

    # @program_cache context keys distinguish B12X_SM89_W13D_SPLITK toggles in-process.
    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x.gemm.blockscaled import _preparation as bs_prep

    monkeypatch.setattr(dense_compile, "target_is_pre_hopper", lambda: True)
    monkeypatch.setattr(
        "b12x._lib.sm80_pipeline.target_is_pre_hopper", lambda: True
    )
    monkeypatch.setenv("B12X_SM89_W13D_SPLITK", "0")
    k0 = dense_compile._sm89_dense_context_key()
    p0 = bs_prep._packed_pdl_key(None, None, None, None, 0, 114, (8, 9))
    monkeypatch.setenv("B12X_SM89_W13D_SPLITK", "auto")
    k1 = dense_compile._sm89_dense_context_key()
    p1 = bs_prep._packed_pdl_key(None, None, None, None, 0, 114, (8, 9))
    assert k0 != k1 and p0 != p1

    # Medium N=1792 selects 2-way split-K in auto mode.
    compiled.clear()
    _compile(n=1792, k=5120, mma_tiler_mn=(64, 64))
    assert len(compiled) == 3
    assert compiled[1].slices == 2 and compiled[2].slices == 2

    # Epilogue extensions (quantize_c, residual, RoPE) never compile internal split-K.
    for ext_kw in (
        dict(quantize_c=True),
        dict(has_residual=True),
        dict(rope_dim=64, rope_head_dim=128),
    ):
        compiled.clear()
        _compile(n=128, k=5120, mma_tiler_mn=(64, 64), **ext_kw)
        assert len(compiled) == 1


@pytest.mark.parametrize("tile_m", [16, 64])
def test_quantized_c_specialization_and_disjoint_stores(launches, tile_m):
    compiled, calls = launches
    m, n, k = 4, 128, 5120
    a, b = _values(m, k), _values(n, k)
    values = torch.empty((m, n), dtype=FP8)
    mma = _tiled(m, n).permute(3, 4, 1, 5, 2, 0).view(SF)
    rows = torch.empty((m, n // 32), dtype=SF)
    args = (a, b, _linear(m, k), _linear(n, k))
    outputs = dict(quant_c_values_gpu=values, quant_c_scale_mma_gpu=mma)
    for write in (False, True):
        run = _compile(
            quantize_c=True,
            mma_tiler_mn=(tile_m, 64),
            quantize_c_write_scale_rows=write,
        )
        assert run(
            *args, **outputs, quant_c_scale_rows_gpu=rows if write else None
        ) is None
        parts = compiled[-1].parts if tile_m == 16 else [(0, compiled[-1])]
        assert all(kernel.quantize_c_write_scale_rows is write for _, kernel in parts)
    assert compiled[0].key() != compiled[1].key()
    with pytest.raises(ValueError):
        run(
            *args,
            **outputs,
            quant_c_scale_rows_gpu=mma.permute(
                5, 2, 4, 0, 1, 3
            ).view(-1)[:16].view_as(rows),
        )
    with pytest.raises(ValueError):
        run(*args, **outputs, quant_c_scale_rows_gpu=None)
    assert len(calls) == 2


@pytest.mark.parametrize("k", [320, 576])
def test_swiglu_uses_physical_activation_and_unmodified_weight(ada, k):
    rows, n = 3, 128
    calls = []
    q = epi.SwiGLUDownQuery(
        rows,
        288 if k == 320 else k,
        k,
        n,
        False,
        0.0,
        False,
        False,
        1.0,
        0.0,
        False,
        False,
    )
    state = epi.SwiGLUDownState(
        q,
        torch.device("cpu"),
        lambda *a: None,
        lambda **kw: calls.append(kw),
        None,
        torch.ones(1),
    )
    activation = _tiled(rows, k)
    weight = _linear(n, k) if k == 320 else _tiled(n, k)
    args = [
        torch.empty((rows, 2 * q.width), dtype=torch.bfloat16),
        torch.empty((rows, k), dtype=FP8),
        None,
        activation,
        torch.empty((n, k), dtype=FP8),
        weight,
        torch.empty((rows, n), dtype=torch.bfloat16),
    ]
    state.run(*args)
    assert calls[0]["sfa_tensor_gpu"].stride() == activation.permute(
        3, 4, 1, 5, 2, 0
    ).stride()
    actual = calls[0]["sfb_tensor_gpu"]
    assert actual.data_ptr() == weight.data_ptr()
    assert actual.ndim == weight.ndim
    if k == 320:
        assert actual.view(torch.uint8)[0, 1, 0] == 120
    for bad in (weight.transpose(-1, -2), weight.view(-1)[:-1], weight.float()):
        args[5] = bad
        with pytest.raises(ValueError):
            state.run(*args)
    assert len(calls) == 1


@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("linear", [True, False])
def test_fused_rope_and_residual_use_original_scale_storage(
    ada, monkeypatch, head_dim, linear
):
    m, n, k = 4, 512, 1280
    source = torch.empty((m, k), dtype=torch.bfloat16)
    output = torch.empty((m, n), dtype=torch.bfloat16)
    angles = torch.empty((m, 32, 2), dtype=torch.float32)
    a, b = _values(m, k).squeeze(-1), _values(n, k).squeeze(-1)
    sa = _tiled(m, k)
    base = _linear(n, k) if linear else _tiled(n, k)
    sb = base if linear else base.permute(3, 4, 1, 5, 2, 0)
    calls, quantized = [], []

    class Quant:
        def __call__(self, *args):
            quantized.append(args)

    q = SimpleNamespace(
        recipe="mxfp8",
        in_features=k,
        padded_in_features=k,
        num_tokens=m,
        out_features=n,
        swiglu_limit=None,
        round_silu=True,
        source_aligned=True,
    )
    state = SimpleNamespace(
        query=q,
        config=SimpleNamespace(mode="quantized", fuse_swiglu=False),
        programs={"quantize": Quant()},
        offsets=(m * k, m * k + sa.numel(), 0, 0),
        required_workspace=16384,
    )
    from contextlib import nullcontext

    workspace = torch.empty(state.required_workspace, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(epi, "require_prepared", lambda *args: state)
    runner = SimpleNamespace(
        runner=lambda **kw: calls.append(kw),
        alpha_one=torch.ones(1),
        lowering=SimpleNamespace(n=n, k=k),
        rows=m,
        rope_dim=64,
        head_dim=head_dim,
    )
    assert epi.run_encoded_dense_rope(runner, a, sa, b, base, output, angles)
    assert epi.run_quantized_dense_rope(
        runner, None, source, b, sb, output, workspace, angles
    )
    assert epi.run_quantized_dense_residual(
        runner, None, source, b, sb, output, output, workspace
    )
    assert len(quantized) == 2
    for launch in calls:
        actual = launch["sfb_tensor_gpu"]
        assert actual.data_ptr() == sb.data_ptr()
        assert actual.stride() == sb.stride()
        assert launch["sfa_tensor_gpu"].ndim == 6
        if linear:
            assert actual.view(torch.uint8)[0, 1, 0] == 110
            assert actual.view(torch.uint8)[0, 1, 39] == 149
    with pytest.raises(ValueError):
        epi.run_quantized_dense_rope(
            runner, None, source, b, sb.transpose(1, 2), output, workspace, angles
        )
    assert len(quantized) == 2
    tc = epi.TcGemvRopeRunner(
        lambda *args, **kw: calls.append((args, kw)), None, head_dim, 64, q, 0
    )
    epi.run_tc_gemv_rope(tc, source, b, sb, output, angles, None)
    args, kw = calls[-1]
    assert args[2].data_ptr() == sb.data_ptr()
    assert kw["linear_scales"] is linear


def _wo_weight(rows, k, groups, linear):
    values = _values(rows, k, groups)
    scales = (
        _linear(rows, k, groups)
        if linear
        else _tiled(rows, k, groups).permute(3, 4, 1, 5, 2, 0).view(SF)
    )
    return wo.MXFP8Rows(
        values=values.squeeze(-1),
        scale_mma=scales,
        scale_rows=scales if linear else None,
    )


@pytest.mark.parametrize("linear", [True, False])
@pytest.mark.parametrize("inverse", [True, False])
def test_split_wo_uses_full_dispatch_contract(ada, linear, inverse, monkeypatch):
    m, groups, k, rank, hidden = 2, 2, 512, 128, 256
    caps = wo.Caps(
        max_tokens=m,
        groups=groups,
        group_width=k,
        rank=rank,
        hidden=hidden,
        device="cpu",
    )
    rope = dict(heads_per_group=1, nope_dim=448, rope_dim=64)
    invocation = dict(operation="inv_rope", **rope) if inverse else {}
    query = wo.plan(caps, invocation=invocation).query
    wa, wb = (
        _wo_weight(rank, k, groups, linear),
        _wo_weight(hidden, groups * rank, 1, linear),
    )
    x = torch.empty((m, groups, k), dtype=torch.bfloat16)
    out = torch.empty((m, hidden, 1), dtype=torch.bfloat16)
    monkeypatch.setattr("b12x.gemm._shared.wo_mxfp8._check_gpu_tensor", lambda *_: None)
    scratch = wp._A16WOScratchState(caps, wo.WoProjectionConfig(backend="a16_tc_gemv"))
    storage = torch.empty(scratch.scratch_specs()[0].nbytes, dtype=torch.uint8)
    weights = wo.Weights(wa, wb, groups, k, rank, hidden)
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs.get("linear_scales", False)))

    prepared = wp._PreparedWO(
        scratch, query, None, None, None, None, a16_wo_a=record, a16_wo_b=record
    )
    if inverse:
        binding = prepared.bind_inv_rope(
            o=x,
            positions=torch.zeros(m, dtype=torch.int64),
            cos_sin_cache=torch.ones((m, 64), dtype=torch.bfloat16),
            weights=weights,
            scratch=storage,
            out=out,
            **rope,
        )
        prepared.run_inv_rope(binding)
        prepared.run_inv_rope_wo_a(
            o=x,
            positions=binding.positions,
            cos_sin_cache=binding.cos_sin_cache,
            wo_a=wa,
            scratch=storage,
            **rope,
        )
    else:
        binding = prepared.bind(source_tgd=x, weights=weights, scratch=storage, out=out)
        prepared.run(binding)
        prepared.run_wo_a(source_tgd=x, wo_a=wa, scratch=storage)
    prepared.run_wo_b(wo_b=wb, scratch=storage, out=out)
    assert [flag for _, flag in calls] == [linear] * 4
    for full, split in zip(calls[:2], calls[2:]):
        assert [a.data_ptr() if torch.is_tensor(a) else a for a in full[0]] == [
            a.data_ptr() if torch.is_tensor(a) else a for a in split[0]
        ]
    with pytest.raises(ValueError):
        prepared.run_wo_b(
            wo_b=replace(wb, scale_mma=wb.scale_mma.transpose(1, 2)),
            scratch=storage,
            out=out,
        )
    assert len(calls) == 4


MXFP8 = dict(
    ab_dtype="float8_e4m3fn",
    sf_dtype="float8_e8m0fnu",
    c_dtype="bfloat16",
    sf_vec_size=32,
)


def _prepared_core(p):
    programs = preparation._compile_dense_lowering.__wrapped__(p.to_dict(), 0)
    return preparation._DenseExecutionState(
        p, torch.device("cpu"), programs["gemm"], programs.get("reduce"), torch.ones(1)
    )


@pytest.mark.parametrize("k", [320, 576, 1280])
def test_direct_and_public_prepared_paths(launches, monkeypatch, k):
    _, calls = launches
    m, n = 3, 128
    a, b = _values(m, k), _values(n, k)
    sa_base, sb = _tiled(m, k), _linear(n, k)
    sa = sa_base.permute(3, 4, 1, 5, 2, 0).view(SF)
    out = torch.empty((m, n, 1), dtype=torch.bfloat16)
    workspace = torch.empty(256, dtype=torch.float32)
    options = dict(
        **MXFP8, _split_k_workspace=workspace, _split_k_slices_override=1, sm_count=114
    )
    q = _tuning.query_from_call(
        (a, sa), (b, sb), out, entry_point="gemm.mm", options=options
    )
    p = _preparation._default_lowering(q, ADA)
    state = _preparation._PreparedDense(q, _prepared_core(p))
    plan = SimpleNamespace(handle=42)
    monkeypatch.setattr(_preparation, "plan_from_handle", lambda handle: plan)
    monkeypatch.setattr(_preparation, "require_prepared", lambda *args: state)
    assert gemm.mm((a, sa), (b, sb), out, workspace=workspace, plan=plan) is out
    _preparation.mxfp8_mm_bases(
        a[:, :, 0],
        sa_base,
        b[:, :, 0],
        sb.view(torch.uint8),
        out[:, :, 0],
        workspace.view(torch.uint8),
        plan=plan,
    )
    assert execution.dense_gemm((a, sa), (b, sb), out, **options) is out
    assert len(calls) == 3
    for call in calls:
        assert call[:5] == (
            a.data_ptr(),
            b.data_ptr(),
            sa_base.data_ptr(),
            sb.data_ptr(),
            out.data_ptr(),
        )
        assert [int(i) for i in call[-3:-1]] == [0, 1]
    pitched = _values(m, k + 16)[:, :k]
    with pytest.raises(ValueError):
        _tuning.query_from_call(
            (pitched, sa), (b, sb), out, entry_point="gemm.mm", options=options
        )
    with pytest.raises(ValueError):
        gemm.mm((pitched, sa), (b, sb), out, workspace=workspace, plan=plan)
    with pytest.raises(ValueError):
        execution.dense_gemm((pitched, sa), (b, sb), out, **options)
    for bad in (5, 8):
        with pytest.raises(ValueError, match="split-K"):
            execution.dense_gemm(
                (a, sa), (b, sb), out, **(options | {"_split_k_slices_override": bad})
            )
    assert len(calls) == 3


@pytest.mark.parametrize("groups, m", [(1, 4), (2, 64)])
def test_wo_quantized_a_feeds_b_without_row_or_bf16_storage(
    launches, monkeypatch, groups, m
):
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig

    _, calls = launches
    k, rank, hidden = 8192, 1024, 5120
    caps = wo.Caps(
        max_tokens=m,
        groups=groups,
        group_width=k,
        rank=rank,
        hidden=hidden,
        device="cpu",
    )
    plan = wo.plan(caps, invocation={"operation": "prequantized"})
    config = WoProjectionConfig(backend="mxfp8")
    jobs = plan._compile_jobs(config, SimpleNamespace(ordinal=0, identity=ADA))
    assert len(jobs) == 2
    a, b = (preparation._DenseLowering.from_dict(job.args[0]) for job in jobs)
    assert a.quantize_c and not a.quantize_c_write_scale_rows
    assert a.policy.split_k_slices == b.policy.split_k_slices == 1
    scratch_state = wp._materialize_wo_projection_scratch(
        caps,
        config=config,
        include_x_q=False,
        quantize_c=True,
        include_scale_rows=False,
    )
    prepared = wp._PreparedWO(
        scratch_state, plan.query, _prepared_core(a), _prepared_core(b), None, None
    )
    scratch = torch.empty(scratch_state.scratch_specs()[0].nbytes, dtype=torch.uint8)
    out = torch.empty((m, hidden), dtype=torch.bfloat16)
    views = scratch_state._views_from_scratch(scratch=scratch, tokens=m, out=out)
    assert views.tmp is views.tmp_q.scale_rows is None
    x = _values(m, k, groups).squeeze(-1)
    scales = _tiled(m, k, groups)
    weights = wo.WOProjectionMXFP8Weights(
        wo_a=_wo_weight(rank, k, groups, True),
        wo_b=_wo_weight(hidden, groups * rank, 1, True),
        groups=groups,
        group_width=k,
        rank=rank,
        hidden=hidden,
    )

    def unexpected(*a, **kw):
        pytest.fail("WO should use only its supplied scratch and output")

    monkeypatch.setattr(torch, "empty", unexpected)
    result = prepared.run_prequantized(
        x_q_values=x, x_q_scale_mma=scales, weights=weights, scratch=scratch, out=out,
    )
    assert result.data_ptr() == out.data_ptr()
    first, second = calls
    assert first[4] == first[6] == 16  # neither BF16 C nor linear scales is stored
    assert first[5] == views.tmp_q.values.data_ptr() == second[0]
    assert first[7] == views.tmp_q.scale_mma.data_ptr() == second[2]
    assert second[4] == out.data_ptr()
    for call in calls:
        assert [int(i) for i in call[-3:-1]] == [0, 1]


@pytest.mark.parametrize("slices", [2, 4])
def test_prepared_reduction_sees_exactly_the_written_planes(
    launches, monkeypatch, slices
):
    """Poisoned host storage checks launch/reducer wiring, not GPU arithmetic."""
    m, n, k = 4, 128, 5120
    q = _query(max_rows=m, out_features=n, in_features=k)
    config = replace(_tuning.default_config(q, ADA), split_k_slices=slices)
    p = _preparation._configured_lowering(q, config, ADA)
    elements = _preparation._split_k_elements(p)
    assert elements == slices * m * n
    workspace = torch.full((elements + 4,), float("nan"))
    out = torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16)
    recorded = []

    def compile_gpu(kernel, *args, **kwargs):
        def launch_gpu(*ptrs):
            assert ptrs[4] == workspace.data_ptr()
            parts = getattr(kernel, "parts", [(0, kernel)])
            for _, part in parts:
                assert part.slices == slices and part.c_dtype == cutlass.Float32
            planes = workspace[:elements].view(slices, m, n)
            for i in range(slices):
                planes[i].fill_(i + 1)
            recorded.append("launch")

        return launch_gpu

    def reduce(temporary, output, size, block, pdl):
        recorded.append("reduce")
        assert temporary.shape == (slices, m, n)
        assert torch.isfinite(temporary).all() and size == m * n
        output[:, :, 0].copy_(temporary.sum(0))

    monkeypatch.setattr(sm89_fp8, "b12x_compile", compile_gpu)
    reducer = getattr(preparation, f"_reduce_split_k{slices}_bf16_kernel")
    monkeypatch.setattr(reducer, "warmup", lambda *a, **kw: {(1, 1, 1): reduce})
    core = _prepared_core(p)
    args = ((_values(m, k), _linear(m, k)), (_values(n, k), _linear(n, k)), out)
    for invalid in (None, workspace[: elements - 1]):
        with pytest.raises(ValueError, match="workspace"):
            core.run(*args, split_k_workspace=invalid)
    assert not recorded
    assert core.run(*args, split_k_workspace=workspace) is out
    assert recorded == ["launch", "reduce"]
    assert torch.isnan(workspace[elements:]).all()
    assert torch.all(out == slices * (slices + 1) // 2)


def test_plain_fp8_keeps_unit_alpha_and_no_scales(launches):
    _, calls = launches
    q = _query(recipe="tensor_fp8", allow_bf16_atomic_reduction=True)
    config = _tuning.default_config(q, ADA)
    p = _preparation._configured_lowering(q, config, ADA)
    assert p.plain_fp8
    scales = torch.empty(1, dtype=SF)
    core = _prepared_core(p)
    out = torch.empty((p.m, p.n, 1), dtype=torch.bfloat16)
    args = ((_values(p.m, p.k), scales), (_values(p.n, p.k), scales))
    assert core.run(*args, out) is out
    assert len(calls) == 1


def test_swizzled_size_does_not_override_linear_rank(ada):
    from b12x.gemm.blockscaled._linear import _mxfp8_scale_mma_from_input
    from b12x.gemm.blockscaled._preparation import _mxfp8_weight_view

    m, k = 128, 1280
    scales = _linear(m, k)
    malformed = scales.transpose(1, 2).contiguous()
    for call in (
        lambda s: _mxfp8_scale_mma_from_input(s, rows=m, width=k, logical_width=k),
        lambda s: _mxfp8_weight_view(s, m, k, s.device),
    ):
        result = call(scales)
        assert result.data_ptr() == scales.data_ptr()
        assert result.view(torch.uint8)[0, 1, 0].item() == 110
        with pytest.raises(ValueError, match="linear"):
            call(malformed)


@pytest.mark.parametrize("write_rows", [True, False])
def test_direct_wo_quantized_output(launches, monkeypatch, write_rows):
    from b12x.gemm._shared import wo_mxfp8 as shared

    _, calls = launches
    m, n, k = 4, 128, 5120
    lhs = _wo_weight(m, k, 1, False)
    rhs = _wo_weight(n, k, 1, True)
    out = _wo_weight(m, n, 1, False)
    if write_rows:
        out = replace(out, scale_rows=_linear(m, n))
    monkeypatch.setattr(shared, "_check_gpu_tensor", lambda *args: None)
    monkeypatch.setattr(execution, "get_active_sm_count", lambda device: ADA.sm_count)
    assert shared.wo_a_dense_gemm_mxfp8(lhs, rhs, quantized_out=out) is None
    assert len(calls) == 1
    assert calls[0][4] == 16
    assert calls[0][5] == out.values.data_ptr()
    assert calls[0][6] == (out.scale_rows.data_ptr() if write_rows else 16)
    assert calls[0][7] == out.scale_mma.data_ptr()
    with pytest.raises(ValueError):
        shared.wo_a_dense_gemm_mxfp8(
            lhs, rhs, quantized_out=_wo_weight(m, n, 1, True)
        )
    assert len(calls) == 1


def test_blackwell_keeps_external_split_plans(monkeypatch):
    blackwell = DeviceIdentity("nvidia", (12, 0), 188, "SM120")
    monkeypatch.setattr(sm80_pipeline, "target_arch_major_minor", lambda: (12, 0))
    q = _query()
    candidates = _tuning.TUNING.eligible_plan(q, blackwell).candidates
    assert {5, 8} <= {c.split_k_slices for _, c in candidates}


def test_retained_wo_quantizers_never_write_rows_over_mma():
    from b12x.gemm._shared import wo_mxfp8 as shared

    m, k = 128, 128
    source = torch.empty((m, 1, k), dtype=torch.bfloat16)
    source_trg = source.transpose(1, 2)
    tiled = _wo_weight(m, k, 1, False)
    raw = tiled.scale_mma.permute(5, 2, 4, 0, 1, 3).view(1, m, k // 32)
    aliased = replace(tiled, scale_rows=raw)
    calls = []

    class Quant:
        def __getitem__(self, grid):
            return lambda *args: calls.append(args)

    launcher = Quant()
    kernels = shared._WOQuantizers(
        (), launcher, launcher, launcher, 1, 1, False, launcher, launcher, launcher
    )
    with pytest.raises(ValueError, match="overlap"):
        kernels.quantize_a(source, aliased)
    with pytest.raises(ValueError, match="overlap"):
        kernels.quantize_a_inv_rope(
            source, None, None, aliased, groups=1, heads_per_group=1,
            nope_dim=64, rope_dim=64,
        )
    with pytest.raises(ValueError, match="overlap"):
        kernels.quantize_b(source_trg, aliased)
    assert not calls
    kernels.quantize_a(source, tiled, write_scale_rows=False)
    kernels.quantize_b(source_trg, tiled, write_scale_rows=False)
    assert len(calls) == 2
