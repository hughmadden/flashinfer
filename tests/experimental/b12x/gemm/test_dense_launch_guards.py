"""CPU checks of prepared WO and split-K launch boundaries, not GPU arithmetic."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x import gemm
from b12x._lib import sm80_pipeline
from b12x._lib.dense_gemm import execution, launch, preparation
from b12x.gemm import _preparation as dense
from b12x.gemm._shared import wo_mxfp8 as shared
from b12x.gemm.wo_projection import _preparation as wp, api as wo
from b12x.preparation import DeviceIdentity


@pytest.fixture(params=[(8, 9), (12, 0)], ids=["sm89", "sm120"])
def arch(request, monkeypatch):
    cc = request.param
    monkeypatch.setattr(sm80_pipeline, "target_arch_major_minor", lambda: cc)
    return DeviceIdentity("nvidia", cc, 114 if cc == (8, 9) else 188, "test")


class _Recorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args: self.calls.append((grid, args))


def _projection(monkeypatch, groups):
    caps = wo.Caps(
        max_tokens=129,
        groups=groups,
        group_width=256,
        rank=128,
        hidden=256,
        device="cpu",
    )
    rope = dict(heads_per_group=2, nope_dim=64, rope_dim=64)
    plan = wo.plan(
        caps, invocation=dict(operation="inv_rope", dynamic_tokens=True, **rope)
    )
    launch = _Recorder()
    quantizers = shared._WOQuantizers(
        (), launch, launch, launch, 1, 1, False, launch, launch, launch
    )
    state = wp._PreparedWO(
        SimpleNamespace(caps=caps), plan.query, None, None, None, quantizers
    )
    monkeypatch.setattr(wo, "require_prepared", lambda *args: state)
    return plan, state, launch, dict(groups=groups, **rope)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("write_rows", [False, True])
@pytest.mark.parametrize("op", ["a", "inverse", "b"])
def test_wo_live_destinations(arch, monkeypatch, groups, write_rows, op):
    plan, _, launch, rope = _projection(monkeypatch, groups)
    width, batch = (128 * groups, 1) if op == "b" else (256, groups)

    def destination(m):
        out = shared.empty_mxfp8_rows_for_dense_gemm(
            m, width, num_groups=batch, device="cpu"
        )
        return out if write_rows else replace(out, scale_rows=None)

    def run(m, out):
        if op == "b":
            tmp = torch.empty((groups, m, 128), dtype=torch.bfloat16).permute(1, 2, 0)
            return wo.quantize_input_b(tmp, plan=plan, out=out)
        source = torch.empty((m, groups, 256), dtype=torch.bfloat16)
        if op == "a":
            return wo.quantize_input(source, plan=plan, out=out)
        return wo.quantize_input_inv_rope(
            source.view(m, groups * 2, 128),
            torch.zeros(m, dtype=torch.int64),
            torch.empty((4, 64), dtype=torch.bfloat16),
            plan=plan,
            out=out,
            **rope,
        )

    short, live = destination(128), destination(129)
    assert run(128, short) is short
    assert run(129, live) is live
    assert [grid[0] for grid, _ in launch.calls] == [128, 129]
    assert all(args[-1] == write_rows for _, args in launch.calls)
    for bad in (
        short,
        replace(live, values=short.values),
        replace(live, scale_mma=short.scale_mma),
        (
            replace(live, scale_rows=short.scale_rows)
            if write_rows
            else replace(live, values=live.values.float())
        ),
        replace(
            live,
            values=torch.empty_strided(
                live.values.shape, (0,) * live.values.ndim, dtype=live.values.dtype
            ),
        ),
        replace(live, scale_mma=live.scale_mma.transpose(1, 3)),
        replace(live, scale_mma=live.scale_mma.float()),
        replace(live, scale_mma=live.scale_mma.to("meta")),
        replace(
            live,
            values=torch.empty(live.values.numel() + 1, dtype=live.values.dtype)[
                1:
            ].as_strided(live.values.shape, live.values.stride()),
        ),
    ):
        with pytest.raises(ValueError):
            run(129, bad)
    assert len(launch.calls) == 2


@pytest.mark.parametrize("short", ["values", "scale_mma", "scale_rows", "source"])
def test_wo_checks_backing_storage(monkeypatch, short):
    plan, _, launch, _ = _projection(monkeypatch, 2)
    source = torch.empty((129, 2, 256), dtype=torch.bfloat16)
    out = shared.empty_mxfp8_rows_for_dense_gemm(129, 256, num_groups=2, device="cpu")
    tensor = source if short == "source" else getattr(out, short)
    # The logical shape and strides survive a resize of the underlying pool.
    tensor.untyped_storage().resize_(tensor.nbytes - 16)
    with pytest.raises(ValueError, match="storage"):
        wo.quantize_input(source, plan=plan, out=out)
    assert not launch.calls


def test_wo_checks_prepared_geometry_and_aliases(monkeypatch):
    plan, _, launch, rope = _projection(monkeypatch, 2)
    m = 129
    a = torch.empty((m, 2, 256), dtype=torch.bfloat16)
    out = shared.empty_mxfp8_rows_for_dense_gemm(m, 256, num_groups=2, device="cpu")
    for source in (a.float(), a[:, :1], a.transpose(1, 2), a.to("meta")):
        with pytest.raises(ValueError):
            wo.quantize_input(source, plan=plan, out=out)
    for source in (a[:, :, :128].transpose(1, 2), a.view(m, 256, 2)):
        with pytest.raises(ValueError):
            wo.quantize_input_b(source, plan=plan)
    aliased = a.view(torch.float8_e4m3fn).as_strided(
        out.values.shape, out.values.stride()
    )
    for bad in (
        replace(out, values=aliased),
        replace(out, scale_rows=out.scale_rows.transpose(1, 2).contiguous()),
        replace(
            out,
            scale_rows=torch.empty((2, m, 16), dtype=out.scale_rows.dtype)[:, :, ::2],
        ),
        replace(
            out,
            scale_rows=torch.empty(
                out.scale_rows.numel() + 1, dtype=out.scale_rows.dtype
            )[1:].view_as(out.scale_rows),
        ),
    ):
        with pytest.raises(ValueError):
            wo.quantize_input(a, plan=plan, out=bad)
    o = a.view(m, 4, 128)
    pos = torch.zeros(m, dtype=torch.int64)
    cache = torch.ones((4, 64), dtype=torch.bfloat16)
    for inputs in (
        (a, pos, cache),
        (o, pos[:-1], cache),
        (o, pos.int(), cache),
        (o, pos, cache.float()),
        (o, pos, cache[:, ::2]),
        (o, pos, cache.to("meta")),
    ):
        with pytest.raises(ValueError):
            wo.quantize_input_inv_rope(*inputs, plan=plan, out=out, **rope)
    cache_alias = (
        out.values.permute(2, 0, 1).view(-1).view(torch.bfloat16)[:256].view(4, 64)
    )
    with pytest.raises(ValueError, match="overlap"):
        wo.quantize_input_inv_rope(o, pos, cache_alias, plan=plan, out=out, **rope)
    assert not launch.calls
    assert wo.quantize_input(a, plan=plan).values.shape == (m, 256, 2)


@pytest.fixture
def streams(monkeypatch):
    env = SimpleNamespace(
        stream=SimpleNamespace(cuda_stream=7, query=lambda: False), capture=False
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: env.stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: env.capture)
    return env


def test_wo_rejects_mixed_stream_before_quantization(monkeypatch, streams):
    _, state, launch, _ = _projection(monkeypatch, 2)
    source = torch.empty((129, 2, 256), dtype=torch.bfloat16)
    monkeypatch.setattr(shared, "_check_gpu_tensor", lambda *_: None)
    base = wp._materialize_wo_projection_scratch(
        state._scratch_state.caps,
        config=wo.WoProjectionConfig(backend="mxfp8"),
        include_x_q=True,
        quantize_c=True,
        include_scale_rows=False,
    )
    state = replace(
        state, _scratch_state=base, query=replace(state.query, operation="plain")
    )
    rows = shared.empty_mxfp8_rows_for_dense_gemm
    binding = state.bind(
        source_tgd=source,
        weights=wo.Weights(
            rows(128, 256, num_groups=2, device="cpu"),
            rows(256, 256, device="cpu"),
            2,
            256,
            128,
            256,
        ),
        scratch=torch.empty(base.scratch_specs()[0].nbytes, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        wp._PreparedWO,
        "_run_ordinary_wo_a",
        lambda *args, **kwargs: launch.calls.append("A"),
    )
    monkeypatch.setattr(
        wp._PreparedWO,
        "_run_ordinary_wo_b",
        lambda *args, **kwargs: launch.calls.append("B"),
    )
    with pytest.raises(ValueError, match="stream"):
        state.run(binding, stream=9)
    assert not launch.calls
    state.run(binding, stream=streams.stream)
    assert launch.calls[1:] == ["A", "B"]


def _split(arch, slices, *, owned=False, functional=False):
    q = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=4,
        in_features=5120,
        out_features=128,
        output_mode="functional" if functional else "provided",
        alpha_mode="unit",
        workspace_form="owned" if owned else "provided",
        allow_bf16_atomic_reduction=False,
    )
    options = dict(
        _split_k_slices_override=slices,
        mma_tiler_mn=(64, 64),
        load_path="tma",
        swap_ab=False,
    )
    p = dense._lower_query(q, arch, options)
    lhs, rhs, out, _, dtypes = dense._metadata_operands(q)
    a, sa, b, sb = (torch.empty_like(t, device="cpu") for t in (*lhs, *rhs))
    output = None if out is None else torch.empty_like(out, device="cpu")
    workspace = torch.full((slices * 4 * 128,), float("nan"))
    recorded = []

    def producer(**kwargs):
        planes = kwargs["c_tensor_gpu"]
        recorded.append(("gemm", planes))
        planes.fill_(1)

    def reduce(planes, dest, size, block, pdl):
        recorded.append(("reduce", planes))
        dest[:, :, 0].copy_(planes.sum(0))

    core = preparation._DenseExecutionState(
        p, a.device, producer, {(1, 1, 1): reduce}, torch.ones(1)
    )
    state = dense._PreparedDense(q, core, workspace if owned else None)
    args = (a, sa, b, sb, None, output)
    options.update(
        **dtypes,
        c_dtype="bfloat16",
        sm_count=arch.sm_count,
        allow_bf16_atomic_reduction=False,
    )
    return state, args, workspace, options, recorded


@pytest.mark.parametrize("slices", [2, 4])
@pytest.mark.parametrize("functional", [False, True])
def test_split_requires_current_stream(arch, streams, monkeypatch, slices, functional):
    _, args, workspace, options, _ = _split(arch, slices, functional=functional)
    a, sa, b, sb, _, out = args
    monkeypatch.setattr(execution, "_cached_alpha_one", lambda dev: torch.ones(1))
    monkeypatch.setattr(
        launch,
        "_dense_gemm_launch_flat",
        lambda *args: pytest.fail("producer launched"),
    )
    with pytest.raises(ValueError, match="stream"):
        execution.dense_gemm(
            (a, sa), (b, sb), out, stream=9, _split_k_workspace=workspace, **options
        )


@pytest.mark.parametrize("functional", [False, True])
def test_direct_split_uses_provided_planes(arch, streams, monkeypatch, functional):
    _, args, workspace, options, _ = _split(arch, 2, functional=functional)
    a, sa, b, sb, _, out = args
    monkeypatch.setattr(execution, "_cached_alpha_one", lambda dev: torch.ones(1))

    def produce(*args):
        assert args[4].data_ptr() == workspace.data_ptr()
        args[4].fill_(2)

    def reduce(planes, dest, **kwargs):
        assert planes.data_ptr() == workspace.data_ptr()
        dest.copy_(planes.sum(2, keepdim=True))

    monkeypatch.setattr(launch, "_dense_gemm_launch_flat", produce)
    monkeypatch.setattr(execution, "_reduce_split_k2_bf16", reduce)
    result = execution.dense_gemm(
        (a, sa),
        (b, sb),
        out,
        stream=streams.stream,
        _split_k_workspace=workspace,
        **options,
    )
    assert (result == 4).all()


@pytest.mark.parametrize("slices", [2, 4])
def test_prepared_split_with_external_planes(arch, streams, slices):
    state, args, workspace, _, calls = _split(arch, slices)
    with pytest.raises(ValueError, match="stream"):
        state.run(*args, workspace, torch.bfloat16, 9)
    with pytest.raises(ValueError, match="overlap"):
        state.run(*args, args[2].view(-1).view(torch.float32), torch.bfloat16, 7)
    with pytest.raises(ValueError, match="overlap"):
        state.run(
            *args[:-1],
            workspace.view(torch.bfloat16)[:512].view(4, 128, 1),
            workspace,
            torch.bfloat16,
            7,
        )
    with pytest.raises(ValueError, match="workspace"):
        state.run(*args, workspace[:-1], torch.bfloat16, 7)
    assert not calls and workspace.isnan().all()
    actual = state.run(*args, workspace, torch.bfloat16, streams.stream)
    assert (actual == slices).all()
    assert [name for name, _ in calls] == ["gemm", "reduce"]
    assert all(x.data_ptr() == workspace.data_ptr() for _, x in calls)
    streams.stream = SimpleNamespace(cuda_stream=9)
    other = torch.empty_like(workspace)
    state.run(*args, other, torch.bfloat16, 9)
    assert calls[-1][1].data_ptr() == other.data_ptr()


@pytest.mark.parametrize("functional", [False, True])
def test_owned_split_rejects_pending_reuse(arch, streams, functional):
    state, args, workspace, _, calls = _split(
        arch, 2, owned=True, functional=functional
    )

    def run():
        return state.run(*args, None, torch.bfloat16, None)

    assert (run() == 2).all()
    assert calls[-1][1].data_ptr() == workspace.data_ptr()
    streams.stream = SimpleNamespace(cuda_stream=9)
    with pytest.raises(RuntimeError, match="workspace"):
        run()
    assert len(calls) == 2


@pytest.mark.parametrize("functional", [False, True])
def test_capture_does_not_share_owned_planes(arch, streams, functional):
    state, args, workspace, _, calls = _split(
        arch, 4, owned=True, functional=functional
    )
    streams.capture = True
    for _ in range(2):
        state.run(*args, None, torch.bfloat16, None)
    # Model separate graph pools: even captures on the same stream can replay
    # concurrently. Retain the allocations here just as the pools would.
    pointers = {x.data_ptr() for name, x in calls if name == "reduce"}
    assert len(pointers) == 2 and workspace.data_ptr() not in pointers


def test_owned_split_blocks_reentry_through_reduction(arch, streams):
    state, args, workspace, _, calls = _split(arch, 2, owned=True)
    original = state.core.reduction[(1, 1, 1)]

    def run():
        return state.run(*args, None, torch.bfloat16, None)

    def reducer(*params):
        with pytest.raises(RuntimeError, match="workspace"):
            run()
        original(*params)

    state.core.reduction[(1, 1, 1)] = reducer
    run()
    run()  # same-stream queueing is safe even while work is pending
    streams.stream.query = lambda: True
    streams.stream = SimpleNamespace(cuda_stream=9)
    run()  # drained ownership may transfer without waiting
    assert [name for name, _ in calls] == ["gemm", "reduce"] * 3
    assert all(t.data_ptr() == workspace.data_ptr() for _, t in calls)


def test_packed_functional_keeps_both_activations_and_planes_private(
    arch, streams, monkeypatch
):
    from b12x.gemm.blockscaled import _preparation as packed

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    dev = torch.device("cpu")
    m, n, k = 4, 128, 5120
    source = torch.empty((m, k), dtype=torch.bfloat16)
    weight = shared.empty_mxfp8_rows_for_dense_gemm(n, k, device=dev)
    bases = shared.empty_mxfp8_rows_bases(m, k, num_groups=1, device=dev)
    workspace = torch.empty(4 * 2 * m * n, dtype=torch.uint8)
    calls = []
    q = SimpleNamespace(
        recipe="mxfp8",
        source_activation="identity",
        in_features=k,
        padded_in_features=k,
        out_features=n,
        num_tokens=m,
        expected_m=None,
        source_aligned=True,
        source_contiguous=True,
        output_mode="functional",
        workspace_form="owned",
        activation_scale_available=False,
        global_scale_kind="none",
    )
    core, _, _, _, launches = _split(arch, 2, functional=True)
    state = packed._PackedExecutionState(
        q,
        SimpleNamespace(mode="quantized"),
        dev,
        {"quantize": lambda _, *dst: calls.append(dst)},
        core.core,
        None,
        None,
        workspace.numel(),
        workspace,
        bases,
    )

    def run():
        return state.run(source, weight.values, weight.scale_mma, None)

    run()
    streams.stream = SimpleNamespace(cuda_stream=9)
    with pytest.raises(RuntimeError, match="workspace"):
        run()
    assert len(calls) == 1
    streams.capture = True
    run()
    run()
    for idx, base in enumerate(bases):
        assert calls[0][idx].data_ptr() == base.data_ptr()
        assert len({call[idx].data_ptr() for call in calls}) == 3
    assert len({t.data_ptr() for name, t in launches if name == "reduce"}) == 3
