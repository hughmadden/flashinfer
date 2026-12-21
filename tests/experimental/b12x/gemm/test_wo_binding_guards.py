"""CPU launch-boundary tests: real WO layouts, host stand-ins for device launches."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.dense_gemm import _prefill_128x256 as sk, layout
from b12x.gemm._shared import wo_mxfp8 as shared
from b12x.gemm.wo_projection import _preparation as wp, _tc_gemv as tc, api as wo
from b12x.preparation import DeviceIdentity


def _fixture(monkeypatch, *, operation="inv_rope", groups=2, a16=False, tail=0):
    monkeypatch.setattr(shared, "_check_gpu_tensor", lambda *_: None)
    m = 2 if a16 else 129
    caps = wo.Caps(
        device="cpu", max_tokens=m, groups=groups, group_width=512, rank=128, hidden=256
    )
    rope = dict(heads_per_group=1, nope_dim=448, rope_dim=64)
    plan = wo.plan(
        caps,
        invocation=dict(
            operation=operation, dynamic_tokens=True, cos_sin_dtype="float32", **rope
        ),
    )
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))

    if a16:
        base = wp._A16WOScratchState(caps, wo.WoProjectionConfig(backend="a16_tc_gemv"))
        state = wp._PreparedWO(base, plan.query, None, None, None, None, launch, launch)
    else:
        base = wp._materialize_wo_projection_scratch(
            caps,
            config=wo.WoProjectionConfig(backend="mxfp8"),
            include_x_q=operation != "prequantized",
            quantize_c=True,
            include_scale_rows=False,
        )
        if tail:
            base = wp._WOScratchWithStreamK(base, sk_nbytes=tail)
        lower = SimpleNamespace(
            mma_tiler_mn=(128, 256), quantize_c=True, b_tile_major=False
        )
        core = SimpleNamespace(run=launch, lowering=lower)
        quant = SimpleNamespace(quantize_a=launch, quantize_a_inv_rope=launch)
        state = wp._PreparedWO(base, plan.query, core, core, None, quant)
    plan._install(
        SimpleNamespace(state=state, scratch=base.scratch_specs(), closed=False)
    )
    monkeypatch.setattr(wo, "require_prepared", lambda p, *_: p.prepared.state)
    monkeypatch.setattr("b12x.preparation.types.require_prepared", wo.require_prepared)

    def rows(n, k, g):
        return shared.empty_mxfp8_rows_for_dense_gemm(n, k, num_groups=g, device="cpu")

    weights = wo.Weights(
        rows(128, 512, groups), rows(256, groups * 128, 1), groups, 512, 128, 256
    )
    return SimpleNamespace(
        plan=plan,
        state=state,
        calls=calls,
        weights=weights,
        x=rows(m, 512, groups),
        scratch=torch.empty(base.scratch_specs()[0].nbytes, dtype=torch.uint8),
        out=torch.empty((m, 256), dtype=torch.bfloat16),
        o=torch.empty((m, groups, 512), dtype=torch.bfloat16),
        positions=torch.zeros(m, dtype=torch.int64),
        angles=torch.ones((m, 64)),
        rope=rope,
    )


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_inverse_rejects_bad_metadata_before_enqueue(monkeypatch, a16, split):
    f = _fixture(monkeypatch, a16=a16)

    def run(x, pos, cs):
        if split:
            wo.run_inv_rope_wo_a(
                x, pos, cs, f.weights.wo_a, scratch=f.scratch, plan=f.plan
            )
        else:
            wo.run_inv_rope_out(
                x, pos, cs, f.weights, out=f.out, scratch=f.scratch, plan=f.plan
            )

    x, p, c = f.o, f.positions, f.angles
    for args in (
        (x[:, :1], p, c),
        (x, p[:-1], c),
        (x, p, c[:, :32]),
        (x, p, c[:0]),
        (x, torch.zeros(2 * len(p), dtype=p.dtype)[::2], c),
        (x, p, torch.ones((len(c), 128))[:, :64]),
        (torch.empty(x.numel() + 1, dtype=x.dtype)[1:].view_as(x), p, c),
        (x, torch.empty(len(p) + 1, dtype=p.dtype)[1:], c),
    ):
        with pytest.raises(ValueError):
            run(*args)
    # Mixed meta tensors route through the fake custom op; test the real binder.
    with pytest.raises(ValueError):
        f.state.bind_inv_rope(
            o=x,
            positions=p,
            cos_sin_cache=c.to("meta"),
            weights=f.weights,
            scratch=f.scratch,
            out=f.out,
            **f.rope
        )
    assert not f.calls
    run(x, p, c)
    assert f.calls


def test_split_a16_rejects_short_plain_input(monkeypatch):
    f = _fixture(monkeypatch, operation="plain", a16=True)
    with pytest.raises(ValueError):
        wo.run_wo_a(f.o[:, :1], f.weights.wo_a, scratch=f.scratch, plan=f.plan)
    assert not f.calls


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("split", [False, True])
def test_prequantized_planes_and_scratch(monkeypatch, groups, split):
    f = _fixture(monkeypatch, groups=groups, operation="prequantized")

    def run(values, mma, scratch=f.scratch):
        if split:
            d = wo.run_prequantized_wo_a(
                values, mma, f.weights.wo_a, scratch=scratch, plan=f.plan
            )
            wo.run_prequantized_wo_b(
                d, f.weights.wo_b, out=f.out, scratch=scratch, plan=f.plan
            )
        else:
            wo.run_prequantized_out(
                values, mma, f.weights, out=f.out, scratch=scratch, plan=f.plan
            )

    v, s = f.x.values, f.x.scale_mma
    for args in (
        (v, s[:, :, :1]),
        (v, s.transpose(1, 3)),
        (v, s, f.scratch[:-1]),
        (
            v,
            s,
            f.weights.wo_a.values.view(torch.uint8).as_strided(
                (f.scratch.numel(),), (1,)
            ),
        ),
        (v, s, v.view(torch.uint8).as_strided((f.scratch.numel(),), (1,))),
        (v, f.scratch[: s.numel()].as_strided(s.shape, s.stride())),
        (v, s, torch.empty(f.scratch.numel() + 1, dtype=torch.uint8)[1:]),
    ):
        with pytest.raises(ValueError):
            run(*args)
    with pytest.raises(ValueError):
        f.state.run_prequantized_wo_a(
            x_q_values=v,
            x_q_scale_mma=s.to("meta"),
            wo_a=f.weights.wo_a,
            scratch=f.scratch,
        )
    assert not f.calls
    run(v, s)
    run(v, s.permute(5, 2, 4, 0, 1, 3))
    assert len(f.calls) == 4


def test_prequantized_borrowed_input_slots(monkeypatch):
    f = _fixture(monkeypatch, operation="plain")
    v, s = wo.prequantized_x_q_views(f.plan, scratch=f.scratch, tokens=len(f.o))
    wo.run_prequantized_out(v, s, f.weights, out=f.out, scratch=f.scratch, plan=f.plan)
    assert len(f.calls) == 2
    with pytest.raises(ValueError):
        wo.run_prequantized_out(
            v,
            f.scratch[: s.numel()].as_strided(s.shape, s.stride()),
            f.weights,
            out=f.out,
            scratch=f.scratch,
            plan=f.plan,
        )
    assert len(f.calls) == 2


@pytest.mark.parametrize("a16", [False, True])
@pytest.mark.parametrize("operation", ["plain", "inv_rope"])
def test_saved_binding_rejects_replacement_resize_and_generation(
    monkeypatch, operation, a16
):
    f = _fixture(monkeypatch, operation=operation, a16=a16)
    kw = dict(scratch=f.scratch, out=f.out, weights=f.weights)
    b = (
        wo.bind(f.plan, source_tgd=f.o, **kw)
        if operation == "plain"
        else wo.bind_inv_rope(
            f.plan, o=f.o, positions=f.positions, cos_sin_cache=f.angles, **f.rope, **kw
        )
    )
    run = wo.run if operation == "plain" else wo.run_inv_rope
    run(binding=b, plan=f.plan)
    f.calls.clear()
    with pytest.raises(ValueError):
        run(binding=replace(b, output=b.output[:1]), plan=f.plan)
    with pytest.raises(ValueError):
        run(binding=replace(b, expected_m=1), plan=f.plan)
    raw_run = f.state.run if operation == "plain" else f.state.run_inv_rope
    with pytest.raises(ValueError):
        raw_run(SimpleNamespace(**vars(b)))
    f.plan.prepared.state = replace(f.state)
    with pytest.raises(ValueError):
        b.run()
    f.plan.prepared.state = f.state
    f.scratch.untyped_storage().resize_(f.scratch.nbytes - 16)
    with pytest.raises(ValueError):
        run(binding=b, plan=f.plan)
    assert not f.calls


@pytest.mark.parametrize(
    "what", ["scratch", "weights", "angles", "output", "position", "mma"]
)
def test_full_binding_checks_backing_before_launch(monkeypatch, what):
    f = _fixture(monkeypatch)
    t = dict(
        scratch=f.scratch,
        weights=f.weights.wo_b.values,
        angles=f.angles,
        output=f.out,
        position=f.positions,
        mma=f.weights.wo_b.scale_mma,
    )[what]
    t.untyped_storage().resize_(t.nbytes - 16)
    with pytest.raises(ValueError, match="storage"):
        wo.run_inv_rope_out(
            f.o,
            f.positions,
            f.angles,
            f.weights,
            out=f.out,
            scratch=f.scratch,
            plan=f.plan,
        )
    assert not f.calls


@pytest.mark.parametrize("a16", [False, True])
def test_full_binding_rejects_live_overlap(monkeypatch, a16):
    f = _fixture(monkeypatch, a16=a16)
    for x in (f.o, f.weights.wo_b.values):
        # Use an arena covering both inputs even when the scratch is larger.
        pool = torch.empty(max(f.scratch.numel(), x.nbytes), dtype=torch.uint8)
        alias = pool[: x.nbytes].view(x.dtype).view_as(x)
        weights = (
            f.weights
            if x is f.o
            else replace(f.weights, wo_b=replace(f.weights.wo_b, values=alias))
        )
        with pytest.raises(ValueError, match="overlap"):
            wo.bind_inv_rope(
                f.plan,
                o=alias if x is f.o else f.o,
                positions=f.positions,
                cos_sin_cache=f.angles,
                weights=weights,
                scratch=pool,
                out=f.out,
                **f.rope
            )
    assert not f.calls


@pytest.mark.parametrize("prequantized", [False, True])
def test_split_b_requires_producing_plan_slice_and_length(monkeypatch, prequantized):
    f = _fixture(monkeypatch, operation="plain")
    if prequantized:
        dep = wo.run_prequantized_wo_a(
            f.x.values, f.x.scale_mma, f.weights.wo_a, scratch=f.scratch, plan=f.plan
        )
    else:
        dep = wo.run_wo_a(f.o, f.weights.wo_a, scratch=f.scratch, plan=f.plan)
    run = wo.run_prequantized_wo_b if prequantized else wo.run_wo_b
    f.calls.clear()
    for scratch, out in ((f.scratch.clone(), f.out), (f.scratch, f.out[:-1])):
        with pytest.raises(ValueError):
            run(dep, f.weights.wo_b, out=out, scratch=scratch, plan=f.plan)
    other = replace(f.plan)
    other._install(f.plan.prepared)
    with pytest.raises(ValueError):
        run(dep, f.weights.wo_b, out=f.out, scratch=f.scratch, plan=other)
    f.plan.prepared.state = replace(f.state)
    with pytest.raises(ValueError):
        run(dep, f.weights.wo_b, out=f.out, scratch=f.scratch, plan=f.plan)
    assert not f.calls
    f.plan.prepared.state = f.state
    run(dep, f.weights.wo_b, out=f.out, scratch=f.scratch, plan=f.plan)
    assert len(f.calls) == 1


def test_streamk_tail_requires_supplied_slice_and_stays_in_it(monkeypatch):
    shape = (640, 5120, 1, 2048, 188)
    n = sk.streamk_required_bytes(*shape)
    assert sk.streamk_rem_tiles(*shape) == 100 and n == 13108224
    f = _fixture(monkeypatch, operation="plain", tail=n)
    arena = torch.full((f.scratch.nbytes + 512,), 0xA5, dtype=torch.uint8)
    scratch = arena[256:-256]
    with pytest.raises(ValueError):
        wo.bind(
            f.plan, source_tgd=f.o, weights=f.weights, scratch=scratch[:-n], out=f.out
        )
    b = wo.bind(f.plan, source_tgd=f.o, weights=f.weights, scratch=scratch, out=f.out)
    b.run()
    ws = f.calls[-1][1]["split_k_workspace"]
    assert ws.data_ptr() == scratch[-n:].data_ptr()
    partials, locks, slots = sk.split_streamk_workspace(ws, 100)
    assert partials.nbytes == n - 1024 and locks.nbytes == 1024 and slots == 100
    locks.zero_()
    assert arena[256:-256][-1024:].count_nonzero() == 0
    assert (arena[-256:] == 0xA5).all()


def test_dense_uses_physical_pitch_and_checks_extent():
    arena = torch.empty(512, dtype=torch.bfloat16)
    pitched = arena.as_strided((2, 128), (256, 1))
    assert layout._overlap(pitched, arena[256:384])
    assert not layout._overlap(pitched, arena[384:])
    pitched = pitched.unsqueeze(-1)
    arena.untyped_storage().resize_(512)
    with pytest.raises(ValueError, match="storage"):
        layout._require_dense_value(
            pitched,
            pitched.shape,
            pitched.dtype,
            pitched.device,
            "A",
            allow_row_stride=True,
        )


@pytest.mark.parametrize("operation", ["plain", "inv_rope"])
@pytest.mark.parametrize("observed", [False, True])
def test_dsmem_prediction_cannot_shrink_declared_scratch(
    monkeypatch, operation, observed
):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    cfg = wo.WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    plan = wo.plan(
        caps,
        invocation=dict(
            operation=operation,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            cos_sin_dtype="float32",
        ),
    )
    d = SimpleNamespace(
        identity=DeviceIdentity("nvidia", (12, 0), 188, "test"), ordinal=0
    )
    monkeypatch.setattr(wp, "load_programs", lambda *_: None)
    monkeypatch.setattr(tc, "grouped_woa_auto_dsmem", lambda *_: True)
    monkeypatch.setattr(
        wp, "compile_a16_wo_a", lambda *_: SimpleNamespace(use_dsmem=observed)
    )
    monkeypatch.setattr(
        wp, "compile_a16_wo_b", lambda *_: SimpleNamespace(use_dsmem=False)
    )
    published = plan._memory_requirements(cfg, d).scratch[0].nbytes
    assert published == tc.wo_a16_tc_gemv_tmp_bytes(8, 2, 1024)
    if observed:
        ready = plan._materialize(SimpleNamespace(config=cfg), d)
        assert ready.scratch_specs()[0].nbytes == published
        assert ready._scratch_state.use_dsmem is True
    else:
        with pytest.raises(RuntimeError, match="failed live occupancy validation"):
            plan._materialize(SimpleNamespace(config=cfg), d)


def test_split_b_rejects_missing_global_reduction_buffers(monkeypatch):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    cfg = wo.WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    d = SimpleNamespace(
        identity=DeviceIdentity("nvidia", (12, 1), 48, "test"), ordinal=0
    )
    monkeypatch.setattr(wp, "load_programs", lambda *_: None)
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._mxfp8_tc_gemv._mxfp8_tc_gemv_auto_dsmem",
        lambda *a, **kw: True,
    )
    monkeypatch.setattr(
        wp, "compile_a16_wo_a", lambda *_: SimpleNamespace(use_dsmem=True)
    )
    monkeypatch.setattr(
        wp, "compile_a16_wo_b", lambda *_: SimpleNamespace(use_dsmem=False)
    )
    with pytest.raises(RuntimeError, match="failed live occupancy validation"):
        wo.plan(caps)._materialize(SimpleNamespace(config=cfg), d)


@pytest.mark.parametrize("groups", [1, 2])
def test_prequantized_recipe_bases_and_short_dtype(monkeypatch, groups):
    f = _fixture(monkeypatch, groups=groups, operation="prequantized")
    bases = tuple(
        torch.empty(shape, dtype=dt)
        for shape, dt in zip(
            wo.input_storage_shapes(len(f.o), groups, 512),
            (torch.float8_e4m3fn, torch.uint8, torch.uint8),
        )
    )
    wo.run_prequantized_out(bases, f.weights, out=f.out, scratch=f.scratch, plan=f.plan)
    assert len(f.calls) == 2
    bad = f.x.scale_mma.view(torch.int8)
    with pytest.raises(ValueError):
        wo.run_prequantized_out(
            f.x.values, bad, f.weights, out=f.out, scratch=f.scratch, plan=f.plan
        )
    assert len(f.calls) == 2


@pytest.mark.parametrize("a16", [True, False])
def test_split_rechecks_extent_address_and_output(monkeypatch, a16):
    f = _fixture(monkeypatch, a16=a16, operation="plain")
    dep = wo.run_wo_a(f.o, f.weights.wo_a, scratch=f.scratch, plan=f.plan)
    f.calls.clear()
    with pytest.raises(ValueError):
        wo.run_wo_b(
            dep, f.weights.wo_b, out=f.out.half(), scratch=f.scratch, plan=f.plan
        )
    other = torch.empty_like(f.scratch)
    f.scratch.set_(other)
    with pytest.raises(ValueError):
        wo.run_wo_b(dep, f.weights.wo_b, out=f.out, scratch=f.scratch, plan=f.plan)
    assert not f.calls


def test_grouped_wo_split_compiles_with_functionalization(monkeypatch):
    f = _fixture(monkeypatch, operation="plain")

    @torch.compile(backend="aot_eager", fullgraph=True)
    def split(src, scratch, out):
        dep = wo.run_wo_a(src, f.weights.wo_a, scratch=scratch, plan=f.plan)
        return wo.run_wo_b(dep, f.weights.wo_b, out=out, scratch=scratch, plan=f.plan)

    assert split(f.o, f.scratch, f.out) is f.out
    assert len(f.calls) == 3
