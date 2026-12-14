"""Launch work and replay coverage for ragged SM120 relative prefill."""

import math

import pytest
import torch


def test_ragged_prefill_launch_budget(monkeypatch):
    """Observe the actual launch during offline lowering, not a second grid model."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import CompilerDiagnosticError
    from cutlass.cutlass_dsl.cutlass import KernelLauncher

    from b12x.attention.relative_prefill import _preparation as prep
    from b12x.attention.relative_prefill._tuning import TUNING, RelativePrefillQuery

    batch, capacity = 64, 4096
    query = RelativePrefillQuery(
        num_q_heads=24,
        num_kv_heads=8,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=batch,
        max_total_q=capacity,
        sm_count=188,
    )
    cfg = TUNING.default_config(query)
    heads = query.num_kv_heads if cfg.grouped else query.num_q_heads
    grids = []
    launch = KernelLauncher.launch

    def observe(self, *args, **kwargs):
        grids.append(tuple(cutlass.Int32(x).value for x in kwargs["grid"]))
        return launch(self, *args, **kwargs)

    monkeypatch.setattr(KernelLauncher, "launch", observe)
    # Fix only the dimensions used to form the grid, keeping data strides dynamic.
    sizes = {("q", 0): capacity, ("lengths", 0): batch, ("lse_part", 2): cfg.max_splits}
    operands = []
    for name, rank, dtype, align in prep._FORWARD_OPERANDS:
        shape = tuple(sizes.get((name, i), cute.sym_int(32)) for i in range(rank))
        strides = tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,)
        operands.append(
            cute.runtime.make_fake_tensor(dtype, shape, strides, assumed_align=align)
        )
    try:
        cute.compile(
            prep._forward_kernel(query, cfg),
            *operands,
            cutlass.Float32(1.0),
            cute.runtime.make_fake_stream(),
            options="--gpu-arch=sm_120a",
            no_jit_engine=True,
        )
    except CompilerDiagnosticError as exc:
        # CPU-only CI bundles cu12 ptxas, which rejects CUDA 13 SM120 FP8 cvt
        # instructions after tracing has already emitted the lowered grid.
        if (
            torch.cuda.is_available()
            or exc.backend != "ptxas"
            or "Unexpected instruction types specified for 'cvt'" not in exc.ptxas_error
            or not grids
        ):
            raise
    slots = batch + (capacity - 1) // cfg.q_tile_tokens
    (grid,) = grids
    assert math.prod(grid) <= slots * heads * cfg.max_splits


@pytest.mark.parametrize("window,split", [(0, False), (0, True), (256, False)])
def test_ragged_prefill_replay(window, split):
    """Shift empty requests and unaligned tails across tile cuts on the same graph."""
    if torch.version.cuda is None or not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    from b12x.attention import relative_prefill as rp
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    batch, capacity, heads, dim = 6, 256, 2, 128
    device = torch.device("cuda", torch.cuda.current_device())
    q = torch.zeros((capacity, heads, dim), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q)
    shape = (batch, window + capacity, 1, dim)
    k = torch.zeros(shape, dtype=torch.float8_e4m3fn, device=device)
    v = torch.randn(shape, device=device).to(k.dtype)
    pages = torch.arange(batch, device=device, dtype=torch.int32)[:, None]
    lengths = torch.zeros(batch, dtype=torch.int32, device=device)
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    inputs = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=pages,
        lengths=lengths,
        cu_seqlens_q=cu,
        bias=torch.zeros_like(q),
        gate=torch.zeros_like(q),
        sink=q[0, :, 0].contiguous(),
        gated=out,
    )
    cfg = rp.RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=not window,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=split,
        max_splits=3 if split else 1,
        min_stages_per_split=1,
    )
    caps = rp.Caps(
        device=device,
        num_q_heads=heads,
        num_kv_heads=1,
        head_dim=dim,
        page_size=capacity,
        rel_extent=dim,
        max_batch=batch,
        max_total_q=capacity,
        window_left=window - 1,
    )
    plan = rp.plan(caps, override=cfg)

    def prepare(state):
        specs = scratch_specs(state.query, state.config, device)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = state.bind(plan=plan, scratch=scratch, **inputs)
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(binding,)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="ragged", prepare_call=prepare),))
        scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        ]
        binding = rp.bind(plan, scratch=scratch, **inputs)
        rp.run(binding)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rp.run(binding)
        for sizes in ((0, 1, 130, 64, 0, 7), (64, 0, 1, 129, 0, 0), (0,) * batch):
            lengths.copy_(torch.tensor(sizes, device=device, dtype=torch.int32))
            cu[1:].copy_(lengths.cumsum(0))
            pages.copy_(pages.flip(0))
            out.fill_(float("nan"))
            graph.replay()
            # Equal logits including one sink, and a gate of 1/2.
            ref = torch.zeros_like(out, dtype=torch.float32)
            start = 0
            for r, n in enumerate(sizes):
                page = r if window else int(pages[r, 0])
                values = v[page, window : window + n].float()
                denom = 2 * torch.arange(2, n + 2, device=device)[:, None, None]
                ref[start : start + n] = values.cumsum(0) / denom
                start += n
            torch.testing.assert_close(
                out[:start].float(), ref[:start], rtol=0.01, atol=0.002
            )
            assert torch.count_nonzero(out[start:]) == 0
