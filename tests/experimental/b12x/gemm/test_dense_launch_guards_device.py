"""Prepared SM89/SM120 launches with poisoned scratch and overlapping graph replay."""

from dataclasses import replace

import pytest
import torch

from b12x import gemm
from b12x.gemm import wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm
from b12x.preparation import PreparationSession, PreparedCall


@pytest.fixture
def device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (8, 9),
        (12, 0),
    ):
        pytest.skip("requires an SM89 or SM120 device")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("write_rows", [True, False])
def test_prepared_wo_tile_boundary(device, groups, write_rows):
    m, width, rank = 129, 256, 128
    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=256,
    )
    rope = dict(heads_per_group=2, nope_dim=64, rope_dim=64)
    plan = wo.plan(
        caps, invocation=dict(operation="inv_rope", dynamic_tokens=True, **rope)
    )

    # Vary exact powers of two by row, group and K-block. Identity RoPE
    # preserves them, so normalized FP8 values are 256 and scales are exact.
    def blocks(k):
        exp = (
            torch.arange(m * groups * (k // 32), device=device).view(m, groups, -1) % 7
        )
        values = exp.float().exp2().repeat_interleave(32, dim=2).bfloat16()
        return values, (119 + exp).byte()

    source, a_bytes = blocks(width)
    pos = torch.zeros(m, device=device, dtype=torch.int64)
    cache = torch.ones((1, 64), device=device, dtype=torch.bfloat16)
    cache[:, 32:].zero_()
    tmp, b_bytes = blocks(rank)
    tmp = tmp.permute(1, 0, 2).contiguous().permute(1, 2, 0)
    a_bytes = a_bytes.transpose(0, 1)
    b_bytes = b_bytes.reshape(1, m, -1)

    def rows(tokens, k, batch):
        out = empty_mxfp8_rows_for_dense_gemm(
            tokens, k, num_groups=batch, device=device
        )
        return out if write_rows else replace(out, scale_rows=None)

    a = rows(m, width, groups)
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="wo-quantize",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.quantize_a(source, out=a)
                    ),
                ),
            )
        )
        for run, expected in (
            (lambda out: wo.quantize_input(source, plan=plan, out=out), a_bytes),
            (
                lambda out: wo.quantize_input_inv_rope(
                    source.view(m, groups * 2, 128),
                    pos,
                    cache,
                    plan=plan,
                    out=out,
                    groups=groups,
                    **rope,
                ),
                a_bytes,
            ),
            (lambda out: wo.quantize_input_b(tmp, plan=plan, out=out), b_bytes),
        ):
            batch, _, chunks = expected.shape
            k = 32 * chunks
            with pytest.raises(ValueError):
                run(rows(m - 1, k, batch))
            out = rows(m, k, batch)
            out.scale_mma.view(torch.uint8).fill_(255)
            out.values.view(torch.uint8).fill_(255)
            if write_rows:
                out.scale_rows.view(torch.uint8).fill_(255)
            run(out)
            assert (out.values.float() == 256).all()
            tiled = out.scale_mma.view(torch.uint8).permute(5, 2, 1, 0, 4, 3)
            assert torch.equal(tiled.reshape(batch, -1, chunks)[:, :m], expected)
            if write_rows:
                assert torch.equal(out.scale_rows.view(torch.uint8), expected)


@pytest.mark.parametrize("slices", [2, 4])
@pytest.mark.parametrize("owned", [False, True])
def test_prepared_split_concurrent_replay(device, slices, owned):
    m, n, k = 4, 128, 5120
    query = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="unit",
        allow_bf16_atomic_reduction=False,
        workspace_form="owned" if owned else "provided",
    )
    config = gemm.DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=slices,
        large_m_unroll=False,
        target_occupancy=None,
    )
    plan = gemm.plan(query, override=config)

    def operand(count, value):
        rows = empty_mxfp8_rows_for_dense_gemm(count, k, device=device)
        rows.values.copy_(
            torch.full((count, k), value, dtype=torch.bfloat16, device=device)
        )
        return rows.values.unsqueeze(-1), rows.scale_mma

    rhs = operand(n, 1)
    lhs = [operand(m, 1), operand(m, -2)]
    outputs = [torch.empty((m, n, 1), dtype=torch.bfloat16, device=device) for _ in lhs]
    planes = [
        None if owned else torch.empty(slices * m * n, device=device) for _ in lhs
    ]
    streams = [torch.cuda.Stream() for _ in lhs]
    graphs = [torch.cuda.CUDAGraph() for _ in lhs]

    def run(lane, stream=None):
        gemm.mm(
            lhs[lane],
            rhs,
            outputs[lane],
            plan=plan,
            stream=stream,
            workspace=planes[lane],
        )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="split",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            *lhs[0],
                            *rhs,
                            None,
                            outputs[0],
                            planes[0],
                            torch.bfloat16,
                            None,
                        )
                    ),
                ),
            )
        )
        torch.cuda.synchronize()
        eager_workspace = plan.prepared.state.workspace if owned else planes[0]
        eager_workspace.fill_(float("nan"))
        with torch.cuda.stream(streams[0]):
            torch.cuda._sleep(2_000_000)
        with pytest.raises(ValueError, match="stream"):
            run(0, streams[0])
        torch.cuda.synchronize()
        assert torch.isnan(eager_workspace).all()
        references = []
        for lane, expected in enumerate((k, -2 * k)):
            run(lane)
            references.append(outputs[lane].clone())
            assert (references[-1] == expected).all()
            # Capture on one stream; replay on two streams with distinct pools.
            with session.capture(), torch.cuda.graph(graphs[lane], stream=streams[0]):
                run(lane, streams[0])
        session.freeze()
        if owned:
            eager_workspace.fill_(float("nan"))
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        for _ in range(16):
            for lane, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    outputs[lane].fill_(float("nan"))
                    if not owned:
                        planes[lane].fill_(float("nan"))
                    graphs[lane].replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        for actual, expected in zip(outputs, references):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if owned:
            assert torch.isnan(eager_workspace).all()
        else:
            assert all(torch.isfinite(x).all() for x in planes)
        for graph in graphs:
            graph.reset()
