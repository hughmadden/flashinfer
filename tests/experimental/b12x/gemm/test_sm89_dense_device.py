"""SM89 device regressions. These require real device stores and reductions."""

import pytest
import torch

from b12x._lib.dense_gemm.execution import dense_gemm


@pytest.fixture(autouse=True)
def _require_ada():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires an SM89 GPU")


MXFP8 = dict(
    ab_dtype="float8_e4m3fn",
    sf_dtype="float8_e8m0fnu",
    c_dtype="bfloat16",
    sf_vec_size=32,
    swap_ab=False,
    allow_bf16_atomic_reduction=False,
)


def _operand(rows, k, *, tiled, shift=0):
    values = torch.ones((rows, k, 1), device="cuda").to(torch.float8_e4m3fn)
    row = torch.arange(rows)[:, None]
    group = torch.arange(k // 32)[None, :]
    exponent = (row * 3 + group + shift) % 5 - 2
    scales = (127 + exponent).byte()
    if tiled:
        storage = torch.full(
            (1, (rows + 127) // 128, (k + 127) // 128, 32, 4, 4),
            0xFF,
            dtype=torch.uint8,
        )
        storage[
            0, row // 128, group // 4, row % 32, row % 128 // 32, group % 4
        ] = scales
        scales = storage.cuda().permute(3, 4, 1, 5, 2, 0)
    else:
        scales = scales.unsqueeze(0).cuda()
    return (values, scales.view(torch.float8_e8m0fnu)), torch.exp2(exponent.float())


@pytest.mark.parametrize(
    "k,slices", [(320, 1), (576, 1), (1280, 1), (5120, 2), (5120, 4)]
)
@pytest.mark.parametrize("tile_m", [16, 64])
def test_mixed_layout_and_poisoned_partials(k, slices, tile_m):
    m, n = 4, 128
    lhs, sa = _operand(m, k, tiled=True)
    rhs, sb = _operand(n, k, tiled=False, shift=1)
    reference = (32 * (sa @ sb.T)).bfloat16()
    out = torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16, device="cuda")
    count = slices * m * n
    scratch = torch.full((count + 4,), float("nan"), device="cuda")
    dense_gemm(
        lhs,
        rhs,
        out,
        **MXFP8,
        mma_tiler_mn=(tile_m, 64),
        _split_k_slices_override=slices,
        _split_k_workspace=scratch[:count],
    )
    torch.testing.assert_close(out[:, :, 0].cpu(), reference, atol=0, rtol=0)
    if slices > 1:
        assert torch.isfinite(scratch[:count]).all()
    assert torch.isnan(scratch[count:]).all()


@pytest.mark.parametrize("tile_m", [16, 64])
def test_quantized_a_to_identity_b_without_linear_store(tile_m):
    m, n, k = 4, 128, 128
    lhs, _ = _operand(m, k, tiled=True)
    rhs, _ = _operand(n, k, tiled=False)
    # Use unit scales so that the intermediate is exactly representable.
    lhs[1].view(torch.uint8).fill_(127)
    rhs[1].view(torch.uint8).fill_(127)
    identity = torch.eye(n, device="cuda").to(torch.float8_e4m3fn).unsqueeze(-1)
    values = torch.empty((m, n), dtype=torch.float8_e4m3fn, device="cuda")
    raw = torch.full((512 + 16,), 0xFF, device="cuda", dtype=torch.uint8)
    mma = raw[:512].view(1, 1, 1, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    mma = mma.view(torch.float8_e8m0fnu)
    out = torch.empty((m, n, 1), device="cuda", dtype=torch.bfloat16)
    options = dict(**MXFP8, mma_tiler_mn=(tile_m, 64), _split_k_slices_override=1)
    dense_gemm(lhs, rhs, _quantized_c=(values, None, mma), **options)
    dense_gemm((values.unsqueeze(-1), mma), (identity, rhs[1]), out, **options)
    reference = torch.full((m, n), float(k), dtype=torch.bfloat16)
    torch.testing.assert_close(out[:, :, 0].cpu(), reference, atol=0, rtol=0)
    assert (raw[512:] == 0xFF).all()


def test_concurrent_unsplit_graphs_keep_distinct_outputs():
    m, n, k = 64, 1792, 5120
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    operands = []
    rhs, _ = _operand(n, k, tiled=False)
    rhs[1].view(torch.uint8).fill_(127)
    for lane in range(2):
        lhs, _ = _operand(m, k, tiled=True)
        lhs[1].view(torch.uint8).fill_(127 - lane)
        out = torch.empty((m, n, 1), dtype=torch.bfloat16, device="cuda")
        operands.append((lhs, rhs, out))

    def run(lane):
        dense_gemm(
            *operands[lane],
            **MXFP8,
            mma_tiler_mn=(64, 64),
            _split_k_slices_override=1,
            stream=streams[lane],
        )

    for lane, stream in enumerate(streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(lane)
        stream.synchronize()
        with torch.cuda.graph(graphs[lane], stream=stream):
            run(lane)
    for _ in range(8):
        for lane, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                operands[lane][2].fill_(float("nan"))
                graphs[lane].replay()
    for lane, stream in enumerate(streams):
        torch.cuda.current_stream().wait_stream(stream)
        assert (operands[lane][2] == k / (2**lane)).all()


@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("tile_m", [16, 64])
def test_nonuniform_q_rope_against_unfused_projection(head_dim, tile_m):
    m, n, k = 4, 1024, 1280
    lhs, sa = _operand(m, k, tiled=True)
    rhs, sb = _operand(n, k, tiled=False, shift=1)
    # Rotate each adjacent pair in the 64-wide suffix by pi/2. With exact
    # sine and cosine the reference is independent of the device fast math.
    angles = torch.zeros((m, 64), device="cuda")
    angles[:, 32:] = 1
    out = torch.empty((m, n, 1), device="cuda", dtype=torch.bfloat16)
    dense_gemm(
        lhs,
        rhs,
        out,
        **MXFP8,
        mma_tiler_mn=(tile_m, 64),
        _split_k_slices_override=1,
        rope_cos_sin=angles,
        rope_head_dim=head_dim,
        rope_dim=64,
        rope_split=True,
    )
    reference = (32 * (sa @ sb.T)).bfloat16().view(m, -1, head_dim)
    tail = reference[..., -64:]
    real, imag = tail[..., ::2].clone(), tail[..., 1::2].clone()
    tail[..., ::2] = -imag
    tail[..., 1::2] = real
    torch.testing.assert_close(out[:, :, 0].cpu(), reference.view(m, n), atol=0, rtol=0)
