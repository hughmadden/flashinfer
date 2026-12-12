# SPDX-License-Identifier: Apache-2.0
"""Exercise the FP32 scale and single rounding of the non-power-of-two key writer."""

import pytest
import torch
import triton
import triton.language as tl

from b12x.attention.dsa_indexer._glm_pool_kernels import _write_pool


@triton.jit
def _write_rows(keys, cache, scales, page_bytes):
    row = tl.program_id(0)
    dim = tl.arange(0, 128)
    x = tl.load(keys + row * 128 + dim)
    _write_pool(
        cache, scales, row, x, dim, dim < 128, row >= 0,
        page_bytes, 64, 128, 448.0, HADAMARD=False, POWER_OF_TWO_SCALE=False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nonbinary_key_scale_preserves_fp32_rounding_on_replay():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native E4M3 conversion needs SM89 or later")
    rows = 4096
    generator = torch.Generator(device="cuda").manual_seed(7231)
    keys = torch.randn(
        (rows, 128), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    # The scaled values sit just above E4M3 midpoints. Truncation to
    # FP16 before conversion changes the nearest representable value.
    keys[0, 0:3] = torch.tensor([2.59375, 0.01519775390625, -0.97265625])
    keys[0, 3:] = 0
    keys[1].zero_()
    packed = torch.empty((rows // 64, 64 * 132), device="cuda", dtype=torch.uint8)

    def launch():
        _write_rows[(rows,)](
            keys, packed.view(torch.float8_e4m3fn), packed.view(torch.float32),
            packed.stride(0), num_warps=4,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        for _ in range(2):
            graph.replay()
            scale = (keys.float().abs().amax(1).clamp_min(1e-4).double() / 448).float()
            reciprocal = scale.double().reciprocal().float()
            reference = (keys.float() * reciprocal[:, None]).clamp(-448, 448)
            expected = reference.to(torch.float8_e4m3fn).view(torch.uint8)
            actual = packed[:, :64 * 128].reshape(rows, 128)
            actual_scales = packed[:, 64 * 128:].view(torch.float32).reshape(rows)
            assert torch.equal(actual_scales, scale)
            assert torch.equal(actual, expected)
            keys.neg_()
    torch.cuda.current_stream().wait_stream(stream)
