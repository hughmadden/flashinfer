"""Cutoff ties in the Ada DCP candidate exchange."""

import pytest
import torch

from b12x.attention.dsa_indexer.tiled_topk import run_tiled_topk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,topk", [(4096, 2048), (8192, 512)])
def test_tiled_cutoff_ties_are_stable_on_replay(width, topk):
    rows, block_q, block_k = 96, 32, 512
    generator = torch.Generator(device="cuda").manual_seed(557)
    logits = torch.randint(
        0, 128, (rows, width), generator=generator, device="cuda"
    ).float()
    # Include a tie bucket too big for the shared candidate buffer.
    logits[::3] = 1.0
    logits[1::3] = torch.arange(width, device="cuda") % 4
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    tiles = logits.view(rows // block_q, block_q, -1, block_k).transpose(1, 2)
    tiles = tiles.contiguous().flatten()
    values = torch.empty((rows, topk), device="cuda", dtype=torch.float32)
    ids = torch.empty_like(values, dtype=torch.int32)

    def select():
        run_tiled_topk(
            tile_logits=tiles,
            k_start=None,
            lengths=lengths,
            topk=topk,
            block_q=block_q,
            block_k=block_k,
            num_k_tiles=width // block_k,
            zero_row_start=True,
            stable_ties=True,
            output_values=values,
            output_indices=ids,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            select()
        expected = torch.argsort(logits, descending=True, stable=True)[:, :topk]
        expected = expected.sort(dim=1).values
        for _ in range(5):
            ids.fill_(-1)
            graph.replay()
            assert torch.equal(ids.sort(dim=1).values, expected)
            assert torch.equal(values, logits.gather(1, ids.long()))
    torch.cuda.current_stream().wait_stream(stream)
