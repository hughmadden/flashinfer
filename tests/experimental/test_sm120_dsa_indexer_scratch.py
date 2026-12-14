# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Peak scratch of the ragged SM120 DSA indexer with both routes live."""

import pytest
import torch

from flashinfer.dsa_indexer import dsa_indexer_det_topk
from flashinfer.experimental.sm120_dsa_indexer import _api, ragged_scratch_bytes
from flashinfer.utils import is_sm120f_supported


@pytest.mark.parametrize("heads,budget_mib", [(32, 327), (64, 257)])
def test_ragged_scratch_budget(monkeypatch, heads, budget_mib):
    # 188 SMs: the largest resident class dominates at H32. At H64 the
    # 4096 rows of candidate scores and ids dominate. Allow room for metadata.
    monkeypatch.setattr(_api, "_sm_count", lambda dev: 188)
    bound = ragged_scratch_bytes(4101, 512, heads, torch.device("cpu"))
    assert bound <= budget_mib * 1024**2


@pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or not is_sm120f_supported(torch.device("cuda")),
    reason="Requires SM120 and CUDA 12.9 or newer",
)
@pytest.mark.parametrize("heads,pdl", [(32, True), (64, False)])
def test_ragged_mixed_peak_and_exact_rescan(heads, pdl):
    # A long segment in each scan chunk, around a resident segment. All
    # scores tie within a segment, overflowing the long rows' candidate lists.
    # The five-row last chunk exercises the fused threshold and finalize.
    dev = torch.device("cuda")
    rows, top_k = 4101, 512
    q = torch.ones(rows, heads, 128, device=dev).to(torch.float8_e4m3fn)
    k = torch.ones(65536 + 4092 + 65536, 128, device=dev).to(torch.float8_e4m3fn)
    w = torch.ones(rows, heads, device=dev)
    scale = torch.ones(k.shape[0], device=dev)
    scale[65536:-65536] = 2
    scale[-65536:] = 4
    cu_q = torch.tensor([0, 4, 4096, rows], device=dev, dtype=torch.int32)
    cu_k = torch.tensor(
        [0, 65536, 65536 + 4092, k.shape[0]], device=dev, dtype=torch.int32
    )
    ids = torch.empty(rows, top_k, dtype=torch.int32, device=dev)
    scores = torch.empty_like(ids, dtype=torch.float32)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    base_requested = torch.cuda.memory_stats(dev)["requested_bytes.all.current"]
    dsa_indexer_det_topk(
        q,
        k,
        w,
        cu_q,
        cu_k,
        backend="sm120",
        k_scale=scale,
        top_k=top_k,
        indices=ids,
        scores=scores,
        enable_pdl=pdl,
    )
    torch.cuda.synchronize()
    used = torch.cuda.memory_stats(dev)["requested_bytes.all.peak"] - base_requested
    assert used <= ragged_scratch_bytes(rows, top_k, heads, dev)

    col = torch.arange(top_k, device=dev)
    for start, end, keys, factor in (
        (0, 4, 65536, 1),
        (4, 4096, 4092, 2),
        (4096, rows, 65536, 4),
    ):
        visible = torch.arange(keys - (end - start) + 1, keys + 1, device=dev)[:, None]
        expected = (visible - top_k).clamp_min(0) + col
        assert torch.equal(ids[start:end], torch.where(col < visible, expected, -1))
        assert torch.equal(
            scores[start:end],
            torch.where(col < visible, 128.0 * heads * factor, -torch.inf),
        )
