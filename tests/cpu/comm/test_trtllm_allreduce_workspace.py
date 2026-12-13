"""Memory budgets at the allocation boundary, without a CUDA context."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer.comm import trtllm_ar


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", [2, 4, 8, 16])
@pytest.mark.parametrize("tokens", [32768, 131072])
@pytest.mark.parametrize("fp32", [False, True])
def test_twoshot_payload_budget(monkeypatch, world_size, tokens, fp32):
    hidden = 6144
    payload = tokens * hidden * (4 if fp32 else 2)
    requests = []

    def reserve(size_bytes, *_):
        requests.append(size_bytes)
        if len(requests) == 3:
            # Stop before any buffer is initialized or published to peers.
            raise MemoryError("recorded workspace requests")
        return [], None, None

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(trtllm_ar, "_alloc_symm_buffer_bytes", reserve)
    with pytest.raises(MemoryError, match="recorded workspace requests"):
        trtllm_ar.trtllm_create_ipc_workspace_for_all_reduce_fusion(
            tp_rank=0,
            tp_size=world_size,
            max_token_num=tokens,
            hidden_dim=hidden,
            use_fp32_lamport=fp32,
            group=SimpleNamespace(group_name="tp"),
        )

    # Do not buy a smaller two-shot buffer by reducing one-shot capacity.
    staging, flags, lamport = requests
    assert lamport == 3 * min(world_size * payload, trtllm_ar.MAX_COMM_SIZE)
    assert flags == world_size * trtllm_ar.BarrierFlagCount * 4
    assert staging == payload
