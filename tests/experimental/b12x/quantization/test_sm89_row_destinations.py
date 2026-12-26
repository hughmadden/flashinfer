"""CPU checks for the dual-write MXFP8 row quantizer."""

from contextlib import nullcontext

import pytest
import torch

from b12x.quantization.mxfp8 import _preparation as rows


@pytest.mark.parametrize("swizzled", [False, True])
def test_scale_destinations_must_not_alias(swizzled, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    source = torch.empty((128, 128), dtype=torch.bfloat16)
    values = torch.empty_like(source, dtype=torch.float8_e4m3fn)
    storage = torch.empty(1024, dtype=torch.uint8)
    compact = storage[:512].view(1, 128, 4)
    mma = storage[512:]
    if swizzled:
        mma = mma.view(1, 1, 1, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    alias = storage[512:].view_as(compact)
    query = rows.query_from_call(source, values, compact, mma)
    with pytest.raises(ValueError, match="overlap"):
        rows.query_from_call(source, values, alias, mma)
    calls = []
    state = rows._Mxfp8RowsExecutionState(
        query, source.device, lambda *args: calls.append(args)
    )
    state.run(source, values, compact, mma)
    with pytest.raises(ValueError, match="overlap"):
        state.run(source, values, alias, mma)
    assert len(calls) == 1
