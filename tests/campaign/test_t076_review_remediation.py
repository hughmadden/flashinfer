"""T076 review remediation: threshold-adjacent, near-tie, bias, NaN contracts.

CPU arithmetic checks mirror the shared sqrtsoftplus/tie/NaN rules. Exact
bitwise GPU parity across the Triton/CuTe dispatch threshold still requires an
SM89 run (see the gated GPU differential in test_t076_sm89_router_parity.py)
and is not claimed by these CPU tests.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _order_key(x: float) -> int:
    bits = struct.unpack("I", struct.pack("f", _f32(x)))[0]
    return (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)


def _score(x: float) -> float:
    # sqrtsoftplus: sqrt(max(x, 0) + log1p(exp(-abs(x))))
    x = _f32(x)
    if math.isnan(x):
        return float("nan")
    return _f32(math.sqrt(_f32(max(x, 0.0) + _f32(math.log1p(_f32(math.exp(-abs(x))))))))


def _select(logits, *, topk=6, bias=None):
    scores = [_score(x) for x in logits]
    sel = []
    for idx, x in enumerate(logits):
        s = scores[idx] + (bias[idx] if bias is not None else 0.0)
        if math.isnan(s) or math.isinf(s) and s < 0:
            continue
        # Larger expert ID wins exact ties (same key packing as both kernels).
        sel.append((_order_key(s), idx, _f32(logits[idx]), scores[idx]))
    sel.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picked = sel[:topk]
    ids = [item[1] for item in picked]
    weights = [item[3] for item in picked]
    if weights:
        total = _f32(sum(weights) + 1e-20)
        weights = [_f32(w / total) for w in weights]
    while len(ids) < topk:
        ids.append(-1)
        weights.append(0.0)
    return ids, weights


def test_t076_threshold_adjacent_support_flips_at_documented_boundary(monkeypatch):
    from b12x.moe._shared.kernels import route_topk_sm89

    monkeypatch.delenv("B12X_SM89_W13C_ROUTE_TOPK_MIN_M", raising=False)
    kwargs = dict(
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
    )
    assert route_topk_sm89.sm89_route_topk_supported(num_tokens=1023, **kwargs) is False
    assert route_topk_sm89.sm89_route_topk_supported(num_tokens=1024, **kwargs) is True
    assert route_topk_sm89.sm89_route_topk_supported(num_tokens=1025, **kwargs) is True


def test_t076_near_tie_correction_bias_and_nan_selection_contract():
    # Near-ties at the top-6 cutoff: larger expert IDs win deterministically.
    logits = [-2.0] * 32
    for idx in range(10, 18):
        logits[idx] = 1.0
    ids, weights = _select(logits, topk=6)
    assert ids == [17, 16, 15, 14, 13, 12]
    assert all(math.isclose(w, 1.0 / 6.0, rel_tol=1e-5) for w in weights)

    # Correction bias flips the cutoff selection before top-k / renormalize.
    bias = [0.0] * 32
    bias[20] = 4.0
    ids_bias, _ = _select(logits, topk=6, bias=bias)
    assert ids_bias[0] == 20
    assert len(ids_bias) == 6 and len(set(ids_bias)) == 6

    # NaN scores are excluded; unfilled slots report ID -1 and zero weight.
    nan_logits = [float("nan")] * 32
    ids_nan, weights_nan = _select(nan_logits, topk=6)
    assert ids_nan == [-1] * 6
    assert weights_nan == [0.0] * 6
    partly = [float("nan")] * 31 + [2.0]
    ids_partly, weights_partly = _select(partly, topk=6)
    assert ids_partly == [31, -1, -1, -1, -1, -1]
    assert math.isclose(weights_partly[0], 1.0, rel_tol=1e-6)
    assert weights_partly[1:] == [0.0] * 5

    # Threshold-adjacent logits: values near the dispatch row count do not
    # change the arithmetic rule; both formulas in source use the same precise
    # exp/log1p/sqrt_rn terms and larger-ID tie rule.
    from b12x.moe._shared.kernels import route_topk_sm89

    route_path = Path(route_topk_sm89.__file__).resolve()
    routing_src = (route_path.parents[1] / "routing.py").read_text(encoding="utf-8")
    native_src = route_path.read_text(encoding="utf-8")
    assert "cute.math.log1p(t, fastmath=False)" in native_src
    assert "libdevice.log1p(libdevice.exp(-tl.abs(logits)))" in routing_src
    assert "libdevice.sqrt_rn" in routing_src
    assert "larger `expert_id`" in native_src
    assert "breaks ties by larger expert ID" in routing_src
    assert "selectable = eligible & ((bits & 0x7FFFFFFF) <= 0x7F800000)" in routing_src


def test_t076_prepared_route_backend_selection_at_threshold(monkeypatch):
    """Verify 65/1023 prepare Triton and 1024/2048 prepare native SM89 CuTe."""
    from contextlib import nullcontext

    import pytest
    import torch

    from b12x._lib.program_cache import PreparationProgramCache
    from b12x._lib.utils import pdl
    from b12x.moe._shared import routing
    from b12x.moe._shared.kernels import route_topk_sm89 as route
    from b12x.moe.fused_moe import _preparation as prep

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA init"))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(prep, "get_sm_version", lambda _: 89)
    monkeypatch.setattr(pdl, "get_sm_version", lambda _: 89)
    monkeypatch.setattr(route, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        route, "b12x_compile", lambda *args, compile_spec: compile_spec.hash_key
    )
    monkeypatch.setattr(
        routing._route_topk_kernel,
        "warmup",
        lambda *args, num_warps, **kwargs: ("triton", num_warps),
    )
    monkeypatch.delenv("B12X_SM89_W13C_ROUTE_TOPK_MIN_M", raising=False)
    monkeypatch.delenv("B12X_SM89_W13C_ROUTE_TOPK", raising=False)
    monkeypatch.delenv("B12X_MOE_SM89_W12C", raising=False)
    monkeypatch.delenv("B12X_ROUTE_TOPK_NUM_WARPS", raising=False)

    with PreparationProgramCache().activate():
        for rows, expect_native in ((65, False), (1023, False), (1024, True), (2048, True)):
            query = prep.RouteTopKInvocation(
                num_tokens=rows,
                num_experts=384,
                top_k=6,
                logits_dtype="bfloat16",
                score_func="sqrtsoftplus",
                renormalize=True,
                has_correction_bias=False,
                has_valid_tokens=False,
                routed_scaling_factor=1.0,
            ).query()
            launcher = prep.compile_route_topk(
                prep.ROUTE_TUNING.encode_query(query), 0
            )
            is_native = isinstance(launcher, route.Sm89RouteTopkLauncher)
            assert is_native is expect_native, (
                f"num_tokens={rows}: native={is_native}, expected {expect_native} "
                f"(threshold={route.sm89_route_topk_min_tokens()})"
            )


def test_t076_cutoff_fixture_uses_distinct_bf16_values():
    """The GPU fixture cutoff pair must differ in BF16 representation."""
    import pytest

    torch = pytest.importorskip("torch")
    hi = torch.tensor(0x3F81, dtype=torch.int16).view(torch.bfloat16)
    lo = torch.tensor(0x3F80, dtype=torch.int16).view(torch.bfloat16)
    assert hi.item() == 1.0078125
    assert lo.item() == 1.0
    assert int(hi.view(torch.int16).item()) == 0x3F81
    assert int(lo.view(torch.int16).item()) == 0x3F80
    assert hi.item() > lo.item()


def test_t076_fixture_targeted_bias_and_bf16_negative_cutoff_contract():
    """CPU check of the GPU fixture's bias swap and BF16-negative values."""
    import pytest

    torch = pytest.importorskip("torch")

    # The old -2.9921875 assignment rounded back to -3.0 in BF16.
    old = torch.tensor([-2.9921875], dtype=torch.float32).to(torch.bfloat16)
    assert old.item() == -3.0
    fixed = torch.tensor([-2.984375], dtype=torch.float32).to(torch.bfloat16)
    assert fixed.item() == -2.984375
    assert int(fixed.view(torch.uint16).item()) == 0xC03F

    # Row 1 fixture: first five winners 0..4.  Unbiased order is 20 (sixth),
    # 22 (seventh; larger expert ID wins the 1.0 tie), 21 (eighth).  With
    # bias[21] = +0.05, expert 21 moves from eighth to sixth (21, 20, 22).
    logits = [-3.0] * 384
    logits[0:5] = [2.5] * 5
    logits[20] = 1.0078125
    logits[21] = 1.0
    logits[22] = 1.0
    logits[23] = 0.99609375
    logits[24] = 0.9921875
    bias = [0.0] * 384
    for offset, value in enumerate(torch.linspace(-0.5, 0.5, 8).tolist()):
        bias[10 + offset] = value
    bias[21] = 0.05

    ids_no_bias, _ = _select(logits, topk=8)
    ids_bias, _ = _select(logits, topk=8, bias=bias)
    assert ids_no_bias[:5] == [4, 3, 2, 1, 0]
    assert ids_no_bias[5:8] == [20, 22, 21]
    assert ids_bias[:5] == [4, 3, 2, 1, 0]
    assert ids_bias[5:8] == [21, 20, 22]  # expert 21 moves eighth -> sixth
    assert all(idx < 200 for idx in ids_bias)
    assert max(abs(value) for value in bias) <= 0.5

    # Row 5 near-negative fixture now selects the 12 distinct -2.984375 entries.
    row5 = [-3.0] * 384
    row5[100:112] = [-2.984375] * 12
    ids_row5, _ = _select(row5, topk=6)
    assert ids_row5 == [111, 110, 109, 108, 107, 106]
