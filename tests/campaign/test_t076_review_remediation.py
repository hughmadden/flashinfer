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
