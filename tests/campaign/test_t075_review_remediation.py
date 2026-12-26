"""T075 review remediation: boundary continuity and launch-wave budget."""

from __future__ import annotations

import pytest


def _plan(rows, *, sm_count, topk=128, extra_topk=512, h_blocks=8, **kw):
    from b12x.attention._shared.mla.kernel import _CEIL_WAVES_MAX, plan_unified_decode_splits

    nc, ns, cps = plan_unified_decode_splits(
        topk=topk,
        extra_topk=extra_topk,
        max_chunks=256,
        num_tokens=rows,
        h_blocks=h_blocks,
        sm_count=sm_count,
        **kw,
    )
    assert (nc + ns - 1) // ns == cps
    if "forced_num_splits" not in kw:
        if rows * h_blocks <= _CEIL_WAVES_MAX * sm_count:
            assert rows * h_blocks * ns <= _CEIL_WAVES_MAX * sm_count
        else:
            assert ns == 1
    return nc, ns, cps


def test_t075_boundary_continuity_42_43_and_48_49():
    from b12x.attention._shared.mla.kernel import _CEIL_WAVES_MAX

    # 114 SMs: 42 rows x 8 head blocks = 336 CTAs already near the 3-wave cap.
    p42 = _plan(42, sm_count=114)
    p43 = _plan(43, sm_count=114)
    assert p42[1] == p43[1] == 1, (p42, p43)
    assert 42 * 8 * p42[1] <= _CEIL_WAVES_MAX * 114

    # 128 SMs: 48 rows x 8 head blocks = 384 CTAs exactly fills 3 waves.
    p48 = _plan(48, sm_count=128)
    p49 = _plan(49, sm_count=128)
    assert p48[1] == p49[1] == 1, (p48, p49)
    assert 48 * 8 * p48[1] <= _CEIL_WAVES_MAX * 128


def test_t075_splits_flat_1_8_then_monotone_and_override_still_wins():
    for sm_count in (114, 128):
        small = [_plan(rows, sm_count=sm_count)[1] for rows in range(1, 9)]
        assert len(set(small)) == 1, (sm_count, small)
        # No remaining discontinuity: split count never increases with rows.
        splits = [_plan(rows, sm_count=sm_count)[1] for rows in range(1, 101)]
        assert all(b <= a for a, b in zip(splits, splits[1:])), (sm_count, splits)
        # Explicit pinning remains honored at boundary rows.
        for rows in (42, 43, 48, 49):
            assert _plan(rows, sm_count=sm_count, forced_num_splits=3)[1] == 3
