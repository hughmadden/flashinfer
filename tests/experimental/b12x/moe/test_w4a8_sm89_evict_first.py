"""CPU contract tests for SM89 W4A8 MoE L2::evict_first weight streaming."""

from __future__ import annotations

import pytest

from b12x.moe._shared.kernels import w4a8_sm89


def test_sm89_weight_evict_first_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(w4a8_sm89.SM89_MOE_WEIGHT_EVICT_FIRST_ENV, raising=False)
    assert w4a8_sm89.sm89_weight_evict_first_enabled() is True

    for raw, expected in (
        ("1", True),
        ("true", True),
        ("yes", True),
        ("on", True),
        ("auto", True),
        ("", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("off", False),
    ):
        monkeypatch.setenv(w4a8_sm89.SM89_MOE_WEIGHT_EVICT_FIRST_ENV, raw)
        assert w4a8_sm89.sm89_weight_evict_first_enabled() is expected

    monkeypatch.setenv(w4a8_sm89.SM89_MOE_WEIGHT_EVICT_FIRST_ENV, "invalid")
    with pytest.raises(ValueError, match="B12X_SM89_MOE_WEIGHT_EVICT_FIRST"):
        w4a8_sm89.sm89_weight_evict_first_enabled()


def test_sm89_prefill_kernels_accept_weight_evict_first_flag() -> None:
    for evict in (True, False):
        fc1_v2 = w4a8_sm89._Sm89PrefillFc1V2Kernel(
            hidden=5120,
            intermediate=288,
            topk=6,
            activation="silu",
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            fast_math=True,
            mma="fp8",
            stages=2,
            weight_evict_first=evict,
        )
        fc2_v2 = w4a8_sm89._Sm89PrefillFc2V2Kernel(
            hidden=5120,
            intermediate=288,
            topk=6,
            mma="fp8",
            scatter_mode="atomic_f32",
            stages=3,
            weight_evict_first=evict,
        )
        fc1_v1 = w4a8_sm89._Sm89PrefillFc1Kernel(
            hidden=5120,
            intermediate=288,
            topk=6,
            activation="silu",
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            fast_math=True,
            mma="fp8",
            weight_evict_first=evict,
        )
        fc2_v1 = w4a8_sm89._Sm89PrefillFc2Kernel(
            hidden=5120,
            intermediate=288,
            topk=6,
            mma="fp8",
            scatter_mode="atomic_f32",
            weight_evict_first=evict,
        )
        assert fc1_v2.weight_evict_first is evict
        assert fc2_v2.weight_evict_first is evict
        assert fc1_v1.weight_evict_first is evict
        assert fc2_v1.weight_evict_first is evict
