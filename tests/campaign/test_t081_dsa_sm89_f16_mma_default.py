"""T081 / DSF-B081: SM89 DSA FP16-MMA default ON is not FP32-exact.

Raw lead S13-01.  The SM89 DSA indexer uses ``mma.m16n8k32.f16.e4m3`` by
default (``B12X_SM89_DSA_F16_MMA=1``), accumulating each full K32 E2M1 dot
product in FP16 before scaling into FP32.  FP16 is only bit-exact for
|sum| <= 256 while E2M1 products in one K32 block can sum to 1152, so the
default path is not FP32-exact parity.  This CPU contract requires the exact
FP32 path to be the default (opt-in FP16), and checks the env parser remains
fail-closed.  The GPU score/top-k differential is not runnable on the CPU
baseline.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def test_t081_sm89_dsa_f16_mma_default_is_exact_fp32(monkeypatch):
    from b12x.attention.dsa_indexer import _mxfp4_tuning as mt
    from b12x.attention.dsa_indexer import mxfp4

    failures: list[str] = []

    monkeypatch.delenv(mt.SM89_DSA_F16_MMA_ENV, raising=False)
    default_enabled = mt.sm89_dsa_f16_mma_enabled()
    if default_enabled:
        kernel_src = Path(mxfp4.__file__).read_text(encoding="utf-8")
        failures.append(
            "B12X_SM89_DSA_F16_MMA defaults ON: "
            "sm89_dsa_f16_mma_enabled() returned True with env unset. The SM89 "
            "DSA kernel uses full-K32 FP16 accumulation (mma.m16n8k32.f16.e4m3) "
            "whose own comment states bit-exactness only for |sum| <= 256, while "
            "E2M1 x E2M1 K32 sums reach 1152; FP32-exact parity requires the "
            "opt-in FP16 path to default off (or a split FP32-exact accumulator). "
            f"source={mt.__file__} kernel={mxfp4.__file__} "
            f"has_mma_f16={'mma_m16n8k32_f16_e4m3' in kernel_src}"
        )

    if mt.sm89_dsa_f16_mma_enabled is not mxfp4.sm89_dsa_f16_mma_enabled and (
        mxfp4.sm89_dsa_f16_mma_enabled() != default_enabled
    ):
        failures.append("mxfp4 and _mxfp4_tuning disagree on the F16-MMA default")

    # Explicit opt-in remains available, explicit opt-out stays exact.
    monkeypatch.setenv(mt.SM89_DSA_F16_MMA_ENV, "1")
    if mt.sm89_dsa_f16_mma_enabled() is not True:
        failures.append("B12X_SM89_DSA_F16_MMA=1 did not enable FP16 MMA")
    monkeypatch.setenv(mt.SM89_DSA_F16_MMA_ENV, "0")
    if mt.sm89_dsa_f16_mma_enabled() is not False:
        failures.append("B12X_SM89_DSA_F16_MMA=0 did not disable FP16 MMA")

    # The env parser should remain fail-closed on invalid values.
    for bad in ("2", "fp16", "invalid"):
        monkeypatch.setenv(mt.SM89_DSA_F16_MMA_ENV, bad)
        try:
            got = mt.sm89_dsa_f16_mma_enabled()
        except ValueError:
            pass
        except Exception as exc:  # pragma: no cover - diagnostic path
            failures.append(
                f"B12X_SM89_DSA_F16_MMA={bad!r} raised {type(exc).__name__}: {exc}"
            )
        else:
            failures.append(
                f"B12X_SM89_DSA_F16_MMA={bad!r} returned {got!r}, expected ValueError"
            )
    monkeypatch.delenv(mt.SM89_DSA_F16_MMA_ENV, raising=False)

    assert not failures, "\n".join(failures)
