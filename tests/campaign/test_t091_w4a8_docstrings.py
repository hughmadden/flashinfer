"""T091 / DSF-B091: W4A8 SM89 module docstring defaults disagree with code.

Raw leads S13-09 and S14-08.  ``w4a8_sm89.py`` documents the decode/verify
threshold default as 96 while ``_DEFAULT_PREFILL_THRESHOLD`` is 256, and it
documents ``B12X_SM89_MOE_MMA`` default as f16 while ``sm89_decode_mma_mode()``
returns fp8.  This static/CPU contract asserts the docstring matches the real
defaults and the threshold boundary behavior.
"""

from __future__ import annotations

import re


def test_t091_w4a8_sm89_docstring_matches_defaults():
    from b12x.moe._shared.kernels import w4a8_sm89 as w4a8

    failures: list[str] = []
    doc = w4a8.__doc__ or ""
    threshold = int(w4a8._DEFAULT_PREFILL_THRESHOLD)

    if threshold != 256:
        failures.append(f"_DEFAULT_PREFILL_THRESHOLD={threshold}, expected 256")
    if f"default {threshold}" not in doc and f"default ``{threshold}``" not in doc:
        failures.append(
            "w4a8_sm89 module docstring does not document the actual prefill "
            f"threshold default {threshold}"
        )
    if re.search(r"default\s+96\b", doc):
        failures.append(
            "w4a8_sm89 module docstring still claims the old threshold default 96 "
            f"(code default is {threshold})"
        )

    # Runtime default and boundary shapes must agree with the documented threshold.
    env_threshold = w4a8.SM89_PREFILL_THRESHOLD_ENV
    old = w4a8.os.environ.pop(env_threshold, None)
    try:
        if w4a8.sm89_prefill_threshold() != threshold:
            failures.append(
                f"sm89_prefill_threshold()={w4a8.sm89_prefill_threshold()}, "
                f"expected {threshold}"
            )
        if w4a8.sm89_use_prefill(threshold) is not False:
            failures.append(
                f"sm89_use_prefill({threshold}) should be False (decode path)"
            )
        if w4a8.sm89_use_prefill(threshold + 1) is not True:
            failures.append(
                f"sm89_use_prefill({threshold + 1}) should be True (prefill path)"
            )
    finally:
        if old is not None:
            w4a8.os.environ[env_threshold] = old

    # Decode MMA default must be fp8 and the docstring must not claim f16 is default.
    old_mma = w4a8.os.environ.pop(w4a8.SM89_DECODE_MMA_ENV, None)
    try:
        got_mma = w4a8.sm89_decode_mma_mode()
    finally:
        if old_mma is not None:
            w4a8.os.environ[w4a8.SM89_DECODE_MMA_ENV] = old_mma
    if got_mma != "fp8":
        failures.append(
            f"sm89_decode_mma_mode() default={got_mma!r}, expected 'fp8'"
        )
    mma_paragraph = doc
    marker = doc.find("B12X_SM89_MOE_MMA=")
    if marker < 0:
        failures.append("docstring does not describe B12X_SM89_MOE_MMA")
    else:
        mma_paragraph = doc[marker : marker + 400]
        if re.search(r"default\s+``?f16``?", mma_paragraph):
            failures.append(
                "w4a8_sm89 docstring still says B12X_SM89_MOE_MMA defaults to f16 "
                f"(code default is {got_mma!r})"
            )
        if not re.search(r"default\s+``?fp8``?", mma_paragraph):
            failures.append(
                "w4a8_sm89 docstring does not document B12X_SM89_MOE_MMA default fp8"
            )

    assert not failures, "\n".join(failures)
