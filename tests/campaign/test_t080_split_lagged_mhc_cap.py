"""T080 / DSF-B080: split-lagged mHC cap stays 256 tokens instead of 4096.

Raw lead S10-05 (upstream PR #497 / commit 7bfd4cb5).  Pure CPU planner /
capability test; CUDA capability queries are stubbed to SM89.
"""

from __future__ import annotations

import torch


def test_t080_split_lagged_max_tokens_and_supports(monkeypatch):
    from b12x.norm.mhc import _split_lagged as sl

    failures: list[str] = []
    if sl.SPLIT_LAGGED_MAX_TOKENS != 4096:
        failures.append(
            f"SPLIT_LAGGED_MAX_TOKENS={sl.SPLIT_LAGGED_MAX_TOKENS}, expected 4096 "
            "(fork rejects split_mhc at M>256)"
        )
    if sl.CLUSTER_AR_MHC_MAX_TOKENS != 4096:
        failures.append(
            f"CLUSTER_AR_MHC_MAX_TOKENS={sl.CLUSTER_AR_MHC_MAX_TOKENS}, expected 4096"
        )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    device = torch.device("cuda")

    for tokens in (1, 8, 256, 512, 4096):
        supported = sl.supports_split_lagged(device, tokens, 7168, torch.bfloat16)
        if not supported:
            failures.append(
                f"supports_split_lagged(SM89, max_tokens={tokens}, hidden=7168, bf16) "
                "returned False"
            )
    for tokens in (0, 4097):
        if sl.supports_split_lagged(device, tokens, 7168, torch.bfloat16):
            failures.append(
                f"supports_split_lagged accepted out-of-range max_tokens={tokens}"
            )
    if sl.supports_split_lagged(device, 512, 4096, torch.float16):
        failures.append("supports_split_lagged accepted unsupported norm_dtype float16")

    partials = sl.split_lagged_partials_shape(512, 7168)
    if (
        len(partials) != 3
        or partials[0] != 512
        or partials[2] != 32
        or not (1 <= partials[1] <= 128)
    ):
        failures.append(f"split_lagged_partials_shape(512, 7168) returned {partials}")

    # Upstream #497 also adds active-SM resolution for green contexts / MG
    # prefill partition validation.
    try:
        from b12x.attention._shared.mla import prefill as mla_prefill

        if not callable(getattr(mla_prefill, "resolve_active_sm_count", None)):
            failures.append(
                "b12x.attention._shared.mla.prefill lacks resolve_active_sm_count"
            )
    except Exception as exc:  # pragma: no cover - import is CPU-safe in fork
        failures.append(f"failed to import mla prefill for active-SM check: {exc}")

    assert not failures, "\n".join(failures)
