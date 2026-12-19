"""SM120-BFIX-07: rotated TP=3 persistent-layer workspace layouts must match.

Upstream local-inference-lab/flashinfer PR #583.  CPU-only layout contract:
inter=768 oa=2048 and oa=3072 full-tail layouts share identical byte offsets
for self-clearing accumulators and atomic counters; other geometries keep
native oa sizing.
"""

from __future__ import annotations

import pytest

from b12x.moe._shared.kernels.persistent_layer import (
    LAYER_SUPPORTED_MAX_ROWS,
    persistent_layer_workspace_layout,
    persistent_layer_workspace_nbytes,
)
from b12x.moe._shared.kernels.trellismx_persistent_layer import (
    trellismx_persistent_layer_workspace_layout,
    trellismx_persistent_layer_workspace_nbytes,
)


def _check_layout_pair(
    layout_fn,
    nbytes_fn,
    *,
    critical_keys: tuple[str, ...],
) -> None:
    for mr in LAYER_SUPPORTED_MAX_ROWS:
        lay_2048 = layout_fn(768, mr, oa=2048, full_tail=True)
        lay_3072 = layout_fn(768, mr, oa=3072, full_tail=True)
        assert lay_2048 == lay_3072
        assert nbytes_fn(768, mr, oa=2048, full_tail=True) == nbytes_fn(
            768, mr, oa=3072, full_tail=True
        )
        for key in critical_keys:
            assert lay_2048[key] == lay_3072[key]

        # Non-inter=768 (TP=4 inter=576) preserves native oa sizing.
        lay_576_2048 = layout_fn(576, mr, oa=2048, full_tail=True)
        lay_576_3072 = layout_fn(576, mr, oa=3072, full_tail=True)
        assert lay_576_2048["zacc"][1] == mr * 2048 * 4
        assert lay_576_3072["zacc"][1] == mr * 3072 * 4
        assert lay_576_2048["total"][1] < lay_576_3072["total"][1]

        # inter=768 with oa=4096 (>= 3072) keeps its larger oa sizing.
        lay_768_4096 = layout_fn(768, mr, oa=4096, full_tail=True)
        assert lay_768_4096["zacc"][1] == mr * 4096 * 4
        assert lay_768_4096["total"][1] > lay_3072["total"][1]

        # full_tail=False keeps zero-sized attention-tail slots for both oa values.
        ffn_2048 = layout_fn(768, mr, oa=2048, full_tail=False)
        ffn_3072 = layout_fn(768, mr, oa=3072, full_tail=False)
        assert ffn_2048 == ffn_3072
        assert ffn_2048["zacc"] == (0, 0)


def test_inter768_oa2048_persistent_layer_layout_matches_oa3072_cpu() -> None:
    _check_layout_pair(
        persistent_layer_workspace_layout,
        persistent_layer_workspace_nbytes,
        critical_keys=(
            "zacc",
            "z_fp8_ptx",
            "z_sf_u32",
            "y_wob_acc",
            "woa_arrive",
            "wob_arrive",
            "router_arrive",
            "fc1_tile_arrive",
            "ctrl",
        ),
    )


def test_inter768_oa2048_trellismx_persistent_layer_layout_matches_oa3072_cpu() -> None:
    _check_layout_pair(
        trellismx_persistent_layer_workspace_layout,
        trellismx_persistent_layer_workspace_nbytes,
        critical_keys=(
            "zacc",
            "z_fp8_ptx",
            "z_sf_u32",
            "y_wob_acc",
            "woa_arrive",
            "wob_arrive",
            "router_arrive",
            "sh_gu_arrive",
            "pre_ctrl",
            "post_h512_done",
        ),
    )
