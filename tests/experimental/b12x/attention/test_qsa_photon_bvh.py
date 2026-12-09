# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU mathematical oracle, admissibility, bit-exact parity, and pruning tests for PHOTON-BVH."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from b12x.attention import qsa
from b12x.attention.qsa.reference import score_select_reference


def _exact_scores(index_query: torch.Tensor, compressed_keys: torch.Tensor) -> torch.Tensor:
    head_dim = int(index_query.shape[-1])
    dots = torch.einsum("rhd,gd->rhg", index_query.float(), compressed_keys.float())
    return F.relu(dots).sum(dim=1) / math.sqrt(head_dim)


def _make_clustered_keys(
    num_groups: int,
    head_dim: int,
    *,
    page_groups: int = 16,
    seed: int = 42,
    intra_page_noise: float = 0.08,
) -> torch.Tensor:
    """Generate realistic temporally-correlated Level-1 keys (page centroids + local jitter)."""
    g = torch.Generator().manual_seed(seed)
    num_pages = (num_groups + page_groups - 1) // page_groups
    centroids = F.normalize(torch.randn((num_pages, head_dim), generator=g), dim=-1)
    expanded = centroids.repeat_interleave(page_groups, dim=0)[:num_groups]
    noise = torch.randn((num_groups, head_dim), generator=g) * intra_page_noise
    return (expanded + noise).to(torch.bfloat16)


def test_bvh_exports_available_from_qsa_namespace() -> None:
    assert hasattr(qsa, "build_photon_l2_summary")
    assert hasattr(qsa, "photon_bvh_select_exact")
    assert hasattr(qsa, "photon_bvh_select_fixed_budget")
    assert hasattr(qsa, "score_photon_l2_upper_bound")
    assert hasattr(qsa, "update_photon_l2_page")


@pytest.mark.parametrize("storage_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("num_groups", "intra_noise", "scale"),
    [
        (1, 0.0, 1.0),
        (15, 0.25, 1.0),
        (16, 0.25, 1.0),
        (17, 0.5, 3.0),
        (259, 0.15, 0.2),
        (2048, 0.10, 2.5),
    ],
)
def test_dual_upper_bound_is_strictly_admissible(
    storage_dtype: torch.dtype, num_groups: int, intra_noise: float, scale: float
) -> None:
    g = torch.Generator().manual_seed(100 + num_groups)
    keys = _make_clustered_keys(num_groups, 128, intra_page_noise=intra_noise, seed=200 + num_groups) * scale
    # Include an extreme outlier key and an all-zero key to stress numerical bounds.
    if num_groups >= 3:
        keys[0].zero_()
        keys[-1] = torch.randn((128,), generator=g).to(torch.bfloat16) * (scale * 8.0)

    queries = torch.randn((12, 4, 128), generator=g, dtype=torch.bfloat16) * 1.5
    summary = qsa.build_photon_l2_summary(keys, storage_dtype=storage_dtype)
    if storage_dtype == torch.bfloat16:
        assert summary.nbytes_per_page == qsa.PHOTON_BVH_SUMMARY_BYTES_PER_PAGE_BF16 == 780
    ub = qsa.score_photon_l2_upper_bound(queries, summary)
    exact = _exact_scores(queries, keys)

    for page in range(summary.num_pages):
        lo = page * summary.page_groups
        hi = min(num_groups, lo + summary.page_groups)
        page_max = exact[:, lo:hi].amax(dim=1)
        assert bool((ub[:, page] >= page_max).all()), (
            f"Admissibility violated at dtype={storage_dtype} page={page}: min(ub - exact_max)="
            f"{float((ub[:, page] - page_max).min().item()):.3e}"
        )


@pytest.mark.parametrize(
    ("seq_len", "query_positions", "budget"),
    [
        (12, [0, 3, 4, 7, 11], 16),
        (2050, [63, 64, 511, 2047, 2049], 2048),
        (8203, [127, 2048, 4099, 8191, 8202], 2048),
        (16384, [4096, 8192, 12289, 16383], 2048),
    ],
)
def test_photon_bvh_exact_is_bitwise_identical_to_qsa_reference(
    seq_len: int, query_positions: list[int], budget: int
) -> None:
    num_groups = seq_len // 4
    g = torch.Generator().manual_seed(31415 + seq_len)
    keys = _make_clustered_keys(num_groups, 128, intra_page_noise=0.12, seed=2718 + seq_len)
    q_pos = torch.tensor(query_positions, dtype=torch.int64)
    queries = torch.randn((len(query_positions), 4, 128), generator=g, dtype=torch.bfloat16)

    _, ref_selected = score_select_reference(queries, keys, q_pos, seq_len, 4, budget)
    summary = qsa.build_photon_l2_summary(keys)
    bvh_selected, stats = qsa.photon_bvh_select_exact(
        queries,
        keys,
        summary,
        q_pos,
        seq_len,
        compress_ratio=4,
        budget=budget,
        sink_pages=2,
        local_pages=4,
        initial_pages=16,
        expand_step=16,
    )

    assert torch.equal(bvh_selected, ref_selected), "PHOTON-BVH exact selection diverged from QSA reference"
    assert stats.total_expanded_pages <= stats.total_eligible_pages


def test_photon_bvh_exact_preserves_tie_breaking_order() -> None:
    # Identical keys force exact floating-point score ties across all groups; lower group ID must win.
    seq_len = 4096
    num_groups = seq_len // 4
    keys = torch.ones((num_groups, 128), dtype=torch.bfloat16) * 0.25
    queries = torch.ones((2, 4, 128), dtype=torch.bfloat16) * 0.5
    q_pos = torch.tensor([2047, 4095], dtype=torch.int64)

    _, ref_selected = score_select_reference(queries, keys, q_pos, seq_len, 4, 512)
    summary = qsa.build_photon_l2_summary(keys)
    bvh_selected, _ = qsa.photon_bvh_select_exact(
        queries, keys, summary, q_pos, seq_len, compress_ratio=4, budget=512, initial_pages=8, expand_step=8
    )
    assert torch.equal(bvh_selected, ref_selected)


def test_photon_bvh_64k_needle_recovery_and_pruning_gain() -> None:
    # Regime A: Realistic topical/ReLU-separated 64K sequence (16,384 L1 groups -> 1,024 pages).
    # 60 relevant pages align with the query subspace (+2..+4), while ~964 background pages sit in
    # unrelated/negative-orthant ReLU subspaces — verifying massive exact branch-and-bound pruning!
    seq_len = 65536
    num_groups = seq_len // 4
    g = torch.Generator().manual_seed(999)
    needle_dir = F.normalize(torch.randn((128,), generator=g), dim=-1)

    keys_topical = _make_clustered_keys(num_groups, 128, intra_page_noise=0.02, seed=777)
    # Shift background pages slightly negative along needle_dir (typical anisotropic ReLU key space).
    keys_topical = (keys_topical.float() - 0.6 * needle_dir.unsqueeze(0)).to(torch.bfloat16)
    relevant_pages = list(range(100, 160))  # 60 pages = 960 groups > 512 budget
    for p_idx in relevant_pages:
        lo, hi = p_idx * 16, (p_idx + 1) * 16
        keys_topical[lo:hi] = (
            keys_topical[lo:hi].float() + 3.0 * needle_dir.unsqueeze(0)
        ).to(torch.bfloat16)

    query = needle_dir.view(1, 1, 128).expand(1, 4, 128).contiguous().to(torch.bfloat16)
    q_pos = torch.tensor([seq_len - 1], dtype=torch.int64)

    summary_t = qsa.build_photon_l2_summary(keys_topical)
    _, ref_t = score_select_reference(query, keys_topical, q_pos, seq_len, 4, 2048)
    exact_t, stats_t = qsa.photon_bvh_select_exact(
        query, keys_topical, summary_t, q_pos, seq_len,
        compress_ratio=4, budget=2048, sink_pages=8, local_pages=16, initial_pages=64, expand_step=32,
    )
    assert torch.equal(exact_t, ref_t)
    assert stats_t.page_pruned_fraction > 0.70, f"Expected >70% exact pruning, got {stats_t.page_pruned_fraction:.3f}"

    # Regime B: Adversarial low-contrast isotropic Gaussian haystack with 4 deep needles.
    # Exact mode safely expands to guarantee 100% bit-exact parity; static CUDA-graph fixed-budget
    # mode (256 pages = 75% pruned) recovers 100% (4/4) of the deep planted needles!
    keys_iso = _make_clustered_keys(num_groups, 128, intra_page_noise=0.05, seed=778)
    needle_groups = [2011, 5437, 9873, 13205]
    for ng in needle_groups:
        keys_iso[ng] = (needle_dir * 6.0).to(torch.bfloat16)

    summary_i = qsa.build_photon_l2_summary(keys_iso)
    _, ref_i = score_select_reference(query, keys_iso, q_pos, seq_len, 4, 2048)
    exact_i, _ = qsa.photon_bvh_select_exact(
        query, keys_iso, summary_i, q_pos, seq_len, compress_ratio=4, budget=2048, sink_pages=8, local_pages=16, initial_pages=32
    )
    fixed_i, fixed_stats = qsa.photon_bvh_select_fixed_budget(
        query, keys_iso, summary_i, q_pos, seq_len, compress_ratio=4, budget=2048, max_coarse_pages=256, sink_pages=16, local_pages=32
    )
    assert torch.equal(exact_i, ref_i)
    fixed_positions = set(fixed_i[0].tolist())
    for ng in needle_groups:
        assert (ng * 4) in fixed_positions, f"Fixed-budget BVH missed planted needle group {ng}"
    assert fixed_stats.page_pruned_fraction >= 0.74


def test_incremental_page_update_matches_fresh_summary() -> None:
    keys = _make_clustered_keys(70, 128, intra_page_noise=0.2, seed=55)
    summary = qsa.build_photon_l2_summary(keys)
    fresh_keys = keys.clone()
    fresh_keys[32:48] = _make_clustered_keys(16, 128, intra_page_noise=0.3, seed=88)

    qsa.update_photon_l2_page(summary, page_idx=2, page_keys=fresh_keys[32:48], valid_count=16)
    expected = qsa.build_photon_l2_summary(fresh_keys)

    assert torch.allclose(summary.k_min, expected.k_min, atol=0.0, rtol=0.0)
    assert torch.allclose(summary.k_max, expected.k_max, atol=0.0, rtol=0.0)
    assert torch.allclose(summary.k_mean, expected.k_mean, atol=0.0, rtol=0.0)
    assert torch.allclose(summary.radius, expected.radius, atol=0.0, rtol=0.0)
    assert torch.equal(summary.valid_groups, expected.valid_groups)


def test_photon_bvh_exact_sparse_relu_zero_score_fast_exit_and_large_scale_margin() -> None:
    """F-04 regression: <512 ReLU-active groups must prune >85% in O(1) while staying bit-exact."""
    seq_len = 65536
    num_groups = seq_len // 4  # 16,384 groups -> 1,024 pages
    q_dir = torch.zeros((128,), dtype=torch.float32)
    q_dir[0] = 1.0

    # All background keys sit strictly in the negative half-space of q_dir (exact ReLU score = 0.0).
    keys = torch.zeros((num_groups, 128), dtype=torch.bfloat16)
    keys[:, 0] = -2.0
    # Only 20 groups (< 512 budget) are ReLU-active!
    active_groups = [1000, 1001, 4500, 8192, 12000, 15000]
    for g_id in active_groups:
        keys[g_id, 0] = 5.0

    # Large magnitude query (score > 128.0) also tests scale-relative tie margin.
    query = (q_dir * 400.0).view(1, 1, 128).expand(1, 4, 128).contiguous().to(torch.bfloat16)
    q_pos = torch.tensor([seq_len - 1], dtype=torch.int64)

    summary = qsa.build_photon_l2_summary(keys, storage_dtype=torch.bfloat16)
    _, ref = score_select_reference(query, keys, q_pos, seq_len, 4, 2048)
    exact, stats = qsa.photon_bvh_select_exact(
        query,
        keys,
        summary,
        q_pos,
        seq_len,
        compress_ratio=4,
        budget=2048,
        sink_pages=4,
        local_pages=8,
        initial_pages=32,
        expand_step=32,
    )
    assert torch.equal(exact, ref), "Zero-score ReLU fast-exit broke exact ascending-ID tie-breaking"
    assert stats.page_pruned_fraction > 0.85, f"Expected >85% pruning on sparse ReLU, got {stats.page_pruned_fraction:.3f}"


def test_photon_bvh_fixed_budget_rejects_oversized_guard_pages() -> None:
    keys = _make_clustered_keys(1024, 128, seed=11)
    summary = qsa.build_photon_l2_summary(keys)
    q = torch.randn((1, 4, 128), dtype=torch.bfloat16)
    q_pos = torch.tensor([4095], dtype=torch.int64)
    with pytest.raises(ValueError, match="exceeds max_coarse_pages"):
        qsa.photon_bvh_select_fixed_budget(
            q, keys, summary, q_pos, 4096, budget=512, max_coarse_pages=32, sink_pages=20, local_pages=20
        )
