# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PHOTON-BVH: Provably admissible 2-level hierarchical QSA page indexer.

Qwen4 QSA already performs Level-1 compression (``compress_ratio=4`` tokens per
representative key, ``16`` groups per ``64``-token Helios page, ``d=128``).
Exact QSA scoring computes for each query row ``q[H=4, D=128]`` and group ``g``:

    s(q, g) = (1 / sqrt(D)) * sum_{h=0}^{H-1} ReLU(q_h . k_g)

PHOTON-BVH adds a Level-2 summary per 64-token page ``P`` containing up to
``page_groups=16`` Level-1 keys ``{k_g : g in P}``:

    - Outward-rounded axis-aligned bounding box:
          k_min[P, d] <= min_{g in P} k_{g, d}
          k_max[P, d] >= max_{g in P} k_{g, d}
    - Enclosing Euclidean ball around stored centroid k_mean[P]:
          radius[P]   >= max_{g in P} ||k_g - k_mean[P]||_2

For every query head ``h`` and every group ``g in P``:

    q_h . k_g <= u_box(h, P)  := sum_d max(q_{h,d} * k_min[P,d], q_{h,d} * k_max[P,d])
    q_h . k_g <= u_ball(h, P) := q_h . k_mean[P] + ||q_h||_2 * radius[P]

Because ``ReLU`` is monotonically non-decreasing and every head has positive
weight ``+1 / sqrt(D)``, the dual page upper bound:

    UB(q, P) = (1 / sqrt(D)) * sum_h ReLU(min(u_box(h, P), u_ball(h, P)))

is **strictly admissible**: ``UB(q, P) >= max_{g in P} s(q, g)`` even when
``k_min, k_max, k_mean`` are stored in BF16 (``780 B/page``) because bounds are
IEEE-outward-rounded via ``torch.nextafter`` and ``radius`` is measured directly
from the quantized BF16 centroid.

Two selection modes are provided:
  1. ``photon_bvh_select_exact``: branch-and-bound pruning with mathematically
     guaranteed 100% bit-exact top-K group parity against ``score_select_reference``
     (including O(1) ascending-ID tie-breaking when ``< count`` groups are ReLU-active).
  2. ``photon_bvh_select_fixed_budget``: CPU reference oracle for static-shape
     top-K_coarse page selection (Wave 2 replaces the Python driver with a paged
     device-side Triton pipeline for zero-sync CUDA Graph capture).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

PHOTON_L2_PAGE_GROUPS = 16
# Exact BF16 outward-rounded L2 summary:
#   3 * 128 * 2 B (k_min, k_max, k_mean BF16) + 4 B radius (FP32) + 4 B max_norm (FP32) + 4 B valid_groups (INT32) = 780 B.
PHOTON_BVH_SUMMARY_BYTES_PER_PAGE_BF16 = 3 * 128 * 2 + 12
# Wave 2 Two-Stage Ball-then-INT8-Box layout:
#   Stage A: 128 * 2 B BF16 k_mean + 4 B FP32 radius = 260 B
#   Stage B: 2 * 128 B INT8 box + 4 B FP32 scale + 4 B INT32 valid_groups = 264 B -> 524 B total.
PHOTON_BVH_SUMMARY_BYTES_PER_PAGE_INT8 = 128 * 2 + 4 + 2 * 128 + 8


@contextmanager
def _strict_ieee_fp32_matmul(enabled: bool):
    """Disable CUDA TF32 truncation during FP32 matmul bounds so admissibility cannot invert."""
    if not enabled:
        yield
        return
    backend = getattr(torch.backends, "cuda", None)
    matmul = getattr(backend, "matmul", None)
    if matmul is None:
        yield
        return
    if hasattr(matmul, "fp32_precision"):
        prev = matmul.fp32_precision
        matmul.fp32_precision = "ieee"
        try:
            yield
        finally:
            matmul.fp32_precision = prev
    elif hasattr(matmul, "allow_tf32"):
        prev = matmul.allow_tf32
        matmul.allow_tf32 = False
        try:
            yield
        finally:
            matmul.allow_tf32 = prev
    else:
        yield


def _round_down_bf16(x_fp32: torch.Tensor) -> torch.Tensor:
    """Convert FP32 tensor to BF16 rounding strictly toward -inf so output <= input."""
    q = x_fp32.to(torch.bfloat16)
    neg_inf = torch.full_like(q, float("-inf"))
    return torch.where(q.float() > x_fp32, torch.nextafter(q, neg_inf), q)


def _round_up_bf16(x_fp32: torch.Tensor) -> torch.Tensor:
    """Convert FP32 tensor to BF16 rounding strictly toward +inf so output >= input."""
    q = x_fp32.to(torch.bfloat16)
    pos_inf = torch.full_like(q, float("inf"))
    return torch.where(q.float() < x_fp32, torch.nextafter(q, pos_inf), q)


def _round_up_fp32_ulp(x_fp32: torch.Tensor) -> torch.Tensor:
    """Step FP32 upper-bound scalars up by 1 ULP toward +inf."""
    return torch.nextafter(x_fp32, torch.full_like(x_fp32, float("inf")))


@dataclass
class PhotonL2Summary:
    """Level-2 dual bounding-volume summary aligned to 64-token Helios QSA pages."""

    k_min: torch.Tensor  # [pages, head_dim] bfloat16 (default, 780 B/page) or float32
    k_max: torch.Tensor  # [pages, head_dim] bfloat16 or float32
    k_mean: torch.Tensor  # [pages, head_dim] bfloat16 or float32
    radius: torch.Tensor  # [pages] float32
    max_norm: torch.Tensor  # [pages] float32
    valid_groups: torch.Tensor  # [pages] int32
    page_groups: int = PHOTON_L2_PAGE_GROUPS
    eps_slack: float = 1e-4

    @property
    def num_pages(self) -> int:
        return int(self.k_min.shape[0])

    @property
    def head_dim(self) -> int:
        return int(self.k_min.shape[1])

    @property
    def storage_dtype(self) -> torch.dtype:
        return self.k_min.dtype

    @property
    def nbytes_per_page(self) -> int:
        elem_bytes = int(self.k_min.element_size())
        return 3 * self.head_dim * elem_bytes + 4 + 4 + 4

    def clone(self) -> PhotonL2Summary:
        return PhotonL2Summary(
            k_min=self.k_min.clone(),
            k_max=self.k_max.clone(),
            k_mean=self.k_mean.clone(),
            radius=self.radius.clone(),
            max_norm=self.max_norm.clone(),
            valid_groups=self.valid_groups.clone(),
            page_groups=self.page_groups,
            eps_slack=self.eps_slack,
        )


@dataclass(frozen=True)
class PhotonBvhStats:
    """Diagnostic pruning statistics returned alongside selected positions."""

    total_eligible_pages: int
    total_expanded_pages: int
    total_eligible_groups: int
    total_scored_groups: int
    max_pages_expanded_row: int

    @property
    def page_pruned_fraction(self) -> float:
        if self.total_eligible_pages <= 0:
            return 0.0
        return 1.0 - (self.total_expanded_pages / self.total_eligible_pages)

    @property
    def group_pruned_fraction(self) -> float:
        if self.total_eligible_groups <= 0:
            return 0.0
        return 1.0 - (self.total_scored_groups / self.total_eligible_groups)


def build_photon_l2_summary(
    compressed_keys: torch.Tensor,
    *,
    page_groups: int = PHOTON_L2_PAGE_GROUPS,
    eps_slack: float = 1e-4,
    storage_dtype: torch.dtype = torch.bfloat16,
) -> PhotonL2Summary:
    """Build strictly admissible Level-2 page summaries from ``compressed_keys [groups, dim]``.

    Defaults to outward-rounded ``torch.bfloat16`` storage (``780 B/page`` for ``dim=128``),
    matching Helios's ``PHOTON_BVH_SUMMARY_BYTES_PER_PAGE`` budget byte-for-byte.
    """
    if compressed_keys.ndim != 2:
        raise ValueError("compressed_keys must have shape [groups, head_dim]")
    if page_groups <= 0:
        raise ValueError("page_groups must be positive")
    if eps_slack < 0.0 or not math.isfinite(eps_slack):
        raise ValueError("eps_slack must be finite and non-negative")
    if storage_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"storage_dtype must be bfloat16 or float32; got {storage_dtype}")

    num_groups, head_dim = int(compressed_keys.shape[0]), int(compressed_keys.shape[1])
    device = compressed_keys.device
    num_pages = (num_groups + page_groups - 1) // page_groups
    if num_pages == 0:
        return PhotonL2Summary(
            k_min=torch.empty((0, head_dim), dtype=storage_dtype, device=device),
            k_max=torch.empty((0, head_dim), dtype=storage_dtype, device=device),
            k_mean=torch.empty((0, head_dim), dtype=storage_dtype, device=device),
            radius=torch.empty((0,), dtype=torch.float32, device=device),
            max_norm=torch.empty((0,), dtype=torch.float32, device=device),
            valid_groups=torch.empty((0,), dtype=torch.int32, device=device),
            page_groups=page_groups,
            eps_slack=eps_slack,
        )

    keys_f = compressed_keys.float()
    padded_groups = num_pages * page_groups
    if padded_groups != num_groups:
        pad = padded_groups - num_groups
        keys_padded = torch.cat(
            (keys_f, torch.zeros((pad, head_dim), dtype=torch.float32, device=device)),
            dim=0,
        )
    else:
        keys_padded = keys_f

    pages = keys_padded.view(num_pages, page_groups, head_dim)
    slot_idx = torch.arange(padded_groups, device=device).view(num_pages, page_groups)
    valid_mask = slot_idx < num_groups  # [num_pages, page_groups]
    valid_groups = valid_mask.sum(dim=1).to(torch.int32)

    valid_f = valid_mask.unsqueeze(-1).float()
    denom = valid_groups.clamp_min(1).float().unsqueeze(-1)
    k_mean_f = (pages * valid_f).sum(dim=1) / denom

    pos_inf = torch.full_like(pages, float("inf"))
    neg_inf = torch.full_like(pages, float("-inf"))
    k_min_f = torch.where(valid_mask.unsqueeze(-1), pages, pos_inf).amin(dim=1) - eps_slack
    k_max_f = torch.where(valid_mask.unsqueeze(-1), pages, neg_inf).amax(dim=1) + eps_slack

    if storage_dtype == torch.bfloat16:
        k_min_s = _round_down_bf16(k_min_f)
        k_max_s = _round_up_bf16(k_max_f)
        k_mean_s = k_mean_f.to(torch.bfloat16)
    else:
        k_min_s = k_min_f
        k_max_s = k_max_f
        k_mean_s = k_mean_f

    # Measure ball radius directly from the ACTUALLY STORED centroid so centroid quantization
    # error is folded tightly and provably into `radius` (zero admissibility inversion!).
    diff = (pages - k_mean_s.float().unsqueeze(1)) * valid_f
    dists = torch.linalg.vector_norm(diff, dim=-1)
    dists = torch.where(valid_mask, dists, torch.zeros_like(dists))
    radius = _round_up_fp32_ulp(dists.amax(dim=1) + eps_slack)

    norms = torch.linalg.vector_norm(pages * valid_f, dim=-1)
    norms = torch.where(valid_mask, norms, torch.zeros_like(norms))
    max_norm = norms.amax(dim=1)

    return PhotonL2Summary(
        k_min=k_min_s.contiguous(),
        k_max=k_max_s.contiguous(),
        k_mean=k_mean_s.contiguous(),
        radius=radius.contiguous(),
        max_norm=max_norm.contiguous(),
        valid_groups=valid_groups.contiguous(),
        page_groups=page_groups,
        eps_slack=eps_slack,
    )


def update_photon_l2_page(
    summary: PhotonL2Summary,
    page_idx: int,
    page_keys: torch.Tensor,
    valid_count: int,
) -> None:
    """Recompute one Level-2 page summary in-place from its populated Level-1 keys."""
    if not 0 <= page_idx < summary.num_pages:
        raise IndexError(f"page_idx {page_idx} out of range for {summary.num_pages} pages")
    if not 0 <= valid_count <= summary.page_groups:
        raise ValueError(f"valid_count {valid_count} out of range [0, {summary.page_groups}]")
    if page_keys.ndim != 2 or int(page_keys.shape[1]) != summary.head_dim:
        raise ValueError("page_keys must have shape [>=valid_count, head_dim]")
    if int(page_keys.shape[0]) < valid_count:
        raise ValueError("page_keys has fewer rows than valid_count")

    if valid_count == 0:
        summary.k_min[page_idx].zero_()
        summary.k_max[page_idx].zero_()
        summary.k_mean[page_idx].zero_()
        summary.radius[page_idx] = 0.0
        summary.max_norm[page_idx] = 0.0
        summary.valid_groups[page_idx] = 0
        return

    keys = page_keys[:valid_count].float()
    mean_f = keys.mean(dim=0)
    k_min_f = keys.amin(dim=0) - summary.eps_slack
    k_max_f = keys.amax(dim=0) + summary.eps_slack
    if summary.storage_dtype == torch.bfloat16:
        k_min_s = _round_down_bf16(k_min_f)
        k_max_s = _round_up_bf16(k_max_f)
        mean_s = mean_f.to(torch.bfloat16)
    else:
        k_min_s = k_min_f
        k_max_s = k_max_f
        mean_s = mean_f

    radius = _round_up_fp32_ulp(
        torch.linalg.vector_norm(keys - mean_s.float().unsqueeze(0), dim=-1).amax() + summary.eps_slack
    )
    max_norm = torch.linalg.vector_norm(keys, dim=-1).amax()

    summary.k_min[page_idx].copy_(k_min_s)
    summary.k_max[page_idx].copy_(k_max_s)
    summary.k_mean[page_idx].copy_(mean_s)
    summary.radius[page_idx] = radius
    summary.max_norm[page_idx] = max_norm
    summary.valid_groups[page_idx] = int(valid_count)


def score_photon_l2_upper_bound(
    index_query: torch.Tensor,
    summary: PhotonL2Summary,
    *,
    eligible_pages: int | None = None,
    fp_safety_rel: float = 1e-5,
) -> torch.Tensor:
    """Compute admissible dual upper bound ``UB(q, P)`` with shape ``[rows, pages]``.

    Guarantees ``UB(q_row, P) >= max_{g in P} s(q_row, g)`` for every populated page ``P``.
    CUDA FP32 matmuls run with strict IEEE FP32 (TF32 disabled) so mantissa truncation
    cannot invert admissibility.
    """
    if index_query.ndim != 3:
        raise ValueError("index_query must have shape [rows, heads, head_dim]")
    rows, heads, head_dim = (int(index_query.shape[0]), int(index_query.shape[1]), int(index_query.shape[2]))
    if head_dim != summary.head_dim:
        raise ValueError(f"index_query head_dim {head_dim} != summary head_dim {summary.head_dim}")
    if index_query.device != summary.k_min.device:
        raise ValueError(f"device mismatch: index_query on {index_query.device} != summary on {summary.k_min.device}")

    pages = summary.num_pages if eligible_pages is None else min(int(eligible_pages), summary.num_pages)
    if pages <= 0:
        return torch.empty((rows, 0), dtype=torch.float32, device=index_query.device)

    q = index_query.float()  # [R, H, D]
    k_min = summary.k_min[:pages].float()  # [P, D]
    k_max = summary.k_max[:pages].float()  # [P, D]
    k_mean = summary.k_mean[:pages].float()  # [P, D]
    radius = summary.radius[:pages]  # [P]
    max_norm = summary.max_norm[:pages]  # [P]
    valid = summary.valid_groups[:pages] > 0  # [P]

    # Exact AABB dot upper bound: sum_d (q_pos * k_max + q_neg * k_min) in strict IEEE FP32.
    q_flat = q.reshape(rows * heads, head_dim)
    q_pos = q_flat.clamp_min(0.0)
    q_neg = q_flat.clamp_max(0.0)
    with _strict_ieee_fp32_matmul(index_query.is_cuda):
        ub_box = (q_pos @ k_max.T + q_neg @ k_min.T).view(rows, heads, pages)
        q_norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)  # [R, H, 1]
        ub_ball = (q_flat @ k_mean.T).view(rows, heads, pages) + q_norm * radius.view(1, 1, pages)

    # Conservative FP32 rounding margin proportional to ||q|| * max||k|| so
    # associativity differences between GEMM and einsum can never invert the bound.
    margin = float(fp_safety_rel) * (q_norm * max_norm.view(1, 1, pages) + 1.0)
    u_head = torch.minimum(ub_box, ub_ball) + margin

    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    ub = F.relu(u_head).sum(dim=1) * inv_sqrt_d  # [R, P]
    return torch.where(valid.unsqueeze(0), ub, torch.full_like(ub, float("-inf")))


def _build_guard_page_mask(
    eligible_groups: int,
    page_groups: int,
    sink_pages: int,
    local_pages: int,
    device: torch.device,
) -> tuple[int, torch.Tensor]:
    """Return ``(eligible_pages, guard_mask [eligible_pages])`` covering sink, local, and partial tail."""
    if eligible_groups <= 0:
        return 0, torch.empty((0,), dtype=torch.bool, device=device)
    eligible_pages = (eligible_groups + page_groups - 1) // page_groups
    guard = torch.zeros((eligible_pages,), dtype=torch.bool, device=device)
    if sink_pages > 0:
        guard[: min(sink_pages, eligible_pages)] = True
    if local_pages > 0:
        guard[max(0, eligible_pages - local_pages) :] = True
    guard[eligible_pages - 1] = True
    return eligible_pages, guard


def _expand_pages_to_groups(
    page_ids: torch.Tensor,
    page_groups: int,
    eligible_groups: int,
) -> torch.Tensor:
    """Expand page IDs to valid global Level-1 group IDs ``< eligible_groups``."""
    if page_ids.numel() == 0:
        return page_ids.new_empty((0,), dtype=torch.int64)
    offsets = torch.arange(page_groups, dtype=torch.int64, device=page_ids.device)
    groups = (page_ids.to(torch.int64).unsqueeze(1) * page_groups + offsets.unsqueeze(0)).reshape(-1)
    return groups[groups < eligible_groups]


def _score_candidate_groups_exact(
    index_query_row: torch.Tensor,
    compressed_keys: torch.Tensor,
    candidate_groups: torch.Tensor,
) -> torch.Tensor:
    """Compute exact QSA Level-1 scores matching ``score_select_reference``."""
    head_dim = int(index_query_row.shape[-1])
    cand_keys = compressed_keys.index_select(0, candidate_groups).float()
    with _strict_ieee_fp32_matmul(index_query_row.is_cuda):
        dots = torch.einsum("hd,gd->hg", index_query_row.float(), cand_keys)
    return F.relu(dots).sum(dim=0) / math.sqrt(head_dim)


def _select_top_groups_stable(
    candidate_groups: torch.Tensor,
    candidate_scores: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """Select top-``count`` global group IDs matching exact descending-score, ascending-ID order."""
    id_order = torch.argsort(candidate_groups, stable=True)
    sorted_groups = candidate_groups.index_select(0, id_order)
    sorted_scores = candidate_scores.index_select(0, id_order)
    score_order = torch.argsort(sorted_scores, descending=True, stable=True)
    return sorted_groups.index_select(0, score_order[:count])


def _write_selected_row(
    selected_row: torch.Tensor,
    top_groups: torch.Tensor,
    position: int,
    compress_ratio: int,
) -> None:
    if top_groups.numel() > 0:
        lanes = torch.arange(compress_ratio, dtype=torch.int64, device=top_groups.device)
        expanded = (top_groups.unsqueeze(1) * compress_ratio + lanes.unsqueeze(0)).reshape(-1)
    else:
        expanded = top_groups.new_empty((0,), dtype=torch.int64)
    tail_start = ((position + 1) // compress_ratio) * compress_ratio
    tail = torch.arange(tail_start, position + 1, dtype=torch.int64, device=selected_row.device)
    positions = torch.cat((expanded, tail))
    selected_row[: int(positions.numel())] = positions.to(torch.int32)


def photon_bvh_select_exact(
    index_query: torch.Tensor,
    compressed_keys: torch.Tensor,
    summary: PhotonL2Summary,
    query_positions: torch.Tensor,
    sequence_length: int,
    *,
    compress_ratio: int = 4,
    budget: int = 2048,
    sink_pages: int = 4,
    local_pages: int = 16,
    initial_pages: int = 64,
    expand_step: int = 64,
) -> tuple[torch.Tensor, PhotonBvhStats]:
    """Branch-and-bound hierarchical QSA selection with 100% bit-exact parity vs full L1 scan."""
    rows, _, head_dim = index_query.shape
    if compressed_keys.ndim != 2 or int(compressed_keys.shape[1]) != head_dim:
        raise ValueError("compressed_keys must have shape [groups, index_head_dim]")
    if tuple(query_positions.shape) != (rows,):
        raise ValueError("query_positions must have shape [rows]")
    if int(budget) % int(compress_ratio):
        raise ValueError("budget must be divisible by compress_ratio")
    if initial_pages <= 0 or expand_step <= 0:
        raise ValueError("initial_pages and expand_step must be positive")

    group_budget = int(budget) // int(compress_ratio)
    width = int(budget) + int(compress_ratio) - 1
    device = index_query.device
    selected = torch.full((rows, width), -1, dtype=torch.int32, device=device)

    max_eligible_groups = min(int(sequence_length) // int(compress_ratio), int(compressed_keys.shape[0]))
    max_eligible_pages = (max_eligible_groups + summary.page_groups - 1) // summary.page_groups
    all_ub = launch_photon_l2_dual_ub(index_query, summary, eligible_pages=max_eligible_pages)

    total_elig_pages = 0
    total_exp_pages = 0
    total_elig_groups = 0
    total_scored_groups = 0
    max_exp_row = 0

    for row in range(rows):
        position = int(query_positions[row].item())
        eligible_groups = min((position + 1) // int(compress_ratio), max_eligible_groups)
        if eligible_groups <= 0:
            _write_selected_row(selected[row], torch.empty((0,), dtype=torch.int64, device=device), position, compress_ratio)
            continue

        eligible_pages, guard_mask = _build_guard_page_mask(
            eligible_groups, summary.page_groups, sink_pages, local_pages, device
        )
        total_elig_pages += eligible_pages
        total_elig_groups += eligible_groups

        count = min(group_budget, eligible_groups)
        if eligible_groups <= group_budget:
            all_groups = torch.arange(eligible_groups, dtype=torch.int64, device=device)
            scores = _score_candidate_groups_exact(index_query[row], compressed_keys, all_groups)
            top_groups = _select_top_groups_stable(all_groups, scores, count)
            _write_selected_row(selected[row], top_groups, position, compress_ratio)
            total_exp_pages += eligible_pages
            total_scored_groups += eligible_groups
            max_exp_row = max(max_exp_row, eligible_pages)
            continue

        ub_row = all_ub[row, :eligible_pages]
        guard_pages = torch.nonzero(guard_mask, as_tuple=False).reshape(-1)
        non_guard_pages = torch.nonzero(~guard_mask, as_tuple=False).reshape(-1)

        if non_guard_pages.numel() > 0:
            non_guard_ub = ub_row.index_select(0, non_guard_pages)
            order = torch.argsort(non_guard_ub, descending=True, stable=True)
            ordered_non_guard = non_guard_pages.index_select(0, order)
            ordered_non_guard_ub = non_guard_ub.index_select(0, order)
        else:
            ordered_non_guard = non_guard_pages
            ordered_non_guard_ub = torch.empty((0,), dtype=torch.float32, device=device)

        min_pages_for_budget = (count + summary.page_groups - 1) // summary.page_groups
        take_non_guard = min(
            int(ordered_non_guard.numel()),
            max(int(initial_pages), max(0, min_pages_for_budget - int(guard_pages.numel()) + 1)),
        )

        expanded_chunks: list[torch.Tensor] = [guard_pages]
        if take_non_guard > 0:
            expanded_chunks.append(ordered_non_guard[:take_non_guard])
        cursor = take_non_guard
        expanded_non_guard_count = take_non_guard

        cand_groups = _expand_pages_to_groups(torch.cat(expanded_chunks), summary.page_groups, eligible_groups)
        cand_scores = _score_candidate_groups_exact(index_query[row], compressed_keys, cand_groups)

        # Branch-and-bound loop with scale-relative tie margin AND O(1) exact zero-score ReLU exit.
        while cursor < int(ordered_non_guard.numel()):
            if cand_scores.numel() >= count:
                kth_score = float(torch.topk(cand_scores, count).values[-1].item())
                next_ub = float(ordered_non_guard_ub[cursor].item())
                tie_margin = max(1e-6, 1e-5 * abs(kth_score))
                if next_ub < kth_score - tie_margin:
                    break
                # Zero-score ReLU fast-exit: when next_ub <= 0.0 and kth_score == 0.0, every
                # unexpanded page has exact score 0.0 for all its groups. Under ascending-ID
                # tie-breaking, every zero-score group entering top-`count` MUST have
                # group_id < count, i.e. page_id < ceil(count / page_groups) (<= 32 pages).
                if kth_score <= 0.0 and next_ub <= 0.0:
                    remaining = ordered_non_guard[cursor:]
                    low_zero_pages = remaining[remaining < min_pages_for_budget]
                    if low_zero_pages.numel() > 0:
                        extra_groups = _expand_pages_to_groups(low_zero_pages, summary.page_groups, eligible_groups)
                        extra_scores = _score_candidate_groups_exact(index_query[row], compressed_keys, extra_groups)
                        cand_groups = torch.cat((cand_groups, extra_groups))
                        cand_scores = torch.cat((cand_scores, extra_scores))
                        expanded_non_guard_count += int(low_zero_pages.numel())
                    break
            next_end = min(cursor + int(expand_step), int(ordered_non_guard.numel()))
            extra_pages = ordered_non_guard[cursor:next_end]
            extra_groups = _expand_pages_to_groups(extra_pages, summary.page_groups, eligible_groups)
            extra_scores = _score_candidate_groups_exact(index_query[row], compressed_keys, extra_groups)
            cand_groups = torch.cat((cand_groups, extra_groups))
            cand_scores = torch.cat((cand_scores, extra_scores))
            expanded_non_guard_count += next_end - cursor
            cursor = next_end

        expanded_pages = int(guard_pages.numel()) + expanded_non_guard_count
        total_exp_pages += expanded_pages
        total_scored_groups += int(cand_groups.numel())
        max_exp_row = max(max_exp_row, expanded_pages)

        top_groups = _select_top_groups_stable(cand_groups, cand_scores, count)
        _write_selected_row(selected[row], top_groups, position, compress_ratio)

    stats = PhotonBvhStats(
        total_eligible_pages=total_elig_pages,
        total_expanded_pages=total_exp_pages,
        total_eligible_groups=total_elig_groups,
        total_scored_groups=total_scored_groups,
        max_pages_expanded_row=max_exp_row,
    )
    return selected, stats


def photon_bvh_select_fixed_budget(
    index_query: torch.Tensor,
    compressed_keys: torch.Tensor,
    summary: PhotonL2Summary,
    query_positions: torch.Tensor,
    sequence_length: int,
    *,
    compress_ratio: int = 4,
    budget: int = 2048,
    max_coarse_pages: int = 256,
    sink_pages: int = 16,
    local_pages: int = 32,
) -> tuple[torch.Tensor, PhotonBvhStats]:
    """Reference oracle for static-budget hierarchical QSA page selection.

    Always scores Prefix Sink, Local Sliding Window, and causal boundary pages at
    exact Level-1 resolution, then fills the remaining page budget up to
    ``max_coarse_pages`` (default 256 pages = 4,096 L1 groups = 8x oversampling of 512)
    by descending dual upper bound ``UB(q, P)``.

    Note: Wave 2 GPU integration implements this exact algorithm as a pure device-side
    paged Triton pipeline over ``compressed_block_table`` (zero host syncs) for CUDA Graph capture.
    """
    rows, _, head_dim = index_query.shape
    if compressed_keys.ndim != 2 or int(compressed_keys.shape[1]) != head_dim:
        raise ValueError("compressed_keys must have shape [groups, index_head_dim]")
    if tuple(query_positions.shape) != (rows,):
        raise ValueError("query_positions must have shape [rows]")
    if int(budget) % int(compress_ratio):
        raise ValueError("budget must be divisible by compress_ratio")
    if sink_pages < 0 or local_pages < 0:
        raise ValueError("sink_pages and local_pages must be non-negative")
    group_budget = int(budget) // int(compress_ratio)
    min_required_pages = (group_budget + summary.page_groups - 1) // summary.page_groups
    if max_coarse_pages < min_required_pages:
        raise ValueError(
            f"max_coarse_pages ({max_coarse_pages}) must be >= {min_required_pages} to cover budget={budget}"
        )
    max_guard_pages = int(sink_pages) + max(int(local_pages), 1)
    if max_guard_pages > int(max_coarse_pages):
        raise ValueError(
            f"sink_pages + max(local_pages, 1) ({max_guard_pages}) exceeds max_coarse_pages ({max_coarse_pages})"
        )

    width = int(budget) + int(compress_ratio) - 1
    device = index_query.device
    selected = torch.full((rows, width), -1, dtype=torch.int32, device=device)

    max_eligible_groups = min(int(sequence_length) // int(compress_ratio), int(compressed_keys.shape[0]))
    max_eligible_pages = (max_eligible_groups + summary.page_groups - 1) // summary.page_groups
    all_ub = launch_photon_l2_dual_ub(index_query, summary, eligible_pages=max_eligible_pages)

    total_elig_pages = 0
    total_exp_pages = 0
    total_elig_groups = 0
    total_scored_groups = 0
    max_exp_row = 0

    for row in range(rows):
        position = int(query_positions[row].item())
        eligible_groups = min((position + 1) // int(compress_ratio), max_eligible_groups)
        if eligible_groups <= 0:
            _write_selected_row(selected[row], torch.empty((0,), dtype=torch.int64, device=device), position, compress_ratio)
            continue

        eligible_pages, guard_mask = _build_guard_page_mask(
            eligible_groups, summary.page_groups, sink_pages, local_pages, device
        )
        total_elig_pages += eligible_pages
        total_elig_groups += eligible_groups
        count = min(group_budget, eligible_groups)

        if eligible_pages <= max_coarse_pages:
            chosen_pages = torch.arange(eligible_pages, dtype=torch.int64, device=device)
        else:
            guard_pages = torch.nonzero(guard_mask, as_tuple=False).reshape(-1)
            non_guard_pages = torch.nonzero(~guard_mask, as_tuple=False).reshape(-1)
            remaining_budget = max(0, int(max_coarse_pages) - int(guard_pages.numel()))
            if remaining_budget > 0 and non_guard_pages.numel() > 0:
                ng_ub = all_ub[row, :eligible_pages].index_select(0, non_guard_pages)
                k = min(remaining_budget, int(non_guard_pages.numel()))
                # Deterministic tie-breaking by ascending page_id for equal upper bounds.
                ng_order = torch.argsort(ng_ub, descending=True, stable=True)[:k]
                chosen_pages = torch.cat((guard_pages, non_guard_pages.index_select(0, ng_order)))
            else:
                chosen_pages = guard_pages[:max_coarse_pages]

        cand_groups = _expand_pages_to_groups(chosen_pages, summary.page_groups, eligible_groups)
        cand_scores = _score_candidate_groups_exact(index_query[row], compressed_keys, cand_groups)
        top_groups = _select_top_groups_stable(cand_groups, cand_scores, count)
        _write_selected_row(selected[row], top_groups, position, compress_ratio)

        exp_p = int(chosen_pages.numel())
        total_exp_pages += exp_p
        total_scored_groups += int(cand_groups.numel())
        max_exp_row = max(max_exp_row, exp_p)

    stats = PhotonBvhStats(
        total_eligible_pages=total_elig_pages,
        total_expanded_pages=total_exp_pages,
        total_eligible_groups=total_elig_groups,
        total_scored_groups=total_scored_groups,
        max_pages_expanded_row=max_exp_row,
    )
    return selected, stats


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _photon_l2_dual_ub_kernel(
        Q_ptr,          # [rows, HEADS, DIM] fp16/bf16/fp32
        KMin_ptr,       # [pages, DIM] bf16/fp32
        KMax_ptr,       # [pages, DIM] bf16/fp32
        KMean_ptr,      # [pages, DIM] bf16/fp32
        Radius_ptr,     # [pages] fp32
        MaxNorm_ptr,    # [pages] fp32
        Valid_ptr,      # [pages] int32
        Out_ptr,        # [rows, pages] fp32
        rows,
        pages,
        stride_qr, stride_qh,
        stride_kmin, stride_kmax, stride_kmean,
        stride_or,
        FP_SAFETY_REL: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Fused Triton kernel computing exact dual AABB ∩ Ball upper bound per page tile."""
        row = tl.program_id(0)
        p_tile = tl.program_id(1)
        if row >= rows:
            return
        p_offs = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < pages
        valid = tl.load(Valid_ptr + p_offs, mask=p_mask, other=0) > 0
        radius = tl.load(Radius_ptr + p_offs, mask=p_mask, other=0.0)
        max_norm = tl.load(MaxNorm_ptr + p_offs, mask=p_mask, other=0.0)

        d_offs = tl.arange(0, DIM)
        k_mask = p_mask[:, None]
        k_min = tl.load(KMin_ptr + p_offs[:, None] * stride_kmin + d_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)
        k_max = tl.load(KMax_ptr + p_offs[:, None] * stride_kmax + d_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)
        k_mean = tl.load(KMean_ptr + p_offs[:, None] * stride_kmean + d_offs[None, :], mask=k_mask, other=0.0).to(tl.float32)

        ub_sum = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for h in tl.static_range(0, HEADS):
            q_h = tl.load(Q_ptr + row * stride_qr + h * stride_qh + d_offs).to(tl.float32)
            q_norm = tl.sqrt(tl.sum(q_h * q_h, axis=0))
            box_term = tl.maximum(q_h[None, :] * k_min, q_h[None, :] * k_max)
            ub_box = tl.sum(box_term, axis=1)
            ub_ball = tl.sum(q_h[None, :] * k_mean, axis=1) + q_norm * radius
            margin = FP_SAFETY_REL * (q_norm * max_norm + 1.0)
            u_h = tl.minimum(ub_box, ub_ball) + margin
            ub_sum += tl.maximum(u_h, 0.0)

        inv_sqrt_d = 1.0 / tl.sqrt(float(DIM))
        out = tl.where(valid, ub_sum * inv_sqrt_d, -float("inf"))
        tl.store(Out_ptr + row * stride_or + p_offs, out, mask=p_mask)

    def launch_photon_l2_dual_ub(
        index_query: torch.Tensor,
        summary: PhotonL2Summary,
        *,
        eligible_pages: int | None = None,
        fp_safety_rel: float = 1e-5,
    ) -> torch.Tensor:
        """GPU Triton launcher for ``score_photon_l2_upper_bound`` (IEEE FP32 fallback on CPU/non-pow2)."""
        if index_query.ndim != 3:
            raise ValueError("index_query must have shape [rows, heads, head_dim]")
        rows, heads, dim = int(index_query.shape[0]), int(index_query.shape[1]), int(index_query.shape[2])
        if dim != summary.head_dim:
            raise ValueError(f"index_query head_dim {dim} != summary head_dim {summary.head_dim}")
        dev = index_query.device
        for name, t in (
            ("k_min", summary.k_min),
            ("k_max", summary.k_max),
            ("k_mean", summary.k_mean),
            ("radius", summary.radius),
            ("max_norm", summary.max_norm),
            ("valid_groups", summary.valid_groups),
        ):
            if t.device != dev:
                raise ValueError(f"device mismatch: index_query on {dev} != summary.{name} on {t.device}")

        is_pow2_dim = dim > 0 and (dim & (dim - 1)) == 0
        if not index_query.is_cuda or not is_pow2_dim:
            return score_photon_l2_upper_bound(
                index_query, summary, eligible_pages=eligible_pages, fp_safety_rel=fp_safety_rel
            )

        q = index_query if index_query.stride(2) == 1 else index_query.contiguous()
        k_min = summary.k_min if summary.k_min.stride(1) == 1 else summary.k_min.contiguous()
        k_max = summary.k_max if summary.k_max.stride(1) == 1 else summary.k_max.contiguous()
        k_mean = summary.k_mean if summary.k_mean.stride(1) == 1 else summary.k_mean.contiguous()
        radius = summary.radius.contiguous()
        max_norm = summary.max_norm.contiguous()
        valid_groups = summary.valid_groups.contiguous()

        pages = summary.num_pages if eligible_pages is None else min(int(eligible_pages), summary.num_pages)
        out = torch.empty((rows, pages), dtype=torch.float32, device=dev)
        if rows == 0 or pages == 0:
            return out
        block_p = 32
        grid = (rows, (pages + block_p - 1) // block_p)
        _photon_l2_dual_ub_kernel[grid](
            q,
            k_min,
            k_max,
            k_mean,
            radius,
            max_norm,
            valid_groups,
            out,
            rows,
            pages,
            q.stride(0),
            q.stride(1),
            k_min.stride(0),
            k_max.stride(0),
            k_mean.stride(0),
            out.stride(0),
            FP_SAFETY_REL=float(fp_safety_rel),
            HEADS=heads,
            DIM=dim,
            BLOCK_P=block_p,
        )
        return out

except ImportError:  # pragma: no cover - CPU-only builds without triton
    launch_photon_l2_dual_ub = score_photon_l2_upper_bound


__all__ = [
    "PHOTON_BVH_SUMMARY_BYTES_PER_PAGE_BF16",
    "PHOTON_BVH_SUMMARY_BYTES_PER_PAGE_INT8",
    "PHOTON_L2_PAGE_GROUPS",
    "PhotonBvhStats",
    "PhotonL2Summary",
    "build_photon_l2_summary",
    "launch_photon_l2_dual_ub",
    "photon_bvh_select_exact",
    "photon_bvh_select_fixed_budget",
    "score_photon_l2_upper_bound",
    "update_photon_l2_page",
]
