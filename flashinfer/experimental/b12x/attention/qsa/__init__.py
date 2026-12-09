"""Prepared grouped-selector sparse GQA for Qwen3.8-Flash-Next."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="qsa",
    group="attention",
    api_style="prepared",
    entry_points=(
        "CacheRequirements",
        "Caps",
        "DraftSelectionPlan",
        "DraftSelectionReuse",
        "DraftSelectionState",
        "Plan",
        "Binding",
        "LocalSelection",
        "QsaConfig",
        "QsaQuery",
        "STABLE_TOPK_BLOCK",
        "cache_requirements",
        "compile_score_representatives",
        "compile_sparse_paged_gqa",
        "compile_stable_selection",
        "draft_selection_plan",
        "invocation_from_descriptors",
        "invocation_from_tensors",
        "launch_prepare_index_query",
        "launch_score_representatives",
        "launch_score_representatives_tiled",
        "launch_sparse_paged_gqa",
        "launch_stabilize_topk",
        "launch_stable_selection",
        "launch_stage_topk_carry",
        "launch_topk_groups",
        "plan",
        "bind",
        "prepare_index_query_kernel",
        "run",
        "run_sharded_attention",
        "select",
        "split_row_limit",
        "attend",
        "attend_reuse",
        "is_supported",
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
    ),
    dtypes=("bf16",),
    recipes=("grouped_selector_sparse_gqa",),
    requires=("triton",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="3a437ab5168060e4d625f05e1625c04089f1ba37",
        paths=(
            "b12x/attention/dsa_indexer/",
            "b12x/attention/paged/",
            "b12x/attention/sparse_mla/",
        ),
    ),
    test_path="tests/experimental/b12x/attention/test_qsa_contract.py",
    since="1.3.0",
    notes=(
        "QSA declarations require PreparationSession materialization before "
        "binding; all cache and selector mutation remains explicit.",
    ),
)

if TYPE_CHECKING:
    from .api import (
        Binding,
        CacheRequirements,
        Caps,
        DraftSelectionPlan,
        DraftSelectionReuse,
        DraftSelectionState,
        Plan,
        QsaConfig,
        QsaQuery,
        bind,
        cache_requirements,
        draft_selection_plan,
        invocation_from_descriptors,
        invocation_from_tensors,
        LocalSelection,
        attend,
        attend_reuse,
        is_supported,
        plan,
        run,
        select,
    )

install_lazy_api(globals(), META)
