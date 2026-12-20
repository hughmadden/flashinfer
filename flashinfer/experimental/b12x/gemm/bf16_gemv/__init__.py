"""Prepared CuTe small-N BF16 GEMV for exact decode-sized projections.

Declare an exact source/weight specialization with ``query_from_call`` and
``plan``, prepare it through ``PreparationSession``, then pass the returned
``Plan`` to ``mm``.  Unsupported dtype, layout, alignment, K, or
M inputs fail during declaration admission; this component has no runtime
fallback or standalone precompile path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="bf16_gemv",
    group="gemm",
    api_style="prepared",
    entry_points=(
        "Plan",
        "GemvQuery",
        "GemvConfig",
        "plan",
        "bind",
        "query_from_call",
        "mm",
        "bf16_gemv_masked",
        "tc_cta_mask_tiles",
        "is_supported",
        "is_disabled",
        "SMALL_M_MAX",
        "SMALL_N_GEMV_MAX_OUT",
        "SMALL_N_GEMV_MIN_IN",
        "VocabSummaryBuffers",
        "VocabSummaryResult",
        "vocab_summary_tile_n",
        "vocab_summary_num_tiles",
        "allocate_vocab_summary_outputs",
        "bf16_gemv_vocab_summary_stage1",
        "reduce_vocab_tile_summaries",
        "bf16_gemv_vocab_summary",
        "DUAL_TC_SUPPORTS_FP32_OUT_A",
        "compile_dual_tc_projection",
        "dual_tc_flags_numel",
        "dual_tc_scratch_numel",
        "dual_tc_split_k",
        "bf16_dual_gemv_out",
    ),
    dtypes=("bf16",),
    provenance=Provenance(
        repo="https://github.com/phaelon74/b12x",
        commit="9c78d553",
        paths=(
            "b12x/gemm/bf16_gemv.py",
            "b12x/gemm/bf16_gemv_op.py",
            "b12x/integration/vllm_plugin.py",
        ),
    ),
    test_path="tests/experimental/b12x/gemm/test_bf16_gemv.py",
    since="1.0.1",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        Plan,
        SMALL_M_MAX,
        GemvConfig,
        GemvQuery,
        SMALL_N_GEMV_MAX_OUT,
        SMALL_N_GEMV_MIN_IN,
        bind,
        bf16_gemv_masked,
        is_disabled,
        is_supported,
        mm,
        plan,
        query_from_call,
        tc_cta_mask_tiles,
        VocabSummaryBuffers,
        VocabSummaryResult,
        allocate_vocab_summary_outputs,
        bf16_gemv_vocab_summary,
        bf16_gemv_vocab_summary_stage1,
        reduce_vocab_tile_summaries,
        vocab_summary_num_tiles,
        vocab_summary_tile_n,
    )

install_lazy_api(globals(), META)
