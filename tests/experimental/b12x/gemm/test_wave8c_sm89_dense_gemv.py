"""CPU unit & contract tests for Wave 8C SM89 Dense MXFP8, WO Projection & Router BF16 GEMV."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DeviceIdentity, FrozenMapping

SM89 = DeviceIdentity("nvidia", (8, 9), 114, "RTX 4090 D 48GB")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


# ---------------------------------------------------------------------------
# 1. wo_projection persistent split-K flags & zero-memset execution (d3062e24a)
# ---------------------------------------------------------------------------


def test_wo_a16_splitk_flags_persistent_and_zero_memset():
    from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps
    from b12x.gemm.wo_projection._preparation import _PreparedWO, plan as wo_plan
    from b12x.gemm.wo_projection._tc_gemv import (
        wo_a16_tc_gemv_flags_bytes,
        wo_a16_tc_gemv_scratch_bytes,
        wo_a16_tc_gemv_splitk_bytes,
        wo_a16_tc_gemv_tmp_bytes,
    )
    from b12x.gemm.wo_projection._tuning import TUNING as WO_TUNING, WoProjectionConfig

    assert WO_TUNING.candidate_contract_version >= 10

    caps = WOProjectionScratchCaps(
        device="cpu",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    assert wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, split_k=2) == (
        wo_a16_tc_gemv_tmp_bytes(8, 2, 1024)
        + wo_a16_tc_gemv_splitk_bytes(8, 2, 1024, 2)
    )
    assert wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=2) == 128 * 4
    assert wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=1) == 0

    declaration = wo_plan(
        caps,
        invocation=dict(
            operation="inv_rope",
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            positions_dtype="int64",
            cos_sin_dtype="float32",
        ),
    )
    for dev_id in (SM89, SM120):
        dev = SimpleNamespace(ordinal=0, identity=dev_id)
        cfg_sk2 = WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=2,
            wo_a_warps=4,
            wo_b_warps=4,
        )
        mem_sk2 = declaration._memory_requirements(cfg_sk2, dev)
        assert len(mem_sk2.persistent) == 1
        assert mem_sk2.persistent[0].key == (
            "wo_projection.a16_woa_flags",
            0,
            2,
            1024,
            4096,
            2,
        )
        assert mem_sk2.persistent[0].required_nbytes == 512
        assert mem_sk2.persistent[0].resident_nbytes == 0

        mem_sk1 = declaration._memory_requirements(replace(cfg_sk2, wo_a_split_k=1), dev)
        assert mem_sk1.persistent == ()

    class _GuardFlags:
        def zero_(self):
            raise AssertionError("persistent split-K flags must not be memset per launch")

    guard_flags = _GuardFlags()
    captured = {}

    prepared = _PreparedWO(
        _scratch_state=None,
        query=declaration.query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=lambda *args: captured.__setitem__("wo_a", args),
        a16_wo_b=lambda *args: captured.__setitem__("wo_b", args),
        a16_woa_flags=guard_flags,
        a16_split_k=2,
    )
    binding = SimpleNamespace(
        o="o",
        source_tgd="src",
        positions="pos",
        cos_sin_cache="cs",
        weights=SimpleNamespace(
            wo_a=SimpleNamespace(values="wa", scale_mma="sa"),
            wo_b=SimpleNamespace(values="wb", scale_mma="sb"),
        ),
        tmp="tmp",
        x_q="splitk_scratch",
        tmp_q=None,
        output=torch.empty((8, 5120, 1), dtype=torch.bfloat16),
        return_3d=False,
    )
    prepared.run_inv_rope(binding)
    assert captured["wo_a"][7] is guard_flags
    prepared.run(binding)
    assert captured["wo_a"][7] is guard_flags


# ---------------------------------------------------------------------------
# 2. MXFP8MultiRowTCGemv active_k (K=576/160/288) & SM89 114-SM tuning
# ---------------------------------------------------------------------------


def test_mxfp8_tc_gemv_active_k_and_dequant_contracts():
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        MXFP8MultiRowTCGemvKernel,
        effective_mxfp8_tc_gemv_warps,
        mxfp8_tc_gemv_active_k,
    )
    from b12x.gemm.blockscaled._preparation import _workspace_bytes
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING as BLOCKSCALED_TUNING,
        mxfp8_a16_dequant,
        mxfp8_a16_tc_gemv_splits,
        mxfp8_sm89_a16_dequant,
    )

    assert BLOCKSCALED_TUNING.candidate_contract_version >= 64

    # Active-K alignment trims dead padded 64-wide tail chunks while preserving stride.
    assert mxfp8_tc_gemv_active_k(576, 640) == 576
    assert mxfp8_tc_gemv_active_k(576, 576) == 576
    assert mxfp8_tc_gemv_active_k(160, 256) == 192
    assert mxfp8_tc_gemv_active_k(288, 384) == 320
    assert mxfp8_tc_gemv_active_k(5120, 5120) == 5120

    # K=576 -> 9 active 64-wide chunks -> 3 balanced warps (not 2 warps on 10 padded chunks!).
    assert effective_mxfp8_tc_gemv_warps(576, 1, 4) == 3
    assert effective_mxfp8_tc_gemv_warps(576, 3, 4) == 3
    assert effective_mxfp8_tc_gemv_warps(192, 1, 4) == 3

    kern = MXFP8MultiRowTCGemvKernel(
        n=5120,
        in_features=576,
        padded_k=640,
        max_m_tiles=1,
        split_k=1,
        warps=4,
    )
    assert kern.k == 640
    assert kern.active_k == 576
    assert kern.chunks_per_split == 9
    assert kern.warps == 3
    assert kern.chunks_per_warp == 3

    # Dequant supports 32-aligned logical K and sizes workspace to logical in_features.
    q_deq = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=128,
        in_features=576,
        padded_in_features=640,
        out_features=5120,
        output_mode="provided",
        workspace_form="provided",
    )
    cfg_deq = BlockscaledConfig(
        mode="a16", a16_backend="auto", tile_n=128, tile_k=128, split_k=1
    )
    assert mxfp8_a16_dequant(q_deq, cfg_deq)
    assert mxfp8_sm89_a16_dequant(q_deq, cfg_deq, SM89)
    assert _workspace_bytes(q_deq, cfg_deq, SM89) == 5120 * 576 * 2
    assert _workspace_bytes(q_deq, cfg_deq, SM120) == 5120 * 576 * 2

    # Small-N K=576 exposes split_k=3 cleanly (9 chunks / 3 = 3).
    q_small_n = replace(q_deq, num_tokens=8, out_features=512)
    assert 3 in mxfp8_a16_tc_gemv_splits(q_small_n)
    cfg_sk3 = BlockscaledConfig(
        mode="a16",
        a16_backend="tc_gemv",
        tile_n=16,
        tile_k=64,
        split_k=3,
        mma_warps=4,
    )
    BLOCKSCALED_TUNING.validate_config(q_small_n, cfg_sk3, SM120)
    BLOCKSCALED_TUNING.validate_config(q_small_n, cfg_sk3, SM89)


@pytest.mark.parametrize(
    "out_features,in_features,padded_k",
    [
        (1792, 5120, 5120),  # qkv_a (112 N-blocks)
        (2112, 5120, 5120),  # qkv_a_full (132 N-blocks)
        (3072, 5120, 5120),  # kv_b (192 N-blocks)
        (5120, 576, 640),    # shared_down padded K=640 (320 N-blocks, active_k=576)
        (5120, 576, 576),    # shared_down unpadded K=576
        (576, 5120, 5120),   # shared_gu (36 N-blocks)
        (5120, 1024, 1024),  # wo_b / o_proj (320 N-blocks)
        (4096, 1024, 1024),  # wide 256 N-blocks
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 3, 5, 8, 16])
def test_mxfp8_tc_gemv_sm89_all_ds41_shapes_default_in_choices(
    out_features: int, in_features: int, padded_k: int, num_tokens: int
):
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledQuery,
        TUNING as BLOCKSCALED_TUNING,
    )

    q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=num_tokens,
        in_features=in_features,
        padded_in_features=padded_k,
        out_features=out_features,
        output_mode="provided",
        workspace_form="provided",
        autotune_effort="default",
    )
    default = BLOCKSCALED_TUNING.default_config(q, SM89)
    BLOCKSCALED_TUNING.validate_config(q, default, SM89)
    selected = {cfg for _, cfg in BLOCKSCALED_TUNING.choices(q, SM89)}
    assert default in selected, f"default {default} missing from SM89 choices for {(out_features, in_features, padded_k, num_tokens)}"
    assert default.mode == "a16"
    assert default.a16_backend == "tc_gemv"

    # Specific Wave 8C SM89 114-SM shape invariants:
    tc_choices = [c for c in selected if c.mode == "a16" and c.a16_backend == "tc_gemv"]
    splits = {c.split_k for c in tc_choices}
    if out_features == 1792 and in_features == 5120:
        # 112 N-blocks fills 98.2% of 114 SMs in 1 wave: allow sk=1 and sk=2, prune 448-CTA sk=4!
        assert 1 in splits
        assert 2 in splits
        assert 4 not in splits
    elif out_features == 576 and in_features == 5120:
        # 36 N-blocks: race sk=4 (144 CTAs), sk=5 (180 CTAs), sk=8 (288 CTAs)
        assert {4, 5, 8}.issubset(splits)
    elif out_features == 5120 and in_features == 576:
        # 320 N-blocks, 9 active chunks: single-pass sk=1 only, no split-K overhead
        assert splits == {1}


# ---------------------------------------------------------------------------
# 3. Router bf16_gemv SM89 tc_n8 (BN=8) & 114-SM split-K tuning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_features", [384, 512])
@pytest.mark.parametrize("num_tokens", [1, 3, 5, 8, 16])
def test_bf16_gemv_sm89_router_tc_n8_and_splitk_pruning(
    out_features: int, num_tokens: int
):
    from b12x.gemm.bf16_gemv._tensor_core import (
        tc_splitk_flags_bytes,
        tc_splitk_scratch_bytes,
    )
    from b12x.gemm.bf16_gemv._tuning import (
        GemvQuery,
        TUNING as BF16_TUNING,
    )

    assert BF16_TUNING.candidate_contract_version >= 22

    # Buffer sizing for BN=8 (16x8 = 128 floats/split/block) vs BN=16 (8x16 = 128 floats/split/block).
    assert tc_splitk_flags_bytes(384, 2, tile_n=8) == 48 * 4
    assert tc_splitk_flags_bytes(384, 4, tile_n=16) == 24 * 4
    assert tc_splitk_scratch_bytes(8, 384, 2, tile_n=8) == 48 * 2 * 1 * 128 * 4
    assert tc_splitk_scratch_bytes(8, 384, 4, tile_n=16) == 24 * 4 * 1 * 128 * 4

    q = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=num_tokens,
        in_features=5120,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        autotune_effort="default",
    )
    default = BF16_TUNING.default_config(q, SM89)
    BF16_TUNING.validate_config(q, default, SM89)
    selected = {cfg for _, cfg in BF16_TUNING.choices(q, SM89)}
    assert default in selected

    # Wave 7 degenerate 16-way split-K (384 / 512 CTAs = 3.4-4.5 waves!) MUST be pruned.
    tc_sks = {c.split_k for c in selected if c.backend == "tc"}
    tc_n8_sks = {c.split_k for c in selected if c.backend == "tc_n8"}
    assert 16 not in tc_sks
    assert 16 not in tc_n8_sks
    # Clean ~1-2 wave candidates must be present on SM89!
    assert len(tc_n8_sks) > 0
    assert 4 in tc_sks or 5 in tc_sks
    if out_features == 384:
        assert {2, 4, 5}.intersection(tc_n8_sks)
        assert {4, 5, 8}.issubset(tc_sks)
    if num_tokens >= 5:
        assert default.backend == "tc_n8"
        assert default.split_k in (2, 4)


def test_bf16_gemv_sm120_d3062e24a_small_n_contracts():
    from b12x.gemm.bf16_gemv._tuning import (
        GemvQuery,
        TUNING as BF16_TUNING,
    )

    # N=384, K=5120 on 188-SM SM120 defaults to split-K tc (d3062e24a).
    q_router = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=5120,
        out_features=384,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        autotune_effort="default",
    )
    default = BF16_TUNING.default_config(q_router, SM120)
    assert default.backend == "tc"
    assert default.split_k > 1
    assert default in {cfg for _, cfg in BF16_TUNING.choices(q_router, SM120)}

    # Tiny-N N=32 (`index_weight`) allows min_ctas=16 cleanly on SM120 & SM89.
    q_tiny = replace(q_router, out_features=32)
    for dev in (SM120, SM89):
        sel = {cfg for _, cfg in BF16_TUNING.choices(q_tiny, dev)}
        assert BF16_TUNING.default_config(q_tiny, dev) in sel
        assert any(c.backend in ("tc", "tc_n8") and c.split_k >= 8 for c in sel)


# ---------------------------------------------------------------------------
# 4. 62fd2f293 contracts: swiglu_quantize_rows export, k_alignment=64, SM89 epilogues
# ---------------------------------------------------------------------------


def test_quantization_mxfp8_k_alignment_64_and_swiglu_export():
    from b12x.quantization import mxfp8

    assert hasattr(mxfp8, "swiglu_quantize_rows")
    assert callable(mxfp8.swiglu_quantize_rows)

    v64, sr64, sm64 = mxfp8.dense_rows_storage_shapes(128, 576, k_alignment=64)
    assert v64 == (128, 576)
    assert sr64 == (1, 128, 18)
    assert sm64 == (1, 1, 5, 32, 4, 4)

    with pytest.raises(ValueError, match="divisible by 128"):
        mxfp8.dense_rows_storage_shapes(128, 576, k_alignment=128)
    with pytest.raises(ValueError, match="k_alignment"):
        mxfp8.dense_rows_storage_shapes(128, 576, k_alignment=32)


def test_gemm_tuning_evict_first_false_and_k64_sm89():
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as GEMM_TUNING

    assert GEMM_TUNING.candidate_contract_version >= 38

    # ready_small_mxfp8 never uses evict_first=True (d3062e24a).
    q_small = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=8,
        in_features=5120,
        out_features=1792,
        output_mode="provided",
        rhs_prefetch_ready=True,
        autotune_effort="audit",
    )
    for dev in (SM120, SM89):
        for _, cfg in GEMM_TUNING.choices(q_small, dev):
            assert cfg.evict_first is False

    # Unpadded K=576 (k % 64 == 0, k % 128 != 0) is valid and selects tile_k=64 on SM89 & SM120.
    q_k576 = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=512,
        in_features=576,
        out_features=5120,
        output_mode="provided",
        autotune_effort="default",
    )
    for dev in (SM120, SM89):
        GEMM_TUNING.validate_query(q_k576, dev)
        default = GEMM_TUNING.default_config(q_k576, dev)
        assert default.tile_k == 64
        GEMM_TUNING.validate_config(q_k576, default, dev)
        assert default in {cfg for _, cfg in GEMM_TUNING.choices(q_k576, dev)}


def test_sm89_dense_gemm_and_gemv_epilogue_and_k576_contracts():
    import cutlass

    from b12x._lib.sm89_fp8 import (
        Sm89Block32Gemm,
        Sm89Block32Gemv,
        Sm89RowSplitLaunch,
        _select_sm89_launch,
    )

    # K=576 + residual on Sm89Block32Gemm (prefill) and Sm89Block32Gemv (decode).
    g_k576 = Sm89Block32Gemm(5120, 576, tile_mn=(64, 128), stages=2, warp_layout=(2, 4), has_residual=True)
    assert g_k576.k_odd_64 is True
    assert g_k576.k_blocks == 5
    assert g_k576.vec_epilogue is True
    assert "epilogue_ext" in g_k576.key()

    v_k576 = Sm89Block32Gemv(5120, 576, max_rows=16, warps=8, col_groups=1, has_residual=True)
    assert v_k576.k_odd_64 is True
    assert v_k576.blocks == 5
    assert "epilogue_ext" in v_k576.key()

    # Tail-64 Q-RoPE on both GEMM and GEMV.
    g_rope = Sm89Block32Gemm(
        8192, 1280, tile_mn=(64, 128), stages=2, warp_layout=(2, 4),
        rope_head_dim=512, rope_dim=64, rope_split=True, rope_inverse=False,
    )
    v_rope = Sm89Block32Gemv(
        8192, 1280, max_rows=16, warps=8, col_groups=1,
        rope_head_dim=512, rope_dim=64, rope_split=True, rope_inverse=False,
    )
    assert g_rope.key() != Sm89Block32Gemm(8192, 1280, tile_mn=(64, 128), stages=2, warp_layout=(2, 4)).key()
    assert v_rope.key() != Sm89Block32Gemv(8192, 1280, max_rows=16, warps=8, col_groups=1).key()

    # quantize_c on both GEMM (M>32) and GEMV (M<=32, col_groups=4 -> cols=32).
    launch_wo = _select_sm89_launch(
        n=256, k=512, l=2, c_dtype=cutlass.BFloat16, mma_tiler_mn=(16, 64),
        split_k_slices=1, sm_count=114, alpha_is_one=True, plain_fp8=False,
        use_f16_mma=False, quantize_c=True,
    )
    assert isinstance(launch_wo, Sm89RowSplitLaunch)
    assert isinstance(launch_wo.parts[0][1], Sm89Block32Gemv)
    assert launch_wo.parts[0][1].quantize_c is True
    assert launch_wo.parts[0][1].cols == 32
    assert isinstance(launch_wo.parts[1][1], Sm89Block32Gemm)
    assert launch_wo.parts[1][1].quantize_c is True

    # Invalid combinations rejected eagerly.
    with pytest.raises(ValueError, match="cannot combine"):
        Sm89Block32Gemm(256, 512, groups=2, tile_mn=(64, 64), warp_layout=(2, 2), quantize_c=True, has_residual=True)
    with pytest.raises(ValueError, match="rope_dim=64"):
        Sm89Block32Gemm(8192, 1280, tile_mn=(64, 128), warp_layout=(2, 4), rope_head_dim=512, rope_dim=32)
