"""CPU and SM120 GPU verification for the Cooperative-SM & Green-Context contract."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils.device import (
    effective_cooperative_sms,
    get_active_sm_count,
    get_num_sm,
    record_min_compute_sms,
    track_capture_min_compute_sms,
)
from b12x.attention._shared.mla.bitmask_verify import plan_bitmask_union_splits
from b12x.comm.pcie._launch_geometry import validate_cluster_residency
from b12x.moe._shared.kernels.micro.kernel import MoEMicroKernelBackend
from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
    _w4a16_fused_persistent_grid_x,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellis3CompileResult,
    MixedTrellisCompileResult,
)
from b12x.moe.ep_moe._impl import EPMoEScratchCaps, _materialize_layout
from b12x.moe.ep_moe._tuning import EpMoeQuery
from b12x.moe.fused_moe import _impl as fused_impl
from b12x.moe.fused_moe import _preparation as fused_prep


def _require_sm120() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")


def test_effective_cooperative_sms_validation_and_bounds() -> None:
    assert effective_cooperative_sms(None, 0, available_sms=188) == 188
    assert effective_cooperative_sms(None, 4, available_sms=188) == 184
    assert effective_cooperative_sms(None, 187, available_sms=188) == 1
    assert effective_cooperative_sms(torch.device("cpu"), 0) == 1

    for bad in (-1, True, False, 1.5, "4"):
        with pytest.raises(ValueError, match="reserve_sms"):
            effective_cooperative_sms(None, bad, available_sms=188)  # type: ignore[arg-type]

    for oversized in (188, 189):
        with pytest.raises(ValueError, match="reserve_sms"):
            effective_cooperative_sms(None, oversized, available_sms=188)


def test_capture_min_compute_sms_tracker_isolates_and_tracks_max() -> None:
    # Recording outside a tracker is a safe no-op.
    record_min_compute_sms(64)
    with track_capture_min_compute_sms() as outer:
        assert outer["min_compute_sms"] == 0
        record_min_compute_sms(32)
        record_min_compute_sms(16)
        assert outer["min_compute_sms"] == 32
        with track_capture_min_compute_sms() as inner:
            assert inner["min_compute_sms"] == 0
            record_min_compute_sms(96)
            assert inner["min_compute_sms"] == 96
        assert outer["min_compute_sms"] == 96
        record_min_compute_sms(48)
        assert outer["min_compute_sms"] == 96


def test_micro_kernel_omits_m1_fc2_onepass_and_is_unconditionally_grid_stride() -> None:
    kernel = MoEMicroKernelBackend(
        sf_vec_size=16,
        mma_tiler_mn=(64, 128),
        output_tile_count_n=1,
        single_token=True,
    )
    # topk=8, n=1024 -> fc1_tasks > 188 so grid_x fills 188, while fc2_tasks = 5120 // 32 = 160 <= 188.
    kernel.configure(1, 5120, 1024, 8, 16, max_active_ctas=188)
    assert not hasattr(kernel, "m1_fc2_onepass")
    assert kernel.grid_x == 188

    kernel_reserved = MoEMicroKernelBackend(
        sf_vec_size=16,
        mma_tiler_mn=(64, 128),
        output_tile_count_n=1,
        single_token=True,
    )
    kernel_reserved.configure(1, 5120, 1024, 8, 16, max_active_ctas=140)
    assert kernel_reserved.grid_x == 140


def test_w4a16_persistent_grid_and_ep_moe_honor_reserve_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fused_full = SimpleNamespace(
        reserve_sms=0,
        blocks_per_sm=2,
        weight_layout="packed",
        moe_block_size=16,
    )
    fused_reserved = SimpleNamespace(
        reserve_sms=8,
        blocks_per_sm=2,
        weight_layout="packed",
        moe_block_size=16,
    )
    fused_oversized = SimpleNamespace(
        reserve_sms=188,
        blocks_per_sm=2,
        weight_layout="packed",
        moe_block_size=16,
    )
    assert (
        _w4a16_fused_persistent_grid_x(
            fused=fused_full,
            m=64,
            topk=2,
            intermediate_size=128,
            activation="silu",
            direct_topk_routes=False,
            sms=188,
        )
        == 376
    )
    assert (
        _w4a16_fused_persistent_grid_x(
            fused=fused_reserved,
            m=64,
            topk=2,
            intermediate_size=128,
            activation="silu",
            direct_topk_routes=False,
            sms=188,
        )
        == 360
    )
    with pytest.raises(ValueError, match="reserve_sms"):
        _w4a16_fused_persistent_grid_x(
            fused=fused_oversized,
            m=64,
            topk=2,
            intermediate_size=128,
            activation="silu",
            direct_topk_routes=False,
            sms=188,
        )

    import b12x.moe.ep_moe._impl as ep_impl

    monkeypatch.setattr(ep_impl, "get_active_sm_count", lambda _dev: 120)
    weight_plan = fused_impl.plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
        w13_layout="w13",
    )
    layout_full = _materialize_layout(
        EPMoEScratchCaps(
            max_tokens=16,
            num_topk=2,
            global_num_experts=8,
            device="cpu",
            weight_plan=weight_plan,
            reserve_sms=0,
        )
    )
    layout_reserved = _materialize_layout(
        EPMoEScratchCaps(
            max_tokens=16,
            num_topk=2,
            global_num_experts=8,
            device="cpu",
            weight_plan=weight_plan,
            reserve_sms=20,
        )
    )
    assert layout_full is not None and layout_reserved is not None
    with pytest.raises(ValueError, match="reserve_sms"):
        EPMoEScratchCaps(
            max_tokens=16,
            num_topk=2,
            global_num_experts=8,
            device="cpu",
            weight_plan=weight_plan,
            reserve_sms=-1,
        )
    assert (
        EpMoeQuery(
            max_tokens=16,
            num_tokens=16,
            top_k=2,
            num_experts=8,
            local_num_experts=4,
            hidden_size=128,
            intermediate_size=128,
            activation="silu",
            apply_router_weight_on_input=False,
            swiglu_limit=None,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            route_ids_dtype="int32",
            fast_math=False,
            reserve_sms=4,
        ).reserve_sms
        == 4
    )


def test_prewarm_w4a16_and_mixed_trellis_forward_reserve_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_reserve: list[int] = []

    def fake_compile_w4a16(**kwargs):
        seen_reserve.append(kwargs["reserve_sms"])
        return SimpleNamespace(compiled=object())

    import b12x.moe._shared.kernels.w4a16.kernel.buffers as w4a16_buffers
    import b12x.moe._shared.kernels.w4a16.kernel.execution as w4a16_exec
    import b12x.moe._shared.kernels.w4a16.kernel.fused_launch as fused_launch
    import b12x.moe._shared.kernels.w4a16.kernel.sum_launch as sum_launch

    monkeypatch.setattr(fused_launch, "compile_w4a16_fused_moe", fake_compile_w4a16)
    monkeypatch.setattr(sum_launch, "compile_w4a16_topk_sum", lambda **_kw: object())
    monkeypatch.setattr(w4a16_buffers, "_rot_scales_dummy", lambda _dev: None)
    monkeypatch.setattr(
        w4a16_exec, "pack_topk_routes_by_expert", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(fused_impl, "get_active_sm_count", lambda _dev: 188)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: pytest.MonkeyPatch.context())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(
            multi_processor_count=188,
            shared_memory_per_block_optin=99 * 1024,
        ),
    )
    workspace = SimpleNamespace(
        device=torch.device("cuda", 0),
        k=128,
        n=128,
        weight_E=4,
        route_E=4,
        num_topk=2,
        activation="silu",
        dtype=torch.bfloat16,
        route_block_size_m=8,
        w4a16_fast_math=False,
        w4a16_tile_config=None,
        w4a16_pipeline_stages=None,
        w4a16_fc1_pipeline_stages=None,
        w4a16_skip_empty_m_blocks=False,
        w4a16_small_m_occupancy=False,
        csf_inline_scales=False,
        w4a16_route_mode="auto",
        w4a16_packed_schedule="fused",
        full_rotation=False,
        trellis_bits=0,
        trellis_codebook=None,
        trellis_tile_config=None,
        intermediate_hadamard=False,
        trellis_pair_kinds=None,
        planned_fused_launches={},
        planned_topk_sum_launches={},
        planned_mapped_direct_launches={},
        planned_direct_topk_launches={},
        planned_tc_decode_launches={},
        planned_route_pack_capacities=set(),
    )
    fused_impl._prewarm_w4a16_planned_launches(
        workspace,
        token_counts=(2,),
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        reserve_sms=6,
    )
    assert len(seen_reserve) >= 4 and all(v == 6 for v in seen_reserve)

    # Verify MixedTrellisCompileResult / MixedTrellis3CompileResult expose reserve_sms with default 0.
    from dataclasses import fields

    fields_2 = {f.name: f for f in fields(MixedTrellisCompileResult)}
    fields_3 = {f.name: f for f in fields(MixedTrellis3CompileResult)}
    assert "reserve_sms" in fields_2 and fields_2["reserve_sms"].default == 0
    assert "reserve_sms" in fields_3 and fields_3["reserve_sms"].default == 0


def test_bitmask_union_splits_respects_active_sm_budget() -> None:
    # Under auto, exceeding sm_count falls back from DSMEM to workspace.
    splits_auto, use_dsmem_auto = plan_bitmask_union_splits(
        batch_size=1,
        num_heads=1,
        verify_width=1,
        has_indexed=True,
        sm_count=4,
        split_mode="auto",
        forced_num_splits=8,
        has_workspace=True,
    )
    assert use_dsmem_auto is False
    assert splits_auto == 8

    # Under explicit dsmem, exceeding sm_count fails closed.
    with pytest.raises(ValueError, match="SM count"):
        plan_bitmask_union_splits(
            batch_size=1,
            num_heads=1,
            verify_width=1,
            has_indexed=True,
            sm_count=4,
            split_mode="dsmem",
            forced_num_splits=8,
            has_workspace=True,
        )


def test_validate_cluster_residency_uses_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cuda.bindings.driver as cu
    import b12x._lib.utils.device as dev_utils
    from b12x.preparation.types import CandidateResourceIneligibleError

    monkeypatch.setattr(dev_utils, "get_active_sm_count", lambda _dev, stream=None: 16)
    monkeypatch.setattr(
        cu,
        "cuLibraryGetKernel",
        lambda _lib, _name: (cu.CUresult.CUDA_SUCCESS, object()),
    )
    monkeypatch.setattr(
        cu, "cuKernelGetFunction", lambda _k: (cu.CUresult.CUDA_SUCCESS, object())
    )
    monkeypatch.setattr(
        cu,
        "cuOccupancyMaxPotentialClusterSize",
        lambda _fn, _cfg: (cu.CUresult.CUDA_SUCCESS, 8),
    )
    monkeypatch.setattr(
        cu,
        "cuOccupancyMaxActiveClusters",
        lambda _fn, _cfg: (cu.CUresult.CUDA_SUCCESS, 20),
    )
    monkeypatch.setattr(
        cu,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        lambda _fn, _t, _s: (cu.CUresult.CUDA_SUCCESS, 1),
    )

    fake_launcher = SimpleNamespace(
        __b12x_dependencies__=(
            SimpleNamespace(
                _executable=SimpleNamespace(kernel_info=("k",), library=1),
            ),
        )
    )

    # 16 blocks in clusters of 8 fits inside 16 active SMs.
    validate_cluster_residency(fake_launcher, blocks=16, threads=128, cluster_size=8)

    # 24 blocks in clusters of 8 exceeds 16 active SMs even though cuOccupancyMaxActiveClusters returned 20.
    with pytest.raises(
        CandidateResourceIneligibleError, match="active SM partition residency"
    ):
        validate_cluster_residency(
            fake_launcher, blocks=24, threads=128, cluster_size=8
        )

    # Cluster size > active_sms fails before occupancy probing.
    with pytest.raises(
        CandidateResourceIneligibleError, match="active SM partition capacity"
    ):
        validate_cluster_residency(
            fake_launcher, blocks=32, threads=128, cluster_size=32
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_green_context_active_sm_queries_and_split_lagged() -> None:
    _require_sm120()
    import cuda.bindings.driver as cu
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x.norm.mhc import _split_lagged

    device = torch.device("cuda", 0)
    total_sms = get_num_sm(device)
    assert total_sms >= 32
    streams, resources = split_device_green_ctx_by_sm_count(device, [16])
    small_sms = int(resources[0].sm.smCount)
    large_sms = int(resources[1].sm.smCount)
    assert small_sms >= 8
    assert large_sms >= 8
    assert small_sms + large_sms <= total_sms

    assert get_active_sm_count(0, stream=streams[0]) == small_sms
    assert get_active_sm_count(0, stream=streams[1]) == large_sms
    assert effective_cooperative_sms(0, 4, stream=streams[0]) == small_sms - 4
    with pytest.raises(ValueError, match="reserve_sms"):
        effective_cooperative_sms(0, small_sms, stream=streams[0])

    # Pushing the green context's CUcontext updates stream-less active-SM queries and _split_lagged.
    st, gctx = cu.cuStreamGetGreenCtx(cu.CUstream(streams[0].cuda_stream))
    assert st == cu.CUresult.CUDA_SUCCESS
    st, green_cu_ctx = cu.cuCtxFromGreenCtx(gctx)
    assert st == cu.CUresult.CUDA_SUCCESS
    st = cu.cuCtxPushCurrent(green_cu_ctx)[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        assert get_active_sm_count(0) == small_sms
        assert _split_lagged._available_sm_count(0) == small_sms
    finally:
        cu.cuCtxPopCurrent()

    assert get_active_sm_count(0) == total_sms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_m1_micro_moe_grid_stride_safe_under_clamped_grid_x() -> None:
    """Compile M=1 cooperative micro MoE with fc2_tasks <= full_sms, then launch with clamped grid_x.

    Previously m1_fc2_onepass emitted a single-pass FC2 branch whenever
    full_grid_x >= H // 32; shrinking grid_x at replay time (Helios
    clamp_cooperative_launch under Green Context SM partitioning) silently left
    trailing channels [grid_x * 32 .. H) unwritten.
    """
    _require_sm120()
    device = torch.device("cuda", 0)
    full_sms = get_active_sm_count(device)
    assert full_sms > 160, f"expected SM120 with >160 SMs, got {full_sms}"

    torch.manual_seed(20261203)
    m, k, n, num_experts, topk = 1, 5120, 1024, 16, 8
    assert k // 32 <= full_sms

    compiled, full_grid_x = fused_impl._get_micro_kernel(
        num_experts,
        m,
        k,
        n,
        topk,
        topk_ids_dtype=torch.int32,
        fast_math=False,
        share_input_across_experts=True,
        share_expert_scales=True,
        single_token=True,
        activation="silu",
        device=device,
        quant_mode="nvfp4",
        reserve_sms=0,
    )
    assert full_grid_x == full_sms

    # Also verify reserve_sms reduces the configured micro grid_x.
    compiled_res, reserved_grid_x = fused_impl._get_micro_kernel(
        num_experts,
        m,
        k,
        n,
        topk,
        topk_ids_dtype=torch.int32,
        fast_math=False,
        share_input_across_experts=True,
        share_expert_scales=True,
        single_token=True,
        activation="silu",
        device=device,
        quant_mode="nvfp4",
        reserve_sms=40,
    )
    assert reserved_grid_x == full_sms - 40

    x = (torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    w1_fp4 = torch.randint(
        0, 256, (num_experts, 2 * n, k // 2), dtype=torch.uint8, device=device
    )
    w1_bs = torch.full(
        (num_experts, 2 * n, k // 16), 0x38, dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.randint(
        0, 256, (num_experts, k, n // 2), dtype=torch.uint8, device=device
    )
    w2_bs = torch.full(
        (num_experts, k, n // 16), 0x38, dtype=torch.uint8, device=device
    )
    w1_alphas = torch.ones((num_experts,), dtype=torch.float32, device=device)
    a1_gscale = torch.ones((num_experts,), dtype=torch.float32, device=device)
    a2_gscale = torch.ones((num_experts,), dtype=torch.float32, device=device)
    w2_alphas = torch.ones((num_experts,), dtype=torch.float32, device=device)
    topk_ids = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device
    )
    topk_weights = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=device)
    inter = torch.empty((m * topk * n,), dtype=torch.uint32, device=device)
    barrier_count = torch.zeros((1,), dtype=torch.int32, device=device)
    barrier_epoch = torch.zeros((1,), dtype=torch.int32, device=device)

    out_full = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device=device)
    MoEMicroKernelBackend.launch(
        compiled,
        x=x,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_bs,
        w1_alphas=w1_alphas,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        inter_fp32=inter,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_bs,
        w2_alphas=w2_alphas,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        out=out_full,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        m=m,
        grid_x=full_grid_x,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_full).all()
    assert out_full[:, 3072:].abs().max().item() > 0.0

    # Launch the SAME compiled binary with grid_x=96 (< fc2_tasks=160), simulating Helios clamping.
    clamped_grid_x = 96
    out_clamped = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device=device)
    barrier_count.zero_()
    barrier_epoch.zero_()
    MoEMicroKernelBackend.launch(
        compiled,
        x=x,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_bs,
        w1_alphas=w1_alphas,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        inter_fp32=inter,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_bs,
        w2_alphas=w2_alphas,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        out=out_clamped,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        m=m,
        grid_x=clamped_grid_x,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_clamped).all(), (
        "trailing channels left unwritten under clamped grid_x"
    )
    assert torch.equal(out_clamped, out_full)

    # Also run the reserve_sms=20 compiled binary.
    out_reserved = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device=device)
    barrier_count.zero_()
    barrier_epoch.zero_()
    MoEMicroKernelBackend.launch(
        compiled_res,
        x=x,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_bs,
        w1_alphas=w1_alphas,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        inter_fp32=inter,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_bs,
        w2_alphas=w2_alphas,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        out=out_reserved,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        m=m,
        grid_x=reserved_grid_x,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_reserved, out_full)


def test_blackwell_w4a16_cute_dsl_reserve_sms_validation() -> None:
    import inspect
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_w4a16

    sig = inspect.signature(moe_w4a16.launch_w4a16_moe)
    assert "reserve_sms" in sig.parameters
    assert sig.parameters["reserve_sms"].default == 0
    for bad in (-1, True, False, "4"):
        with pytest.raises(ValueError, match="reserve_sms"):
            moe_w4a16._run_grouped_gemm(
                weight=None,  # type: ignore[arg-type]
                weight_sf=None,  # type: ignore[arg-type]
                activations=None,  # type: ignore[arg-type]
                tile_idx_to_expert_idx=None,  # type: ignore[arg-type]
                tile_idx_to_mn_limit=None,  # type: ignore[arg-type]
                num_non_exiting_tiles=None,  # type: ignore[arg-type]
                alpha=None,  # type: ignore[arg-type]
                output=None,  # type: ignore[arg-type]
                num_local_experts=1,
                activation_type=None,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                swiglu_limit=float("inf"),
                situ_beta=None,
                situ_linear_beta=None,
                use_fused_finalize=False,
                permuted_idx_to_expanded_idx=None,
                token_final_scales=None,
                enable_pdl=False,
                tactic=((128, 128, 128), (1, 1), True),
                swap_ab=False,
                reserve_sms=bad,  # type: ignore[arg-type]
            )
