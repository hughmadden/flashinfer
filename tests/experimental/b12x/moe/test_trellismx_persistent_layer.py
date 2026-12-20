"""SM120 GPU verification suite for Wave 3 Modular CuTe Persistent Layer for TrellisMX P8:
- `TrellisMXPreFFNMegakernel`: invRoPE + wo_a + wo_b + Push-v2 Attn AR + Post-Attn mHC
  + FFN mHC/Sinkhorn-20 + Pre-FFN RMSNorm + P8 H512/suh/H128/MXFP8 input prep + Router
  + Early MXFP8 Shared Expert + PDL launch_dependents.
- `P8NativeTPMoE.run_routed_fc1_fc2`: route-table + 4-rate NPK FC1/FC2 only (zero input-prep
  duplication, zero standalone reducer launch).
- `TrellisMXPostFFNMegakernel`: PDL wait + fused P8CoupledTopKSum (H128 -> svh -> H512)
  + shared_out + Push-v2 MLP AR + optional Post-FFN mHC + Next-Layer Pre-Attn RMSNorm + MXFP8.

Tests cover:
1. Bit-exact P8 input-prep parity (`rp2` and `1plane`, with non-trivial `gate_up_suh`).
2. Bit-exact Post-FFN parity vs `P8CoupledTopKSumKernel` (FP32 & FP16 route outputs, Target & Draft).
3. Full 3-stage pipeline vs unfused P8 reference across M in {1, 8, 16, 48, 96} on:
   - TP=2 geometry (oa=4096, inter=1152, Target E=384/K=6 & Draft E=128/K=3)
   - TP=3 geometry (oa=3072, inter=768, E=384/K=6)
   - TP=1 geometry (oa=8192, inter=2304, full_tail & ffn_only) + padded tokens.
4. Real 2-GPU TP=2 test on GPUs with Push-v2 Attention & MLP AllReduces, 3 consecutive epochs,
   and 2-GPU CUDA-Graph capture & replay (Target & Draft, M in {1, 8, 16, 48, 96}).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

import cutlass
from cutlass.cutlass_dsl import Int32
from cutlass.cute.runtime import make_ptr

from b12x._lib.utils.device import current_cuda_stream
from b12x.gemm.blockscaled import pack_weight
from b12x.moe._shared.kernels.persistent_layer import (
    LAYER_HC,
    LAYER_HIDDEN,
    LAYER_MIX,
    pack_peer_ptrs_tensor,
    resolve_layer_max_rows,
)
from b12x.moe._shared.kernels.trellismx_persistent_layer import (
    allocate_trellismx_persistent_layer_inbox,
    compile_trellismx_post_ffn,
    compile_trellismx_pre_ffn,
    default_trellismx_oa_for_intermediate,
    launch_trellismx_post_ffn,
    launch_trellismx_pre_ffn,
    trellismx_persistent_layer_workspace_nbytes,
)
from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
from b12x.moe._shared.p8.p8_native_kernel import (
    P8NativeTPMoE,
    P8TensorSource,
    compile_p8_programs,
)
from b12x.testing import mhc as mhc_ref
from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
    _synthetic_per_expert_v2_dense_sidecar,
)
from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
    ROUTED_SCALE,
    SWIGLU_LIMIT,
    _dequant_mxfp8_2d,
    _enable_p2p_all,
    _quant_dequant_mxfp8,
    _require_sm120_188sm,
)
from tests.experimental.b12x.moe.test_w4a8_persistent_layer import (
    HC_EPS,
    NORM_EPS,
    _cos_sim,
    _dequant_mxfp8_mma_input,
    _make_attn_weights,
    _make_runtime_inputs,
    _ref_attn_local,
    _ref_mhc_and_xnorm,
)

H = LAYER_HIDDEN


def _make_non_trivial_p8_runtime(
    *,
    experts: int,
    intermediate: int,
    topk: int,
    device: torch.device,
    world_size: int = 2,
    rank: int = 0,
    seed: int = 71,
    max_tokens: int = 96,
) -> tuple[P8NativeTPMoE, torch.Tensor]:
    """Build a real 4-rate full-coupled P8NativeTPMoE with non-trivial signed suh/svh."""
    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts,
        hidden=H,
        intermediate=intermediate,
        world_size=world_size,
        rank=rank,
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + rank * 97 + experts)
    suh = (
        (torch.randint(0, 2, (H,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((H,), generator=gen))
    ).to(torch.float16)
    svh = (
        (torch.randint(0, 2, (H,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((H,), generator=gen))
    ).to(torch.float16)
    tensors["gate_up_suh_fp16"] = suh
    tensors["down_svh_fp16"] = svh
    metadata["sha256_gate_up_suh_fp16"] = tensor_sha256(suh)
    metadata["sha256_down_svh_fp16"] = tensor_sha256(svh)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=device,
        tp_rank=rank,
        world_size=world_size,
        layer=0,
        topk=topk,
        hidden=H,
        intermediate=intermediate,
        options=opts,
    )
    dev_idx = int(device.index or 0)
    rt.install_compiled_programs(
        compile_p8_programs(rt.program_spec, max_tokens, dev_idx), max_tokens
    )
    (spec,) = rt.scratch_specs(device, max_tokens)
    scratch = torch.zeros((spec.nbytes,), dtype=torch.uint8, device=device)
    return rt, scratch


def _make_non_p8_layer_weights(
    *,
    num_experts: int,
    intermediate: int,
    oa: int,
    device: torch.device,
    seed: int = 12345,
) -> dict[str, torch.Tensor]:
    """Attention + mHC + Router + Shared Expert weights (MXFP8)."""
    attn = _make_attn_weights(oa, device, seed=seed + 777)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 999)

    sh_gu_q = (
        torch.randn(
            (2 * intermediate, H), dtype=torch.bfloat16, device=device, generator=g
        )
        * 0.05
    ).to(torch.float8_e4m3fn)
    sh_gu_s = torch.randint(
        124,
        128,
        (2 * intermediate, H // 32),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )
    sh_gu_w = pack_weight(sh_gu_q, sh_gu_s, recipe="mxfp8")

    sh_dn_q = (
        torch.randn((H, intermediate), dtype=torch.bfloat16, device=device, generator=g)
        * 0.05
    ).to(torch.float8_e4m3fn)
    sh_dn_s = torch.randint(
        124, 128, (H, intermediate // 32), dtype=torch.uint8, device=device, generator=g
    )
    sh_dn_w = pack_weight(sh_dn_q, sh_dn_s, recipe="mxfp8", k_alignment=64)

    w_router = (
        torch.randn((num_experts, H), dtype=torch.bfloat16, device=device, generator=g)
        * 0.05
    ).contiguous()
    cb = (
        torch.randn((num_experts,), dtype=torch.float32, device=device, generator=g)
        * 0.1
    ).contiguous()
    fn = (
        torch.randn(
            (LAYER_MIX, LAYER_HC * H), dtype=torch.float32, device=device, generator=g
        )
        / 64.0
    ).contiguous()
    hc_scale = (
        torch.randn((3,), dtype=torch.float32, device=device, generator=g) / 3.0
    ).contiguous()
    hc_base = (
        torch.randn((LAYER_MIX,), dtype=torch.float32, device=device, generator=g) / 5.0
    ).contiguous()
    ffn_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()
    next_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()

    return {
        **attn,
        "sh_gu_q": sh_gu_q,
        "sh_gu_s": sh_gu_s,
        "sh_gu_vals": sh_gu_w.weight.values,
        "sh_gu_scale_mma": sh_gu_w.weight.scale_mma,
        "sh_dn_q": sh_dn_q,
        "sh_dn_s": sh_dn_s,
        "sh_dn_vals": sh_dn_w.weight.values,
        "sh_dn_scale_mma": sh_dn_w.weight.scale_mma,
        "w_router": w_router,
        "cb": cb,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "ffn_norm": ffn_norm,
        "next_norm": next_norm,
    }


def _ref_router(
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    cb: torch.Tensor,
    *,
    top_k: int,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference sqrtsoftplus router matching TrellisMXPreFFNMegakernel."""
    logits = F.linear(y_norm.float(), w_router.float())
    scores = torch.sqrt(F.softplus(logits).clamp_min(0.0))
    sel = scores + cb.unsqueeze(0)
    _, topk_ids = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
    topk_sc = torch.gather(scores, -1, topk_ids)
    topk_w = topk_sc * (ROUTED_SCALE / (topk_sc.sum(dim=-1, keepdim=True) + 1e-20))
    topk_ids = topk_ids.to(torch.int32)
    if valid_mask is not None:
        topk_ids = torch.where(
            valid_mask.unsqueeze(-1), topk_ids, torch.full_like(topk_ids, -1)
        )
        topk_w = torch.where(valid_mask.unsqueeze(-1), topk_w, torch.zeros_like(topk_w))
    return topk_ids, topk_w


def _ref_shared_expert(
    y_norm: torch.Tensor,
    sh_gu_q: torch.Tensor,
    sh_gu_s: torch.Tensor,
    sh_dn_q: torch.Tensor,
    sh_dn_s: torch.Tensor,
    *,
    intermediate: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    y_q = _quant_dequant_mxfp8(y_norm.float())
    gu_deq = _dequant_mxfp8_2d(sh_gu_q, sh_gu_s)
    gu = F.linear(y_q, gu_deq)
    gate = gu[:, :intermediate].clamp(max=SWIGLU_LIMIT)
    up = gu[:, intermediate:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    act = F.silu(gate) * up
    act_q = _quant_dequant_mxfp8(act)
    dn_deq = _dequant_mxfp8_2d(sh_dn_q, sh_dn_s)
    out = F.linear(act_q, dn_deq).to(torch.bfloat16)
    if valid_mask is not None:
        out = torch.where(valid_mask.unsqueeze(-1), out, torch.zeros_like(out))
    return out


# =============================================================================
# 1. Bit-exact P8 input-prep parity (RP2 and 1-plane)
# =============================================================================


def _require_p8_scratch_views() -> None:
    if not hasattr(P8NativeTPMoE, "scratch_views"):
        pytest.skip(
            "requires P8NativeTPMoE.scratch_views / run_routed_fc1_fc2 from PR #346"
        )


@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_trellismx_pre_ffn_p8_input_prep_bit_exact(m_tokens: int) -> None:
    """`TrellisMXPreFFNMegakernel` produces BIT-EXACT `packed_a` and `scale_flat` vs P8's own prologue."""
    _require_sm120_188sm()
    _require_p8_scratch_views()
    dev = torch.device("cuda:0")
    experts, inter, topk = 384, 1152, 6
    oa = default_trellismx_oa_for_intermediate(inter)

    rt, scratch_ref = _make_non_trivial_p8_runtime(
        experts=experts,
        intermediate=inter,
        topk=topk,
        device=dev,
        world_size=2,
        max_tokens=96,
    )
    scratch_fused = torch.zeros_like(scratch_ref)
    w = _make_non_p8_layer_weights(
        num_experts=experts, intermediate=inter, oa=oa, device=dev, seed=101 + m_tokens
    )

    torch.manual_seed(500 + m_tokens)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=dev) * 0.5
    ).contiguous()

    views = rt.scratch_views(m_tokens, scratch_fused)
    views_ref = rt.scratch_views(m_tokens, scratch_ref)
    assert views["supports_prepacked_input"]
    expected_mode = "rp2" if m_tokens <= 16 else "1plane"
    assert views["p8_input_mode"] == expected_mode

    max_rows = resolve_layer_max_rows(m_tokens)
    ws = torch.zeros(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=inter, max_rows=max_rows, oa=oa, full_tail=False
        ),
        dtype=torch.uint8,
        device=dev,
    )
    topk_ids = torch.empty((m_tokens, topk), dtype=torch.int32, device=dev)
    topk_w = torch.empty((m_tokens, topk), dtype=torch.float32, device=dev)
    shared_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)

    launch_trellismx_pre_ffn(
        mode="ffn_only",
        y_norm=y_norm,
        w_router=w["w_router"],
        correction_bias=w["cb"],
        sh_gu_vals=w["sh_gu_vals"],
        sh_gu_scale_mma=w["sh_gu_scale_mma"],
        sh_dn_vals=w["sh_dn_vals"],
        sh_dn_scale_mma=w["sh_dn_scale_mma"],
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        topk_ids_out=topk_ids,
        topk_weights_out=topk_w,
        shared_out=shared_out,
        ws=ws,
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        world_size=1,
        p8_input_mode=views["p8_input_mode"],
        p8_rp2_stride=views["rp2_stride"],
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
    )

    # Run reference P8 prologue on the exact same y_norm and routing.
    out_ref = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    rt(y_norm, topk_w, topk_ids, out=out_ref, scratch=scratch_ref)
    torch.cuda.synchronize()

    # Check bit-exactness of every live token row (and residual plane for RP2!).
    ref_pa = views_ref["packed_a"].view(torch.uint8)
    got_pa = views["packed_a"].view(torch.uint8)
    ref_sf = views_ref["scale_flat"].view(torch.uint8)
    got_sf = views["scale_flat"].view(torch.uint8)

    assert torch.equal(got_pa[:m_tokens], ref_pa[:m_tokens]), (
        f"M={m_tokens} ({expected_mode}): hi-plane packed_a mismatch"
    )
    assert torch.equal(got_sf[:m_tokens], ref_sf[:m_tokens]), (
        f"M={m_tokens} ({expected_mode}): hi-plane scale_flat mismatch"
    )
    if expected_mode == "rp2":
        st = views["rp2_stride"]
        assert torch.equal(got_pa[st : st + m_tokens], ref_pa[st : st + m_tokens]), (
            f"M={m_tokens} (rp2): lo-plane packed_a mismatch"
        )
        assert torch.equal(got_sf[st : st + m_tokens], ref_sf[st : st + m_tokens]), (
            f"M={m_tokens} (rp2): lo-plane scale_flat mismatch"
        )

    # Check router & shared expert vs PyTorch reference.
    ref_ids, ref_w = _ref_router(y_norm, w["w_router"], w["cb"], top_k=topk)
    assert torch.equal(topk_ids, ref_ids)
    assert float((topk_w - ref_w).abs().max().item()) < 2e-3
    ref_sh = _ref_shared_expert(
        y_norm,
        w["sh_gu_q"],
        w["sh_gu_s"],
        w["sh_dn_q"],
        w["sh_dn_s"],
        intermediate=inter,
    )
    assert _cos_sim(shared_out, ref_sh) > 0.999


# =============================================================================
# 2. Post-FFN parity vs P8CoupledTopKSumKernel (FP32 and FP16 route outputs)
# =============================================================================


@pytest.mark.parametrize("fp16_route", [False, True])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_trellismx_post_ffn_parity_vs_p8_coupled_topk(
    fp16_route: bool,
    has_shared: bool,
    num_experts: int,
    top_k: int,
    m_tokens: int,
) -> None:
    """`TrellisMXPostFFNMegakernel(world_size=1)` matches `P8CoupledTopKSumKernel` (+ shared_out)."""
    _require_sm120_188sm(num_experts=num_experts)
    dev = torch.device("cuda:0")
    torch.manual_seed(900 + m_tokens + num_experts + int(fp16_route) * 17)
    inter = 1152
    oa = 4096
    max_rows = resolve_layer_max_rows(m_tokens)

    topk_ids = torch.stack(
        [torch.randperm(num_experts, device=dev)[:top_k] for _ in range(m_tokens)],
        dim=0,
    ).to(torch.int32)
    topk_w = torch.softmax(
        torch.randn(m_tokens, top_k, device=dev, dtype=torch.float32), dim=-1
    )
    shared_out = (
        (torch.randn(m_tokens, H, device=dev, dtype=torch.bfloat16) * 0.4).contiguous()
        if has_shared
        else None
    )
    svh = (
        (
            (torch.randint(0, 2, (H,), device=dev, dtype=torch.int32) * 2 - 1).float()
            * (0.75 + 0.5 * torch.rand((H,), device=dev))
        )
        .to(torch.float16)
        .contiguous()
    )

    import inspect

    ref_params = inspect.signature(P8CoupledTopKSumKernel.__init__).parameters
    ref_kwargs = {
        "topk": top_k,
        "hidden": H,
        "experts": num_experts,
    }
    if "use_pdl" in ref_params:
        ref_kwargs["use_pdl"] = True
    supports_accum = "accumulate_output" in ref_params
    if supports_accum:
        ref_kwargs["accumulate_output"] = has_shared
    k_ref = P8CoupledTopKSumKernel(**ref_kwargs)
    out_ref = (
        shared_out.clone()
        if (has_shared and supports_accum and shared_out is not None)
        else torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    )
    stream = current_cuda_stream()
    w_p = make_ptr(
        cutlass.Float32,
        topk_w.data_ptr(),
        cutlass.cute.AddressSpace.gmem,
        assumed_align=4,
    )
    id_p = make_ptr(
        cutlass.Int32,
        topk_ids.data_ptr(),
        cutlass.cute.AddressSpace.gmem,
        assumed_align=4,
    )
    out_p = make_ptr(
        cutlass.BFloat16,
        out_ref.data_ptr(),
        cutlass.cute.AddressSpace.gmem,
        assumed_align=16,
    )

    if fp16_route:
        routes = (
            torch.randn(m_tokens, top_k, H, device=dev, dtype=torch.float16) * 0.25
        ).contiguous()
        scale_comp = torch.zeros(
            H + num_experts * 3 * inter + H, device=dev, dtype=torch.float16
        )
        scale_comp[H + num_experts * 3 * inter :] = svh
        k_ref.launch_fp16(
            make_ptr(
                cutlass.Uint32,
                routes.data_ptr(),
                cutlass.cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            w_p,
            id_p,
            make_ptr(
                cutlass.Float16,
                scale_comp.data_ptr(),
                cutlass.cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            out_p,
            Int32(m_tokens),
            Int32(inter),
            stream,
        )
    else:
        routes = (
            torch.randn(m_tokens, top_k, H, device=dev, dtype=torch.float32) * 0.25
        ).contiguous()
        k_ref(
            make_ptr(
                cutlass.Float32,
                routes.data_ptr(),
                cutlass.cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            w_p,
            id_p,
            out_p,
            Int32(m_tokens),
            stream,
        )

    ws = torch.zeros(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=inter, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=dev,
    )
    out_got = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    launch_trellismx_post_ffn(
        routes=routes,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        down_svh=svh if fp16_route else None,
        shared_out=shared_out,
        ws=ws,
        combined_out=out_got,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=inter,
        oa=oa,
        full_tail=True,
        max_rows=max_rows,
        world_size=1,
        fp16_route_output=fp16_route,
    )
    torch.cuda.synchronize()
    if has_shared and not supports_accum and shared_out is not None:
        out_ref = (out_ref.float() + shared_out.float()).to(torch.bfloat16)

    if not has_shared:
        assert torch.equal(out_got, out_ref), (
            f"M={m_tokens} fp16={fp16_route} E={num_experts}: max_diff="
            f"{(out_got.float() - out_ref.float()).abs().max().item()}"
        )
    else:
        assert _cos_sim(out_got, out_ref) > 0.99999
        assert float((out_got.float() - out_ref.float()).abs().max().item()) <= 0.03125


# =============================================================================
# 3. Full 3-stage pipeline vs unfused P8 reference (TP=2, TP=3, TP=1 geometries)
# =============================================================================


@pytest.mark.parametrize(
    "inter,oa,num_experts,top_k,mode",
    [
        (1152, 4096, 384, 6, "full_tail"),  # TP=2 Target (2.35 bpw)
        (1152, 4096, 128, 3, "full_tail"),  # TP=2 Draft
        (768, 3072, 384, 6, "full_tail"),  # TP=3 Target (3.00 bpw)
        (2304, 8192, 384, 6, "full_tail"),  # TP=1 Target full_tail
        (1152, 4096, 384, 6, "ffn_only"),  # FFN-only mode
    ],
)
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_trellismx_3stage_single_gpu_geometries(
    inter: int,
    oa: int,
    num_experts: int,
    top_k: int,
    mode: str,
    m_tokens: int,
) -> None:
    """End-to-end PreFFN -> P8.run_routed_fc1_fc2 -> PostFFN(+post_mHC) vs unfused P8 reference."""
    _require_sm120_188sm(num_experts=num_experts)
    _require_p8_scratch_views()
    dev = torch.device("cuda:0")
    max_rows = resolve_layer_max_rows(m_tokens)
    full_tail = mode == "full_tail"

    rt, scratch_fused = _make_non_trivial_p8_runtime(
        experts=num_experts,
        intermediate=inter,
        topk=top_k,
        device=dev,
        world_size=2 if inter == 1152 else (3 if inter == 768 else 1),
        max_tokens=96,
    )
    scratch_ref = torch.zeros_like(scratch_fused)
    w = _make_non_p8_layer_weights(
        num_experts=num_experts,
        intermediate=inter,
        oa=oa,
        device=dev,
        seed=7000 + inter + m_tokens,
    )
    inp = _make_runtime_inputs(m_tokens, oa, dev, seed=8000 + inter + m_tokens)

    # Test padded token handling on M=16 (valid_tokens=11, 5 padded rows).
    if m_tokens == 16:
        n_valid = 11
        num_valid_t = torch.tensor([n_valid], dtype=torch.int32, device=dev)
        valid_mask = torch.arange(m_tokens, device=dev) < n_valid
    else:
        num_valid_t = None
        valid_mask = None

    views = rt.scratch_views(m_tokens, scratch_fused)
    assert views["supports_prepacked_input"]

    ws = torch.zeros(
        trellismx_persistent_layer_workspace_nbytes(
            intermediate=inter, max_rows=max_rows, oa=oa, full_tail=full_tail
        ),
        dtype=torch.uint8,
        device=dev,
    )
    resid1 = torch.empty_like(inp["resid0"])
    ffn_pre = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_post = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=dev)
    ffn_comb = torch.empty(
        (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=dev
    )
    y_norm_in = (
        (
            torch.randn((m_tokens, H), dtype=torch.bfloat16, device=dev) * 0.4
        ).contiguous()
        if not full_tail
        else None
    )
    y_norm_cap = (
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
        if full_tail
        else None
    )
    topk_ids = torch.empty((m_tokens, top_k), dtype=torch.int32, device=dev)
    topk_w = torch.empty((m_tokens, top_k), dtype=torch.float32, device=dev)
    shared_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    combined_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)

    next_resid = torch.empty_like(inp["resid0"])
    next_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    next_a_vals = torch.empty((m_tokens, H), dtype=torch.float8_e4m3fn, device=dev)
    next_a_smma = torch.empty(
        (((m_tokens + 127) // 128) * (H // 128) * 512,), dtype=torch.uint8, device=dev
    )

    # Stage 1: TrellisMXPreFFNMegakernel
    launch_trellismx_pre_ffn(
        mode=mode,
        o_attn=inp["o_attn"] if full_tail else None,
        cos_sin=inp["cos_sin"] if full_tail else None,
        wo_a_vals=w["wo_a_vals"] if full_tail else None,
        wo_a_scale_mma=w["wo_a_scale_mma"] if full_tail else None,
        wo_b_vals=w["wo_b_vals"] if full_tail else None,
        wo_b_scale_mma=w["wo_b_scale_mma"] if full_tail else None,
        resid0=inp["resid0"] if full_tail else None,
        attn_post=inp["attn_post"] if full_tail else None,
        attn_comb=inp["attn_comb"] if full_tail else None,
        attn_pre=inp["attn_pre"] if full_tail else None,
        fn=w["fn"] if full_tail else None,
        hc_scale=w["hc_scale"] if full_tail else None,
        hc_base=w["hc_base"] if full_tail else None,
        ffn_norm=w["ffn_norm"] if full_tail else None,
        resid1=resid1 if full_tail else None,
        ffn_pre=ffn_pre if full_tail else None,
        ffn_post=ffn_post if full_tail else None,
        ffn_comb=ffn_comb if full_tail else None,
        y_norm=y_norm_in,
        y_norm_out=y_norm_cap,
        w_router=w["w_router"],
        correction_bias=w["cb"],
        num_valid_tokens=num_valid_t,
        sh_gu_vals=w["sh_gu_vals"],
        sh_gu_scale_mma=w["sh_gu_scale_mma"],
        sh_dn_vals=w["sh_dn_vals"],
        sh_dn_scale_mma=w["sh_dn_scale_mma"],
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        topk_ids_out=topk_ids,
        topk_weights_out=topk_w,
        shared_out=shared_out,
        ws=ws,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        world_size=1,
        p8_input_mode=views["p8_input_mode"],
        p8_rp2_stride=views["rp2_stride"],
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
    )

    # Stage 2: P8 4-rate NPK routed FC1 + FC2 only (prepacked_input=True!)
    routes, fp16_route = rt.run_routed_fc1_fc2(
        topk_w, topk_ids, scratch=scratch_fused, prepacked_input=True
    )

    # Stage 3: TrellisMXPostFFNMegakernel (with fused post-mHC + next pre-attn norm/MXFP8 when full_tail)
    launch_trellismx_post_ffn(
        routes=routes,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        down_svh=views["down_svh"],
        shared_out=shared_out,
        num_valid_tokens=num_valid_t,
        ws=ws,
        combined_out=combined_out,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=inter,
        oa=oa,
        full_tail=full_tail,
        max_rows=max_rows,
        world_size=1,
        fp16_route_output=fp16_route,
        pm_resid1=resid1 if full_tail else None,
        pm_ffn_post=ffn_post if full_tail else None,
        pm_ffn_comb=ffn_comb if full_tail else None,
        pm_ffn_pre=ffn_pre if full_tail else None,
        pm_next_norm=w["next_norm"] if full_tail else None,
        pm_next_resid=next_resid if full_tail else None,
        pm_next_norm_out=next_norm_out if full_tail else None,
        pm_next_a_vals=next_a_vals if full_tail else None,
        pm_next_a_smma=next_a_smma if full_tail else None,
        pm_norm_eps=NORM_EPS,
    )
    torch.cuda.synchronize()

    # Build unfused reference using real P8NativeTPMoE.__call__ on exact y_norm.
    if full_tail:
        y_attn_ref = _ref_attn_local(
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_q=w["wo_a_q"],
            wo_a_s=w["wo_a_s"],
            wo_b_q=w["wo_b_q"],
            wo_b_s=w["wo_b_s"],
            oa=oa,
            valid_mask=valid_mask,
        )
        r1_ref, fpre_ref, fpost_ref, fcomb_ref, y_norm_ref = _ref_mhc_and_xnorm(
            y_attn=y_attn_ref,
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=w["fn"],
            hc_scale=w["hc_scale"],
            hc_base=w["hc_base"],
            ffn_norm=w["ffn_norm"],
            valid_mask=valid_mask,
        )
        assert _cos_sim(resid1, r1_ref) > 0.999
        assert float((ffn_pre - fpre_ref).abs().max().item()) < 2e-3
        assert float((ffn_post - fpost_ref).abs().max().item()) < 2e-3
        assert float((ffn_comb - fcomb_ref).abs().max().item()) < 2e-3
        assert y_norm_cap is not None and _cos_sim(y_norm_cap, y_norm_ref) > 0.999
        p8_in_ref = y_norm_cap
    else:
        assert y_norm_in is not None
        p8_in_ref = (
            torch.where(
                valid_mask.unsqueeze(-1), y_norm_in, torch.zeros_like(y_norm_in)
            )
            if valid_mask is not None
            else y_norm_in
        )

    # Exact P8 routed output from unfused rt.__call__ on identical (y_norm, topk_w, topk_ids)
    routed_ref = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=dev)
    rt(p8_in_ref, topk_w, topk_ids, out=routed_ref, scratch=scratch_ref)
    torch.cuda.synchronize()

    shared_ref = _ref_shared_expert(
        p8_in_ref,
        w["sh_gu_q"],
        w["sh_gu_s"],
        w["sh_dn_q"],
        w["sh_dn_s"],
        intermediate=inter,
        valid_mask=valid_mask,
    )
    assert _cos_sim(shared_out, shared_ref) > 0.999

    # Combined output must match (routed_ref + shared_out) to within 1 BF16 ULP!
    comb_ref_exact = (routed_ref.float() + shared_out.float()).to(torch.bfloat16)
    if valid_mask is not None:
        comb_ref_exact = torch.where(
            valid_mask.unsqueeze(-1), comb_ref_exact, torch.zeros_like(comb_ref_exact)
        )
        assert (combined_out[~valid_mask] == 0).all()
        assert (topk_ids[~valid_mask] == -1).all()
        assert (topk_w[~valid_mask] == 0).all()
    assert _cos_sim(combined_out, comb_ref_exact) > 0.99995, (
        f"mode={mode} inter={inter} M={m_tokens}: cos_sim={_cos_sim(combined_out, comb_ref_exact)}"
    )

    if full_tail:
        nr_ref = mhc_ref.post_reference(combined_out, resid1, ffn_post, ffn_comb)
        xc_next = (ffn_pre.unsqueeze(-1) * nr_ref.float()).sum(dim=1).to(torch.bfloat16)
        rs_next = torch.rsqrt(
            xc_next.float().square().mean(dim=-1, keepdim=True) + NORM_EPS
        )
        nn_ref = (w["next_norm"].float() * (xc_next.float() * rs_next)).to(
            torch.bfloat16
        )
        if valid_mask is not None:
            nr_ref = torch.where(
                valid_mask.view(-1, 1, 1), nr_ref, torch.zeros_like(nr_ref)
            )
            nn_ref = torch.where(
                valid_mask.view(-1, 1), nn_ref, torch.zeros_like(nn_ref)
            )
        assert _cos_sim(next_resid, nr_ref) > 0.9999
        assert _cos_sim(next_norm_out, nn_ref) > 0.9999
        deq_next = _dequant_mxfp8_mma_input(next_a_vals, next_a_smma)
        if valid_mask is not None:
            assert _cos_sim(deq_next[valid_mask], nn_ref[valid_mask]) > 0.995
        else:
            assert _cos_sim(deq_next, nn_ref) > 0.995


# =============================================================================
# 4. Real 2-GPU TP=2 test (Push-v2 Attn AR + P8 FC1/FC2 + Push-v2 MLP AR + CUDA Graph)
# =============================================================================


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48, 96])
def test_real_2gpu_tp2_trellismx_3stage_full_layer_and_cuda_graph(
    num_experts: int,
    top_k: int,
    m_tokens: int,
) -> None:
    """Real 2-GPU TP=2 (oa=4096, inter=1152) 3-stage TrellisMX persistent layer + CUDA Graph."""
    _require_sm120_188sm(num_experts=num_experts)
    _require_p8_scratch_views()
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 SM120 GPUs")
    _enable_p2p_all(2)

    world_size = 2
    inter = 1152
    oa = 4096
    max_rows = resolve_layer_max_rows(m_tokens)
    devs = [torch.device(f"cuda:{r}") for r in range(world_size)]

    # Replicated inputs/weights across ranks (resid0, attn_*, fn, hc_*, ffn_norm, w_router, cb, next_norm)
    inp0 = _make_runtime_inputs(
        m_tokens, oa, devs[0], seed=14000 + num_experts + m_tokens
    )
    w0 = _make_non_p8_layer_weights(
        num_experts=num_experts,
        intermediate=inter,
        oa=oa,
        device=devs[0],
        seed=15000 + num_experts,
    )

    rts = []
    scratches_fused = []
    scratches_ref = []
    rank_weights = []
    rank_o_attns = []
    for r, dev in enumerate(devs):
        with torch.cuda.device(dev):
            rt, sc_f = _make_non_trivial_p8_runtime(
                experts=num_experts,
                intermediate=inter,
                topk=top_k,
                device=dev,
                world_size=world_size,
                rank=r,
                seed=16000 + num_experts,
                max_tokens=96,
            )
            rts.append(rt)
            scratches_fused.append(sc_f)
            scratches_ref.append(torch.zeros_like(sc_f))

            # Distinct rank-local attention (wo_a/wo_b/o_attn) and shared expert (sh_gu/sh_dn);
            # replicated mHC/norm/router weights.
            w_r = _make_non_p8_layer_weights(
                num_experts=num_experts,
                intermediate=inter,
                oa=oa,
                device=dev,
                seed=17000 + num_experts + r * 313,
            )
            for k_rep in (
                "w_router",
                "cb",
                "fn",
                "hc_scale",
                "hc_base",
                "ffn_norm",
                "next_norm",
            ):
                w_r[k_rep] = w0[k_rep].to(dev).contiguous()
            rank_weights.append(w_r)

            g_o = torch.Generator(device=dev).manual_seed(18000 + m_tokens + r * 17)
            o_r = (
                torch.randn(
                    (m_tokens, (oa // 1024) * 4096),
                    dtype=torch.bfloat16,
                    device=dev,
                    generator=g_o,
                )
                * 0.35
            ).contiguous()
            rank_o_attns.append(o_r)

    # Pre-compile Pre-FFN and Post-FFN on each device (avoid compiling inside worker threads).
    views_per_rank = [
        rts[r].scratch_views(m_tokens, scratches_fused[r]) for r in range(world_size)
    ]
    p8_mode = views_per_rank[0]["p8_input_mode"]
    fp16_route = views_per_rank[0]["fp16_route_output"]
    pre_compiled = [
        compile_trellismx_pre_ffn(
            mode="full_tail",
            num_experts=num_experts,
            top_k=top_k,
            intermediate=inter,
            oa=oa,
            max_rows=max_rows,
            world_size=world_size,
            p8_input_mode=p8_mode,
            device=devs[r],
        )
        for r in range(world_size)
    ]
    post_compiled = [
        compile_trellismx_post_ffn(
            num_experts=num_experts,
            top_k=top_k,
            max_rows=max_rows,
            world_size=world_size,
            fp16_route_output=fp16_route,
            has_shared_out=True,
            fuse_post_mhc=True,
            device=devs[r],
        )
        for r in range(world_size)
    ]

    inboxes = [
        allocate_trellismx_persistent_layer_inbox(max_rows, world_size, dev)
        for dev in devs
    ]
    peer_ptrs = [int(ib.data_ptr()) for ib in inboxes]
    peer_ptrs_tensors = [pack_peer_ptrs_tensor(peer_ptrs, dev) for dev in devs]

    ws_nbytes = trellismx_persistent_layer_workspace_nbytes(
        intermediate=inter, max_rows=max_rows, oa=oa, full_tail=True
    )
    rank_state = []
    for r, dev in enumerate(devs):
        with torch.cuda.device(dev):
            rank_state.append(
                {
                    "ws": torch.zeros(ws_nbytes, dtype=torch.uint8, device=dev),
                    "cos_sin": inp0["cos_sin"].to(dev).contiguous(),
                    "resid0": inp0["resid0"].to(dev).contiguous(),
                    "attn_post": inp0["attn_post"].to(dev).contiguous(),
                    "attn_comb": inp0["attn_comb"].to(dev).contiguous(),
                    "attn_pre": inp0["attn_pre"].to(dev).contiguous(),
                    "resid1": torch.empty(
                        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=dev
                    ),
                    "ffn_pre": torch.empty(
                        (m_tokens, LAYER_HC), dtype=torch.float32, device=dev
                    ),
                    "ffn_post": torch.empty(
                        (m_tokens, LAYER_HC), dtype=torch.float32, device=dev
                    ),
                    "ffn_comb": torch.empty(
                        (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=dev
                    ),
                    "y_norm_cap": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "topk_ids": torch.empty(
                        (m_tokens, top_k), dtype=torch.int32, device=dev
                    ),
                    "topk_w": torch.empty(
                        (m_tokens, top_k), dtype=torch.float32, device=dev
                    ),
                    "shared_out": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "combined_out": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "next_resid": torch.empty(
                        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=dev
                    ),
                    "next_norm_out": torch.empty(
                        (m_tokens, H), dtype=torch.bfloat16, device=dev
                    ),
                    "next_a_vals": torch.empty(
                        (m_tokens, H), dtype=torch.float8_e4m3fn, device=dev
                    ),
                    "next_a_smma": torch.zeros(
                        (((m_tokens + 127) // 128) * (H // 128) * 512,),
                        dtype=torch.uint8,
                        device=dev,
                    ),
                }
            )
    for dev in devs:
        torch.cuda.synchronize(dev)

    def _run_rank_once(r: int) -> None:
        dev = devs[r]
        st = rank_state[r]
        w_r = rank_weights[r]
        vw = views_per_rank[r]
        with torch.cuda.device(dev):
            launch_trellismx_pre_ffn(
                mode="full_tail",
                o_attn=rank_o_attns[r],
                cos_sin=st["cos_sin"],
                wo_a_vals=w_r["wo_a_vals"],
                wo_a_scale_mma=w_r["wo_a_scale_mma"],
                wo_b_vals=w_r["wo_b_vals"],
                wo_b_scale_mma=w_r["wo_b_scale_mma"],
                resid0=st["resid0"],
                attn_post=st["attn_post"],
                attn_comb=st["attn_comb"],
                attn_pre=st["attn_pre"],
                fn=w_r["fn"],
                hc_scale=w_r["hc_scale"],
                hc_base=w_r["hc_base"],
                ffn_norm=w_r["ffn_norm"],
                resid1=st["resid1"],
                ffn_pre=st["ffn_pre"],
                ffn_post=st["ffn_post"],
                ffn_comb=st["ffn_comb"],
                y_norm_out=st["y_norm_cap"],
                w_router=w_r["w_router"],
                correction_bias=w_r["cb"],
                sh_gu_vals=w_r["sh_gu_vals"],
                sh_gu_scale_mma=w_r["sh_gu_scale_mma"],
                sh_dn_vals=w_r["sh_dn_vals"],
                sh_dn_scale_mma=w_r["sh_dn_scale_mma"],
                gate_up_suh=vw["gate_up_suh"],
                p8_packed_a=vw["packed_a"],
                p8_scale_flat=vw["scale_flat"],
                topk_ids_out=st["topk_ids"],
                topk_weights_out=st["topk_w"],
                shared_out=st["shared_out"],
                ws=st["ws"],
                num_experts=num_experts,
                top_k=top_k,
                intermediate=inter,
                oa=oa,
                max_rows=max_rows,
                allreduce_peer_ptrs=peer_ptrs_tensors[r],
                rank=r,
                world_size=world_size,
                p8_input_mode=p8_mode,
                p8_rp2_stride=vw["rp2_stride"],
                norm_eps=NORM_EPS,
                hc_eps=HC_EPS,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
                compiled=pre_compiled[r],
            )
            routes, _ = rts[r].run_routed_fc1_fc2(
                st["topk_w"],
                st["topk_ids"],
                scratch=scratches_fused[r],
                prepacked_input=True,
            )
            launch_trellismx_post_ffn(
                routes=routes,
                topk_weights=st["topk_w"],
                topk_ids=st["topk_ids"],
                down_svh=vw["down_svh"],
                shared_out=st["shared_out"],
                ws=st["ws"],
                combined_out=st["combined_out"],
                num_experts=num_experts,
                top_k=top_k,
                intermediate=inter,
                oa=oa,
                full_tail=True,
                max_rows=max_rows,
                fp16_route_output=fp16_route,
                allreduce_peer_ptrs=peer_ptrs_tensors[r],
                rank=r,
                world_size=world_size,
                pm_resid1=st["resid1"],
                pm_ffn_post=st["ffn_post"],
                pm_ffn_comb=st["ffn_comb"],
                pm_ffn_pre=st["ffn_pre"],
                pm_next_norm=w_r["next_norm"],
                pm_next_resid=st["next_resid"],
                pm_next_norm_out=st["next_norm_out"],
                pm_next_a_vals=st["next_a_vals"],
                pm_next_a_smma=st["next_a_smma"],
                pm_norm_eps=NORM_EPS,
                compiled=post_compiled[r],
            )

    # Run 3 consecutive eager epochs (tests epoch self-increment & clean ctrl reset).
    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _epoch in range(3):
            futs = [ex.submit(_run_rank_once, r) for r in range(world_size)]
            for f in futs:
                f.result()
            for dev in devs:
                torch.cuda.synchronize(dev)

    # Verify bit-identical outputs across both GPUs (canonical Push-v2 sum guarantees
    # bit-exactness across ranks; FP32 split-K router weights match within 1e-6 ULP).
    for key in (
        "resid1",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "topk_ids",
        "combined_out",
        "next_resid",
        "next_norm_out",
        "next_a_vals",
        "next_a_smma",
    ):
        t0 = rank_state[0][key].cpu()
        t1 = rank_state[1][key].cpu()
        assert torch.equal(t0, t1), (
            f"E={num_experts} M={m_tokens}: GPU0 vs GPU1 mismatch on {key}"
        )
    assert (
        float(
            (rank_state[0]["topk_w"].cpu() - rank_state[1]["topk_w"].cpu())
            .abs()
            .max()
            .item()
        )
        < 1e-4
    )

    # Verify numerical parity vs unfused 2-GPU reference!
    y_attn_locals = []
    for r in range(world_size):
        with torch.cuda.device(devs[r]):
            w_r = rank_weights[r]
            y_loc = _ref_attn_local(
                o_attn=rank_o_attns[r],
                cos_sin=rank_state[r]["cos_sin"],
                wo_a_q=w_r["wo_a_q"],
                wo_a_s=w_r["wo_a_s"],
                wo_b_q=w_r["wo_b_q"],
                wo_b_s=w_r["wo_b_s"],
                oa=oa,
            )
            y_attn_locals.append(y_loc.to(devs[0]))
    y_attn_ar_ref = (y_attn_locals[0].float() + y_attn_locals[1].float()).to(
        torch.bfloat16
    )
    r1_ref, fpre_ref, fpost_ref, fcomb_ref, y_norm_ref = _ref_mhc_and_xnorm(
        y_attn=y_attn_ar_ref,
        resid0=inp0["resid0"],
        attn_post=inp0["attn_post"],
        attn_comb=inp0["attn_comb"],
        attn_pre=inp0["attn_pre"],
        fn=w0["fn"],
        hc_scale=w0["hc_scale"],
        hc_base=w0["hc_base"],
        ffn_norm=w0["ffn_norm"],
    )
    assert _cos_sim(rank_state[0]["resid1"], r1_ref) > 0.999
    assert _cos_sim(rank_state[0]["y_norm_cap"], y_norm_ref) > 0.999

    ffn_locals = []
    for r in range(world_size):
        with torch.cuda.device(devs[r]):
            w_r = rank_weights[r]
            routed_r = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=devs[r])
            rts[r](
                rank_state[r]["y_norm_cap"],
                rank_state[r]["topk_w"],
                rank_state[r]["topk_ids"],
                out=routed_r,
                scratch=scratches_ref[r],
            )
            shared_r = _ref_shared_expert(
                rank_state[r]["y_norm_cap"],
                w_r["sh_gu_q"],
                w_r["sh_gu_s"],
                w_r["sh_dn_q"],
                w_r["sh_dn_s"],
                intermediate=inter,
            )
            torch.cuda.synchronize(devs[r])
            ffn_locals.append(
                (routed_r.float() + shared_r.float()).to(torch.bfloat16).to(devs[0])
            )
    ffn_ar_ref = (ffn_locals[0].float() + ffn_locals[1].float()).to(torch.bfloat16)
    assert _cos_sim(rank_state[0]["combined_out"], ffn_ar_ref) > 0.999

    nr_ref = mhc_ref.post_reference(
        ffn_ar_ref,
        rank_state[0]["resid1"],
        rank_state[0]["ffn_post"],
        rank_state[0]["ffn_comb"],
    )
    xc_next = (
        (rank_state[0]["ffn_pre"].unsqueeze(-1) * nr_ref.float())
        .sum(dim=1)
        .to(torch.bfloat16)
    )
    rs_next = torch.rsqrt(
        xc_next.float().square().mean(dim=-1, keepdim=True) + NORM_EPS
    )
    nn_ref = (w0["next_norm"].float() * (xc_next.float() * rs_next)).to(torch.bfloat16)
    assert _cos_sim(rank_state[0]["next_resid"], nr_ref) > 0.999
    assert _cos_sim(rank_state[0]["next_norm_out"], nn_ref) > 0.999

    # Capture 2-GPU CUDA Graph of the complete 3-stage pipeline and replay 20x!
    eager_snap = {
        k: rank_state[0][k].clone()
        for k in (
            "combined_out",
            "next_resid",
            "next_norm_out",
            "next_a_vals",
            "next_a_smma",
        )
    }
    streams = [torch.cuda.Stream(device=dev) for dev in devs]
    graphs = [torch.cuda.CUDAGraph() for _ in devs]

    def _capture_rank(r: int) -> None:
        with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]):
            with torch.cuda.graph(graphs[r], stream=streams[r]):
                _run_rank_once(r)

    for r in range(world_size):
        _capture_rank(r)
    for dev in devs:
        torch.cuda.synchronize(dev)

    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _ in range(20):
            futs = []
            for r in range(world_size):

                def _replay(idx: int) -> None:
                    with torch.cuda.device(devs[idx]), torch.cuda.stream(streams[idx]):
                        graphs[idx].replay()

                futs.append(ex.submit(_replay, r))
            for f in futs:
                f.result()
            for r in range(world_size):
                streams[r].synchronize()

    for k, ref_t in eager_snap.items():
        # Canonical Push-v2 sum guarantees bit-exactness across GPU0 and GPU1 after 20 replays.
        assert torch.equal(rank_state[0][k].cpu(), rank_state[1][k].cpu()), (
            f"CUDA graph GPU0 vs GPU1 mismatch on {k}"
        )
        if k in ("combined_out", "next_resid", "next_norm_out"):
            assert _cos_sim(rank_state[0][k], ref_t) > 0.9999, (
                f"CUDA graph drift on {k}: cos_sim={_cos_sim(rank_state[0][k], ref_t)}"
            )
    deq_eager = _dequant_mxfp8_mma_input(
        eager_snap["next_a_vals"], eager_snap["next_a_smma"]
    )
    deq_graph = _dequant_mxfp8_mma_input(
        rank_state[0]["next_a_vals"], rank_state[0]["next_a_smma"]
    )
    assert _cos_sim(deq_graph, deq_eager) > 0.9999


# -----------------------------------------------------------------------------
# Host-side contract, guard, and public-facade unit tests (CPU + optional CUDA)
# -----------------------------------------------------------------------------


def test_trellismx_pre_ffn_rejects_undersized_grid_ctas():
    """Guard lower-SM GPUs / green contexts against cooperative deadlock."""
    from b12x.moe._shared.kernels.trellismx_persistent_layer import (
        TrellisMXPostFFNMegakernel,
        TrellisMXPreFFNMegakernel,
    )

    for kwargs in (
        {"num_experts": 384, "sm_count": 48, "ctas_per_sm": 2},  # 96 < 160
        {"num_experts": 384, "sm_count": 84, "ctas_per_sm": 1},  # 84 < 160
        {"num_experts": 384, "sm_count": 60, "ctas_per_sm": 2},  # 120 < 160
        {"num_experts": 128, "sm_count": 50, "ctas_per_sm": 2},  # 100 < 120
        {"num_experts": 128, "sm_count": 10, "ctas_per_sm": 1, "max_rows": 96},
    ):
        with pytest.raises(ValueError, match="grid_ctas"):
            TrellisMXPreFFNMegakernel(**kwargs)

    # Valid grids must construct cleanly.
    k_target = TrellisMXPreFFNMegakernel(
        num_experts=384, sm_count=80, ctas_per_sm=2, max_rows=16
    )
    assert k_target.grid_ctas == 160
    k_draft = TrellisMXPreFFNMegakernel(
        num_experts=128, sm_count=60, ctas_per_sm=2, max_rows=96
    )
    assert k_draft.grid_ctas == 120

    with pytest.raises(ValueError, match="sm_count"):
        TrellisMXPostFFNMegakernel(sm_count=0)


def test_persistent_shared_validators_and_executor_helper():
    """Shared launch validators and executor materialization cover all edge cases."""
    from b12x.moe._shared.kernels.persistent_layer import (
        materialize_default_executor,
        validate_positions_tensor,
        validate_rank_and_world_size,
        validate_sh_dn_k_stride,
    )

    assert validate_rank_and_world_size(0, 1) == (0, 1)
    assert validate_rank_and_world_size(2, 3) == (2, 3)
    with pytest.raises(ValueError, match="world_size"):
        validate_rank_and_world_size(0, 5)
    with pytest.raises(ValueError, match="rank"):
        validate_rank_and_world_size(1, 1)
    with pytest.raises(ValueError, match="rank"):
        validate_rank_and_world_size(-1, 2)
    with pytest.raises(ValueError, match="rank"):
        validate_rank_and_world_size(2, 2)

    dummy = torch.empty((4,), dtype=torch.uint8)
    assert validate_positions_tensor(None, 4, dummy) == (0, dummy)
    pos64 = torch.arange(4, dtype=torch.int64)
    assert validate_positions_tensor(pos64, 4, dummy) == (1, pos64)
    pos32 = torch.arange(8, dtype=torch.int32)
    assert validate_positions_tensor(pos32, 4, dummy) == (2, pos32)
    with pytest.raises(ValueError, match="positions"):
        validate_positions_tensor(torch.arange(2, dtype=torch.int64), 4, dummy)
    with pytest.raises(ValueError, match="positions"):
        validate_positions_tensor(torch.arange(8, dtype=torch.int64)[::2], 4, dummy)
    with pytest.raises(ValueError, match="positions"):
        validate_positions_tensor(torch.zeros((2, 4), dtype=torch.int64), 4, dummy)
    with pytest.raises(ValueError, match="int64 or int32"):
        validate_positions_tensor(torch.arange(4, dtype=torch.float32), 4, dummy)

    sh_dn = torch.empty((5120, 768), dtype=torch.uint8)
    assert validate_sh_dn_k_stride(768, sh_dn) == 768
    sh_dn_pad = torch.empty((5120, 896), dtype=torch.uint8)
    assert validate_sh_dn_k_stride(768, sh_dn_pad) == 896
    with pytest.raises(ValueError, match="sh_dn_k_stride"):
        validate_sh_dn_k_stride(768, torch.empty((5120, 800), dtype=torch.uint8))
    with pytest.raises(ValueError, match="row-major"):
        validate_sh_dn_k_stride(768, sh_dn.t())

    class _FakeCompiled:
        def __init__(self):
            self._default_executor = None
            self.calls = 0

        def to(self, target):
            self.calls += 1
            return ("exec", target)

    fake = _FakeCompiled()
    materialize_default_executor(fake)
    materialize_default_executor(fake)
    assert fake.calls == 1
    assert fake._default_executor == ("exec", None)

    class _FailingCompiled:
        _default_executor = None

        def to(self, target):
            raise RuntimeError("transient")

    failing = _FailingCompiled()
    with pytest.warns(RuntimeWarning, match="transient"):
        materialize_default_executor(failing)
    assert failing._default_executor is None


def test_make_csf_readers_branchless_compat():
    """make_csf_readers works both with and without branchless CsfInlineReader support."""
    import inspect

    from b12x._lib.quant.csf_inline import CsfInlineReader
    from b12x.moe._shared.kernels.persistent_layer._csf import (
        CSF_INLINE_SUPPORTS_BRANCHLESS,
        make_csf_readers,
    )

    expected_branchless = (
        "branchless" in inspect.signature(CsfInlineReader.__init__).parameters
    )
    assert CSF_INLINE_SUPPORTS_BRANCHLESS is expected_branchless
    w13, w2 = make_csf_readers(384, 768)
    assert w13.plane.rows == 1536 and w2.plane.rows == 5120
    if expected_branchless:
        assert w13.branchless is True and w2.branchless is True


def test_pack_peer_ptrs_tensor_guards(monkeypatch):
    """pack_peer_ptrs_tensor validates world_size, null pointers, capture safety, and device."""
    from b12x.moe import persistent
    from b12x.moe._shared.kernels.persistent_layer import (
        attach_compiled_meta,
        persistent_layer_workspace_layout,
        resolve_cuda_device_index,
        validate_compiled_meta,
    )
    from b12x.moe._shared.kernels.trellismx_persistent_layer import (
        trellismx_persistent_layer_workspace_layout,
    )

    # Public facade smoke checks & regime-selector alias identity (CPU-safe).
    assert persistent.resolve_regime_max_rows is persistent.resolve_layer_max_rows
    assert persistent.resolve_layer_max_rows(1) == 8
    assert persistent.resolve_layer_max_rows(16) == 16
    assert persistent.resolve_layer_max_rows(96) == 96
    assert persistent.default_oa_for_intermediate(768) == 3072
    assert persistent.default_trellismx_oa_for_intermediate(2304) == 8192
    assert persistent.persistent_ffn_workspace_nbytes(768, 8) > 0
    assert persistent.persistent_layer_workspace_nbytes(768, 16) > 0
    assert persistent.trellismx_persistent_layer_workspace_nbytes(1152, 16) > 0
    assert persistent.persistent_layer_inbox_nbytes(96, 2) > 0

    # Workspace layout caching returns fresh mutable copies matching nbytes.
    lay_a = persistent_layer_workspace_layout(768, 16, oa=3072, full_tail=True)
    lay_b = persistent_layer_workspace_layout(768, 16, oa=3072, full_tail=True)
    assert lay_a == lay_b and lay_a is not lay_b
    assert lay_a["total"][1] == persistent.persistent_layer_workspace_nbytes(
        768, 16, oa=3072, full_tail=True
    )
    tlay_a = trellismx_persistent_layer_workspace_layout(
        1152, 16, oa=4096, full_tail=True
    )
    tlay_b = trellismx_persistent_layer_workspace_layout(
        1152, 16, oa=4096, full_tail=True
    )
    assert tlay_a == tlay_b and tlay_a is not tlay_b
    assert tlay_a["total"][1] == persistent.trellismx_persistent_layer_workspace_nbytes(
        1152, 16, oa=4096, full_tail=True
    )

    # resolve_cuda_device_index rejects non-CUDA devices and resolves cuda without index.
    with pytest.raises(ValueError, match="CUDA device"):
        resolve_cuda_device_index(torch.device("cpu"))
    with pytest.raises(ValueError, match="ordinal"):
        resolve_cuda_device_index(-1)
    with pytest.raises(ValueError, match="bool"):
        resolve_cuda_device_index(True)
    assert resolve_cuda_device_index(torch.device("cuda:3")) == 3
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert resolve_cuda_device_index(torch.device("cuda")) == 2
    assert resolve_cuda_device_index(None) == 2

    # pack_peer_ptrs_tensor rejects empty, short, >4, null-pointer, and capture-time inputs.
    with pytest.raises(ValueError, match="non-empty"):
        persistent.pack_peer_ptrs_tensor([], torch.device("cuda:0"))
    with pytest.raises(ValueError, match="at most 4"):
        persistent.pack_peer_ptrs_tensor([1, 2, 3, 4, 5], torch.device("cuda:0"))
    with pytest.raises(ValueError, match="must match world_size"):
        persistent.pack_peer_ptrs_tensor(
            [111, 222], torch.device("cuda:0"), world_size=4
        )
    with pytest.raises(ValueError, match="null"):
        persistent.pack_peer_ptrs_tensor([111, 0], torch.device("cuda:0"), world_size=2)

    # Compile-metadata validator catches kind & specialization mismatches.
    class _TaggedHandle:
        pass

    h = attach_compiled_meta(
        _TaggedHandle(),
        "w4a8_persistent_layer",
        {"mode": "full_tail", "fuse_post_mhc": False, "world_size": 2},
    )
    validate_compiled_meta(
        h,
        "w4a8_persistent_layer",
        {"mode": "full_tail", "fuse_post_mhc": False, "world_size": 2},
    )
    with pytest.raises(ValueError, match="kind mismatch"):
        validate_compiled_meta(h, "trellismx_post_ffn", {"fuse_post_mhc": False})
    with pytest.raises(ValueError, match="fuse_post_mhc"):
        validate_compiled_meta(
            h,
            "w4a8_persistent_layer",
            {"mode": "full_tail", "fuse_post_mhc": True, "world_size": 2},
        )

    # Launcher contiguity & ffn_norm dtype guards (CPU-safe before any kernel launch).
    noncontig = torch.empty((2, LAYER_HIDDEN * 2), dtype=torch.bfloat16)[:, ::2]
    dummy_u8 = torch.empty((16,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="contiguous"):
        persistent.launch_w4a8_persistent_layer(
            mode="ffn_only",
            w_router=dummy_u8,
            correction_bias=dummy_u8,
            w13_rp=dummy_u8,
            w13_sfb=dummy_u8,
            w2_rp=dummy_u8,
            w2_sfb=dummy_u8,
            sh_gu_vals=dummy_u8,
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=dummy_u8,
            sh_dn_scale_mma=dummy_u8,
            ws=dummy_u8,
            combined_out=noncontig,
        )
    with pytest.raises(ValueError, match="contiguous"):
        persistent.launch_trellismx_post_ffn(
            routes=dummy_u8,
            topk_weights=dummy_u8,
            topk_ids=dummy_u8,
            ws=dummy_u8,
            combined_out=noncontig,
        )
    with pytest.raises(ValueError, match="contiguous"):
        persistent.launch_trellismx_pre_ffn(
            mode="ffn_only",
            w_router=dummy_u8,
            correction_bias=dummy_u8,
            sh_gu_vals=dummy_u8,
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=dummy_u8,
            sh_dn_scale_mma=dummy_u8,
            gate_up_suh=dummy_u8,
            p8_packed_a=dummy_u8,
            p8_scale_flat=dummy_u8,
            topk_ids_out=dummy_u8,
            topk_weights_out=dummy_u8,
            shared_out=noncontig,
            ws=dummy_u8,
        )
    ws_tmx = torch.empty(
        (
            persistent.trellismx_persistent_layer_workspace_nbytes(
                1152, 8, full_tail=True
            ),
        ),
        dtype=torch.uint8,
    )
    with pytest.raises(ValueError, match="ffn_norm must be bfloat16 or float32"):
        persistent.launch_trellismx_pre_ffn(
            mode="full_tail",
            o_attn=torch.empty((1, 16384), dtype=torch.bfloat16),
            cos_sin=torch.empty((1, 64), dtype=torch.float32),
            wo_a_vals=dummy_u8,
            wo_a_scale_mma=dummy_u8,
            wo_b_vals=dummy_u8,
            wo_b_scale_mma=dummy_u8,
            resid0=dummy_u8,
            attn_post=dummy_u8,
            attn_comb=dummy_u8,
            attn_pre=dummy_u8,
            fn=dummy_u8,
            hc_scale=dummy_u8,
            hc_base=dummy_u8,
            ffn_norm=torch.empty((LAYER_HIDDEN,), dtype=torch.float16),
            resid1=dummy_u8,
            ffn_pre=dummy_u8,
            ffn_post=dummy_u8,
            ffn_comb=dummy_u8,
            w_router=torch.empty((384, LAYER_HIDDEN), dtype=torch.bfloat16),
            correction_bias=dummy_u8,
            sh_gu_vals=torch.empty((2304, LAYER_HIDDEN), dtype=torch.uint8),
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=torch.empty((LAYER_HIDDEN, 1152), dtype=torch.uint8),
            sh_dn_scale_mma=dummy_u8,
            gate_up_suh=dummy_u8,
            p8_packed_a=dummy_u8,
            p8_scale_flat=dummy_u8,
            topk_ids_out=torch.empty((1, 6), dtype=torch.int32),
            topk_weights_out=torch.empty((1, 6), dtype=torch.float32),
            shared_out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
            ws=ws_tmx,
        )

    # Restore real current_device before CUDA checks.
    monkeypatch.undo()
    if not torch.cuda.is_available():
        return

    dev0 = torch.device("cuda:0")
    packed = persistent.pack_peer_ptrs_tensor([111, 222], dev0, world_size=2)
    assert packed.device == dev0 and packed.dtype == torch.int64 and packed.numel() == 4
    # Pre-packed CUDA tensor returns the exact same tensor (no copy / no sync).
    assert persistent.pack_peer_ptrs_tensor(packed, dev0, world_size=2) is packed

    # Simulated CUDA-graph capture must reject sequence and CPU-tensor inputs,
    # while still accepting a pre-packed CUDA tensor.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert persistent.pack_peer_ptrs_tensor(packed, dev0, world_size=2) is packed
    with pytest.raises(RuntimeError, match="CUDA-graph capture"):
        persistent.pack_peer_ptrs_tensor([111, 222], dev0, world_size=2)
    with pytest.raises(RuntimeError, match="CUDA-graph capture"):
        persistent.pack_peer_ptrs_tensor(
            torch.tensor([111, 222, 111, 111], dtype=torch.int64), dev0, world_size=2
        )
    monkeypatch.undo()

    # Undersized CUDA tensor must raise ValueError rather than D2H sync.
    short_cuda = torch.tensor([111, 222], dtype=torch.int64, device=dev0)
    with pytest.raises(ValueError, match="at least 4 elements"):
        persistent.pack_peer_ptrs_tensor(short_cuda, dev0, world_size=2)

    # Non-contiguous CUDA tensor must raise ValueError.
    noncontig_cuda = torch.arange(8, dtype=torch.int64, device=dev0)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        persistent.pack_peer_ptrs_tensor(noncontig_cuda, dev0, world_size=2)

    # Mismatched compiled= handle on real launchers rejects before kernel dispatch.
    mismatched_post = attach_compiled_meta(
        _TaggedHandle(),
        "trellismx_post_ffn",
        {
            "device_index": 0,
            "num_experts": 384,
            "top_k": 6,
            "max_rows": 8,
            "ctas_per_sm": 2,
            "sm_count": 188,
            "world_size": 1,
            "fp16_route_output": False,
            "has_shared_out": True,
            "fuse_post_mhc": True,
            "use_pdl": True,
        },
    )
    ws_cuda = torch.zeros(
        (
            persistent.trellismx_persistent_layer_workspace_nbytes(
                1152, 8, full_tail=False
            ),
        ),
        dtype=torch.uint8,
        device=dev0,
    )
    with pytest.raises(ValueError, match="fuse_post_mhc"):
        persistent.launch_trellismx_post_ffn(
            routes=torch.empty((1, 6, LAYER_HIDDEN), dtype=torch.float32, device=dev0),
            topk_weights=torch.empty((1, 6), dtype=torch.float32, device=dev0),
            topk_ids=torch.empty((1, 6), dtype=torch.int32, device=dev0),
            shared_out=torch.empty(
                (1, LAYER_HIDDEN), dtype=torch.bfloat16, device=dev0
            ),
            ws=ws_cuda,
            combined_out=torch.empty(
                (1, LAYER_HIDDEN), dtype=torch.bfloat16, device=dev0
            ),
            full_tail=False,
            max_rows=8,
            compiled=mismatched_post,
        )

    mismatched_layer = attach_compiled_meta(
        _TaggedHandle(),
        "w4a8_persistent_layer",
        {
            "device_index": 0,
            "mode": "ffn_only",
            "num_experts": 384,
            "top_k": 6,
            "intermediate": 768,
            "oa": 3072,
            "max_rows": 8,
            "ctas_per_sm": 2,
            "sm_count": 188,
            "csf_inline": False,
            "world_size": 1,
            "fuse_post_mhc": True,
            "score_func": "sqrtsoftplus",
            "use_pdl": True,
            "two_shot_w0_min": 16,
            "two_shot_w1_min": 129,
        },
    )
    ws_w4a8 = torch.zeros(
        (
            persistent.persistent_layer_workspace_nbytes(
                768, 8, oa=3072, full_tail=False
            ),
        ),
        dtype=torch.uint8,
        device=dev0,
    )
    with pytest.raises(ValueError, match="fuse_post_mhc"):
        persistent.launch_w4a8_persistent_layer(
            mode="ffn_only",
            y_norm=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16, device=dev0),
            w_router=torch.empty(
                (384, LAYER_HIDDEN), dtype=torch.bfloat16, device=dev0
            ),
            correction_bias=torch.empty((384,), dtype=torch.float32, device=dev0),
            w13_rp=torch.empty((16,), dtype=torch.uint8, device=dev0),
            w13_sfb=torch.empty((16,), dtype=torch.uint8, device=dev0),
            w2_rp=torch.empty((16,), dtype=torch.uint8, device=dev0),
            w2_sfb=torch.empty((16,), dtype=torch.uint8, device=dev0),
            sh_gu_vals=torch.empty(
                (1536, LAYER_HIDDEN), dtype=torch.uint8, device=dev0
            ),
            sh_gu_scale_mma=torch.empty((16,), dtype=torch.uint8, device=dev0),
            sh_dn_vals=torch.empty((LAYER_HIDDEN, 768), dtype=torch.uint8, device=dev0),
            sh_dn_scale_mma=torch.empty((16,), dtype=torch.uint8, device=dev0),
            ws=ws_w4a8,
            combined_out=torch.empty(
                (1, LAYER_HIDDEN), dtype=torch.bfloat16, device=dev0
            ),
            max_rows=8,
            compiled=mismatched_layer,
        )

    # Wrong CUDA device must raise ValueError when >=2 GPUs are visible.
    if torch.cuda.device_count() >= 2:
        dev1 = torch.device("cuda:1")
        with pytest.raises(ValueError, match="expected"):
            persistent.pack_peer_ptrs_tensor(packed, dev1, world_size=2)


def test_persistent_host_guards_and_compile_planning():
    """CPU unit tests for o_attn/cos_sin bounds, compiled meta completeness,
    DeferredCuTeKernel planning safety, and partial pm_* rejection.
    """
    from b12x._lib.compile_plan import (
        CompiledCuTeProgram,
        DeferredCuTeKernel,
        ProgramKey,
        plan_compilations,
    )
    from b12x.moe import persistent
    from b12x.moe._shared.kernels.persistent_layer import (
        attach_compiled_meta,
        materialize_default_executor,
        validate_compiled_meta,
        validate_full_tail_attn_inputs,
    )

    # 1. o_attn & cos_sin validation (shared helper + TrellisMX Pre-FFN + W4A8 Layer).
    valid_o = torch.empty((2, 16384), dtype=torch.bfloat16)
    valid_cs = torch.empty((2, 64), dtype=torch.float32)
    assert validate_full_tail_attn_inputs(valid_o, valid_cs, 2, 4096) == 16384
    with pytest.raises(ValueError, match="o_attn must have shape >="):
        validate_full_tail_attn_inputs(
            torch.empty((2, 4096), dtype=torch.bfloat16), valid_cs, 2, 4096
        )
    with pytest.raises(ValueError, match="stride\\(1\\)==1"):
        validate_full_tail_attn_inputs(
            torch.empty((2, 32768), dtype=torch.bfloat16)[:, ::2], valid_cs, 2, 4096
        )
    with pytest.raises(ValueError, match="o_stride must be >="):
        validate_full_tail_attn_inputs(valid_o, valid_cs, 2, 4096, o_stride=8192)
    with pytest.raises(ValueError, match="cos_sin must be contiguous"):
        validate_full_tail_attn_inputs(
            valid_o, torch.empty((2, 128), dtype=torch.float32)[:, ::2], 2, 4096
        )

    dummy_u8 = torch.empty((16,), dtype=torch.uint8)
    ws_tmx_full = torch.empty(
        (
            persistent.trellismx_persistent_layer_workspace_nbytes(
                1152, 8, full_tail=True
            ),
        ),
        dtype=torch.uint8,
    )
    tmx_full_kwargs = dict(
        mode="full_tail",
        o_attn=torch.empty(
            (1, 4096), dtype=torch.bfloat16
        ),  # 4x undersized for oa=4096
        cos_sin=torch.empty((1, 64), dtype=torch.float32),
        wo_a_vals=dummy_u8,
        wo_a_scale_mma=dummy_u8,
        wo_b_vals=dummy_u8,
        wo_b_scale_mma=dummy_u8,
        resid0=dummy_u8,
        attn_post=dummy_u8,
        attn_comb=dummy_u8,
        attn_pre=dummy_u8,
        fn=dummy_u8,
        hc_scale=dummy_u8,
        hc_base=dummy_u8,
        ffn_norm=torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16),
        resid1=dummy_u8,
        ffn_pre=dummy_u8,
        ffn_post=dummy_u8,
        ffn_comb=dummy_u8,
        w_router=torch.empty((384, LAYER_HIDDEN), dtype=torch.bfloat16),
        correction_bias=dummy_u8,
        sh_gu_vals=torch.empty((2304, LAYER_HIDDEN), dtype=torch.uint8),
        sh_gu_scale_mma=dummy_u8,
        sh_dn_vals=torch.empty((LAYER_HIDDEN, 1152), dtype=torch.uint8),
        sh_dn_scale_mma=dummy_u8,
        gate_up_suh=dummy_u8,
        p8_packed_a=dummy_u8,
        p8_scale_flat=dummy_u8,
        topk_ids_out=torch.empty((1, 6), dtype=torch.int32),
        topk_weights_out=torch.empty((1, 6), dtype=torch.float32),
        shared_out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
        ws=ws_tmx_full,
    )
    with pytest.raises(ValueError, match="o_attn must have shape >="):
        persistent.launch_trellismx_pre_ffn(**tmx_full_kwargs)

    # 2. validate_compiled_meta: missing keys, untagged CompiledCuTeProgram/DeferredCuTeKernel,
    #    and ctas_per_sm / sm_count / two_shot_w*_min mismatches.
    prog_key = ProgramKey("cute", "test.other.kernel", "other")
    untagged_prog = CompiledCuTeProgram(object(), prog_key)
    untagged_deferred = DeferredCuTeKernel(prog_key, ("mem", 0))
    with pytest.raises(ValueError, match="missing persistent specialization metadata"):
        validate_compiled_meta(
            untagged_prog, "w4a8_persistent_layer", {"ctas_per_sm": 2}
        )
    with pytest.raises(ValueError, match="missing persistent specialization metadata"):
        validate_compiled_meta(
            untagged_deferred, "trellismx_pre_ffn", {"ctas_per_sm": 2}
        )

    class _Tagged:
        pass

    partial_meta = attach_compiled_meta(
        _Tagged(), "w4a8_persistent_layer", {"mode": "ffn_only"}
    )
    with pytest.raises(ValueError, match="ctas_per_sm.*<missing>"):
        validate_compiled_meta(
            partial_meta,
            "w4a8_persistent_layer",
            {"mode": "ffn_only", "ctas_per_sm": 2},
        )
    full_meta = attach_compiled_meta(
        _Tagged(),
        "w4a8_persistent_layer",
        {
            "ctas_per_sm": 1,
            "sm_count": 188,
            "two_shot_w0_min": 16,
            "two_shot_w1_min": 129,
        },
    )
    with pytest.raises(ValueError, match="ctas_per_sm"):
        validate_compiled_meta(
            full_meta,
            "w4a8_persistent_layer",
            {
                "ctas_per_sm": 2,
                "sm_count": 188,
                "two_shot_w0_min": 16,
                "two_shot_w1_min": 129,
            },
        )
    with pytest.raises(ValueError, match="two_shot_w0_min"):
        validate_compiled_meta(
            full_meta,
            "w4a8_persistent_layer",
            {
                "ctas_per_sm": 1,
                "sm_count": 188,
                "two_shot_w0_min": 32,
                "two_shot_w1_min": 129,
            },
        )
    with pytest.raises(ValueError, match="sm_count"):
        validate_compiled_meta(
            full_meta,
            "w4a8_persistent_layer",
            {
                "ctas_per_sm": 1,
                "sm_count": 160,
                "two_shot_w0_min": 16,
                "two_shot_w1_min": 129,
            },
        )

    # 3. materialize_default_executor must never touch DeferredCuTeKernel or execute under planning().
    deferred = DeferredCuTeKernel(prog_key, ("mem", 1))
    materialize_default_executor(deferred)
    with plan_compilations():
        materialize_default_executor(deferred)

        class _PlanningTrap:
            def to(self, _target):
                raise AssertionError("must not materialize during plan_compilations()")

        materialize_default_executor(_PlanningTrap())

    # 4. Partial pm_* tensors must raise ValueError instead of silently disabling post-mHC/MXFP8.
    ws_w4a8_ffn = torch.empty(
        (
            persistent.persistent_layer_workspace_nbytes(
                768, 8, oa=3072, full_tail=False
            ),
        ),
        dtype=torch.uint8,
    )
    w4a8_base = dict(
        mode="ffn_only",
        y_norm=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
        w_router=torch.empty((384, LAYER_HIDDEN), dtype=torch.bfloat16),
        correction_bias=dummy_u8,
        w13_rp=dummy_u8,
        w13_sfb=dummy_u8,
        w2_rp=dummy_u8,
        w2_sfb=dummy_u8,
        sh_gu_vals=torch.empty((1536, LAYER_HIDDEN), dtype=torch.uint8),
        sh_gu_scale_mma=dummy_u8,
        sh_dn_vals=torch.empty((LAYER_HIDDEN, 768), dtype=torch.uint8),
        sh_dn_scale_mma=dummy_u8,
        ws=ws_w4a8_ffn,
        combined_out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
        max_rows=8,
    )
    with pytest.raises(ValueError, match="fused post-FFN mHC requires tensors"):
        persistent.launch_w4a8_persistent_layer(
            **w4a8_base,
            pm_next_norm=torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="pm_next_a_vals and pm_next_a_smma"):
        persistent.launch_w4a8_persistent_layer(
            **w4a8_base,
            pm_resid1=dummy_u8,
            pm_ffn_post=dummy_u8,
            pm_ffn_comb=dummy_u8,
            pm_ffn_pre=dummy_u8,
            pm_next_norm=torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16),
            pm_next_resid=dummy_u8,
            pm_next_norm_out=dummy_u8,
            pm_next_a_vals=dummy_u8,
        )

    ws_tmx_post = torch.empty(
        (
            persistent.trellismx_persistent_layer_workspace_nbytes(
                1152, 8, full_tail=False
            ),
        ),
        dtype=torch.uint8,
    )
    tmx_post_base = dict(
        routes=dummy_u8,
        topk_weights=dummy_u8,
        topk_ids=torch.empty((1, 6), dtype=torch.int32),
        shared_out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
        ws=ws_tmx_post,
        combined_out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
        full_tail=False,
        max_rows=8,
    )
    with pytest.raises(ValueError, match="fused post-FFN mHC requires tensors"):
        persistent.launch_trellismx_post_ffn(
            **tmx_post_base,
            pm_next_norm=torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="pm_next_a_vals and pm_next_a_smma"):
        persistent.launch_trellismx_post_ffn(
            **tmx_post_base,
            pm_resid1=dummy_u8,
            pm_ffn_post=dummy_u8,
            pm_ffn_comb=dummy_u8,
            pm_ffn_pre=dummy_u8,
            pm_next_norm=torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16),
            pm_next_resid=dummy_u8,
            pm_next_norm_out=dummy_u8,
            pm_next_a_smma=dummy_u8,
        )

    # W4A8 persistent FFN: partial post_mhc dict & symmetric compiled= parameter check.
    import inspect

    assert (
        "compiled"
        in inspect.signature(persistent.launch_w4a8_persistent_ffn).parameters
    )
    ws_ffn = torch.empty(
        (persistent.persistent_ffn_workspace_nbytes(768, 8),), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="post_mhc requires non-None tensors"):
        persistent.launch_w4a8_persistent_ffn(
            y_norm=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
            w_router=torch.empty((384, LAYER_HIDDEN), dtype=torch.bfloat16),
            correction_bias=dummy_u8,
            w13_rp=dummy_u8,
            w13_sfb=dummy_u8,
            w2_rp=dummy_u8,
            w2_sfb=dummy_u8,
            sh_gu_vals=torch.empty((1536, LAYER_HIDDEN), dtype=torch.uint8),
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=torch.empty((LAYER_HIDDEN, 768), dtype=torch.uint8),
            sh_dn_scale_mma=dummy_u8,
            workspace=ws_ffn,
            out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
            top_k=6,
            routed_scaling_factor=1.0,
            max_rows=8,
            post_mhc={"next_norm": torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16)},
        )
    with pytest.raises(ValueError, match="next_a_vals.*next_a_smma"):
        persistent.launch_w4a8_persistent_ffn(
            y_norm=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
            w_router=torch.empty((384, LAYER_HIDDEN), dtype=torch.bfloat16),
            correction_bias=dummy_u8,
            w13_rp=dummy_u8,
            w13_sfb=dummy_u8,
            w2_rp=dummy_u8,
            w2_sfb=dummy_u8,
            sh_gu_vals=torch.empty((1536, LAYER_HIDDEN), dtype=torch.uint8),
            sh_gu_scale_mma=dummy_u8,
            sh_dn_vals=torch.empty((LAYER_HIDDEN, 768), dtype=torch.uint8),
            sh_dn_scale_mma=dummy_u8,
            workspace=ws_ffn,
            out=torch.empty((1, LAYER_HIDDEN), dtype=torch.bfloat16),
            top_k=6,
            routed_scaling_factor=1.0,
            max_rows=8,
            post_mhc={
                "resid1": dummy_u8,
                "ffn_post": dummy_u8,
                "ffn_comb": dummy_u8,
                "ffn_pre": dummy_u8,
                "next_norm": torch.empty((LAYER_HIDDEN,), dtype=torch.bfloat16),
                "next_resid": dummy_u8,
                "next_norm_out": dummy_u8,
                "next_a_vals": dummy_u8,
            },
        )
