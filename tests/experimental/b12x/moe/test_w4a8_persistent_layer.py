"""End-to-end numerical parity, CUDA-graph determinism, and real 3-GPU Push-v2 tests
for the unified SM120 CuTe DSL persistent full-tail layer megakernel (`w4a8_persistent_layer.py`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

from b12x.gemm.blockscaled import pack_weight
from b12x.moe._shared.kernels.persistent_layer import (
    LAYER_HC,
    LAYER_HDIM,
    LAYER_HIDDEN,
    LAYER_MIX,
    LAYER_OAK,
    LAYER_ROPE_DIM,
    LAYER_ROPE_HALF,
    allocate_push_v2_inbox,
    default_oa_for_intermediate,
    pack_peer_ptrs_tensor,
)
from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
    launch_w4a8_persistent_ffn,
    persistent_ffn_workspace_nbytes,
)
from b12x.moe._shared.kernels.w4a8_persistent_layer import (
    compile_w4a8_persistent_layer,
    launch_w4a8_persistent_layer,
    persistent_layer_workspace_nbytes,
    resolve_layer_max_rows,
)
from b12x.testing import mhc as mhc_ref
from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
    E2M1_LUT,
    ROUTED_SCALE,
    SWIGLU_LIMIT,
    _dequant_mxfp8_2d,
    _enable_p2p_all,
    _make_layer,
    _quant_dequant_mxfp8,
    _ref_ffn,
    _require_sm120_188sm,
)

H = LAYER_HIDDEN
NORM_EPS = 1e-6
HC_EPS = 1e-6


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            a.float().flatten().unsqueeze(0),
            b.float().flatten().unsqueeze(0),
        ).item()
    )


def _dequant_mxfp8_mma_input(
    a_vals: torch.Tensor, a_smma: torch.Tensor
) -> torch.Tensor:
    """Dequantize dense [M, H] FP8 E4M3 + MMA-swizzled UE8M0 scales back to FP32."""
    m, k = a_vals.shape
    num_tk = k // 128
    vals = a_vals.float().reshape(m, k // 32, 32)
    smma = a_smma.view(torch.uint8)
    tile_m_stride = num_tk * 512
    sf = torch.empty((m, k // 32), dtype=torch.uint8, device=a_vals.device)
    for tok in range(m):
        tm = tok // 128
        r32 = tok & 31
        r4 = (tok >> 5) & 3
        for g in range(k // 32):
            tk = g // 4
            k4 = g & 3
            off = tm * tile_m_stride + tk * 512 + r32 * 16 + r4 * 4 + k4
            sf[tok, g] = smma[off]
    scales = torch.where(
        sf > 0,
        torch.ldexp(torch.ones_like(sf, dtype=torch.float32), sf.to(torch.int32) - 127),
        torch.zeros_like(sf, dtype=torch.float32),
    )
    return (vals * scales.unsqueeze(-1)).reshape(m, k)


def _make_attn_weights(
    oa: int, device: torch.device, seed: int
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    wo_a_q = (
        torch.randn((oa, LAYER_OAK), dtype=torch.bfloat16, device=device, generator=g)
        * 0.08
    ).to(torch.float8_e4m3fn)
    wo_a_s = torch.randint(
        125, 130, (oa, LAYER_OAK // 32), dtype=torch.uint8, device=device, generator=g
    )
    wo_a_w = pack_weight(wo_a_q, wo_a_s, recipe="mxfp8")

    wo_b_q = (
        torch.randn((H, oa), dtype=torch.bfloat16, device=device, generator=g) * 0.08
    ).to(torch.float8_e4m3fn)
    wo_b_s = torch.randint(
        125, 130, (H, oa // 32), dtype=torch.uint8, device=device, generator=g
    )
    wo_b_w = pack_weight(wo_b_q, wo_b_s, recipe="mxfp8")
    return {
        "wo_a_q": wo_a_q,
        "wo_a_s": wo_a_s,
        "wo_a_vals": wo_a_w.weight.values,
        "wo_a_scale_mma": wo_a_w.weight.scale_mma,
        "wo_b_q": wo_b_q,
        "wo_b_s": wo_b_s,
        "wo_b_vals": wo_b_w.weight.values,
        "wo_b_scale_mma": wo_b_w.weight.scale_mma,
    }


def _make_full_layer_bundle(
    num_experts: int,
    intermediate: int,
    device: torch.device,
    seed: int = 12345,
) -> dict:
    oa = default_oa_for_intermediate(intermediate)
    torch.manual_seed(seed)
    ffn = _make_layer(num_experts, device, intermediate=intermediate, sh_dn_k_align=64)
    attn = _make_attn_weights(oa, device, seed=seed + 777)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 999)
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
    ffn_norm_bf16 = (
        torch.randn((H,), dtype=torch.bfloat16, device=device, generator=g) * 0.25 + 1.0
    ).contiguous()
    ffn_norm_f32 = ffn_norm_bf16.float().contiguous()
    return {
        **ffn,
        **attn,
        "oa": oa,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "ffn_norm_bf16": ffn_norm_bf16,
        "ffn_norm_f32": ffn_norm_f32,
    }


def _ref_attn_local(
    *,
    o_attn: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_q: torch.Tensor,
    wo_a_s: torch.Tensor,
    wo_b_q: torch.Tensor,
    wo_b_s: torch.Tensor,
    oa: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference invRoPE + grouped wo_a + MXFP8 quant + wo_b -> local BF16 [M, 5120]."""
    m = o_attn.shape[0]
    num_o_groups = oa // 1024
    o_f = o_attn[:, : num_o_groups * LAYER_OAK].float().clone()
    if valid_mask is not None:
        o_f = o_f * valid_mask.float().unsqueeze(-1)

    # Apply inverse RoPE to head dims 448..511 across all (num_o_groups * 8) heads
    o_h = o_f.view(m, num_o_groups * 8, LAYER_HDIM)
    tail = o_h[:, :, LAYER_HDIM - LAYER_ROPE_DIM :]  # [M, nh, 64]
    xe = tail[:, :, 0::2]
    xo = tail[:, :, 1::2]
    c = cos_sin[:, :LAYER_ROPE_HALF].unsqueeze(1)
    s = cos_sin[:, LAYER_ROPE_HALF:].unsqueeze(1)
    ye = (xe * c + xo * s).to(torch.bfloat16).float()
    yo = (xo * c - xe * s).to(torch.bfloat16).float()
    rot = torch.empty_like(tail)
    rot[:, :, 0::2] = ye
    rot[:, :, 1::2] = yo
    o_h[:, :, LAYER_HDIM - LAYER_ROPE_DIM :] = rot

    # Grouped wo_a: each 1024-row group multiplies its own 4096-col block
    wa_deq = _dequant_mxfp8_2d(wo_a_q, wo_a_s)  # [oa, 4096]
    z_parts = []
    for g_idx in range(num_o_groups):
        og = o_h[:, g_idx * 8 : (g_idx + 1) * 8, :].reshape(m, LAYER_OAK)
        wg = wa_deq[g_idx * 1024 : (g_idx + 1) * 1024, :]
        z_parts.append(F.linear(og, wg))
    z = torch.cat(z_parts, dim=-1).to(torch.bfloat16).float()
    z_q = _quant_dequant_mxfp8(z)

    wb_deq = _dequant_mxfp8_2d(wo_b_q, wo_b_s)  # [5120, oa]
    y_loc = F.linear(z_q, wb_deq).to(torch.bfloat16)
    if valid_mask is not None:
        y_loc = torch.where(valid_mask.unsqueeze(-1), y_loc, torch.zeros_like(y_loc))
    return y_loc


def _ref_mhc_and_xnorm(
    *,
    y_attn: torch.Tensor,
    resid0: torch.Tensor,
    attn_post: torch.Tensor,
    attn_comb: torch.Tensor,
    attn_pre: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    ffn_norm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference J_OWNA + J_MIX (Sinkhorn-20) + J_XNORM."""
    resid1 = mhc_ref.post_reference(y_attn, resid0, attn_post, attn_comb)
    xc = (attn_pre.unsqueeze(-1) * resid1.float()).sum(dim=1).to(torch.bfloat16)
    if valid_mask is not None:
        resid1 = torch.where(
            valid_mask.view(-1, 1, 1), resid1, torch.zeros_like(resid1)
        )
        xc = torch.where(valid_mask.view(-1, 1), xc, torch.zeros_like(xc))

    # FFN mHC pre/post/comb (exact match to mhc.pre_reference with sinkhorn_iters=20)
    flat = resid1.flatten(1).float()
    mixes = F.linear(flat, fn.float()) * torch.rsqrt(
        flat.square().mean(dim=-1, keepdim=True) + NORM_EPS
    )
    ffn_pre = torch.sigmoid(mixes[:, :4] * hc_scale[0] + hc_base[:4]) + HC_EPS
    ffn_post = 2.0 * torch.sigmoid(mixes[:, 4:8] * hc_scale[1] + hc_base[4:8])
    comb = mixes[:, 8:].view(-1, 4, 4) * hc_scale[2] + hc_base[8:].view(4, 4)
    comb = torch.softmax(comb, dim=-1) + HC_EPS
    comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)
    for _ in range(19):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + HC_EPS)

    # Pre-FFN RMSNorm
    rs_xc = torch.rsqrt(xc.float().square().mean(dim=-1, keepdim=True) + NORM_EPS)
    y_norm = (ffn_norm.float() * (xc.float() * rs_xc)).to(torch.bfloat16)
    if valid_mask is not None:
        y_norm = torch.where(valid_mask.view(-1, 1), y_norm, torch.zeros_like(y_norm))
    return resid1, ffn_pre, ffn_post, comb, y_norm


def _make_runtime_inputs(
    m_tokens: int,
    oa: int,
    device: torch.device,
    seed: int = 4242,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    num_o_groups = oa // 1024
    o_attn = (
        torch.randn(
            (m_tokens, num_o_groups * LAYER_OAK),
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        * 0.4
    ).contiguous()
    angles = (
        torch.randn(
            (m_tokens, LAYER_ROPE_HALF),
            dtype=torch.float32,
            device=device,
            generator=g,
        )
        * 2.0
    )
    cos_sin = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()
    resid0 = (
        torch.randn(
            (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device, generator=g
        )
        * 0.3
    ).contiguous()
    attn_post = (
        torch.rand(
            (m_tokens, LAYER_HC), dtype=torch.float32, device=device, generator=g
        )
        * 1.4
        + 0.2
    ).contiguous()
    attn_comb = torch.softmax(
        torch.randn(
            (m_tokens, LAYER_HC, LAYER_HC),
            dtype=torch.float32,
            device=device,
            generator=g,
        ),
        dim=-1,
    ).contiguous()
    attn_pre = (
        torch.rand(
            (m_tokens, LAYER_HC), dtype=torch.float32, device=device, generator=g
        )
        * 0.8
        + 0.1
    ).contiguous()
    return {
        "o_attn": o_attn,
        "cos_sin": cos_sin,
        "resid0": resid0,
        "attn_post": attn_post,
        "attn_comb": attn_comb,
        "attn_pre": attn_pre,
    }


_BUNDLE_CACHE: dict[tuple[int, int, int], dict] = {}


def _get_bundle(num_experts: int, intermediate: int, device: torch.device) -> dict:
    key = (num_experts, intermediate, device.index)
    if key not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[key] = _make_full_layer_bundle(
            num_experts, intermediate, device, seed=20000 + num_experts + intermediate
        )
    return _BUNDLE_CACHE[key]


# =============================================================================
# 1. Full M=1..96 Sweep: TP=3 & TP=4, Target (384E/k=6) & Draft (128E/k=3), Dense == CSF
# =============================================================================


@pytest.mark.parametrize("intermediate", [768, 576])
@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96])
def test_full_tail_m1_to_m96_tp3_and_tp4_target_and_draft_dense_and_csf(
    intermediate: int, num_experts: int, top_k: int, m_tokens: int
):
    device = _require_sm120_188sm()
    b = _get_bundle(num_experts, intermediate, device)
    oa = b["oa"]
    max_rows = resolve_layer_max_rows(m_tokens)
    inp = _make_runtime_inputs(
        m_tokens, oa, device, seed=5000 + m_tokens + intermediate
    )

    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            intermediate, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    rep = b["rep"]

    def _run(csf_inline: bool):
        out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
        r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
        fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
        fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
        fc = torch.empty(
            (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device
        )
        launch_w4a8_persistent_layer(
            mode="full_tail",
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_vals=b["wo_a_vals"],
            wo_a_scale_mma=b["wo_a_scale_mma"],
            wo_b_vals=b["wo_b_vals"],
            wo_b_scale_mma=b["wo_b_scale_mma"],
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=b["fn"],
            hc_scale=b["hc_scale"],
            hc_base=b["hc_base"],
            ffn_norm=b["ffn_norm_bf16"],
            resid1=r1,
            ffn_pre=fp,
            ffn_post=fpo,
            ffn_comb=fc,
            w_router=b["w_router"],
            correction_bias=b["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=b["csf_w13_sfb"] if csf_inline else rep.w13_sfb,
            w2_rp=rep.w2_rp,
            w2_sfb=b["csf_w2_sfb"] if csf_inline else rep.w2_sfb,
            sh_gu_vals=b["sh_gu_w"].weight.values,
            sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=b["sh_dn_w"].weight.values,
            sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
            ws=ws,
            combined_out=out,
            num_experts=num_experts,
            top_k=top_k,
            intermediate=intermediate,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            csf_inline=csf_inline,
        )
        torch.cuda.synchronize(device)
        return out, r1, fp, fpo, fc

    out_d, r1_d, fp_d, fpo_d, fc_d = _run(csf_inline=False)
    out_c, r1_c, fp_c, fpo_c, fc_c = _run(csf_inline=True)

    # Dense vs CSF inline: bit-exact when wo_a/wo_b/gate atomic FP32 order matches.
    # Allow for a rare 1-ULP synthetic top-k tie-flip on a single row while enforcing
    # strict per-row median cosine > 0.9999 and overall cosine > 0.999.
    assert _cos_sim(r1_c, r1_d) > 0.99999, (
        f"resid1 CSF vs Dense cos={_cos_sim(r1_c, r1_d)}"
    )
    assert (fp_c - fp_d).abs().max().item() < 1e-3
    assert (fpo_c - fpo_d).abs().max().item() < 1e-3
    assert (fc_c - fc_d).abs().max().item() < 1e-3
    assert _cos_sim(out_c, out_d) > 0.999, (
        f"combined_out CSF vs Dense cos={_cos_sim(out_c, out_d)}"
    )
    row_cos = [_cos_sim(out_c[i], out_d[i]) for i in range(m_tokens)]
    row_cos.sort()
    assert row_cos[len(row_cos) // 2] > 0.9999, (
        f"median row CSF vs Dense cos={row_cos[len(row_cos) // 2]:.6f}"
    )

    # Compare against full end-to-end PyTorch reference
    y_attn_ref = _ref_attn_local(
        o_attn=inp["o_attn"],
        cos_sin=inp["cos_sin"],
        wo_a_q=b["wo_a_q"],
        wo_a_s=b["wo_a_s"],
        wo_b_q=b["wo_b_q"],
        wo_b_s=b["wo_b_s"],
        oa=oa,
    )
    r1_ref, fp_ref, fpo_ref, fc_ref, y_norm_ref = _ref_mhc_and_xnorm(
        y_attn=y_attn_ref,
        resid0=inp["resid0"],
        attn_post=inp["attn_post"],
        attn_comb=inp["attn_comb"],
        attn_pre=inp["attn_pre"],
        fn=b["fn"],
        hc_scale=b["hc_scale"],
        hc_base=b["hc_base"],
        ffn_norm=b["ffn_norm_bf16"],
    )
    out_ref = _ref_ffn(
        top_k=top_k,
        score_func="sqrtsoftplus",
        y_norm=y_norm_ref,
        w_router=b["w_router"],
        cb=b["cb"],
        vcb=None,
        image_mask=None,
        num_valid_tokens=None,
        w13_raw=b["w13_raw"],
        w13_sf=b["w13_sf"],
        w2_raw=b["w2_raw"],
        w2_sf=b["w2_sf"],
        sh_gu_q=b["sh_gu_q"],
        sh_gu_s=b["sh_gu_s"],
        sh_dn_q=b["sh_dn_q"],
        sh_dn_s=b["sh_dn_s"],
        lut=E2M1_LUT.to(device),
    )

    assert _cos_sim(r1_d, r1_ref) > 0.9998, f"resid1 cos={_cos_sim(r1_d, r1_ref)}"
    assert (fp_d - fp_ref).abs().max().item() < 2e-3
    assert (fpo_d - fpo_ref).abs().max().item() < 2e-3
    assert (fc_d - fc_ref).abs().max().item() < 2e-3
    cos_out = _cos_sim(out_d, out_ref)
    assert cos_out > 0.998, (
        f"full-tail combined_out cos={cos_out:.6f} (M={m_tokens}, N={intermediate}, E={num_experts})"
    )


# =============================================================================
# 2. Fused Post-FFN mHC + Next-Layer Pre-Attn RMSNorm + MXFP8 Quant (J_PN)
# =============================================================================


@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 48])
def test_full_tail_fused_post_mhc_and_next_norm_mxfp8(
    norm_dtype: torch.dtype, m_tokens: int
):
    device = _require_sm120_188sm()
    b = _get_bundle(384, 768, device)
    oa = b["oa"]
    max_rows = resolve_layer_max_rows(m_tokens)
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=6000 + m_tokens)

    ffn_norm = b["ffn_norm_bf16"] if norm_dtype == torch.bfloat16 else b["ffn_norm_f32"]
    next_norm = (
        torch.randn((H,), dtype=norm_dtype, device=device) * 0.25 + 1.0
    ).contiguous()

    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            768, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
    fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fc = torch.empty((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device)
    next_resid = torch.empty(
        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device
    )
    next_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    next_a_vals = torch.empty((m_tokens, H), dtype=torch.float8_e4m3fn, device=device)
    m_tiles = (m_tokens + 127) // 128
    next_a_smma = torch.zeros(
        (m_tiles * (H // 128) * 512,), dtype=torch.uint8, device=device
    )

    rep = b["rep"]
    launch_w4a8_persistent_layer(
        mode="full_tail",
        o_attn=inp["o_attn"],
        cos_sin=inp["cos_sin"],
        wo_a_vals=b["wo_a_vals"],
        wo_a_scale_mma=b["wo_a_scale_mma"],
        wo_b_vals=b["wo_b_vals"],
        wo_b_scale_mma=b["wo_b_scale_mma"],
        resid0=inp["resid0"],
        attn_post=inp["attn_post"],
        attn_comb=inp["attn_comb"],
        attn_pre=inp["attn_pre"],
        fn=b["fn"],
        hc_scale=b["hc_scale"],
        hc_base=b["hc_base"],
        ffn_norm=ffn_norm,
        resid1=r1,
        ffn_pre=fp,
        ffn_post=fpo,
        ffn_comb=fc,
        w_router=b["w_router"],
        correction_bias=b["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=b["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=b["csf_w2_sfb"],
        sh_gu_vals=b["sh_gu_w"].weight.values,
        sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
        sh_dn_vals=b["sh_dn_w"].weight.values,
        sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
        ws=ws,
        combined_out=out,
        num_experts=384,
        top_k=6,
        intermediate=768,
        oa=oa,
        max_rows=max_rows,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        csf_inline=True,
        pm_next_norm=next_norm,
        pm_next_resid=next_resid,
        pm_next_norm_out=next_norm_out,
        pm_next_a_vals=next_a_vals,
        pm_next_a_smma=next_a_smma,
    )
    torch.cuda.synchronize(device)

    # Verify Post-FFN mHC + J_PN directly against mhc.post_reference + RMSNorm
    ref_next_resid = mhc_ref.post_reference(out, r1, fpo, fc)
    assert _cos_sim(next_resid, ref_next_resid) > 0.99999
    ref_y = (fp.unsqueeze(-1) * ref_next_resid.float()).sum(dim=1).to(torch.bfloat16)
    inv_rms = torch.rsqrt(ref_y.float().square().mean(dim=-1, keepdim=True) + NORM_EPS)
    ref_next_norm = (next_norm.float() * (ref_y.float() * inv_rms)).to(torch.bfloat16)
    assert _cos_sim(next_norm_out, ref_next_norm) > 0.9999

    deq_a = _dequant_mxfp8_mma_input(next_a_vals, next_a_smma)
    assert _cos_sim(deq_a, next_norm_out) > 0.999


# =============================================================================
# 3. Skip Padding Rows (`positions < 0`: tail / scattered / all_pad, int64 & int32)
# =============================================================================


@pytest.mark.parametrize("pos_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("pattern", ["tail", "scattered", "all_pad"])
@pytest.mark.parametrize("m_tokens", [8, 16, 48])
def test_full_tail_skip_pad_positions(
    pos_dtype: torch.dtype, pattern: str, m_tokens: int
):
    device = _require_sm120_188sm()
    b = _get_bundle(384, 768, device)
    oa = b["oa"]
    max_rows = resolve_layer_max_rows(m_tokens)
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=7000 + m_tokens)

    if pattern == "tail":
        live = m_tokens // 2
        pos = torch.arange(m_tokens, dtype=pos_dtype, device=device)
        pos[live:] = -1
    elif pattern == "scattered":
        pos = torch.arange(m_tokens, dtype=pos_dtype, device=device)
        pos[1::2] = -1
    else:
        pos = torch.full((m_tokens,), -1, dtype=pos_dtype, device=device)
    valid_mask = pos >= 0

    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            768, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.full((m_tokens, H), 99.0, dtype=torch.bfloat16, device=device)
    r1 = torch.full((m_tokens, LAYER_HC, H), 99.0, dtype=torch.bfloat16, device=device)
    fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fc = torch.empty((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device)

    rep = b["rep"]
    launch_w4a8_persistent_layer(
        mode="full_tail",
        o_attn=inp["o_attn"],
        cos_sin=inp["cos_sin"],
        wo_a_vals=b["wo_a_vals"],
        wo_a_scale_mma=b["wo_a_scale_mma"],
        wo_b_vals=b["wo_b_vals"],
        wo_b_scale_mma=b["wo_b_scale_mma"],
        resid0=inp["resid0"],
        attn_post=inp["attn_post"],
        attn_comb=inp["attn_comb"],
        attn_pre=inp["attn_pre"],
        fn=b["fn"],
        hc_scale=b["hc_scale"],
        hc_base=b["hc_base"],
        ffn_norm=b["ffn_norm_bf16"],
        resid1=r1,
        ffn_pre=fp,
        ffn_post=fpo,
        ffn_comb=fc,
        w_router=b["w_router"],
        correction_bias=b["cb"],
        positions=pos,
        w13_rp=rep.w13_rp,
        w13_sfb=b["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=b["csf_w2_sfb"],
        sh_gu_vals=b["sh_gu_w"].weight.values,
        sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
        sh_dn_vals=b["sh_dn_w"].weight.values,
        sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
        ws=ws,
        combined_out=out,
        num_experts=384,
        top_k=6,
        intermediate=768,
        oa=oa,
        max_rows=max_rows,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        csf_inline=True,
    )
    torch.cuda.synchronize(device)

    assert (
        torch.isfinite(fp).all()
        and torch.isfinite(fpo).all()
        and torch.isfinite(fc).all()
    )
    if (~valid_mask).any():
        assert out[~valid_mask].abs().max().item() == 0.0
        assert r1[~valid_mask].abs().max().item() == 0.0
    if valid_mask.any():
        y_attn_ref = _ref_attn_local(
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_q=b["wo_a_q"],
            wo_a_s=b["wo_a_s"],
            wo_b_q=b["wo_b_q"],
            wo_b_s=b["wo_b_s"],
            oa=oa,
            valid_mask=valid_mask,
        )
        r1_ref, _, _, _, y_norm_ref = _ref_mhc_and_xnorm(
            y_attn=y_attn_ref,
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=b["fn"],
            hc_scale=b["hc_scale"],
            hc_base=b["hc_base"],
            ffn_norm=b["ffn_norm_bf16"],
            valid_mask=valid_mask,
        )
        out_ref = _ref_ffn(
            top_k=6,
            score_func="sqrtsoftplus",
            y_norm=y_norm_ref,
            w_router=b["w_router"],
            cb=b["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=b["w13_raw"],
            w13_sf=b["w13_sf"],
            w2_raw=b["w2_raw"],
            w2_sf=b["w2_sf"],
            sh_gu_q=b["sh_gu_q"],
            sh_gu_s=b["sh_gu_s"],
            sh_dn_q=b["sh_dn_q"],
            sh_dn_s=b["sh_dn_s"],
            lut=E2M1_LUT.to(device),
        )
        assert _cos_sim(r1[valid_mask], r1_ref[valid_mask]) > 0.9999
        assert _cos_sim(out[valid_mask], out_ref[valid_mask]) > 0.998


# =============================================================================
# 4. mode="ffn_only" matches Phase A bit-exact across TP=3/TP=4, Target/Draft
# =============================================================================


@pytest.mark.parametrize("intermediate", [768, 576])
@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 8, 16, 64])
def test_ffn_only_mode_matches_phase_a_bit_exact(
    intermediate: int, num_experts: int, top_k: int, m_tokens: int
):
    device = _require_sm120_188sm()
    b = _get_bundle(num_experts, intermediate, device)
    max_rows = resolve_layer_max_rows(m_tokens)
    torch.manual_seed(8000 + m_tokens + intermediate)
    y_norm = (
        torch.randn((m_tokens, H), dtype=torch.bfloat16, device=device) * 0.4
    ).contiguous()

    ws_ffn = torch.zeros(
        persistent_ffn_workspace_nbytes(intermediate, max_rows=max_rows),
        dtype=torch.uint8,
        device=device,
    )
    ws_layer = torch.zeros(
        persistent_layer_workspace_nbytes(
            intermediate, max_rows=max_rows, full_tail=False
        ),
        dtype=torch.uint8,
        device=device,
    )
    out_ffn = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    out_layer = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    rep = b["rep"]

    launch_w4a8_persistent_ffn(
        y_norm=y_norm,
        w_router=b["w_router"],
        correction_bias=b["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=b["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=b["csf_w2_sfb"],
        sh_gu_vals=b["sh_gu_w"].weight.values,
        sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
        sh_dn_vals=b["sh_dn_w"].weight.values,
        sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
        sh_dn_k_stride=b["sh_dn_w"].padded_in_features,
        workspace=ws_ffn,
        out=out_ffn,
        top_k=top_k,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        csf_inline=True,
    )
    launch_w4a8_persistent_layer(
        mode="ffn_only",
        y_norm=y_norm,
        w_router=b["w_router"],
        correction_bias=b["cb"],
        w13_rp=rep.w13_rp,
        w13_sfb=b["csf_w13_sfb"],
        w2_rp=rep.w2_rp,
        w2_sfb=b["csf_w2_sfb"],
        sh_gu_vals=b["sh_gu_w"].weight.values,
        sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
        sh_dn_vals=b["sh_dn_w"].weight.values,
        sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
        ws=ws_layer,
        combined_out=out_layer,
        num_experts=num_experts,
        top_k=top_k,
        intermediate=intermediate,
        max_rows=max_rows,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        csf_inline=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_layer, out_ffn)


# =============================================================================
# 5. 50x CUDA-Graph Replay Determinism & Zero-Drift Self-Reset
# =============================================================================


@pytest.mark.parametrize("m_tokens", [8, 16, 64])
def test_full_tail_cuda_graph_50x_replay_zero_drift(m_tokens: int):
    device = _require_sm120_188sm()
    b = _get_bundle(384, 768, device)
    oa = b["oa"]
    max_rows = resolve_layer_max_rows(m_tokens)
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=9000 + m_tokens)
    pos = torch.arange(m_tokens, dtype=torch.int64, device=device)
    pos[m_tokens - 2 :] = -1
    next_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
    ).contiguous()

    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            768, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
    fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fc = torch.empty((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device)
    next_resid = torch.empty(
        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device
    )
    next_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    rep = b["rep"]

    def _call():
        launch_w4a8_persistent_layer(
            mode="full_tail",
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_vals=b["wo_a_vals"],
            wo_a_scale_mma=b["wo_a_scale_mma"],
            wo_b_vals=b["wo_b_vals"],
            wo_b_scale_mma=b["wo_b_scale_mma"],
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=b["fn"],
            hc_scale=b["hc_scale"],
            hc_base=b["hc_base"],
            ffn_norm=b["ffn_norm_bf16"],
            resid1=r1,
            ffn_pre=fp,
            ffn_post=fpo,
            ffn_comb=fc,
            w_router=b["w_router"],
            correction_bias=b["cb"],
            positions=pos,
            w13_rp=rep.w13_rp,
            w13_sfb=b["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=b["csf_w2_sfb"],
            sh_gu_vals=b["sh_gu_w"].weight.values,
            sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=b["sh_dn_w"].weight.values,
            sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
            ws=ws,
            combined_out=out,
            num_experts=384,
            top_k=6,
            intermediate=768,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            csf_inline=True,
            pm_next_norm=next_norm,
            pm_next_resid=next_resid,
            pm_next_norm_out=next_norm_out,
        )

    # Eager reference run (warms compile cache too)
    _call()
    torch.cuda.synchronize(device)
    ref_out = out.clone()
    ref_r1 = r1.clone()
    ref_nr = next_resid.clone()
    ref_nn = next_norm_out.clone()

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call()
    torch.cuda.synchronize(device)

    with torch.cuda.stream(stream):
        for _ in range(50):
            graph.replay()
    torch.cuda.synchronize(device)

    # Zero workspace drift across 50 graph replays (within 1-ULP FP32 atomicAdd rounding)
    assert _cos_sim(r1, ref_r1) > 0.99998
    assert _cos_sim(out, ref_out) > 0.9999
    assert _cos_sim(next_resid, ref_nr) > 0.99998
    assert _cos_sim(next_norm_out, ref_nn) > 0.99998
    assert out[m_tokens - 2 :].abs().max().item() == 0.0
    assert r1[m_tokens - 2 :].abs().max().item() == 0.0


# =============================================================================
# 6. REAL 3-GPU TP=3 FULL-TAIL (BOTH J_XA Attn AR & J_XF MLP AR IN ONE LAUNCH!)
# =============================================================================


_3GPU_LAYER_CACHE: dict[tuple[int, int], list[dict]] = {}


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 6, 16, 24, 48, 64, 96])
def test_real_3gpu_tp3_full_tail_both_allreduces_and_cuda_graph(
    num_experts: int, top_k: int, m_tokens: int
):
    if torch.cuda.device_count() < 3:
        pytest.skip("requires 3 SM120 GPUs (e.g. CUDA_VISIBLE_DEVICES=12,13,14)")
    world_size = 3
    for r in range(world_size):
        assert torch.cuda.get_device_capability(r) == (12, 0)
    _enable_p2p_all(world_size)

    oa = 3072
    max_rows = resolve_layer_max_rows(m_tokens)

    # Distinct per-rank TP=3 weights (distinct wo_a, wo_b, routed MoE, shared FFN shards!)
    # Shared replicated weights: fn, hc_scale, hc_base, ffn_norm, w_router, cb, next_norm!
    cache_key = (num_experts, top_k)
    if cache_key not in _3GPU_LAYER_CACHE:
        torch.manual_seed(95000 + num_experts)
        fn_cpu = (
            torch.randn((LAYER_MIX, LAYER_HC * H), dtype=torch.float32) / 64.0
        ).contiguous()
        hc_scale_cpu = (torch.randn((3,), dtype=torch.float32) / 3.0).contiguous()
        hc_base_cpu = (
            torch.randn((LAYER_MIX,), dtype=torch.float32) / 5.0
        ).contiguous()
        ffn_norm_cpu = (
            torch.randn((H,), dtype=torch.bfloat16) * 0.25 + 1.0
        ).contiguous()
        w_router_cpu = (
            torch.randn((num_experts, H), dtype=torch.bfloat16) * 0.05
        ).contiguous()
        cb_cpu = (torch.randn((num_experts,), dtype=torch.float32) * 0.1).contiguous()
        next_norm_cpu = (
            torch.randn((H,), dtype=torch.bfloat16) * 0.25 + 1.0
        ).contiguous()

        rank_layers = []
        for r in range(world_size):
            dev = torch.device("cuda", r)
            with torch.cuda.device(dev):
                layer_r = _make_full_layer_bundle(
                    num_experts, 768, dev, seed=96000 + r * 1000 + num_experts
                )
                # Ensure distinct shared-down weights across ranks too
                if r > 0:
                    g_r = torch.Generator(device=dev)
                    g_r.manual_seed(97000 + r * 100 + num_experts)
                    sh_dn_q = (
                        torch.randn(
                            (H, 768), dtype=torch.bfloat16, device=dev, generator=g_r
                        )
                        * 0.05
                    ).to(torch.float8_e4m3fn)
                    layer_r["sh_dn_q"] = sh_dn_q
                    layer_r["sh_dn_w"] = pack_weight(
                        sh_dn_q, layer_r["sh_dn_s"], recipe="mxfp8", k_alignment=64
                    )
                # Replicated layer weights must match across ranks
                layer_r["fn"] = fn_cpu.to(dev)
                layer_r["hc_scale"] = hc_scale_cpu.to(dev)
                layer_r["hc_base"] = hc_base_cpu.to(dev)
                layer_r["ffn_norm_bf16"] = ffn_norm_cpu.to(dev)
                layer_r["w_router"] = w_router_cpu.to(dev)
                layer_r["cb"] = cb_cpu.to(dev)
                layer_r["next_norm"] = next_norm_cpu.to(dev)
                rank_layers.append(layer_r)
        _3GPU_LAYER_CACHE[cache_key] = rank_layers
    rank_layers = _3GPU_LAYER_CACHE[cache_key]

    # Per-rank distinct o_attn shards, shared replicated resid0 / cos_sin / attn mHC
    torch.manual_seed(98000 + num_experts + m_tokens)
    num_o_groups = oa // 1024
    o_attns = [
        (torch.randn((m_tokens, num_o_groups * LAYER_OAK), dtype=torch.bfloat16) * 0.4)
        .contiguous()
        .to(f"cuda:{r}")
        for r in range(world_size)
    ]
    angles_cpu = torch.randn((m_tokens, LAYER_ROPE_HALF), dtype=torch.float32) * 2.0
    cos_sin_cpu = torch.cat(
        (torch.cos(angles_cpu), torch.sin(angles_cpu)), dim=-1
    ).contiguous()
    resid0_cpu = (
        torch.randn((m_tokens, LAYER_HC, H), dtype=torch.bfloat16) * 0.3
    ).contiguous()
    attn_post_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) * 1.4 + 0.2
    ).contiguous()
    attn_comb_cpu = torch.softmax(
        torch.randn((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32), dim=-1
    ).contiguous()
    attn_pre_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) * 0.8 + 0.1
    ).contiguous()

    cos_sins = [cos_sin_cpu.to(f"cuda:{r}") for r in range(world_size)]
    resid0s = [resid0_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_posts = [attn_post_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_combs = [attn_comb_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_pres = [attn_pre_cpu.to(f"cuda:{r}") for r in range(world_size)]

    inboxes = [
        allocate_push_v2_inbox(max_rows, world_size=world_size, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    peer_ptrs_per_rank = [
        pack_peer_ptrs_tensor(inboxes, device=f"cuda:{r}") for r in range(world_size)
    ]
    wss = [
        torch.zeros(
            persistent_layer_workspace_nbytes(
                768, max_rows=max_rows, oa=oa, full_tail=True
            ),
            dtype=torch.uint8,
            device=f"cuda:{r}",
        )
        for r in range(world_size)
    ]

    outs = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    r1s = [
        torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    fps = [
        torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    fpos = [
        torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    fcs = [
        torch.empty(
            (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}"
        )
        for r in range(world_size)
    ]
    next_resids = [
        torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    next_norms_out = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]

    # Pre-compile & eagerly load CUDA modules on all 3 ranks BEFORE concurrent launch!
    for r in range(world_size):
        with torch.cuda.device(r):
            compile_w4a8_persistent_layer(
                mode="full_tail",
                num_experts=num_experts,
                top_k=top_k,
                intermediate=768,
                oa=oa,
                max_rows=max_rows,
                ctas_per_sm=2,
                use_pdl=True,
                score_func="sqrtsoftplus",
                csf_inline=True,
                world_size=world_size,
                fuse_post_mhc=True,
                device=r,
            )
    for r in range(world_size):
        torch.cuda.synchronize(r)

    streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(world_size)]

    def _call_rank(r: int):
        lr = rank_layers[r]
        rep_r = lr["rep"]
        launch_w4a8_persistent_layer(
            mode="full_tail",
            o_attn=o_attns[r],
            cos_sin=cos_sins[r],
            wo_a_vals=lr["wo_a_vals"],
            wo_a_scale_mma=lr["wo_a_scale_mma"],
            wo_b_vals=lr["wo_b_vals"],
            wo_b_scale_mma=lr["wo_b_scale_mma"],
            resid0=resid0s[r],
            attn_post=attn_posts[r],
            attn_comb=attn_combs[r],
            attn_pre=attn_pres[r],
            fn=lr["fn"],
            hc_scale=lr["hc_scale"],
            hc_base=lr["hc_base"],
            ffn_norm=lr["ffn_norm_bf16"],
            resid1=r1s[r],
            ffn_pre=fps[r],
            ffn_post=fpos[r],
            ffn_comb=fcs[r],
            w_router=lr["w_router"],
            correction_bias=lr["cb"],
            w13_rp=rep_r.w13_rp,
            w13_sfb=lr["csf_w13_sfb"],
            w2_rp=rep_r.w2_rp,
            w2_sfb=lr["csf_w2_sfb"],
            sh_gu_vals=lr["sh_gu_w"].weight.values,
            sh_gu_scale_mma=lr["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=lr["sh_dn_w"].weight.values,
            sh_dn_scale_mma=lr["sh_dn_w"].weight.scale_mma,
            ws=wss[r],
            combined_out=outs[r],
            num_experts=num_experts,
            top_k=top_k,
            intermediate=768,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            csf_inline=True,
            allreduce_peer_ptrs=peer_ptrs_per_rank[r],
            rank=r,
            world_size=world_size,
            pm_next_norm=lr["next_norm"],
            pm_next_resid=next_resids[r],
            pm_next_norm_out=next_norms_out[r],
        )

    def _launch_rank(r: int):
        with torch.cuda.device(r), torch.cuda.stream(streams[r]):
            _call_rank(r)
        streams[r].synchronize()

    # 3 consecutive epochs (ping-pong epoch=0, 1, 2 across BOTH J_XA & J_XF!)
    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _ in range(3):
            futs = [ex.submit(_launch_rank, r) for r in range(world_size)]
            for f in futs:
                f.result()

    # Bit-identical across all 3 GPUs on ALL 7 outputs!
    out0 = outs[0].cpu()
    r1_0 = r1s[0].cpu()
    fp0 = fps[0].cpu()
    fpo0 = fpos[0].cpu()
    fc0 = fcs[0].cpu()
    nr0 = next_resids[0].cpu()
    nn0 = next_norms_out[0].cpu()
    for r in range(1, world_size):
        assert torch.equal(r1s[r].cpu(), r1_0), f"3-GPU rank {r} resid1 != rank 0"
        assert torch.equal(fps[r].cpu(), fp0), f"3-GPU rank {r} ffn_pre != rank 0"
        assert torch.equal(fpos[r].cpu(), fpo0), f"3-GPU rank {r} ffn_post != rank 0"
        assert torch.equal(fcs[r].cpu(), fc0), f"3-GPU rank {r} ffn_comb != rank 0"
        assert torch.equal(outs[r].cpu(), out0), f"3-GPU rank {r} out != rank 0"
        assert torch.equal(next_resids[r].cpu(), nr0), (
            f"3-GPU rank {r} next_resid != rank 0"
        )
        assert torch.equal(next_norms_out[r].cpu(), nn0), (
            f"3-GPU rank {r} next_norm_out != rank 0"
        )

    # Full multi-rank PyTorch reference (Attention AR -> mHC -> RMSNorm -> MoE AR -> Post-mHC)
    y_attn_sum = torch.zeros((m_tokens, H), dtype=torch.float32)
    for r in range(world_size):
        dev = torch.device("cuda", r)
        lr = rank_layers[r]
        with torch.cuda.device(dev):
            ya_r = _ref_attn_local(
                o_attn=o_attns[r],
                cos_sin=cos_sins[r],
                wo_a_q=lr["wo_a_q"],
                wo_a_s=lr["wo_a_s"],
                wo_b_q=lr["wo_b_q"],
                wo_b_s=lr["wo_b_s"],
                oa=oa,
            )
            torch.cuda.synchronize(dev)
        y_attn_sum += ya_r.float().cpu()
    y_attn_ref = y_attn_sum.to(torch.bfloat16)

    with torch.cuda.device(0):
        lr0 = rank_layers[0]
        r1_ref, fp_ref, fpo_ref, fc_ref, y_norm_ref_gpu = _ref_mhc_and_xnorm(
            y_attn=y_attn_ref.to("cuda:0"),
            resid0=resid0s[0],
            attn_post=attn_posts[0],
            attn_comb=attn_combs[0],
            attn_pre=attn_pres[0],
            fn=lr0["fn"],
            hc_scale=lr0["hc_scale"],
            hc_base=lr0["hc_base"],
            ffn_norm=lr0["ffn_norm_bf16"],
        )
        torch.cuda.synchronize(0)
    y_norm_ref_cpu = y_norm_ref_gpu.cpu()

    assert _cos_sim(r1_0, r1_ref.cpu()) > 0.9998
    assert (fp0 - fp_ref.cpu()).abs().max().item() < 5e-3
    assert (fpo0 - fpo_ref.cpu()).abs().max().item() < 5e-3
    assert (fc0 - fc_ref.cpu()).abs().max().item() < 5e-3

    mlp_sum = torch.zeros((m_tokens, H), dtype=torch.float32)
    for r in range(world_size):
        dev = torch.device("cuda", r)
        lr = rank_layers[r]
        with torch.cuda.device(dev):
            ref_r = _ref_ffn(
                top_k=top_k,
                score_func="sqrtsoftplus",
                y_norm=y_norm_ref_cpu.to(dev),
                w_router=lr["w_router"],
                cb=lr["cb"],
                vcb=None,
                image_mask=None,
                num_valid_tokens=None,
                w13_raw=lr["w13_raw"],
                w13_sf=lr["w13_sf"],
                w2_raw=lr["w2_raw"],
                w2_sf=lr["w2_sf"],
                sh_gu_q=lr["sh_gu_q"],
                sh_gu_s=lr["sh_gu_s"],
                sh_dn_q=lr["sh_dn_q"],
                sh_dn_s=lr["sh_dn_s"],
                lut=E2M1_LUT.to(dev),
            )
            torch.cuda.synchronize(dev)
        mlp_sum += ref_r.float().cpu()
    mlp_ref = mlp_sum.to(torch.bfloat16)
    cos_mlp = _cos_sim(out0, mlp_ref)
    assert cos_mlp > 0.998, (
        f"3-GPU full-tail MLP cos={cos_mlp:.6f} (M={m_tokens}, E={num_experts})"
    )

    ref_nr = mhc_ref.post_reference(out0, r1_0, fpo0, fc0)
    assert _cos_sim(nr0, ref_nr) > 0.9999

    # 50x 3-GPU CUDA-Graph replays at M=16 (1-shot) & M=64 (2-shot)!
    if num_experts == 384 and m_tokens in (16, 64):
        graphs = [torch.cuda.CUDAGraph() for _ in range(world_size)]
        for r in range(world_size):
            with torch.cuda.device(r), torch.cuda.graph(graphs[r], stream=streams[r]):
                _call_rank(r)
        for r in range(world_size):
            torch.cuda.synchronize(r)

        def _replay_50(r: int):
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                for _ in range(50):
                    graphs[r].replay()
            streams[r].synchronize()

        with ThreadPoolExecutor(max_workers=world_size) as ex:
            futs = [ex.submit(_replay_50, r) for r in range(world_size)]
            for f in futs:
                f.result()

        # After 50 replays: all 3 ranks MUST STILL be bit-identical to each other
        # and match initial eager run with zero drift (cos > 0.9999)!
        out50 = outs[0].cpu()
        r1_50 = r1s[0].cpu()
        nr50 = next_resids[0].cpu()
        nn50 = next_norms_out[0].cpu()
        for r in range(1, world_size):
            assert torch.equal(outs[r].cpu(), out50)
            assert torch.equal(r1s[r].cpu(), r1_50)
            assert torch.equal(next_resids[r].cpu(), nr50)
            assert torch.equal(next_norms_out[r].cpu(), nn50)
        assert _cos_sim(out50, out0) > 0.9995
        assert _cos_sim(r1_50, r1_0) > 0.9999
        assert _cos_sim(nr50, nr0) > 0.9999
        assert _cos_sim(nn50, nn0) > 0.9999


def test_real_3gpu_tp3_two_shot_w1_explicit_override():
    """Verify explicit two_shot_w1_min=17 (2-shot J_XF) matches 1-shot bit-identical across 3 GPUs."""
    if torch.cuda.device_count() < 3:
        pytest.skip("requires 3 SM120 GPUs (e.g. CUDA_VISIBLE_DEVICES=12,13,14)")
    world_size = 3
    for r in range(world_size):
        assert torch.cuda.get_device_capability(r) == (12, 0)
    _enable_p2p_all(world_size)

    m_tokens, oa, num_experts, top_k = 32, 3072, 128, 3
    max_rows = resolve_layer_max_rows(m_tokens)
    cache_key = (num_experts, top_k)
    if cache_key not in _3GPU_LAYER_CACHE:
        torch.manual_seed(95000 + num_experts)
        fn_cpu = (
            torch.randn((LAYER_MIX, LAYER_HC * H), dtype=torch.float32) / 64.0
        ).contiguous()
        hc_scale_cpu = (torch.randn((3,), dtype=torch.float32) / 3.0).contiguous()
        hc_base_cpu = (
            torch.randn((LAYER_MIX,), dtype=torch.float32) / 5.0
        ).contiguous()
        ffn_norm_cpu = (
            torch.randn((H,), dtype=torch.bfloat16) * 0.25 + 1.0
        ).contiguous()
        w_router_cpu = (
            torch.randn((num_experts, H), dtype=torch.bfloat16) * 0.05
        ).contiguous()
        cb_cpu = (torch.randn((num_experts,), dtype=torch.float32) * 0.1).contiguous()
        next_norm_cpu = (
            torch.randn((H,), dtype=torch.bfloat16) * 0.25 + 1.0
        ).contiguous()
        rank_layers = []
        for r in range(world_size):
            dev = torch.device("cuda", r)
            with torch.cuda.device(dev):
                layer_r = _make_full_layer_bundle(
                    num_experts, 768, dev, seed=96000 + r * 1000 + num_experts
                )
                layer_r["fn"] = fn_cpu.to(dev)
                layer_r["hc_scale"] = hc_scale_cpu.to(dev)
                layer_r["hc_base"] = hc_base_cpu.to(dev)
                layer_r["ffn_norm_bf16"] = ffn_norm_cpu.to(dev)
                layer_r["w_router"] = w_router_cpu.to(dev)
                layer_r["cb"] = cb_cpu.to(dev)
                layer_r["next_norm"] = next_norm_cpu.to(dev)
                rank_layers.append(layer_r)
        _3GPU_LAYER_CACHE[cache_key] = rank_layers
    rank_layers = _3GPU_LAYER_CACHE[cache_key]

    torch.manual_seed(99123)
    o_attns = [
        (torch.randn((m_tokens, 3 * LAYER_OAK), dtype=torch.bfloat16) * 0.4)
        .contiguous()
        .to(f"cuda:{r}")
        for r in range(world_size)
    ]
    angles = torch.randn((m_tokens, LAYER_ROPE_HALF), dtype=torch.float32) * 2.0
    cs_cpu = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()
    cos_sins = [cs_cpu.to(f"cuda:{r}") for r in range(world_size)]
    resid0_cpu = (
        torch.randn((m_tokens, LAYER_HC, H), dtype=torch.bfloat16) * 0.3
    ).contiguous()
    attn_post_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) + 0.2
    ).contiguous()
    attn_comb_cpu = torch.softmax(
        torch.randn((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32), dim=-1
    ).contiguous()
    attn_pre_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) + 0.1
    ).contiguous()
    resid0s = [resid0_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_posts = [attn_post_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_combs = [attn_comb_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_pres = [attn_pre_cpu.to(f"cuda:{r}") for r in range(world_size)]

    def _run_mode(two_shot_w1_min: int):
        inboxes = [
            allocate_push_v2_inbox(max_rows, world_size=world_size, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        ptrs = [
            pack_peer_ptrs_tensor(inboxes, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        wss = [
            torch.zeros(
                persistent_layer_workspace_nbytes(
                    768, max_rows=max_rows, oa=oa, full_tail=True
                ),
                dtype=torch.uint8,
                device=f"cuda:{r}",
            )
            for r in range(world_size)
        ]
        outs = [
            torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        r1s = [
            torch.empty(
                (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=f"cuda:{r}"
            )
            for r in range(world_size)
        ]
        fps = [
            torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        fpos = [
            torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        fcs = [
            torch.empty(
                (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}"
            )
            for r in range(world_size)
        ]
        nrs = [
            torch.empty(
                (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=f"cuda:{r}"
            )
            for r in range(world_size)
        ]
        nns = [
            torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        for r in range(world_size):
            with torch.cuda.device(r):
                compile_w4a8_persistent_layer(
                    mode="full_tail",
                    num_experts=num_experts,
                    top_k=top_k,
                    intermediate=768,
                    oa=oa,
                    max_rows=max_rows,
                    csf_inline=True,
                    world_size=world_size,
                    fuse_post_mhc=True,
                    two_shot_w1_min=two_shot_w1_min,
                    device=r,
                )
        for r in range(world_size):
            torch.cuda.synchronize(r)
        streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(world_size)]

        def _launch(r: int):
            lr = rank_layers[r]
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                launch_w4a8_persistent_layer(
                    mode="full_tail",
                    o_attn=o_attns[r],
                    cos_sin=cos_sins[r],
                    wo_a_vals=lr["wo_a_vals"],
                    wo_a_scale_mma=lr["wo_a_scale_mma"],
                    wo_b_vals=lr["wo_b_vals"],
                    wo_b_scale_mma=lr["wo_b_scale_mma"],
                    resid0=resid0s[r],
                    attn_post=attn_posts[r],
                    attn_comb=attn_combs[r],
                    attn_pre=attn_pres[r],
                    fn=lr["fn"],
                    hc_scale=lr["hc_scale"],
                    hc_base=lr["hc_base"],
                    ffn_norm=lr["ffn_norm_bf16"],
                    resid1=r1s[r],
                    ffn_pre=fps[r],
                    ffn_post=fpos[r],
                    ffn_comb=fcs[r],
                    w_router=lr["w_router"],
                    correction_bias=lr["cb"],
                    w13_rp=lr["rep"].w13_rp,
                    w13_sfb=lr["csf_w13_sfb"],
                    w2_rp=lr["rep"].w2_rp,
                    w2_sfb=lr["csf_w2_sfb"],
                    sh_gu_vals=lr["sh_gu_w"].weight.values,
                    sh_gu_scale_mma=lr["sh_gu_w"].weight.scale_mma,
                    sh_dn_vals=lr["sh_dn_w"].weight.values,
                    sh_dn_scale_mma=lr["sh_dn_w"].weight.scale_mma,
                    ws=wss[r],
                    combined_out=outs[r],
                    num_experts=num_experts,
                    top_k=top_k,
                    intermediate=768,
                    oa=oa,
                    max_rows=max_rows,
                    routed_scaling_factor=ROUTED_SCALE,
                    swiglu_limit=SWIGLU_LIMIT,
                    norm_eps=NORM_EPS,
                    hc_eps=HC_EPS,
                    csf_inline=True,
                    allreduce_peer_ptrs=ptrs[r],
                    rank=r,
                    world_size=world_size,
                    two_shot_w1_min=two_shot_w1_min,
                    pm_next_norm=lr["next_norm"],
                    pm_next_resid=nrs[r],
                    pm_next_norm_out=nns[r],
                )
            streams[r].synchronize()

        with ThreadPoolExecutor(max_workers=world_size) as ex:
            for _ in range(2):
                for f in [ex.submit(_launch, r) for r in range(world_size)]:
                    f.result()
        for r in range(1, world_size):
            assert torch.equal(outs[r].cpu(), outs[0].cpu())
            assert torch.equal(nrs[r].cpu(), nrs[0].cpu())
            assert torch.equal(nns[r].cpu(), nns[0].cpu())
        return outs[0].cpu(), nrs[0].cpu(), nns[0].cpu()

    out_1s, nr_1s, nn_1s = _run_mode(129)
    out_2s, nr_2s, nn_2s = _run_mode(17)
    assert _cos_sim(out_2s, out_1s) > 0.9999
    assert _cos_sim(nr_2s, nr_1s) > 0.9999
    assert _cos_sim(nn_2s, nn_1s) > 0.9999


# =============================================================================
# 7. REAL 2-GPU TP=2 FULL-TAIL & FFN-ONLY (world_size=2, oa=4096, inter=1152)
# =============================================================================


_2GPU_LAYER_CACHE: dict[tuple[int, int], list[dict]] = {}


def _get_2gpu_tp2_layers(num_experts: int, top_k: int) -> list[dict]:
    cache_key = (num_experts, top_k)
    if cache_key not in _2GPU_LAYER_CACHE:
        torch.manual_seed(25000 + num_experts)
        fn_cpu = (
            torch.randn((LAYER_MIX, LAYER_HC * H), dtype=torch.float32) / 64.0
        ).contiguous()
        hc_scale_cpu = (torch.randn((3,), dtype=torch.float32) / 3.0).contiguous()
        hc_base_cpu = (
            torch.randn((LAYER_MIX,), dtype=torch.float32) / 5.0
        ).contiguous()
        ffn_norm_cpu = (
            torch.randn((H,), dtype=torch.bfloat16) * 0.25 + 1.0
        ).contiguous()
        w_router_cpu = (
            torch.randn((num_experts, H), dtype=torch.bfloat16) * 0.05
        ).contiguous()
        cb_cpu = (torch.randn((num_experts,), dtype=torch.float32) * 0.1).contiguous()
        next_norm_cpu = (
            torch.randn((H,), dtype=torch.bfloat16) * 0.25 + 1.0
        ).contiguous()

        rank_layers = []
        for r in range(2):
            dev = torch.device("cuda", r)
            with torch.cuda.device(dev):
                layer_r = _make_full_layer_bundle(
                    num_experts, 1152, dev, seed=26000 + r * 1000 + num_experts
                )
                if r > 0:
                    g_r = torch.Generator(device=dev)
                    g_r.manual_seed(27000 + r * 100 + num_experts)
                    sh_dn_q = (
                        torch.randn(
                            (H, 1152), dtype=torch.bfloat16, device=dev, generator=g_r
                        )
                        * 0.05
                    ).to(torch.float8_e4m3fn)
                    layer_r["sh_dn_q"] = sh_dn_q
                    layer_r["sh_dn_w"] = pack_weight(
                        sh_dn_q, layer_r["sh_dn_s"], recipe="mxfp8", k_alignment=64
                    )
                layer_r["fn"] = fn_cpu.to(dev)
                layer_r["hc_scale"] = hc_scale_cpu.to(dev)
                layer_r["hc_base"] = hc_base_cpu.to(dev)
                layer_r["ffn_norm_bf16"] = ffn_norm_cpu.to(dev)
                layer_r["w_router"] = w_router_cpu.to(dev)
                layer_r["cb"] = cb_cpu.to(dev)
                layer_r["next_norm"] = next_norm_cpu.to(dev)
                rank_layers.append(layer_r)
        _2GPU_LAYER_CACHE[cache_key] = rank_layers
    return _2GPU_LAYER_CACHE[cache_key]


@pytest.mark.parametrize("num_experts,top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("m_tokens", [1, 4, 8, 16, 32, 48, 64, 96])
def test_real_2gpu_tp2_full_tail_both_allreduces_and_cuda_graph(
    num_experts: int, top_k: int, m_tokens: int
):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 SM120 GPUs (e.g. CUDA_VISIBLE_DEVICES=10,11)")
    world_size = 2
    for r in range(world_size):
        assert torch.cuda.get_device_capability(r) == (12, 0)
    _enable_p2p_all(world_size)

    inter = 1152
    oa = 4096
    max_rows = resolve_layer_max_rows(m_tokens)
    rank_layers = _get_2gpu_tp2_layers(num_experts, top_k)

    # Test dense on M in {8, 48} and csf_inline=True on all others (and both for M=16 via FFN test)
    csf_inline = m_tokens not in (8, 48)

    torch.manual_seed(28000 + num_experts + m_tokens)
    num_o_groups = oa // 1024
    o_attns = [
        (torch.randn((m_tokens, num_o_groups * LAYER_OAK), dtype=torch.bfloat16) * 0.4)
        .contiguous()
        .to(f"cuda:{r}")
        for r in range(world_size)
    ]
    angles_cpu = torch.randn((m_tokens, LAYER_ROPE_HALF), dtype=torch.float32) * 2.0
    cos_sin_cpu = torch.cat(
        (torch.cos(angles_cpu), torch.sin(angles_cpu)), dim=-1
    ).contiguous()
    resid0_cpu = (
        torch.randn((m_tokens, LAYER_HC, H), dtype=torch.bfloat16) * 0.3
    ).contiguous()
    attn_post_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) * 1.4 + 0.2
    ).contiguous()
    attn_comb_cpu = torch.softmax(
        torch.randn((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32), dim=-1
    ).contiguous()
    attn_pre_cpu = (
        torch.rand((m_tokens, LAYER_HC), dtype=torch.float32) * 0.8 + 0.1
    ).contiguous()

    cos_sins = [cos_sin_cpu.to(f"cuda:{r}") for r in range(world_size)]
    resid0s = [resid0_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_posts = [attn_post_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_combs = [attn_comb_cpu.to(f"cuda:{r}") for r in range(world_size)]
    attn_pres = [attn_pre_cpu.to(f"cuda:{r}") for r in range(world_size)]

    inboxes = [
        allocate_push_v2_inbox(max_rows, world_size=world_size, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    peer_ptrs_per_rank = [
        pack_peer_ptrs_tensor(inboxes, device=f"cuda:{r}") for r in range(world_size)
    ]
    wss = [
        torch.zeros(
            persistent_layer_workspace_nbytes(
                inter, max_rows=max_rows, oa=oa, full_tail=True
            ),
            dtype=torch.uint8,
            device=f"cuda:{r}",
        )
        for r in range(world_size)
    ]

    outs = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    r1s = [
        torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    fps = [
        torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    fpos = [
        torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    fcs = [
        torch.empty(
            (m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=f"cuda:{r}"
        )
        for r in range(world_size)
    ]
    next_resids = [
        torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    next_norms_out = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]

    for r in range(world_size):
        with torch.cuda.device(r):
            compile_w4a8_persistent_layer(
                mode="full_tail",
                num_experts=num_experts,
                top_k=top_k,
                intermediate=inter,
                oa=oa,
                max_rows=max_rows,
                ctas_per_sm=2,
                use_pdl=True,
                score_func="sqrtsoftplus",
                csf_inline=csf_inline,
                world_size=world_size,
                fuse_post_mhc=True,
                device=r,
            )
    for r in range(world_size):
        torch.cuda.synchronize(r)

    streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(world_size)]

    def _call_rank(r: int):
        lr = rank_layers[r]
        rep_r = lr["rep"]
        launch_w4a8_persistent_layer(
            mode="full_tail",
            o_attn=o_attns[r],
            cos_sin=cos_sins[r],
            wo_a_vals=lr["wo_a_vals"],
            wo_a_scale_mma=lr["wo_a_scale_mma"],
            wo_b_vals=lr["wo_b_vals"],
            wo_b_scale_mma=lr["wo_b_scale_mma"],
            resid0=resid0s[r],
            attn_post=attn_posts[r],
            attn_comb=attn_combs[r],
            attn_pre=attn_pres[r],
            fn=lr["fn"],
            hc_scale=lr["hc_scale"],
            hc_base=lr["hc_base"],
            ffn_norm=lr["ffn_norm_bf16"],
            resid1=r1s[r],
            ffn_pre=fps[r],
            ffn_post=fpos[r],
            ffn_comb=fcs[r],
            w_router=lr["w_router"],
            correction_bias=lr["cb"],
            w13_rp=rep_r.w13_rp,
            w13_sfb=lr["csf_w13_sfb"] if csf_inline else rep_r.w13_sfb,
            w2_rp=rep_r.w2_rp,
            w2_sfb=lr["csf_w2_sfb"] if csf_inline else rep_r.w2_sfb,
            sh_gu_vals=lr["sh_gu_w"].weight.values,
            sh_gu_scale_mma=lr["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=lr["sh_dn_w"].weight.values,
            sh_dn_scale_mma=lr["sh_dn_w"].weight.scale_mma,
            ws=wss[r],
            combined_out=outs[r],
            num_experts=num_experts,
            top_k=top_k,
            intermediate=inter,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            csf_inline=csf_inline,
            allreduce_peer_ptrs=peer_ptrs_per_rank[r],
            rank=r,
            world_size=world_size,
            pm_next_norm=lr["next_norm"],
            pm_next_resid=next_resids[r],
            pm_next_norm_out=next_norms_out[r],
        )

    def _launch_rank(r: int):
        with torch.cuda.device(r), torch.cuda.stream(streams[r]):
            _call_rank(r)
        streams[r].synchronize()

    # 3 consecutive epochs (ping-pong epoch=0, 1, 2 across BOTH J_XA & J_XF!)
    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _ in range(3):
            futs = [ex.submit(_launch_rank, r) for r in range(world_size)]
            for f in futs:
                f.result()

    out0 = outs[0].cpu()
    r1_0 = r1s[0].cpu()
    fp0 = fps[0].cpu()
    fpo0 = fpos[0].cpu()
    fc0 = fcs[0].cpu()
    nr0 = next_resids[0].cpu()
    nn0 = next_norms_out[0].cpu()

    # Bit-identical across both GPUs on ALL 7 outputs!
    assert torch.equal(r1s[1].cpu(), r1_0)
    assert torch.equal(fps[1].cpu(), fp0)
    assert torch.equal(fpos[1].cpu(), fpo0)
    assert torch.equal(fcs[1].cpu(), fc0)
    assert torch.equal(outs[1].cpu(), out0)
    assert torch.equal(next_resids[1].cpu(), nr0)
    assert torch.equal(next_norms_out[1].cpu(), nn0)

    # Full 2-rank PyTorch reference
    y_attn_sum = torch.zeros((m_tokens, H), dtype=torch.float32)
    for r in range(world_size):
        dev = torch.device("cuda", r)
        lr = rank_layers[r]
        with torch.cuda.device(dev):
            ya_r = _ref_attn_local(
                o_attn=o_attns[r],
                cos_sin=cos_sins[r],
                wo_a_q=lr["wo_a_q"],
                wo_a_s=lr["wo_a_s"],
                wo_b_q=lr["wo_b_q"],
                wo_b_s=lr["wo_b_s"],
                oa=oa,
            )
            torch.cuda.synchronize(dev)
        y_attn_sum += ya_r.float().cpu()
    y_attn_ref = y_attn_sum.to(torch.bfloat16)

    with torch.cuda.device(0):
        lr0 = rank_layers[0]
        r1_ref, fp_ref, fpo_ref, fc_ref, y_norm_ref_gpu = _ref_mhc_and_xnorm(
            y_attn=y_attn_ref.to("cuda:0"),
            resid0=resid0s[0],
            attn_post=attn_posts[0],
            attn_comb=attn_combs[0],
            attn_pre=attn_pres[0],
            fn=lr0["fn"],
            hc_scale=lr0["hc_scale"],
            hc_base=lr0["hc_base"],
            ffn_norm=lr0["ffn_norm_bf16"],
        )
        torch.cuda.synchronize(0)
    y_norm_ref_cpu = y_norm_ref_gpu.cpu()

    assert _cos_sim(r1_0, r1_ref.cpu()) > 0.9998
    assert (fp0 - fp_ref.cpu()).abs().max().item() < 5e-3
    assert (fpo0 - fpo_ref.cpu()).abs().max().item() < 5e-3
    assert (fc0 - fc_ref.cpu()).abs().max().item() < 5e-3

    mlp_sum = torch.zeros((m_tokens, H), dtype=torch.float32)
    for r in range(world_size):
        dev = torch.device("cuda", r)
        lr = rank_layers[r]
        with torch.cuda.device(dev):
            ref_r = _ref_ffn(
                top_k=top_k,
                score_func="sqrtsoftplus",
                y_norm=y_norm_ref_cpu.to(dev),
                w_router=lr["w_router"],
                cb=lr["cb"],
                vcb=None,
                image_mask=None,
                num_valid_tokens=None,
                w13_raw=lr["w13_raw"],
                w13_sf=lr["w13_sf"],
                w2_raw=lr["w2_raw"],
                w2_sf=lr["w2_sf"],
                sh_gu_q=lr["sh_gu_q"],
                sh_gu_s=lr["sh_gu_s"],
                sh_dn_q=lr["sh_dn_q"],
                sh_dn_s=lr["sh_dn_s"],
                lut=E2M1_LUT.to(dev),
            )
            torch.cuda.synchronize(dev)
        mlp_sum += ref_r.float().cpu()
    mlp_ref = mlp_sum.to(torch.bfloat16)
    cos_mlp = _cos_sim(out0, mlp_ref)
    assert cos_mlp > 0.998, (
        f"2-GPU TP=2 full-tail MLP cos={cos_mlp:.6f} (M={m_tokens}, E={num_experts}, csf={csf_inline})"
    )

    ref_nr = mhc_ref.post_reference(out0, r1_0, fpo0, fc0)
    assert _cos_sim(nr0, ref_nr) > 0.9999

    # 50x 2-GPU CUDA-Graph replays at M=16 and M=64
    if num_experts == 384 and m_tokens in (16, 64):
        graphs = [torch.cuda.CUDAGraph() for _ in range(world_size)]
        for r in range(world_size):
            with torch.cuda.device(r), torch.cuda.graph(graphs[r], stream=streams[r]):
                _call_rank(r)
        for r in range(world_size):
            torch.cuda.synchronize(r)

        def _replay_50(r: int):
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                for _ in range(50):
                    graphs[r].replay()
            streams[r].synchronize()

        with ThreadPoolExecutor(max_workers=world_size) as ex:
            for f in [ex.submit(_replay_50, r) for r in range(world_size)]:
                f.result()

        out50 = outs[0].cpu()
        assert torch.equal(outs[1].cpu(), out50)
        assert torch.equal(r1s[1].cpu(), r1s[0].cpu())
        assert torch.equal(next_resids[1].cpu(), next_resids[0].cpu())
        assert torch.equal(next_norms_out[1].cpu(), next_norms_out[0].cpu())
        assert _cos_sim(out50, out0) > 0.9995


@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("m_tokens", [1, 16, 48])
def test_real_2gpu_tp2_persistent_ffn_1152(csf_inline: bool, m_tokens: int):
    """Verify standalone W4A8PersistentFFNMegakernel(world_size=2, intermediate=1152) on 2 GPUs."""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 SM120 GPUs (e.g. CUDA_VISIBLE_DEVICES=10,11)")
    world_size = 2
    _enable_p2p_all(world_size)
    inter, num_experts, top_k = 1152, 384, 6
    max_rows = resolve_layer_max_rows(m_tokens)
    rank_layers = _get_2gpu_tp2_layers(num_experts, top_k)

    torch.manual_seed(29000 + m_tokens + int(csf_inline))
    y_cpu = (torch.randn((m_tokens, H), dtype=torch.bfloat16) * 0.4).contiguous()
    ys = [y_cpu.to(f"cuda:{r}") for r in range(world_size)]
    inboxes = [
        allocate_push_v2_inbox(max_rows, world_size=world_size, device=f"cuda:{r}")
        for r in range(world_size)
    ]
    ptrs = [
        pack_peer_ptrs_tensor(inboxes, device=f"cuda:{r}") for r in range(world_size)
    ]
    wss = [
        torch.zeros(
            persistent_ffn_workspace_nbytes(inter, max_rows=max_rows),
            dtype=torch.uint8,
            device=f"cuda:{r}",
        )
        for r in range(world_size)
    ]
    outs = [
        torch.empty((m_tokens, H), dtype=torch.bfloat16, device=f"cuda:{r}")
        for r in range(world_size)
    ]

    from b12x.moe._shared.kernels.w4a8_persistent_ffn import compile_w4a8_persistent_ffn

    for r in range(world_size):
        with torch.cuda.device(r):
            compile_w4a8_persistent_ffn(
                r,
                num_experts=num_experts,
                top_k=top_k,
                intermediate=inter,
                max_rows=max_rows,
                ctas_per_sm=2,
                csf_inline=csf_inline,
                world_size=world_size,
            )
    for r in range(world_size):
        torch.cuda.synchronize(r)

    streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(world_size)]

    def _launch(r: int):
        lr = rank_layers[r]
        rep_r = lr["rep"]
        with torch.cuda.device(r), torch.cuda.stream(streams[r]):
            launch_w4a8_persistent_ffn(
                y_norm=ys[r],
                w_router=lr["w_router"],
                correction_bias=lr["cb"],
                w13_rp=rep_r.w13_rp,
                w13_sfb=lr["csf_w13_sfb"] if csf_inline else rep_r.w13_sfb,
                w2_rp=rep_r.w2_rp,
                w2_sfb=lr["csf_w2_sfb"] if csf_inline else rep_r.w2_sfb,
                sh_gu_vals=lr["sh_gu_w"].weight.values,
                sh_gu_scale_mma=lr["sh_gu_w"].weight.scale_mma,
                sh_dn_vals=lr["sh_dn_w"].weight.values,
                sh_dn_scale_mma=lr["sh_dn_w"].weight.scale_mma,
                workspace=wss[r],
                out=outs[r],
                top_k=top_k,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
                intermediate=inter,
                max_rows=max_rows,
                csf_inline=csf_inline,
                allreduce_peer_ptrs=ptrs[r],
                allreduce_rank=r,
                allreduce_world_size=world_size,
            )
        streams[r].synchronize()

    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for _ in range(2):
            for f in [ex.submit(_launch, r) for r in range(world_size)]:
                f.result()

    out0 = outs[0].cpu()
    assert torch.equal(outs[1].cpu(), out0)

    mlp_sum = torch.zeros((m_tokens, H), dtype=torch.float32)
    for r in range(world_size):
        dev = torch.device("cuda", r)
        lr = rank_layers[r]
        with torch.cuda.device(dev):
            ref_r = _ref_ffn(
                top_k=top_k,
                score_func="sqrtsoftplus",
                y_norm=ys[r],
                w_router=lr["w_router"],
                cb=lr["cb"],
                vcb=None,
                image_mask=None,
                num_valid_tokens=None,
                w13_raw=lr["w13_raw"],
                w13_sf=lr["w13_sf"],
                w2_raw=lr["w2_raw"],
                w2_sf=lr["w2_sf"],
                sh_gu_q=lr["sh_gu_q"],
                sh_gu_s=lr["sh_gu_s"],
                sh_dn_q=lr["sh_dn_q"],
                sh_dn_s=lr["sh_dn_s"],
                lut=E2M1_LUT.to(dev),
            )
            torch.cuda.synchronize(dev)
        mlp_sum += ref_r.float().cpu()
    cos_mlp = _cos_sim(out0, mlp_sum.to(torch.bfloat16))
    assert cos_mlp > 0.998, (
        f"2-GPU TP=2 FFN cos={cos_mlp:.6f} (M={m_tokens}, csf={csf_inline})"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_tail_fused_post_mhc_pn_reclaim_loop_gpu() -> None:
    """Exercise the Phase 5 `total_pn > grid_ctas` pn_cursor re-claim loop on GPU."""
    from b12x.moe._shared.kernels.persistent_layer._push_v2 import PUSH_V2_CHUNKS

    device = _require_sm120_188sm()
    m_tokens = 96
    ctas_per_sm = 1
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    pn_tiles = (m_tokens + 15) // 16
    total_pn = PUSH_V2_CHUNKS * pn_tiles
    grid_ctas = sm_count * ctas_per_sm
    assert total_pn > grid_ctas, (
        f"Expected total_pn ({total_pn}) > grid_ctas ({grid_ctas}) to exercise re-claim loop"
    )

    b = _get_bundle(384, 768, device)
    oa = b["oa"]
    max_rows = resolve_layer_max_rows(m_tokens)
    inp = _make_runtime_inputs(m_tokens, oa, device, seed=6960)
    ffn_norm = b["ffn_norm_bf16"]
    next_norm = (
        torch.randn((H,), dtype=torch.bfloat16, device=device) * 0.25 + 1.0
    ).contiguous()

    ws = torch.zeros(
        persistent_layer_workspace_nbytes(
            768, max_rows=max_rows, oa=oa, full_tail=True
        ),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    r1 = torch.empty((m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device)
    fp = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fpo = torch.empty((m_tokens, LAYER_HC), dtype=torch.float32, device=device)
    fc = torch.empty((m_tokens, LAYER_HC, LAYER_HC), dtype=torch.float32, device=device)
    next_resid = torch.empty(
        (m_tokens, LAYER_HC, H), dtype=torch.bfloat16, device=device
    )
    next_norm_out = torch.empty((m_tokens, H), dtype=torch.bfloat16, device=device)
    next_a_vals = torch.empty((m_tokens, H), dtype=torch.float8_e4m3fn, device=device)
    m_tiles = (m_tokens + 127) // 128
    next_a_smma = torch.zeros(
        (m_tiles * (H // 128) * 512,), dtype=torch.uint8, device=device
    )

    rep = b["rep"]
    # Run twice back-to-back on the same workspace to verify both the re-claim loop
    # and _final_cta_reset clearing pn_cursor cleanly across launches.
    for _ in range(2):
        launch_w4a8_persistent_layer(
            mode="full_tail",
            o_attn=inp["o_attn"],
            cos_sin=inp["cos_sin"],
            wo_a_vals=b["wo_a_vals"],
            wo_a_scale_mma=b["wo_a_scale_mma"],
            wo_b_vals=b["wo_b_vals"],
            wo_b_scale_mma=b["wo_b_scale_mma"],
            resid0=inp["resid0"],
            attn_post=inp["attn_post"],
            attn_comb=inp["attn_comb"],
            attn_pre=inp["attn_pre"],
            fn=b["fn"],
            hc_scale=b["hc_scale"],
            hc_base=b["hc_base"],
            ffn_norm=ffn_norm,
            resid1=r1,
            ffn_pre=fp,
            ffn_post=fpo,
            ffn_comb=fc,
            w_router=b["w_router"],
            correction_bias=b["cb"],
            w13_rp=rep.w13_rp,
            w13_sfb=b["csf_w13_sfb"],
            w2_rp=rep.w2_rp,
            w2_sfb=b["csf_w2_sfb"],
            sh_gu_vals=b["sh_gu_w"].weight.values,
            sh_gu_scale_mma=b["sh_gu_w"].weight.scale_mma,
            sh_dn_vals=b["sh_dn_w"].weight.values,
            sh_dn_scale_mma=b["sh_dn_w"].weight.scale_mma,
            ws=ws,
            combined_out=out,
            num_experts=384,
            top_k=6,
            intermediate=768,
            oa=oa,
            max_rows=max_rows,
            routed_scaling_factor=ROUTED_SCALE,
            swiglu_limit=SWIGLU_LIMIT,
            norm_eps=NORM_EPS,
            hc_eps=HC_EPS,
            ctas_per_sm=ctas_per_sm,
            csf_inline=True,
            pm_next_norm=next_norm,
            pm_next_resid=next_resid,
            pm_next_norm_out=next_norm_out,
            pm_next_a_vals=next_a_vals,
            pm_next_a_smma=next_a_smma,
        )
    torch.cuda.synchronize(device)

    ref_next_resid = mhc_ref.post_reference(out, r1, fpo, fc)
    assert _cos_sim(next_resid, ref_next_resid) > 0.99999
    ref_y = (fp.unsqueeze(-1) * ref_next_resid.float()).sum(dim=1).to(torch.bfloat16)
    inv_rms = torch.rsqrt(ref_y.float().square().mean(dim=-1, keepdim=True) + NORM_EPS)
    ref_next_norm = (next_norm.float() * (ref_y.float() * inv_rms)).to(torch.bfloat16)
    assert _cos_sim(next_norm_out, ref_next_norm) > 0.9999

    deq_a = _dequant_mxfp8_mma_input(next_a_vals, next_a_smma)
    assert _cos_sim(deq_a, next_norm_out) > 0.999


def test_persistent_pn_cursor_and_smem_layout_contract_cpu() -> None:
    """Host-only contract check for SMEM occupancy cap, early PDL, guarded pn_cursor, and prologue hoisting."""
    import ast
    import inspect
    import textwrap

    from b12x.moe._shared.kernels import w4a8_persistent_ffn as ffn_mod
    from b12x.moe._shared.kernels.persistent_layer._layout import (
        CTRL_PN_CURSOR,
        CTRL_WORDS,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
        W4A8PersistentFFNMegakernel,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        W4A8PersistentLayerMegakernel,
    )

    for inter in (576, 768, 1152):
        for max_rows in (8, 16, 96):
            for csf_inline in (False, True):
                ffn = W4A8PersistentFFNMegakernel(
                    num_experts=384,
                    top_k=6,
                    intermediate=inter,
                    max_rows=max_rows,
                    sm_count=188,
                    csf_inline=csf_inline,
                    fuse_post_mhc=True,
                )
                assert ffn._smem_meta_end == ffn._smem_union_bytes + 128
                assert ffn._smem_meta_end % 128 == 0
                assert ffn._smem_csf_bounds_p0_off == ffn._smem_meta_end
                # 2 CTAs/SM must fit in the 48 KiB SMEM carve-out (<= 24 KiB / CTA)
                assert ffn.smem_total_words * 4 <= 24576
                # pn_cursor sits inside ctrl[0.._CTRL_WORDS-2] cleared by _final_cta_reset
                assert (
                    ffn._ws_off_ctrl
                    <= ffn._ws_off_pn_cursor
                    < ffn._ws_off_ctrl + (ffn_mod._CTRL_WORDS - 1) * 4
                )

                for mode in ("full_tail", "ffn_only"):
                    layer = W4A8PersistentLayerMegakernel(
                        mode=mode,
                        num_experts=384,
                        top_k=6,
                        intermediate=inter,
                        max_rows=max_rows,
                        sm_count=188,
                        csf_inline=csf_inline,
                        fuse_post_mhc=True,
                    )
                    assert layer._smem_meta_end == layer._smem_union_bytes + 128
                    assert layer._smem_meta_end % 128 == 0
                    assert layer._smem_csf_bounds_p0_off == layer._smem_meta_end
                    assert layer.smem_total_words * 4 <= 24576
                    assert (
                        layer._ws_off_pn_cursor
                        == layer._ws_off_ctrl + CTRL_PN_CURSOR * 4
                    )
                    assert CTRL_PN_CURSOR < CTRL_WORDS - 1

    # Verify _run_ffn_body keeps pm_* params and routes both pn_cursor claims through _claim_pn_task.
    body_params = set(
        inspect.signature(W4A8PersistentFFNMegakernel._run_ffn_body).parameters
    )
    assert {"pm_resid1", "pm_next_norm", "pm_norm_eps", "pm_min_amax"} <= body_params

    claim_src = textwrap.dedent(
        inspect.getsource(W4A8PersistentFFNMegakernel._claim_pn_task)
    )
    claim_tree = ast.parse(claim_src)
    guarded_if_found = False
    for node in ast.walk(claim_tree):
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            body_calls = [
                ast.unparse(sub.func)
                for sub in ast.walk(node)
                if isinstance(sub, ast.Call)
            ]
            if (
                "ld_relaxed_gpu_u32" in test_src
                and "_ws_off_pn_cursor" in test_src
                and "atom_add_acq_rel_gpu_i32" in body_calls
            ):
                guarded_if_found = True
                break
    assert guarded_if_found, (
        "_claim_pn_task must guard atom_add_acq_rel_gpu_i32 behind ld_relaxed_gpu_u32 on _ws_off_pn_cursor"
    )

    body_src = textwrap.dedent(
        inspect.getsource(W4A8PersistentFFNMegakernel._run_ffn_body)
    )
    body_tree = ast.parse(body_src)
    claim_calls = [
        node
        for node in ast.walk(body_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_claim_pn_task"
    ]
    assert len(claim_calls) == 2, (
        f"Expected 2 _claim_pn_task calls (initial + re-claim loop), found {len(claim_calls)}"
    )

    # Verify early PDL fires after cta_done_count election and before the final-CTA workspace reset branch.
    reset_src = inspect.getsource(W4A8PersistentFFNMegakernel._final_cta_reset)
    assert reset_src.index("atom_add_acq_rel_gpu_i32") < reset_src.index(
        "griddepcontrol_launch_dependents()"
    )
    assert reset_src.index("griddepcontrol_launch_dependents()") < reset_src.index(
        "if ld_shared_i32(smem_flag) == Int32(1):"
    )

    # Verify only truly immutable peer_ptrs setup is hoisted ahead of griddepcontrol_wait(),
    # while mutable/dynamic prologue reads (epoch, num_valid_tokens, positions) stay after
    # griddepcontrol_wait() to avoid stale-RO / RAW hazards.
    for cls in (W4A8PersistentLayerMegakernel, W4A8PersistentFFNMegakernel):
        ksrc = inspect.getsource(cls.kernel)
        wait_pos = ksrc.index("cute.arch.griddepcontrol_wait()")
        sync_pos = ksrc.index("cute.arch.sync_threads()", wait_pos)
        assert ksrc.index("load_peer_bases(pp_base)") < wait_pos
        syms = [
            "PUSH_V2_CTRL_EPOCH_W1_OFF",
            "self._ws_off_epoch",
            "get_ptr_as_int64(num_valid_tokens",
            "get_ptr_as_int64(positions",
            "st_shared_i32(smem_mlive, tight_live)",
        ]
        if cls is W4A8PersistentLayerMegakernel:
            syms.append("PUSH_V2_CTRL_EPOCH_W0_OFF")
        for sym in syms:
            pos = ksrc.index(sym)
            assert wait_pos < pos < sync_pos, (
                f"{cls.__name__}: {sym} must be after wait and before sync"
            )
