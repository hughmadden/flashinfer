"""Wave 32.3 GPU verification for clean-ported b12x GEMM & bf16_gemv improvements."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.dense_gemm._prefill_128x256 import (
    split_streamk_workspace,
    streamk_rem_tiles,
    streamk_required_bytes,
)
from b12x._lib.dense_gemm.compile import _get_compiled_prefill_128x256_swiglu_quant
from b12x._lib.dense_gemm.execution import dense_gemm
from b12x.gemm import bf16_gemv, blockscaled, wo_projection
from b12x.gemm._shared.wo_mxfp8 import (
    MXFP8Rows,
    WOProjectionMXFP8Weights,
    dequantize_mxfp8_rows_torch,
    quantize_mxfp8_rows_torch,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.gemm.bf16_gemv._tuning import GemvConfig, TUNING as BF16_TUNING
from b12x.gemm.wo_projection._tuning import WoProjectionConfig
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.device import DeviceIdentity
from b12x.testing.reference.helpers import require_b12x

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _quantize_mxfp8_operand(x: torch.Tensor):
    """Quantize BF16 [M, K] -> (values [M, K, 1] fp8, scale_mma, scale_rows)."""
    q = quantize_mxfp8_rows_torch(x, retain_scale_rows=True)
    return q.values.unsqueeze(-1), q.scale_mma, q.scale_rows


def _mxfp8_reference(a_vals, a_rows, b_vals, b_rows) -> torch.Tensor:
    a_fp = dequantize_mxfp8_rows_torch(a_vals.squeeze(-1), a_rows).float()
    b_fp = dequantize_mxfp8_rows_torch(b_vals.squeeze(-1), b_rows).float()
    return (a_fp @ b_fp.T).to(torch.bfloat16)


@cuda_required
@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("with_workspace", [False, True])
def test_bf16_gemv_persistent_flags_custom_ops(with_out: bool, with_workspace: bool):
    """Verify persistent_flags bypass ops across all 4 (out, workspace) combinations."""
    torch.manual_seed(32301)
    m, n, k = 8, 32, 5120
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    out = torch.empty(m, n, device="cuda", dtype=torch.float32) if with_out else None
    ws = (
        torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
        if with_workspace
        else None
    )
    flags = torch.zeros(1024, device="cuda", dtype=torch.uint32)

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = bf16_gemv.plan(
            bf16_gemv.query_from_call(x, w, out=out, output_dtype=torch.float32),
            override=GemvConfig(backend="tc", split_k=4),
        )
        sess.prepare(
            (
                decl.request(
                    name="bf16_flags",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(x, w, out=out, workspace=ws, flags=flags)
                    ),
                ),
            )
        )
        res = bf16_gemv.mm(
            x,
            w,
            plan=decl,
            out=out,
            output_dtype=torch.float32,
            workspace=ws,
            flags=flags,
        )
    ref = x.float() @ w.float().T
    torch.testing.assert_close(res, ref, rtol=1e-3, atol=1e-3)
    if with_out:
        assert res.data_ptr() == out.data_ptr()


def test_bf16_gemv_smalln_prefer_tc_up_to_m8_on_sm120():
    """SM120 small-N (N<=64, K>=4096) prefers TC-GEMV cleanly up to M=8 without env vars."""
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    for m in (4, 6, 8):
        q = bf16_gemv.GemvQuery(
            source_dtype="bfloat16",
            weight_dtype="bfloat16",
            max_rows=m,
            in_features=5120,
            out_features=32,
            source_contiguous=True,
            source_aligned=True,
            weight_contiguous=True,
            weight_aligned=True,
            output_dtype="bfloat16",
            autotune_effort="default",
        )
        sm120_default = BF16_TUNING.default_config(q, sm120)
        assert sm120_default.backend == "tc"
        sm120_choices = {c for _, c in BF16_TUNING.choices(q, sm120)}
        assert sm120_default in sm120_choices
        assert all(c.backend != "simt" for c in sm120_choices)
        # Low-SM GB10 preserves simt default membership cleanly.
        gb10_default = BF16_TUNING.default_config(q, gb10)
        gb10_choices = {c for _, c in BF16_TUNING.choices(q, gb10)}
        assert gb10_default in gb10_choices


@cuda_required
@pytest.mark.parametrize("tile", [(64, 64, 64, 2, 2), (64, 128, 64, 4, 2)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_bf16_prefill_direct_vec_matches_reference(tile, out_dtype):
    """Bf16PrefillKernel direct_fp32_acc + coalesced vec_epilogue matches FP32 reference."""
    torch.manual_seed(32302)
    m, n, k = 513, 384, 5120
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    out = torch.empty(m, n, device="cuda", dtype=out_dtype)
    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = bf16_gemv.plan(
            bf16_gemv.query_from_call(x, w, out=out),
            override=GemvConfig(backend="prefill", prefill_tile=tile),
        )
        sess.prepare(
            (
                decl.request(
                    name="bf16_pf",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(x, w, out=out)
                    ),
                ),
            )
        )
        res = bf16_gemv.mm(x, w, out=out, plan=decl)
    ref = (x.float() @ w.float().T).to(out_dtype)
    tol = 2e-4 if out_dtype == torch.float32 else 1.5e-2
    torch.testing.assert_close(res, ref, rtol=tol, atol=tol)


@cuda_required
@pytest.mark.parametrize(
    "atom_241,use_sk", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "m,n,k",
    [
        # 1-wave Stream-K tail: (640/128)*(4096/256) = 5*16 = 80 tiles (< 188)
        (640, 4096, 5120),
        # 2-wave Stream-K tail: (1536/128)*(4096/256) = 12*16 = 192 tiles (rem=4)
        (1536, 4096, 5120),
        # Multi-wave + odd M boundary
        (1029, 2560, 5120),
    ],
)
def test_prefill_128x256_v15_dp_and_streamk_parity(atom_241, use_sk, m, n, k):
    """Verify 288t Prefill128x256 v1.5 (421 DP, 241 DP, 241 reverse-segment SK)."""
    require_b12x()
    torch.manual_seed(32303 + m)
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 4
    a_vals, a_mma, a_rows = _quantize_mxfp8_operand(a_bf)
    b_vals, b_mma, b_rows = _quantize_mxfp8_operand(b_bf)
    ref = _mxfp8_reference(a_vals, a_rows, b_vals, b_rows)

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    sk_bytes = streamk_required_bytes(m, n, 1, k, sm_count)
    ws = (
        torch.empty(sk_bytes, device="cuda", dtype=torch.uint8)
        if (use_sk and sk_bytes > 0)
        else None
    )
    out = dense_gemm(
        (a_vals, a_mma),
        (b_vals, b_mma),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=(128, 256),
        load_path="tma",
        swap_ab=False,
        expected_m=m,
        _split_k_workspace=ws,
        _tile_k_override=64,
        _prefill_atom_241_override=atom_241,
        _prefill_streamk_override=use_sk,
    )[:, :, 0]
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() >= 0.9999


@cuda_required
@pytest.mark.parametrize(
    "atom_241,use_sk", [(False, False), (True, False), (True, True)]
)
def test_prefill_128x256_quantize_c_coalesced_parity(atom_241, use_sk):
    """Verify coalesced 128B .cs quantize_c epilogue on Prefill128x256 (DP & Stream-K)."""
    require_b12x()
    torch.manual_seed(32304)
    m, n, k = 640, 2048, 5120
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 4
    a_vals, a_mma, a_rows = _quantize_mxfp8_operand(a_bf)
    b_vals, b_mma, b_rows = _quantize_mxfp8_operand(b_bf)
    ref_bf = _mxfp8_reference(a_vals, a_rows, b_vals, b_rows)
    ref_q = quantize_mxfp8_rows_torch(ref_bf, retain_scale_rows=True)
    ref_deq = dequantize_mxfp8_rows_torch(ref_q.values, ref_q.scale_rows).float()

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    sk_bytes = streamk_required_bytes(m, n, 1, k, sm_count)
    ws = (
        torch.empty(sk_bytes, device="cuda", dtype=torch.uint8)
        if (use_sk and sk_bytes > 0)
        else None
    )
    qv = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
    qsr = torch.empty((m, n // 32), device="cuda", dtype=torch.float8_e8m0fnu)
    m_tiles = (m + 127) // 128
    k_tiles = (n + 127) // 128
    qsm_phys = torch.empty(
        (m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8
    )
    qsm_view = qsm_phys.view(torch.float8_e8m0fnu).permute(2, 3, 0, 4, 1).unsqueeze(-1)

    dense_gemm(
        (a_vals, a_mma),
        (b_vals, b_mma),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=(128, 256),
        load_path="tma",
        swap_ab=False,
        expected_m=m,
        _quantized_c=(qv, qsr, qsm_view),
        _split_k_workspace=ws,
        _tile_k_override=64,
        _prefill_atom_241_override=atom_241,
        _prefill_streamk_override=use_sk,
    )
    actual_deq = dequantize_mxfp8_rows_torch(qv, qsr.unsqueeze(0)).float()
    cos = F.cosine_similarity(actual_deq.flatten(), ref_deq.flatten(), dim=0)
    assert cos.item() >= 0.9995


@cuda_required
@pytest.mark.parametrize(
    "atom_241,use_sk", [(False, False), (True, False), (True, True)]
)
def test_prefill_128x256_swiglu_quant_single_bar_parity(atom_241, use_sk):
    """Verify 288t Prefill128x256SwiGLUQuantKernel (single-barrier epilogue, DP & SK)."""
    require_b12x()
    torch.manual_seed(32305)
    m, n_half, k = 640, 1024, 5120
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(2 * n_half, k, device="cuda", dtype=torch.bfloat16) / 4
    a_vals, a_mma, a_rows = _quantize_mxfp8_operand(a_bf)
    b_vals, b_mma, b_rows = _quantize_mxfp8_operand(b_bf)

    # B is standard sh_up layout: [gate (n_half rows), up (n_half rows)]
    a_fp = dequantize_mxfp8_rows_torch(a_vals.squeeze(-1), a_rows).float()
    b_fp = dequantize_mxfp8_rows_torch(b_vals.squeeze(-1), b_rows).float()
    raw = a_fp @ b_fp.T  # [m, 2 * n_half]
    gate = raw[:, :n_half]
    up = raw[:, n_half:]
    ref_swiglu = (F.silu(gate) * up).to(torch.bfloat16)
    ref_q = quantize_mxfp8_rows_torch(ref_swiglu, retain_scale_rows=True)
    ref_deq = dequantize_mxfp8_rows_torch(ref_q.values, ref_q.scale_rows).float()

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    runner = _get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half,
        k=k,
        sm_count=sm_count,
        alpha_is_one=True,
        write_scale_rows=True,
        atom_shape_241=atom_241,
        use_streamk=use_sk,
    )
    qv = torch.empty((m, n_half), device="cuda", dtype=torch.float8_e4m3fn)
    qsr = torch.empty((m, n_half // 32), device="cuda", dtype=torch.float8_e8m0fnu)
    m_tiles = (m + 127) // 128
    k_tiles = (n_half + 127) // 128
    qsm_phys = torch.empty(
        (m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8
    )

    rem_tiles = streamk_rem_tiles(m, n_half, 1, k, sm_count, tile_n=128)
    assert rem_tiles > 0
    sk_bytes = streamk_required_bytes(m, n_half, 1, k, sm_count, tile_n=128)
    assert sk_bytes > 0
    ws = torch.empty(sk_bytes, device="cuda", dtype=torch.uint8) if use_sk else None
    if use_sk:
        assert split_streamk_workspace(ws, rem_tiles)[2] == rem_tiles

    runner(
        a_vals.squeeze(-1),
        b_vals.squeeze(-1),
        a_mma,
        b_mma,
        qv,
        qsm_phys,
        quant_c_scale_rows_gpu=qsr,
        streamk_workspace_gpu=ws,
    )
    actual_deq = dequantize_mxfp8_rows_torch(qv, qsr.unsqueeze(0)).float()
    cos = F.cosine_similarity(actual_deq.flatten(), ref_deq.flatten(), dim=0)
    assert cos.item() >= 0.999


@cuda_required
def test_wo_projection_prefill_streamk_end_to_end():
    """Verify WO projection with _WOScratchWithStreamK and v15_241_sk on GPU."""
    from b12x.gemm.wo_projection._preparation import _WOScratchWithStreamK

    require_b12x()
    torch.manual_seed(32306)
    # groups=4, gw=2048, rank=512 -> inner=2048 so both wo_a and wo_b have K>=2048 (k_tiles=32)
    m, groups, gw, rank, hidden = 640, 4, 2048, 512, 5120
    inner = groups * rank
    x = torch.randn(m, groups, gw, device="cuda", dtype=torch.bfloat16) / 4
    w_a_bf = (
        torch.randn(groups, rank, gw, device="cuda", dtype=torch.bfloat16) / gw**0.5
    )
    w_b_bf = (
        torch.randn(hidden, inner, device="cuda", dtype=torch.bfloat16) / inner**0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a_bf, w_b_bf)

    cfg = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_a_prefill_variant="v15_241_sk",
        wo_b_mma_tiler_mn=(128, 256),
        wo_b_tile_k=64,
        wo_b_prefill_variant="v15_241_sk",
    )
    caps = wo_projection.Caps(
        device="cuda",
        max_tokens=m,
        groups=groups,
        group_width=gw,
        rank=rank,
        hidden=hidden,
        dtype=torch.bfloat16,
    )
    specs = ()
    scratch_state_holder = []

    def _prepare(state):
        nonlocal specs
        scratch_state_holder.append(state._scratch_state)
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in specs
        )
        binding = state.bind(scratch=scratch, source_tgd=x, weights=weights)
        return PreparedCall(run=lambda: state.run(binding))

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = wo_projection.plan(caps, override=cfg)
        sess.prepare((decl.request(name="wo_sk", prepare_call=_prepare),))
        assert isinstance(scratch_state_holder[0], _WOScratchWithStreamK)
        assert scratch_state_holder[0].sk_nbytes > 0
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in specs
        )
        binding = wo_projection.bind(
            decl, scratch=scratch, source_tgd=x, weights=weights
        )
        res = wo_projection.run(binding=binding, plan=decl)

    mid = torch.einsum("mgd,grd->mgr", x.float(), w_a_bf.float()).reshape(m, inner)
    ref = (mid @ w_b_bf.float().T).to(torch.bfloat16)
    cos = F.cosine_similarity(res.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() >= 0.995


@cuda_required
def test_wo_projection_run_out_without_weight_scale_rows_gpu():
    """Verify wo_projection.run_out succeeds on GPU when weight scale_rows is None."""
    require_b12x()
    torch.manual_seed(32307)
    m, groups, gw, rank, hidden = 16, 4, 256, 128, 512
    x = torch.randn(m, groups, gw, device="cuda", dtype=torch.bfloat16) / 4
    w_a_bf = (
        torch.randn(groups, rank, gw, device="cuda", dtype=torch.bfloat16) / gw**0.5
    )
    w_b_bf = (
        torch.randn(hidden, groups * rank, device="cuda", dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    packed = quantize_wo_projection_weights_mxfp8_torch(w_a_bf, w_b_bf)
    weights_no_scale_rows = WOProjectionMXFP8Weights(
        wo_a=MXFP8Rows(
            packed.wo_a.values, None, packed.wo_a.scale_mma, packed.wo_a.values_tiled
        ),
        wo_b=MXFP8Rows(
            packed.wo_b.values, None, packed.wo_b.scale_mma, packed.wo_b.values_tiled
        ),
        groups=packed.groups,
        group_width=packed.group_width,
        rank=packed.rank,
        hidden=packed.hidden,
        sfb_k_replicated=packed.sfb_k_replicated,
    )
    caps = wo_projection.Caps(
        device="cuda",
        max_tokens=m,
        groups=groups,
        group_width=gw,
        rank=rank,
        hidden=hidden,
        dtype=torch.bfloat16,
    )
    out = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
    scratch_holder: list[torch.Tensor] = []

    def _prepare(state):
        specs = state._scratch_state.scratch_specs()
        scratch = torch.empty(
            specs[0].shape, dtype=specs[0].dtype, device=specs[0].device
        )
        scratch_holder.append(scratch)
        binding = state.bind(
            scratch=scratch, source_tgd=x, weights=weights_no_scale_rows, out=out
        )
        return PreparedCall(run=lambda: state.run(binding))

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = wo_projection.plan(caps)
        sess.prepare((decl.request(name="wo_run_out_no_sr", prepare_call=_prepare),))
        res = wo_projection.run_out(
            x,
            weights_no_scale_rows,
            out=out,
            scratch=scratch_holder[0],
            plan=decl,
        )
    mid = torch.einsum("mgd,grd->mgr", x.float(), w_a_bf.float()).reshape(
        m, groups * rank
    )
    ref = (mid @ w_b_bf.float().T).to(torch.bfloat16)
    assert res.data_ptr() == out.data_ptr()
    cos = F.cosine_similarity(res.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() >= 0.995


@cuda_required
@pytest.mark.parametrize(
    "rows,hidden,top_k",
    [
        (37, 256, 4),  # total_bytes = 296 (% 8 == 0), top_k <= 16
        (19, 128, 4),  # total_bytes = 164 (% 8 == 4), top_k <= 16
        (13, 256, 20),  # total_bytes = 424 (% 8 == 0), top_k > 16
    ],
)
def test_quantize_pack_ffn_shard_gpu_parity(rows: int, hidden: int, top_k: int):
    """Verify b12x::quantize_pack_ffn_shard numerical parity across alignment & top_k paths."""
    from b12x._lib.quant.mxfp8_rows import quantize_pack_ffn_shard_cute

    require_b12x()
    torch.manual_seed(32308 + rows + hidden + top_k)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 2.0
    route_ids = torch.randint(0, 128, (rows, top_k), device="cuda", dtype=torch.int32)
    route_weights = torch.randn(rows, top_k, device="cuda", dtype=torch.float32)

    groups_k = hidden // 32
    total_bytes = hidden + groups_k + 8 * top_k
    out = torch.empty((rows, total_bytes), device="cuda", dtype=torch.uint8)
    torch.ops.b12x.quantize_pack_ffn_shard(x, route_ids, route_weights, out)
    torch.cuda.synchronize()

    ref_q = quantize_mxfp8_rows_torch(x, retain_scale_rows=True)
    actual_vals = out[:, :hidden].contiguous().view(torch.float8_e4m3fn)
    actual_scales = (
        out[:, hidden : hidden + groups_k].contiguous().view(torch.float8_e8m0fnu)
    )
    actual_ids = (
        out[:, hidden + groups_k : hidden + groups_k + 4 * top_k]
        .contiguous()
        .view(torch.int32)
    )
    actual_weights = (
        out[:, hidden + groups_k + 4 * top_k : total_bytes]
        .contiguous()
        .view(torch.float32)
    )
    actual_deq = dequantize_mxfp8_rows_torch(
        actual_vals, actual_scales.unsqueeze(0)
    ).float()
    ref_deq = dequantize_mxfp8_rows_torch(ref_q.values, ref_q.scale_rows).float()
    torch.testing.assert_close(actual_deq, ref_deq, atol=1e-2, rtol=1e-2)
    assert torch.equal(actual_ids, route_ids)
    assert torch.equal(actual_weights, route_weights)

    # Misaligned output slice must be rejected before kernel launch.
    misaligned = torch.empty(rows * total_bytes + 8, device="cuda", dtype=torch.uint8)[
        1 : 1 + rows * total_bytes
    ]
    with pytest.raises(ValueError, match="aligned"):
        quantize_pack_ffn_shard_cute(x, route_ids, route_weights, misaligned)


@cuda_required
def test_wo_mxfp8_fast_b16_scale_matches_log2_including_inf_and_nan_gpu():
    """Verify FAST_B16_SCALE matches log2 across finite, 0, +inf, -inf, and NaN."""
    from b12x.gemm._shared.wo_mxfp8 import (
        _quantize_attention_inv_rope_to_tdg_kernel,
        _quantize_group_major_trg_to_tk_kernel,
        _quantize_grouped_tgd_to_tdg_kernel,
        empty_mxfp8_rows_for_dense_gemm,
    )

    require_b12x()
    tokens, groups, width = 4, 1, 128
    # Row 0: finite values; Row 1: zeros; Row 2: +inf/-inf; Row 3: NaN
    src = torch.randn(tokens, groups, width, device="cuda", dtype=torch.bfloat16)
    src[1].zero_()
    src[2, 0, 0] = float("inf")
    src[2, 0, 32] = float("-inf")
    src[3, 0, :32] = float("nan")

    # 1. _quantize_grouped_tgd_to_tdg_kernel
    out_fast = empty_mxfp8_rows_for_dense_gemm(
        tokens, width, num_groups=groups, device="cuda"
    )
    out_ref = empty_mxfp8_rows_for_dense_gemm(
        tokens, width, num_groups=groups, device="cuda"
    )
    for out_buf, fast_flag in ((out_fast, True), (out_ref, False)):
        _quantize_grouped_tgd_to_tdg_kernel[(tokens, groups, 1)](
            src,
            out_buf.values,
            out_buf.scale_rows.view(torch.uint8),
            out_buf.scale_mma.view(torch.uint8),
            tokens,
            groups,
            width,
            src.stride(0),
            src.stride(1),
            src.stride(2),
            out_buf.values.stride(0),
            out_buf.values.stride(1),
            out_buf.values.stride(2) if out_buf.values.ndim == 3 else 0,
            out_buf.scale_mma.stride(0),
            out_buf.scale_mma.stride(1),
            out_buf.scale_mma.stride(2),
            out_buf.scale_mma.stride(3),
            out_buf.scale_mma.stride(4),
            out_buf.scale_mma.stride(5),
            CHUNKS_PER_PROGRAM=4,
            FAST_B16_SCALE=fast_flag,
        )
    assert torch.equal(
        out_fast.scale_rows.view(torch.uint8), out_ref.scale_rows.view(torch.uint8)
    )
    sr_u8 = out_fast.scale_rows.view(torch.uint8).squeeze(0)
    assert int(sr_u8[1, 0].item()) == 127  # 0 -> scale_exp=0 (127)
    assert int(sr_u8[2, 0].item()) == 254  # +inf -> scale_exp=127 (254)
    assert int(sr_u8[2, 1].item()) == 254  # -inf -> scale_exp=127 (254)
    assert int(sr_u8[3, 0].item()) == 127  # NaN -> scale_exp=0 (127)

    # 2. _quantize_attention_inv_rope_to_tdg_kernel (no-op RoPE: cos=1, sin=0)
    o = src.view(tokens, 1, width)
    positions = torch.zeros(tokens, device="cuda", dtype=torch.int64)
    cos_sin = torch.zeros(1, 64, device="cuda", dtype=torch.bfloat16)
    cos_sin[:, :32] = 1.0
    out_fast2 = empty_mxfp8_rows_for_dense_gemm(
        tokens, width, num_groups=groups, device="cuda"
    )
    out_ref2 = empty_mxfp8_rows_for_dense_gemm(
        tokens, width, num_groups=groups, device="cuda"
    )
    for out_buf, fast_flag in ((out_fast2, True), (out_ref2, False)):
        _quantize_attention_inv_rope_to_tdg_kernel[(tokens, groups, 1)](
            o,
            positions,
            cos_sin,
            out_buf.values,
            out_buf.scale_rows.view(torch.uint8),
            out_buf.scale_mma.view(torch.uint8),
            out_buf.values,
            tokens,
            groups,
            1,
            width,
            o.stride(0),
            o.stride(1),
            o.stride(2),
            cos_sin.stride(0),
            out_buf.values.stride(0),
            out_buf.values.stride(1),
            out_buf.values.stride(2) if out_buf.values.ndim == 3 else 0,
            out_buf.scale_mma.stride(0),
            out_buf.scale_mma.stride(1),
            out_buf.scale_mma.stride(2),
            out_buf.scale_mma.stride(3),
            out_buf.scale_mma.stride(4),
            out_buf.scale_mma.stride(5),
            0,
            0,
            HEAD_DIM=width,
            NOPE_DIM=64,
            HALF_ROPE_DIM=32,
            CHUNKS_PER_PROGRAM=4,
            FAST_B16_SCALE=fast_flag,
            CLEAR_OUTPUT=False,
            CLEAR_HIDDEN=0,
            CLEAR_BLOCK_SIZE=1,
        )
    assert torch.equal(
        out_fast2.scale_rows.view(torch.uint8), out_ref2.scale_rows.view(torch.uint8)
    )
    assert int(out_fast2.scale_rows.view(torch.uint8).squeeze(0)[2, 0].item()) == 254

    # 3. _quantize_group_major_trg_to_tk_kernel
    src_trg = src.permute(0, 2, 1).contiguous()
    out_fast3 = empty_mxfp8_rows_for_dense_gemm(
        tokens, width, num_groups=1, device="cuda"
    )
    out_ref3 = empty_mxfp8_rows_for_dense_gemm(
        tokens, width, num_groups=1, device="cuda"
    )
    for out_buf, fast_flag in ((out_fast3, True), (out_ref3, False)):
        _quantize_group_major_trg_to_tk_kernel[(tokens, 1)](
            src_trg,
            out_buf.values,
            out_buf.scale_rows.view(torch.uint8),
            out_buf.scale_mma.view(torch.uint8),
            tokens,
            width,
            1,
            src_trg.stride(0),
            src_trg.stride(1),
            src_trg.stride(2),
            out_buf.scale_mma.stride(0),
            out_buf.scale_mma.stride(1),
            out_buf.scale_mma.stride(2),
            out_buf.scale_mma.stride(3),
            out_buf.scale_mma.stride(4),
            out_buf.scale_mma.stride(5),
            CHUNKS_PER_PROGRAM=4,
            FAST_B16_SCALE=fast_flag,
        )
    assert torch.equal(
        out_fast3.scale_rows.view(torch.uint8), out_ref3.scale_rows.view(torch.uint8)
    )
    assert int(out_fast3.scale_rows.view(torch.uint8).squeeze(0)[2, 0].item()) == 254

    # 4. blockscaled._quantize._quantize(..., FP4=False) (+inf / -inf / NaN parity)
    from b12x.gemm.blockscaled._quantize import _quantize as bs_quantize_kernel

    src_bs = src.squeeze(1).contiguous()
    src_bs[1, :32] = float("-inf")
    q_bs = torch.empty((tokens, width), device="cuda", dtype=torch.float8_e4m3fn)
    s_bs = torch.empty(512 * ((width // 32 + 3) // 4), device="cuda", dtype=torch.uint8)
    alpha_bs = torch.empty((1,), device="cuda", dtype=torch.float32)
    dummy_g = torch.ones((1,), device="cuda", dtype=torch.float32)
    bs_quantize_kernel[(tokens, 1)](
        src_bs,
        q_bs,
        s_bs,
        dummy_g,
        dummy_g,
        alpha_bs,
        tokens,
        INPUT_K=width,
        K=width,
        FP4=False,
        RECIPROCAL=False,
        GROUP=32,
        CHUNKS=width // 32,
        SWIGLU=False,
        PAD_SCALE_ROWS=False,
    )
    # _scale_offset(row, group=0, GROUPS=4) = row * 16 for row < 32.
    assert int(s_bs[1 * 16].item()) == 254  # -inf -> scale_exp = 127
    assert int(s_bs[2 * 16].item()) == 254  # +inf -> scale_exp = 127
    assert int(s_bs[3 * 16].item()) == 127  # NaN -> scale_exp = 0
    for r in (0, 2, 3):
        for g in range(width // 32):
            off = r * 16 + g
            ref_sf = int(out_ref.scale_rows.view(torch.uint8).squeeze(0)[r, g].item())
            assert int(s_bs[off].item()) == ref_sf


@cuda_required
def test_wo_projection_split_wo_a_wo_b_streamk_opcheck_gpu():
    """Verify split WO-A/WO-B ops (plain & prequantized) under (128,256) Stream-K + opcheck."""
    from b12x.gemm.wo_projection._preparation import _WOScratchWithStreamK

    require_b12x()
    torch.manual_seed(32310)
    m, groups, gw, rank, hidden = 640, 4, 2048, 512, 5120
    inner = groups * rank
    x = torch.randn(m, groups, gw, device="cuda", dtype=torch.bfloat16) / 4
    w_a_bf = (
        torch.randn(groups, rank, gw, device="cuda", dtype=torch.bfloat16) / gw**0.5
    )
    w_b_bf = (
        torch.randn(hidden, inner, device="cuda", dtype=torch.bfloat16) / inner**0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a_bf, w_b_bf)
    cfg = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_a_prefill_variant="v15_241_sk",
        wo_b_mma_tiler_mn=(128, 256),
        wo_b_tile_k=64,
        wo_b_prefill_variant="v15_241_sk",
    )
    caps = wo_projection.Caps(
        device="cuda",
        max_tokens=m,
        groups=groups,
        group_width=gw,
        rank=rank,
        hidden=hidden,
        dtype=torch.bfloat16,
    )

    # 1. Plain split run_wo_a / run_wo_b under Stream-K + opcheck + require_disjoint.
    plain_specs = ()
    plain_scratch_state = []

    def _prep_plain(state):
        nonlocal plain_specs
        plain_scratch_state.append(state._scratch_state)
        plain_specs = state._scratch_state.scratch_specs()
        scr = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in plain_specs
        )
        b = state.bind(scratch=scr, source_tgd=x, weights=weights)
        return PreparedCall(run=lambda: state.run(b))

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        plain_plan = wo_projection.plan(caps, override=cfg)
        sess.prepare(
            (plain_plan.request(name="wo_split_sk", prepare_call=_prep_plain),)
        )
        assert isinstance(plain_scratch_state[0], _WOScratchWithStreamK)
        assert plain_scratch_state[0].sk_nbytes > 0
        scratch = torch.empty(
            plain_specs[0].shape,
            dtype=plain_specs[0].dtype,
            device=plain_specs[0].device,
        )
        out_mono = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
        wo_projection.run_out(
            x, weights, out=out_mono, scratch=scratch, plan=plain_plan
        )

        out_split = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
        dep = wo_projection.run_wo_a(x, weights.wo_a, scratch=scratch, plan=plain_plan)
        wo_projection.run_wo_b(
            dep, weights.wo_b, out=out_split, scratch=scratch, plan=plain_plan
        )
        torch.testing.assert_close(out_split, out_mono, rtol=1e-2, atol=1e-2)

        # torch.library.opcheck + torch.compile(fullgraph=True) verify mutates_args=("out", "scratch")
        # under Stream-K (skip test_schema because PyTorch SchemaCheckMode calls allclose on Float8_e4m3fn).
        torch.library.opcheck(
            torch.ops.b12x.wo_projection_wo_b.default,
            (
                dep.tokens,
                dep.generation,
                weights.wo_b.values,
                weights.wo_b.scale_mma.view(torch.uint8),
                weights.wo_b.scale_rows.view(torch.uint8),
                weights.wo_b.values_tiled,
                out_split,
                scratch,
                plain_plan.handle,
            ),
            test_utils=("test_faketensor", "test_aot_dispatch_static"),
        )

        @torch.compile(fullgraph=True)
        def _compiled_plain_split(src_t, scr_t, out_t):
            d = wo_projection.run_wo_a(
                src_t, weights.wo_a, scratch=scr_t, plan=plain_plan
            )
            return wo_projection.run_wo_b(
                d, weights.wo_b, out=out_t, scratch=scr_t, plan=plain_plan
            )

        out_compiled = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
        _compiled_plain_split(x, scratch, out_compiled)
        torch.testing.assert_close(out_compiled, out_mono, rtol=1e-2, atol=1e-2)

        # require_disjoint rejects scratch aliasing wo_b weights.
        aliased_vals = (
            scratch[: weights.wo_b.values.numel()]
            .view(weights.wo_b.values.dtype)
            .view(weights.wo_b.values.shape)
        )
        bad_wo_b = MXFP8Rows(
            aliased_vals,
            weights.wo_b.scale_rows,
            weights.wo_b.scale_mma,
            weights.wo_b.values_tiled,
        )
        with pytest.raises(ValueError, match="overlap"):
            wo_projection.run_wo_b(
                dep, bad_wo_b, out=out_split, scratch=scratch, plan=plain_plan
            )
        x_q = wo_projection.quantize_input(x, plan=plain_plan)

    # 2. Prequantized split run_prequantized_wo_a / run_prequantized_wo_b under Stream-K + opcheck.
    preq_specs = ()

    def _prep_preq(state):
        nonlocal preq_specs
        preq_specs = state._scratch_state.scratch_specs()
        scr = torch.empty(
            preq_specs[0].shape, dtype=preq_specs[0].dtype, device=preq_specs[0].device
        )
        out_p = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
        return PreparedCall(
            run=lambda: state.run_prequantized(
                x_q=x_q, weights=weights, scratch=scr, out=out_p
            )
        )

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        preq_plan = wo_projection.plan(
            caps, invocation={"operation": "prequantized"}, override=cfg
        )
        sess.prepare(
            (preq_plan.request(name="wo_preq_split_sk", prepare_call=_prep_preq),)
        )
        scratch_p = torch.empty(
            preq_specs[0].shape, dtype=preq_specs[0].dtype, device=preq_specs[0].device
        )
        out_p_split = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
        dep_p = wo_projection.run_prequantized_wo_a(
            x_q.values, x_q.scale_mma, weights.wo_a, scratch=scratch_p, plan=preq_plan
        )
        wo_projection.run_prequantized_wo_b(
            dep_p, weights.wo_b, out=out_p_split, scratch=scratch_p, plan=preq_plan
        )
        torch.testing.assert_close(out_p_split, out_mono, rtol=1e-2, atol=1e-2)

        torch.library.opcheck(
            torch.ops.b12x.wo_projection_prequantized_wo_b.default,
            (
                dep_p.tokens,
                dep_p.generation,
                weights.wo_b.values,
                weights.wo_b.scale_mma.view(torch.uint8),
                weights.wo_b.scale_rows.view(torch.uint8),
                weights.wo_b.values_tiled,
                out_p_split,
                scratch_p,
                preq_plan.handle,
            ),
            test_utils=("test_faketensor", "test_aot_dispatch_static"),
        )

        @torch.compile(fullgraph=True)
        def _compiled_preq_split(xv, xs, scr_t, out_t):
            d = wo_projection.run_prequantized_wo_a(
                xv, xs, weights.wo_a, scratch=scr_t, plan=preq_plan
            )
            return wo_projection.run_prequantized_wo_b(
                d, weights.wo_b, out=out_t, scratch=scr_t, plan=preq_plan
            )

        out_p_compiled = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
        _compiled_preq_split(x_q.values, x_q.scale_mma, scratch_p, out_p_compiled)
        torch.testing.assert_close(out_p_compiled, out_mono, rtol=1e-2, atol=1e-2)


@cuda_required
def test_swiglu_down_128x256_streamk_workspace_gpu():
    """Verify SwiGLUDown with 128x256 tactic reserves & forwards Stream-K scratch on GPU."""
    from dataclasses import replace as dc_replace

    from b12x.gemm.blockscaled._epilogues import swiglu_down_streamk_bytes
    from b12x.preparation import BackendConfig

    require_b12x()
    torch.manual_seed(32309)
    rows, width, padded_k, out_features = 1024, 4096, 4096, 5120
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    expected_sk = swiglu_down_streamk_bytes(
        rows, out_features, padded_k, sm_count, tactic="cutedsl_128x256_k64"
    )
    assert expected_sk > 0

    query = blockscaled.FusedSwiGLUDownQuery(
        rows=rows,
        width=width,
        padded_k=padded_k,
        out_features=out_features,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
        write_scale_rows=False,
    )
    plan = dc_replace(
        blockscaled.plan_swiglu_down(
            query, device=torch.device("cuda", torch.cuda.current_device())
        ),
        override=BackendConfig(backend="cutedsl_128x256_k64"),
    )
    gate_up = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16) / 4
    vals = torch.empty((rows, padded_k), device="cuda", dtype=torch.float8_e4m3fn)
    m_tiles = (rows + 127) // 128
    k_tiles = padded_k // 128
    smma = torch.empty(
        (1, m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8
    )
    w_bf = (
        torch.randn(out_features, padded_k, device="cuda", dtype=torch.bfloat16)
        / padded_k**0.5
    )
    w_q = quantize_mxfp8_rows_torch(w_bf, retain_scale_rows=True)
    w_mma_phys = w_q.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous()
    out = torch.empty((rows, out_features), device="cuda", dtype=torch.bfloat16)

    seen_state = []
    sk_ws_holder = []

    def _prepare(state):
        seen_state.append(state)
        ws = torch.empty(expected_sk, device="cuda", dtype=torch.uint8)
        sk_ws_holder.append(ws)
        return PreparedCall(
            run=lambda: state.run(
                gate_up,
                vals,
                None,
                smma,
                w_q.values,
                w_mma_phys,
                out,
                streamk_workspace=ws,
            )
        )

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        sess.prepare((plan.request(name="swiglu_down_sk", prepare_call=_prepare),))
        assert seen_state[0].uses_128x256 is True
        blockscaled.run_swiglu_down(
            plan,
            gate_up,
            vals,
            None,
            smma,
            w_q.values,
            w_mma_phys,
            out,
            streamk_workspace=sk_ws_holder[0],
        )
    gate = gate_up[:, :width].float()
    up = gate_up[:, width:].float()
    ref_act = (F.silu(gate) * up).to(torch.bfloat16)
    ref = (ref_act.float() @ w_bf.float().T).to(torch.bfloat16)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() >= 0.995


@cuda_required
def test_prefill_128x256_streamk_zeroes_locks_on_compute_engine_without_memset_nodes():
    """Stream-K lock zeroing must run on the compute engine (0 CU_GRAPH_NODE_TYPE_MEMSET).

    Prevents SM120 Copy Engine deadlocks when Stream-K dense GEMM runs inside a
    multi-stream CUDA graph concurrently with P2P memcpy + FlagLaunch traffic,
    while still protecting against dirty ScratchArena reuse.
    """
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.dense_gemm._prefill_128x256 import (
        Prefill128x256Mxfp8Kernel,
        split_streamk_workspace,
        streamk_rem_tiles,
        streamk_required_bytes,
    )

    sm = torch.cuda.get_device_properties(0).multi_processor_count
    # Pick a 2-wave Stream-K shape (rem_tiles > 0) for the current SM count.
    m, n, k = 4096, 25600, 6144
    sk_tiles = streamk_rem_tiles(m, n, 1, k, sm)
    if sk_tiles <= 0:
        pytest.skip(f"Shape ({m}, {n}, {k}) has sk_tiles=0 on sm_count={sm}")
    req = streamk_required_bytes(m, n, 1, k, sm)

    a = (
        torch.ones((1, m, k), dtype=torch.bfloat16, device="cuda")
        .to(torch.float8_e4m3fn)
        .permute(1, 2, 0)
    )
    b = (
        torch.ones((1, n, k), dtype=torch.bfloat16, device="cuda")
        .to(torch.float8_e4m3fn)
        .permute(1, 2, 0)
    )
    c = torch.zeros((1, m, n), dtype=torch.bfloat16, device="cuda").permute(1, 2, 0)
    sfa = (
        torch.full(
            (1, (m + 127) // 128, (k // 32 + 3) // 4, 32, 4, 4),
            127,
            dtype=torch.uint8,
            device="cuda",
        )
        .view(torch.float8_e8m0fnu)
        .view(-1)
    )
    sfb = (
        torch.full(
            (1, (n + 127) // 128, (k // 32 + 3) // 4, 32, 4, 4),
            127,
            dtype=torch.uint8,
            device="cuda",
        )
        .view(torch.float8_e8m0fnu)
        .view(-1)
    )
    alpha = torch.ones((1,), dtype=torch.float32, device="cuda")
    ws = torch.full((req,), 0x5A, dtype=torch.uint8, device="cuda")
    sk_partials, sk_locks, max_sk_slots = split_streamk_workspace(ws, sk_tiles)
    assert sk_locks is not None

    kern = Prefill128x256Mxfp8Kernel(
        sf_vec_size=32,
        use_streamk=True,
        atom_shape_241=False,
        preserve_raster=True,
        alpha_is_one=True,
    )

    def wrap(t):
        return from_dlpack(t, assumed_align=16)

    # Warm compile on dirty arena and check exact output + clean self-reset locks.
    stream = torch.cuda.Stream()
    cu_stream = cuda.CUstream(stream.cuda_stream)
    with torch.cuda.stream(stream):
        kern(
            wrap(a),
            wrap(b),
            wrap(sfa),
            wrap(sfb),
            wrap(c),
            wrap(alpha),
            sm,
            cu_stream,
            sk_partials=wrap(sk_partials),
            sk_locks=wrap(sk_locks),
            max_sk_slots=max_sk_slots,
        )
    stream.synchronize()
    assert (sk_locks[:sk_tiles] == 0).all()
    assert torch.allclose(c.float(), torch.full_like(c.float(), float(k)), atol=1.0)

    # Capture into a raw CUgraph and assert ZERO MEMSET nodes (only SM kernels).
    (err,) = cuda.cuStreamBeginCapture(
        cu_stream, cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    )
    assert err == cuda.CUresult.CUDA_SUCCESS
    kern(
        wrap(a),
        wrap(b),
        wrap(sfa),
        wrap(sfb),
        wrap(c),
        wrap(alpha),
        sm,
        cu_stream,
        sk_partials=wrap(sk_partials),
        sk_locks=wrap(sk_locks),
        max_sk_slots=max_sk_slots,
    )
    err, cugraph = cuda.cuStreamEndCapture(cu_stream)
    assert err == cuda.CUresult.CUDA_SUCCESS
    try:
        err, _, num_nodes = cuda.cuGraphGetNodes(cugraph, 0)
        assert err == cuda.CUresult.CUDA_SUCCESS
        err, nodes, num_nodes = cuda.cuGraphGetNodes(cugraph, num_nodes)
        assert err == cuda.CUresult.CUDA_SUCCESS
        node_types = [cuda.cuGraphNodeGetType(node)[1] for node in nodes]
        assert all(
            t == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL for t in node_types
        ), f"Expected pure SM kernel nodes (0 MEMSET), got {node_types}"
        assert num_nodes == 2
    finally:
        cuda.cuGraphDestroy(cugraph)
