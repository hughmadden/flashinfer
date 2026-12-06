from __future__ import annotations

import math
import os
import pytest
import torch

from b12x.attention.paged_decode._preparation import (
    PreparedPagedDecode,
    scratch_specs,
)
from b12x.attention.paged_decode._sm89_paged_decode import (
    is_tc_eligible,
    run_sm89_paged_decode,
)
from b12x.attention.paged_decode._tuning import (
    PagedDecodeConfig,
    PagedDecodeQuery,
    default_config,
    validate_config,
)


def _make_prepared(query: PagedDecodeQuery, config: PagedDecodeConfig, device: torch.device):
    validate_config(query, config, device)
    dummy_o = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=device)
    dummy_lse = torch.empty((1, 1, 1), dtype=torch.float32, device=device)
    dummy_sinks = torch.zeros((query.num_q_heads,), dtype=torch.float32, device=device)
    dummy_descale = torch.ones((1,), dtype=torch.float32, device=device)
    return PreparedPagedDecode(
        query=query,
        config=config,
        device=device,
        programs={},
        dummy_part=(dummy_o, dummy_lse),
        dummy_sinks=dummy_sinks,
        dummy_descale=dummy_descale,
    )


def _alloc_scratch(query: PagedDecodeQuery, config: PagedDecodeConfig, device: torch.device):
    if not config.split_kv:
        return ()
    return tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in scratch_specs(query, config, device)
    )


def _fp32_paged_attention_ref(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    softmax_scale: float,
    window_left: int,
    causal: bool,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    descale_layout: str = "tensor",
    sinks: torch.Tensor | None = None,
    tail_k_cache: torch.Tensor | None = None,
    tail_v_cache: torch.Tensor | None = None,
    tail_pages_per_request: int = 0,
) -> torch.Tensor:
    B = int(cache_seqlens.shape[0])
    page_size = int(k_cache.shape[1])
    Hq = int(q.shape[1])
    Hkv = int(k_cache.shape[2])
    group = Hq // Hkv
    D = int(q.shape[2])
    out = torch.zeros_like(q, dtype=torch.float32)

    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    for b in range(B):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        q_len = q1 - q0
        if q_len <= 0:
            continue
        kv_len = int(cache_seqlens[b].item())
        if kv_len <= 0:
            continue
        starts = kv_len - q_len
        if tail_pages_per_request > 0 and tail_k_cache is not None and tail_v_cache is not None:
            full_pages = starts // page_size
            full_toks = full_pages * page_size
            ks, vs = [], []
            if full_pages > 0:
                pids = page_table[b, :full_pages].long()
                ks.append(k_cache[pids].reshape(full_toks, Hkv, D))
                vs.append(v_cache[pids].reshape(full_toks, Hkv, D))
            tail_needed = kv_len - full_toks
            tk_b = tail_k_cache[b * tail_pages_per_request : (b + 1) * tail_pages_per_request].reshape(-1, Hkv, D)
            tv_b = tail_v_cache[b * tail_pages_per_request : (b + 1) * tail_pages_per_request].reshape(-1, Hkv, D)
            ks.append(tk_b[:tail_needed])
            vs.append(tv_b[:tail_needed])
            k_seq = torch.cat(ks, dim=0).float()
            v_seq = torch.cat(vs, dim=0).float()
        else:
            num_pages = (kv_len + page_size - 1) // page_size
            pids = page_table[b, :num_pages].long()
            k_seq = k_cache[pids].reshape(-1, Hkv, D)[:kv_len].float()
            v_seq = v_cache[pids].reshape(-1, Hkv, D)[:kv_len].float()

        if is_fp8 and k_descale is not None and v_descale is not None:
            if descale_layout == "tensor":
                k_seq = k_seq * k_descale.reshape(1, 1, 1).float()
                v_seq = v_seq * v_descale.reshape(1, 1, 1).float()
            elif descale_layout == "head":
                k_seq = k_seq * k_descale[b].reshape(1, Hkv, 1).float()
                v_seq = v_seq * v_descale[b].reshape(1, Hkv, 1).float()

        q_b = q[q0:q1].float()
        k_exp = k_seq.repeat_interleave(group, dim=1)
        v_exp = v_seq.repeat_interleave(group, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q_b, k_exp) * softmax_scale
        q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)[:, None]
        k_pos = torch.arange(kv_len, device=q.device)[None, :]
        mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device)
        if causal:
            mask &= k_pos <= q_pos
        if window_left >= 0:
            mask &= k_pos >= (q_pos - window_left)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))

        if sinks is not None:
            s_val = sinks.float().reshape(Hq, 1, 1).expand(Hq, q_len, 1)
            scores_cat = torch.cat([scores, s_val], dim=-1)
            probs = torch.softmax(scores_cat, dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", probs, v_exp)
    return out


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _build_pool_and_inputs(
    *,
    B: int,
    W: int,
    seqlens: list[int],
    kv_dtype: str,
    window_left: int,
    tail_pages: int,
    device: torch.device,
    q_lens: list[int] | None = None,
    has_sinks: bool = False,
    descale_layout: str = "tensor",
    seed: int = 1234,
):
    g = torch.Generator(device=device).manual_seed(seed)
    page_size = 128
    Hq, Hkv, D = 8, 1, 128
    if q_lens is None:
        q_lens = [W] * B
    assert len(q_lens) == B and len(seqlens) == B
    total_q = sum(q_lens)
    cu_list = [0]
    for ql in q_lens:
        cu_list.append(cu_list[-1] + ql)
    cu_seqlens_q = torch.tensor(cu_list, dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor(seqlens, dtype=torch.int32, device=device)

    max_pages_per_req = max((s + page_size - 1) // page_size for s in seqlens)
    pool_pages = max(512, max_pages_per_req + 16)
    k_raw = torch.randn((pool_pages, page_size, Hkv, D), generator=g, device=device, dtype=torch.float32) * 0.5
    v_raw = torch.randn((pool_pages, page_size, Hkv, D), generator=g, device=device, dtype=torch.float32) * 0.5
    if kv_dtype == "float8_e4m3fn":
        k_cache = k_raw.to(torch.float8_e4m3fn)
        v_cache = v_raw.to(torch.float8_e4m3fn)
        if descale_layout == "tensor":
            k_descale = torch.tensor([1.15], dtype=torch.float32, device=device)
            v_descale = torch.tensor([0.85], dtype=torch.float32, device=device)
        else:
            k_descale = torch.linspace(0.8, 1.3, B, device=device, dtype=torch.float32).reshape(B, Hkv)
            v_descale = torch.linspace(1.2, 0.7, B, device=device, dtype=torch.float32).reshape(B, Hkv)
    else:
        k_cache = k_raw.to(torch.bfloat16)
        v_cache = v_raw.to(torch.bfloat16)
        k_descale = v_descale = None

    page_table = torch.randint(0, pool_pages, (B, max_pages_per_req), generator=g, device=device, dtype=torch.int32)
    q = (torch.randn((total_q, Hq, D), generator=g, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    sinks = torch.linspace(-1.0, 1.0, Hq, device=device, dtype=torch.float32) if has_sinks else None

    tail_k = tail_v = None
    if tail_pages > 0:
        dt = torch.float8_e4m3fn if kv_dtype == "float8_e4m3fn" else torch.bfloat16
        tail_k = (torch.randn((B * tail_pages, page_size, Hkv, D), generator=g, device=device, dtype=torch.float32) * 0.5).to(dt)
        tail_v = (torch.randn((B * tail_pages, page_size, Hkv, D), generator=g, device=device, dtype=torch.float32) * 0.5).to(dt)
        for b in range(B):
            starts = seqlens[b] - q_lens[b]
            prefix = starts % page_size
            if prefix > 0:
                pid = int(page_table[b, starts // page_size].item())
                tail_k[b * tail_pages, :prefix] = k_cache[pid, :prefix]
                tail_v[b * tail_pages, :prefix] = v_cache[pid, :prefix]

    query = PagedDecodeQuery(
        kv_dtype=kv_dtype,
        num_q_heads=Hq,
        num_kv_heads=Hkv,
        head_dim_qk=D,
        head_dim_vo=D,
        page_size=page_size,
        max_batch=B,
        max_q_per_req=W,
        window_left=window_left,
        causal=True,
        has_sinks=has_sinks,
        descale_layout=descale_layout,
        sm_count=114,
        tail_pages_per_request=tail_pages,
    )
    return query, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, sinks, tail_k, tail_v


def _run_pair(query, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, k_descale, v_descale, sinks, tail_k, tail_v, device):
    cfg = default_config(query, device)
    prep = _make_prepared(query, cfg, device)
    scratch = _alloc_scratch(query, cfg, device)
    out_tc = torch.empty_like(q)
    out_sc = torch.empty_like(q)
    scale = 1.0 / math.sqrt(query.head_dim_qk)

    binding_tc = prep.bind(
        plan=None,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        output=out_tc,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        k_descale=k_descale,
        v_descale=v_descale,
        tail_k_cache=tail_k,
        tail_v_cache=tail_v,
        softmax_scale=scale,
    )
    assert binding_tc.relative_bias is q
    os.environ.pop("B12X_SM89_DISABLE_TC", None)
    assert is_tc_eligible(query, binding_tc), f"Expected TC eligible for {query}"

    run_sm89_paged_decode(query, cfg, binding_tc, device)
    torch.cuda.synchronize(device)

    binding_sc = prep.bind(
        plan=None,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        output=out_sc,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        k_descale=k_descale,
        v_descale=v_descale,
        tail_k_cache=tail_k,
        tail_v_cache=tail_v,
        softmax_scale=scale,
    )
    os.environ["B12X_SM89_DISABLE_TC"] = "1"
    try:
        assert not is_tc_eligible(query, binding_sc)
        run_sm89_paged_decode(query, cfg, binding_sc, device)
        torch.cuda.synchronize(device)
    finally:
        os.environ.pop("B12X_SM89_DISABLE_TC", None)

    return cfg, out_tc, out_sc


def test_tuning_config_sm89_splits():
    for kv_dtype, window_left, tail_pages in [
        ("float8_e4m3fn", -1, 0),
        ("bfloat16", 32767, 2),
    ]:
        for B, exp_splits in [(1, 128), (4, 57), (8, 28), (16, 14), (32, 7)]:
            for W in (1, 4, 5, 9):
                q = PagedDecodeQuery(
                    kv_dtype=kv_dtype,
                    num_q_heads=8,
                    num_kv_heads=1,
                    head_dim_qk=128,
                    head_dim_vo=128,
                    page_size=128,
                    max_batch=B,
                    max_q_per_req=W,
                    window_left=window_left,
                    causal=True,
                    has_sinks=False,
                    descale_layout="tensor",
                    sm_count=114,
                    tail_pages_per_request=tail_pages,
                )
                cfg = default_config(q)
                validate_config(q, cfg)
                assert cfg.split_kv is True, (kv_dtype, B, W, cfg)
                assert cfg.head_splits == 1, (kv_dtype, B, W, cfg)
                assert cfg.max_splits == exp_splits, (kv_dtype, B, W, cfg, exp_splits)


@pytest.mark.parametrize("B", [1, 4, 16, 32])
@pytest.mark.parametrize("W", [1, 4, 5, 9])
@pytest.mark.parametrize("case", ["swa512", "global16k", "global32k"])
def test_ergo_fp8_tc_split_parity(B, W, case):
    device = torch.device("cuda:0")
    if case == "swa512":
        window_left = 511
        seqlens = [2048 - (b * 13) % 400 for b in range(B)]
    elif case == "global16k":
        window_left = -1
        seqlens = [16384 - (b * 17) % 256 for b in range(B)]
    else:
        window_left = -1
        seqlens = [32768 - (b * 19) % 256 for b in range(B)]

    args = _build_pool_and_inputs(
        B=B, W=W, seqlens=seqlens, kv_dtype="float8_e4m3fn", window_left=window_left, tail_pages=0, device=device,
        seed=1000 + B * 31 + W * 7 + len(case),
    )
    query, q, k_cache, v_cache, pt, csl, csq, kd, vd, sinks, tk, tv = args
    cfg, out_tc, out_sc = _run_pair(*args, device)

    assert torch.isfinite(out_tc).all(), "NaN/Inf in TC output"
    assert torch.isfinite(out_sc).all(), "NaN/Inf in Scalar output"

    cos_sc = _cosine(out_tc, out_sc)
    max_abs_sc = float((out_tc.float() - out_sc.float()).abs().max().item())
    assert cos_sc >= 0.9999, f"TC vs Scalar cos={cos_sc:.6f} max_abs={max_abs_sc:.5f} ({B},{W},{case})"
    assert max_abs_sc <= 0.03, f"TC vs Scalar max_abs={max_abs_sc:.5f} ({B},{W},{case})"

    if case == "swa512" or B <= 4 or (B == 16 and W in (1, 4)) or (B == 32 and W == 4 and case == "global16k"):
        ref = _fp32_paged_attention_ref(
            q, k_cache, v_cache, pt, csl, csq,
            softmax_scale=1.0 / math.sqrt(128), window_left=window_left, causal=True,
            k_descale=kd, v_descale=vd, descale_layout="tensor",
        )
        cos_ref = _cosine(out_tc, ref)
        max_abs_ref = float((out_tc.float() - ref).abs().max().item())
        assert cos_ref >= 0.9999, f"TC vs FP32 cos={cos_ref:.6f} max_abs={max_abs_ref:.5f} ({B},{W},{case})"
        assert max_abs_ref <= 0.03, f"TC vs FP32 max_abs={max_abs_ref:.5f} ({B},{W},{case})"


def test_ergo_fp8_edge_cases_sinks_varlen_head_descale():
    device = torch.device("cuda:0")
    seqlens = [13, 127, 128, 129, 511, 512, 513, 2049]
    q_lens = [1, 4, 9, 2, 5, 9, 1, 7]
    for window_left in (-1, 511):
        for has_sinks in (False, True):
            for descale_layout in ("tensor", "head"):
                args = _build_pool_and_inputs(
                    B=8, W=9, seqlens=seqlens, q_lens=q_lens, kv_dtype="float8_e4m3fn",
                    window_left=window_left, tail_pages=0, device=device,
                    has_sinks=has_sinks, descale_layout=descale_layout, seed=777,
                )
                query, q, k_cache, v_cache, pt, csl, csq, kd, vd, sinks, tk, tv = args
                _, out_tc, out_sc = _run_pair(*args, device)
                ref = _fp32_paged_attention_ref(
                    q, k_cache, v_cache, pt, csl, csq,
                    softmax_scale=1.0 / math.sqrt(128), window_left=window_left, causal=True,
                    k_descale=kd, v_descale=vd, descale_layout=descale_layout, sinks=sinks,
                )
                assert torch.isfinite(out_tc).all()
                assert _cosine(out_tc, ref) >= 0.9999
                assert _cosine(out_tc, out_sc) >= 0.9999
                assert float((out_tc.float() - ref).abs().max().item()) <= 0.03


@pytest.mark.parametrize("B", [1, 4, 16, 32])
@pytest.mark.parametrize("W", [1, 4, 5, 9])
@pytest.mark.parametrize("case", ["boundary", "16k", "32k"])
def test_dspark_bf16_tc_tail_split_parity(B, W, case):
    device = torch.device("cuda:0")
    if case == "boundary":
        base = [W + 1, 126, 127, 128, 129, 130, 255, 256, 257, 513]
        seqlens = [max(W, base[b % len(base)]) for b in range(B)]
    elif case == "16k":
        seqlens = [16384 - (b * 13) % 256 for b in range(B)]
    else:
        seqlens = [32768 - (b * 17) % 256 for b in range(B)]

    args = _build_pool_and_inputs(
        B=B, W=W, seqlens=seqlens, kv_dtype="bfloat16", window_left=32767, tail_pages=2, device=device,
        seed=2000 + B * 29 + W * 11 + len(case),
    )
    query, q, k_cache, v_cache, pt, csl, csq, kd, vd, sinks, tk, tv = args
    cfg, out_tc, out_sc = _run_pair(*args, device)
    assert cfg.split_kv is True

    assert torch.isfinite(out_tc).all(), "NaN/Inf in DSpark BF16 TC output"
    assert torch.isfinite(out_sc).all(), "NaN/Inf in DSpark BF16 Scalar output"

    cos_sc = _cosine(out_tc, out_sc)
    max_abs_sc = float((out_tc.float() - out_sc.float()).abs().max().item())
    assert cos_sc >= 0.9999, f"DSpark TC vs Scalar cos={cos_sc:.6f} max_abs={max_abs_sc:.5f} ({B},{W},{case})"
    assert max_abs_sc <= 0.02, f"DSpark TC vs Scalar max_abs={max_abs_sc:.5f} ({B},{W},{case})"

    if case == "boundary" or B <= 4 or (B == 16 and W in (1, 4)) or (B == 32 and W == 4 and case == "16k"):
        ref = _fp32_paged_attention_ref(
            q, k_cache, v_cache, pt, csl, csq,
            softmax_scale=1.0 / math.sqrt(128), window_left=32767, causal=True,
            tail_k_cache=tk, tail_v_cache=tv, tail_pages_per_request=2,
        )
        cos_ref = _cosine(out_tc, ref)
        max_abs_ref = float((out_tc.float() - ref).abs().max().item())
        assert cos_ref >= 0.9999, f"DSpark TC vs FP32 cos={cos_ref:.6f} max_abs={max_abs_ref:.5f} ({B},{W},{case})"
        assert max_abs_ref <= 0.02, f"DSpark TC vs FP32 max_abs={max_abs_ref:.5f} ({B},{W},{case})"


def _bench_us(fn, warmup=5, iters=30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def test_sm89_tc_speedup_benchmark():
    device = torch.device("cuda:0")
    print("\n=== SM89 TC vs OLD SCALAR PAGED DECODE BENCHMARK (GPU 0, us) ===")
    print('Family       Ctx        B  W    Old_us     TC_us  Speedup Splits')
    cases = [
        ("Ergo-FP8", "swa512", "float8_e4m3fn", 511, 0, 2048),
        ("Ergo-FP8", "16k",    "float8_e4m3fn", -1,  0, 16384),
        ("Ergo-FP8", "32k",    "float8_e4m3fn", -1,  0, 32768),
        ("DSpark-BF16", "16k", "bfloat16",    32767, 2, 16384),
        ("DSpark-BF16", "32k", "bfloat16",    32767, 2, 32768),
    ]
    for fam, cname, kv_dtype, wl, tp, seq in cases:
        for B, W in [(1, 4), (1, 9), (4, 5), (16, 4), (32, 1), (32, 4)]:
            args = _build_pool_and_inputs(
                B=B, W=W, seqlens=[seq] * B, kv_dtype=kv_dtype, window_left=wl, tail_pages=tp, device=device, seed=99
            )
            query, q, k_cache, v_cache, pt, csl, csq, kd, vd, sinks, tk, tv = args
            cfg_new = default_config(query, device)
            prep_new = _make_prepared(query, cfg_new, device)
            sc_new = _alloc_scratch(query, cfg_new, device)
            out = torch.empty_like(q)
            b_new = prep_new.bind(
                plan=None, scratch=sc_new, q=q, k_cache=k_cache, v_cache=v_cache, output=out,
                page_table=pt, cache_seqlens=csl, cu_seqlens_q=csq,
                k_descale=kd, v_descale=vd, tail_k_cache=tk, tail_v_cache=tv,
                softmax_scale=1.0 / math.sqrt(128),
            )
            if fam == "DSpark-BF16" and B >= 16:
                cfg_old = PagedDecodeConfig(split_kv=False, max_splits=1, head_splits=4, stage_rows=16, num_stages=9, min_tiles_per_split=4)
            else:
                cfg_old = cfg_new
            prep_old = _make_prepared(query, cfg_old, device)
            sc_old = _alloc_scratch(query, cfg_old, device)
            b_old = prep_old.bind(
                plan=None, scratch=sc_old, q=q, k_cache=k_cache, v_cache=v_cache, output=out,
                page_table=pt, cache_seqlens=csl, cu_seqlens_q=csq,
                k_descale=kd, v_descale=vd, tail_k_cache=tk, tail_v_cache=tv,
                softmax_scale=1.0 / math.sqrt(128),
            )
            os.environ["B12X_SM89_DISABLE_TC"] = "1"
            old_us = _bench_us(lambda: run_sm89_paged_decode(query, cfg_old, b_old, device))
            os.environ.pop("B12X_SM89_DISABLE_TC", None)
            tc_us = _bench_us(lambda: run_sm89_paged_decode(query, cfg_new, b_new, device))
            print(f"{fam:<12} {cname:<8} {B:>3} {W:>2} {old_us:>9.1f} {tc_us:>9.1f} {old_us/tc_us:>7.2f}x {cfg_new.max_splits:>6}")
