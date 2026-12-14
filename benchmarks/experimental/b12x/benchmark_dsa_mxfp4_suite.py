"""Reproducible SM120 benchmark suite for prepared b12x MXFP4 DSA indexer paths.

Covers single-query decode (with optional ``persistent_merge_state``), page-block
candidate decode, standard 1-query/request batched decode, speculative multi-query
decode, dense prefill, hierarchical prefill (``candidate_topk_blocks=2048``),
small-Q hierarchical single-row decode (``--suite small-q-hier`` covering 64K
``Q=1..15`` and 4K ``B1_W8`` checks), and MXFP4 Q quantization (with and without
fused tail-64 interleaved Q-RoPE).

Works against both ``main`` and feature branches (detecting optional
``Caps.persistent_merge_state`` and ``quantize_q_mxfp4(..., angles=...)`` at
runtime so matched before/after runs use the exact same harness).
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT / "flashinfer" / "experimental"), str(ROOT)):
    if _p not in sys.path:
        sys.path.append(_p)

import torch

from b12x.attention import dsa_indexer as dsa
from b12x.preparation import PreparationSession, PreparedCall


DEFAULT_CASES: tuple[tuple[str, dict], ...] = (
    (
        "decode_M1_kv8k",
        dict(rows=1, kv_len=8192, mode="decode", persistent_ms=True),
    ),
    (
        "decode_M1_kv32k",
        dict(rows=1, kv_len=32768, mode="decode", persistent_ms=True),
    ),
    (
        "decode_M1_kv64k",
        dict(rows=1, kv_len=65536, mode="decode", persistent_ms=True),
    ),
    (
        "decode_M1_kv128k",
        dict(rows=1, kv_len=131072, mode="decode", persistent_ms=True),
    ),
    (
        "cand_M1_kv64k_c2048",
        dict(rows=1, kv_len=65536, mode="decode", max_candidates=2048),
    ),
    (
        "mq_decode_M16_kv32k_r16",
        dict(rows=16, kv_len=32768, mode="decode", num_requests=16),
    ),
    (
        "mq_decode_M48_kv32k_r48",
        dict(rows=48, kv_len=32768, mode="decode", num_requests=48),
    ),
    (
        "mq_spec_M16_kv32k_r1",
        dict(rows=16, kv_len=32768, mode="decode", num_requests=1),
    ),
    (
        "mq_spec_M48_kv32k_r1",
        dict(rows=48, kv_len=32768, mode="decode", num_requests=1),
    ),
    (
        "mq_batch_M48_kv32k_r8",
        dict(rows=48, kv_len=32768, mode="decode", num_requests=8),
    ),
    (
        "prefill_M2048_kv4k",
        dict(rows=2048, kv_len=4096, mode="prefill"),
    ),
    (
        "prefill_M2048_kv8k",
        dict(rows=2048, kv_len=8192, mode="prefill"),
    ),
    (
        "prefill_M4096_kv4k",
        dict(rows=4096, kv_len=4096, mode="prefill"),
    ),
    (
        "hier_prefill_M256_kv64k",
        dict(rows=256, kv_len=65536, mode="prefill", candidate_topk_blocks=2048),
    ),
    (
        "hier_prefill_M1024_kv64k",
        dict(rows=1024, kv_len=65536, mode="prefill", candidate_topk_blocks=2048),
    ),
)

SMALL_Q_HIER_CASES: tuple[tuple[str, dict], ...] = (
    *(
        (
            f"hier_decode_h{heads}_Q{rows}_kv64k",
            dict(
                rows=rows,
                kv_len=65536,
                mode="decode",
                num_heads=heads,
                page_size=128,
                candidate_topk_blocks=2048,
                pass_qsl=False,
                realistic_scales=True,
            ),
        )
        for heads in (32, 64)
        for rows in (1, 2, 4, 8, 15)
    ),
    *(
        (
            f"hier_decode_h{heads}_Q8_kv4k",
            dict(
                rows=8,
                kv_len=4096,
                mode="decode",
                num_heads=heads,
                page_size=128,
                candidate_topk_blocks=2048,
                pass_qsl=False,
                realistic_scales=True,
            ),
        )
        for heads in (32, 64)
    ),
)

SUITES: dict[str, tuple[tuple[str, dict], ...]] = {
    "default": DEFAULT_CASES,
    "small-q-hier": SMALL_Q_HIER_CASES,
}


def _bench_median_us(fn, *, warmup: int, iters: int, graph_replays: int = 0) -> float:
    if graph_replays > 0:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(graph_replays):
                fn()
        torch.cuda.synchronize()
        replay = graph.replay
        scale = 1000.0 / graph_replays
    else:
        replay = fn
        scale = 1000.0
    for _ in range(warmup):
        replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        replay()
        ends[i].record()
    torch.cuda.synchronize()
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends, strict=True))
    return times_ms[len(times_ms) // 2] * scale


def run_case(
    name: str,
    *,
    rows: int,
    kv_len: int,
    mode: str,
    num_requests: int = 1,
    num_heads: int = 64,
    page_size: int = 64,
    max_candidates: int = 0,
    candidate_topk_blocks: int = 0,
    persistent_ms: bool = False,
    pass_qsl: bool = True,
    realistic_scales: bool = False,
    warmup: int = 15,
    iters: int = 60,
    graph_replays: int = 0,
) -> tuple[str, float, float | None, float | None, dict]:
    device = torch.device("cuda:0")
    head_dim = 128
    topk = 512
    pages = (kv_len + page_size - 1) // page_size
    page_bytes = dsa.index_mxfp4_page_bytes(page_size)

    gen = torch.Generator(device=device).manual_seed(42)
    q_bf16 = torch.randn(
        (rows, num_heads, head_dim), dtype=torch.bfloat16, device=device, generator=gen
    )
    q_mxfp4 = torch.empty(
        (rows, num_heads, head_dim // 2), dtype=torch.uint8, device=device
    )
    q_scales = torch.empty(
        (rows, num_heads, head_dim // 32), dtype=torch.uint8, device=device
    )
    weights = torch.rand(
        (rows, num_heads), dtype=torch.bfloat16, device=device, generator=gen
    )
    k_cache = torch.randint(
        0, 255, (pages + 4, page_bytes), dtype=torch.uint8, device=device, generator=gen
    )
    if realistic_scales:
        k_cache[:, page_size * 64 : page_size * 68] = torch.randint(
            122,
            132,
            (pages + 4, page_size * 4),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        )

    if num_requests == 1:
        pt_rows = 1 if rows > 1 else rows
        page_table = (
            torch.arange(pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(pt_rows, pages)
            .contiguous()
        )
        qsl = (
            torch.tensor([0, rows], dtype=torch.int32, device=device)
            if rows > 1 and pass_qsl
            else None
        )
    else:
        pt_rows = num_requests
        page_table = (
            torch.arange(pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .repeat(pt_rows, 1)
            .contiguous()
        )
        per_req = rows // num_requests
        qsl = torch.arange(0, rows + 1, per_req, dtype=torch.int32, device=device)

    if mode == "prefill" and num_requests == 1:
        cache_lengths = torch.linspace(
            max(topk, kv_len - rows + 1), kv_len, rows, device=device
        ).to(torch.int32)
    else:
        cache_lengths = torch.full((rows,), kv_len, dtype=torch.int32, device=device)
    active_width = torch.tensor([kv_len], dtype=torch.int32, device=device)
    out_idx = torch.empty((rows, topk), dtype=torch.int32, device=device)

    cand_idx = None
    cand_len = None
    if max_candidates > 0:
        # Page-aligned 64-token candidate blocks matching hierarchical stage-1 output.
        num_pages_sel = max_candidates // page_size
        page_starts = (
            torch.linspace(0, pages - 1, num_pages_sel, device=device).to(torch.int32)
            * page_size
        )
        block_offs = torch.arange(page_size, dtype=torch.int32, device=device)
        cand_row = (page_starts.unsqueeze(1) + block_offs.unsqueeze(0)).reshape(-1)
        cand_idx = cand_row.unsqueeze(0).repeat(rows, 1).contiguous()
        cand_len = torch.full((rows,), max_candidates, dtype=torch.int32, device=device)

    caps_kwargs = dict(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=rows,
        max_page_table_width=pages,
        topk=topk,
        mode=mode,
        max_batch=pt_rows,
        page_size=page_size,
        cache_format="mxfp4",
        max_candidates=max_candidates,
        candidate_topk_blocks=candidate_topk_blocks,
    )
    if (
        persistent_ms
        and hasattr(dsa.Caps, "__dataclass_fields__")
        and "persistent_merge_state" in dsa.Caps.__dataclass_fields__
    ):
        caps_kwargs["persistent_merge_state"] = True

    caps = dsa.Caps(**caps_kwargs)
    tensors = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_idx,
    )
    if cand_idx is not None:
        tensors["candidate_indices"] = cand_idx
        tensors["candidate_lengths"] = cand_len
    if candidate_topk_blocks > 0:
        tensors["candidate_output"] = torch.empty(
            (rows, candidate_topk_blocks * 8), dtype=torch.int32, device=device
        )
        tensors["candidate_output_lengths"] = torch.empty(
            (rows,), dtype=torch.int32, device=device
        )
    if qsl is not None:
        tensors["query_start_loc"] = qsl

    plan = dsa.plan(caps, invocation=dsa.invocation_from_tensors(caps, **tensors))
    holder: dict = {}

    def _prep(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        pms = None
        bind_kwargs = dict(scratch=scratch, **tensors)
        if persistent_ms and hasattr(state, "merge_state_numel"):
            ms_n = state.merge_state_numel
            if ms_n > 0:
                pms = torch.zeros((ms_n,), dtype=torch.int32, device=device)
                bind_kwargs["persistent_merge_state"] = pms
        binding = state.bind(**bind_kwargs)
        holder["state"] = state
        holder["binding"] = binding
        holder["scratch"] = scratch
        holder["pms"] = pms
        return PreparedCall(
            run=lambda: state.run(binding), owners=(binding, scratch, pms)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name=name, prepare_call=_prep),))
        dsa.quantize_q_mxfp4(plan, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales)
        state = holder["state"]
        binding = holder["binding"]
        us = _bench_median_us(
            lambda: state.run(binding),
            warmup=warmup,
            iters=iters,
            graph_replays=graph_replays,
        )
        mq_hier = getattr(state, "multiquery_hierarchical", None)
        mq_dispatch = getattr(state, "multiquery_dispatch", None)
        meta = {
            "multiquery_hierarchical": list(mq_hier) if mq_hier is not None else None,
            "p1_splits": int(mq_dispatch[3])
            if mq_hier is not None and mq_dispatch is not None
            else None,
        }
        q_us = None
        qr_us = None
        if name == "prefill_M2048_kv4k":
            q_us = _bench_median_us(
                lambda: dsa.quantize_q_mxfp4(
                    plan, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales
                ),
                warmup=warmup,
                iters=iters,
                graph_replays=graph_replays,
            )
            if "angles" in inspect.signature(dsa.quantize_q_mxfp4).parameters:
                angles = torch.randn((rows, 64), dtype=torch.float32, device=device)
                qr_us = _bench_median_us(
                    lambda: dsa.quantize_q_mxfp4(
                        plan, q_bf16, q_mxfp4=q_mxfp4, q_scales=q_scales, angles=angles
                    ),
                    warmup=warmup,
                    iters=iters,
                    graph_replays=graph_replays,
                )
    return name, round(us, 2), q_us, qr_us, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label", default="pr345", help="Label for printed/JSON output"
    )
    parser.add_argument(
        "--suite",
        choices=tuple(SUITES),
        default="default",
        help="Named benchmark case suite to execute",
    )
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument(
        "--graph-replays",
        type=int,
        default=0,
        help="Replays per captured CUDA graph (0 runs eager launches)",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional subset of case names to run",
    )
    parser.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    selected = set(args.cases) if args.cases else None
    results = {
        "label": args.label,
        "suite": args.suite,
        "graph_replays": args.graph_replays,
        "gpu": torch.cuda.get_device_name(0),
        "dsa_module": dsa.__file__,
        "cases": {},
        "dispatch": {},
    }
    print(f"[{args.label}] module={dsa.__file__}", flush=True)
    for name, kw in SUITES[args.suite]:
        if selected is not None and name not in selected:
            continue
        k, v, q_us, qr_us, meta = run_case(
            name,
            warmup=args.warmup,
            iters=args.iters,
            graph_replays=args.graph_replays,
            **kw,
        )
        results["cases"][k] = v
        if meta["multiquery_hierarchical"] is not None:
            results["dispatch"][k] = meta
            dispatch_suffix = (
                f"  mq_hier={tuple(meta['multiquery_hierarchical'])}"
                f" p1_splits={meta['p1_splits']}"
            )
        else:
            dispatch_suffix = ""
        print(f"[{args.label}] {k:28s}: {v:8.2f} us{dispatch_suffix}", flush=True)
        if q_us is not None:
            results["cases"]["quantize_q_M2048"] = round(q_us, 2)
            print(
                f"[{args.label}] {'quantize_q_M2048':28s}: {q_us:8.2f} us", flush=True
            )
        if qr_us is not None:
            results["cases"]["quantize_q_rope_M2048"] = round(qr_us, 2)
            print(
                f"[{args.label}] {'quantize_q_rope_M2048':28s}: {qr_us:8.2f} us",
                flush=True,
            )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
