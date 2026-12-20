#!/usr/bin/env python3
"""Quokka dense Trellis shape microbenchmark for SM120/SM121.

Covers every Quokka projection at TP1 plus TP2/TP4 row-parallel (N-sharded)
and column-parallel (K-sharded) shards, across native Trellis rates K4/K5/K6
and batch sizes M=1..2048.  Each prepared ``trellis_linear`` plan uses the
default native b12x mixed-dtype Hadamard path (no ``exllamav3_ext`` and only
``gemm_output``/``rotated_compute`` scratch buffers).

Run on an SM120 or SM121 Blackwell host from the repository root::

    python tests/experimental/b12x/bench_quokka_trellis_shapes.py \\
        --compute-dtype bfloat16 --verify-parity \\
        --json /tmp/quokka_trellis_bench.json

Use ``--quick`` for a small smoke matrix, or restrict with ``--shape-filter``,
``--bits``, ``--m`` and ``--compute-dtype``.  The script reports latency in
microseconds, effective GB/s (weight + minimal activation I/O) and effective
TFLOPS, and fails (exit code 1) if the M=8 or M=3 latency trend shows a cliff
or regression beyond the configured ratios.  ``--verify-parity`` additionally
compares each selected default plan against an independent whole-tile
(``schedule_whole_tiles=True``) reference GEMM.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from dataclasses import dataclass


def _discover_repo_root() -> Path:
    """Locate the checkout without indexing a fixed number of parent dirs."""
    starts = [Path(__file__).resolve().parent, Path.cwd()]
    for entry in sys.path:
        try:
            starts.append(Path(entry or ".").resolve())
        except OSError:
            continue
    seen: set[Path] = set()
    for start in starts:
        for candidate in (start, *start.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            if (
                candidate / "flashinfer" / "experimental" / "b12x" / "_compat"
            ).is_dir():
                return candidate
    return Path(__file__).resolve().parent


_REPO_ROOT = _discover_repo_root()
for _path in (_REPO_ROOT, _REPO_ROOT / "flashinfer/experimental/b12x/_compat"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


@dataclass(frozen=True)
class QuokkaShape:
    label: str
    in_features: int
    out_features: int


# Quokka / Matilda Quokka dense projections (input -> output features).
QUOKKA_BASE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("mlp_gate_up_12288", 5120, 12288),
    ("attn_10240", 5120, 10240),
    ("proj_6144", 5120, 6144),
    ("mlp_gate_up_17408", 5120, 17408),
    ("mlp_down_17408", 17408, 5120),
    ("down_6144", 6144, 5120),
)

DEFAULT_BITS = (4, 5, 6)
DEFAULT_MS = (1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
DEFAULT_TPS = (1, 2, 4)


def build_quokka_shapes(
    base_shapes: tuple[tuple[str, int, int], ...] = QUOKKA_BASE_SHAPES,
    tps: tuple[int, ...] = DEFAULT_TPS,
    *,
    dedupe: bool = True,
) -> list[QuokkaShape]:
    """Expand base Quokka projections into TP1 and TP2/TP4 shard shapes."""
    expanded: list[tuple[str, int, int]] = []
    # Emit TP1 base projections first so canonical labels name the base shape.
    if 1 in tps:
        for name, k_dim, n_dim in base_shapes:
            expanded.append((f"{name}/tp1", k_dim, n_dim))
    for tp in tps:
        if tp == 1:
            continue
        for name, k_dim, n_dim in base_shapes:
            if k_dim % tp:
                raise ValueError(f"{name}: K={k_dim} is not divisible by TP={tp}")
            if n_dim % tp:
                raise ValueError(f"{name}: N={n_dim} is not divisible by TP={tp}")
            expanded.append((f"{name}/tp{tp}-out", k_dim, n_dim // tp))
            expanded.append((f"{name}/tp{tp}-in", k_dim // tp, n_dim))
    if not dedupe:
        return [QuokkaShape(*item) for item in expanded]
    aliases: dict[tuple[int, int], list[str]] = {}
    order: list[tuple[int, int]] = []
    for label, k_dim, n_dim in expanded:
        key = (k_dim, n_dim)
        if key not in aliases:
            aliases[key] = []
            order.append(key)
        aliases[key].append(label)
    result = []
    for key in order:
        labels = aliases[key]
        label = labels[0] if len(labels) == 1 else f"{labels[0]}+{len(labels) - 1}"
        result.append(QuokkaShape(label, key[0], key[1]))
    return result


def _parse_int_list(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of positive integers"
        )
    return values


_COMPUTE_DTYPE_ALIASES = {"fp16": "float16", "bf16": "bfloat16"}


def _normalize_compute_dtype_name(name: str) -> str:
    return _COMPUTE_DTYPE_ALIASES.get(name, name)


def _compute_dtypes(name: str, torch):
    name = _normalize_compute_dtype_name(name)
    if name == "float16":
        return (torch.float16,)
    if name == "bfloat16":
        return (torch.bfloat16,)
    if name == "both":
        return (torch.float16, torch.bfloat16)
    raise ValueError(f"unsupported compute dtype {name!r}")


def _x_dtype(name: str, torch):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"unsupported activation dtype {name!r}")


def _effective_metrics(
    *, m: int, k_dim: int, n_dim: int, bits: int, latency_us: float, element_bytes: int
) -> dict[str, float]:
    weight_bytes = k_dim * n_dim * bits / 8.0
    # Minimal external traffic: weights + input activation + output activation.
    io_bytes = weight_bytes + (m * k_dim + m * n_dim) * element_bytes
    seconds = latency_us * 1e-6
    return {
        "weight_bytes": weight_bytes,
        "effective_gbs": io_bytes / seconds / 1e9,
        "weight_gbs": weight_bytes / seconds / 1e9,
        "effective_tflops": (2.0 * m * k_dim * n_dim) / seconds / 1e12,
    }


def _time_prepared_call(
    trellis_linear,
    *,
    session,
    plan,
    x,
    kwargs,
    device,
    graph_repeats: int,
    timed_replays: int,
    warmup: int,
):
    """Measure steady-state device latency with a captured CUDA graph."""
    import torch

    for _ in range(warmup):
        trellis_linear.run(x, plan=plan, **kwargs)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with session.capture(), torch.cuda.graph(graph):
            for _ in range(graph_repeats):
                trellis_linear.run(x, plan=plan, **kwargs)
        torch.cuda.synchronize(device)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(min(3, timed_replays)):
            graph.replay()
        torch.cuda.synchronize(device)
        start.record()
        for _ in range(timed_replays):
            graph.replay()
        end.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start.elapsed_time(end))
        latency_us = elapsed_ms * 1000.0 / (timed_replays * graph_repeats)
    finally:
        graph.reset()
    return latency_us


def _whole_tile_reference_config(*, n_dim: int):
    """Whole-tile reference tile that never selects the Stream-K schedule."""
    from b12x.gemm.trellis_linear._tuning import TrellisConfig

    tile_n = 256 if n_dim % 256 == 0 else 128
    return TrellisConfig(backend="cutedsl", block_rows=64, tile_k=64, tile_n=tile_n)


def _check_parity(
    trellis_linear,
    *,
    weight,
    x_dtype,
    device,
    m: int,
    k_dim: int,
    n_dim: int,
    compute_dtype,
    compile_workers: int,
):
    """Compare the default plan with an independent whole-tile GEMM reference.

    The reference forces ``block_rows=64, tile_k=64`` with an explicit plan
    override so it compiles ``schedule_whole_tiles=True`` and never shares the
    Stream-K GEMM path. For M <= 64 the reference runs 65 rows (with zero
    padding) so it uses the same native M16+ whole-tile geometry without
    falling into the M8 path; only the first M rows are compared.
    """
    import torch
    from b12x.preparation import PreparedCall, PreparationSession

    x = (torch.randn((m, k_dim), device=device) * 0.1).to(x_dtype)
    ref_m = m if m > 64 else 65
    if ref_m == m:
        x_ref = x
    else:
        x_ref = torch.zeros((ref_m, k_dim), dtype=x_dtype, device=device)
        x_ref[:m].copy_(x)
    out_native = torch.empty((m, n_dim), dtype=x_dtype, device=device)
    gemm_native = torch.empty((m, n_dim), dtype=compute_dtype, device=device)
    rot_native = torch.empty((m, k_dim), dtype=compute_dtype, device=device)
    out_ref = torch.empty((ref_m, n_dim), dtype=x_dtype, device=device)
    gemm_ref = torch.empty((ref_m, n_dim), dtype=compute_dtype, device=device)
    rot_ref = torch.empty((ref_m, k_dim), dtype=compute_dtype, device=device)

    def _request(name, rows, x_in, kwargs, override=None):
        query = trellis_linear.query_from_weight(
            weight,
            max_rows=rows,
            input_dtype=x_dtype,
            output_mode="provided",
            c_tmp_mode="internal",
            gemm_output_provided=True,
            rotated_compute_provided=True,
        )
        plan = trellis_linear.plan(query, weight=weight, override=override)
        request = plan.request(
            name=name,
            prepare_call=lambda state, _x=x_in, _kw=kwargs: PreparedCall(
                run=lambda: state.run(_x, **_kw)
            ),
        )
        return plan, request

    native_kwargs = {
        "output": out_native,
        "gemm_output": gemm_native,
        "rotated_compute": rot_native,
    }
    ref_kwargs = {
        "output": out_ref,
        "gemm_output": gemm_ref,
        "rotated_compute": rot_ref,
    }
    native_plan, native_req = _request("native", m, x, native_kwargs)
    reference_config = _whole_tile_reference_config(n_dim=n_dim)
    ref_plan, ref_req = _request(
        "whole_tile_ref", ref_m, x_ref, ref_kwargs, override=reference_config
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=compile_workers
    ) as session:
        session.prepare((native_req, ref_req))
        reference_state = ref_plan.prepared.state
        if reference_state.launch.kernel.schedule_whole_tiles is not True:
            raise RuntimeError(
                "parity reference did not select whole-tile scheduling"
            )
        trellis_linear.run(x, plan=native_plan, **native_kwargs)
        trellis_linear.run(x_ref, plan=ref_plan, **ref_kwargs)
        torch.cuda.synchronize(device)
    native_view = out_native[:m].float()
    ref_view = out_ref[:m].float()
    rel_l2 = float(
        (native_view - ref_view).norm() / ref_view.norm().clamp_min(1e-12)
    )
    return rel_l2


def _analyze_trends(records: list[dict], *, m8_threshold: float, m3_threshold: float):
    """Compute M=8 cliff and M=3 regression ratios per configured shape group."""
    grouped: dict[tuple, dict[int, float]] = {}
    for record in records:
        key = (
            record["shape"],
            record["in_features"],
            record["out_features"],
            record["bits"],
            record["compute_dtype"],
            record["input_dtype"],
        )
        grouped.setdefault(key, {})[int(record["m"])] = float(record["latency_us"])

    m8_checks = []
    m3_checks = []
    for key, latencies in grouped.items():
        if {6, 8, 16}.issubset(latencies):
            trend = latencies[6] + (latencies[16] - latencies[6]) * 0.2
            ratio = latencies[8] / max(trend, 1e-9)
            m8_checks.append(
                {
                    "shape": key[0],
                    "in_features": key[1],
                    "out_features": key[2],
                    "bits": key[3],
                    "compute_dtype": key[4],
                    "input_dtype": key[5],
                    "m6_us": latencies[6],
                    "m8_us": latencies[8],
                    "m16_us": latencies[16],
                    "expected_m8_us": trend,
                    "m8_cliff_ratio": ratio,
                    "ok": ratio <= m8_threshold,
                }
            )
        if {2, 3, 4}.issubset(latencies):
            trend = latencies[2] + (latencies[4] - latencies[2]) * 0.5
            ratio = latencies[3] / max(trend, 1e-9)
            m3_checks.append(
                {
                    "shape": key[0],
                    "in_features": key[1],
                    "out_features": key[2],
                    "bits": key[3],
                    "compute_dtype": key[4],
                    "input_dtype": key[5],
                    "m2_us": latencies[2],
                    "m3_us": latencies[3],
                    "m4_us": latencies[4],
                    "expected_m3_us": trend,
                    "m3_regression_ratio": ratio,
                    "ok": ratio <= m3_threshold,
                }
            )
    return m8_checks, m3_checks


def run_benchmark(args) -> int:
    import torch
    from b12x.gemm import trellis_linear
    from b12x.preparation import PreparedCall, PreparationSession

    if not torch.cuda.is_available():
        print("bench_quokka_trellis_shapes requires a CUDA GPU", file=sys.stderr)
        return 2
    major, minor = torch.cuda.get_device_capability()
    if major != 12 or minor not in (0, 1):
        print(
            f"bench_quokka_trellis_shapes requires SM120/SM121, found sm_{major}{minor}",
            file=sys.stderr,
        )
        return 2
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)

    bits_list = tuple(args.bits)
    m_list = tuple(args.m)
    tps = tuple(args.tp)
    compute_dtypes = _compute_dtypes(args.compute_dtype, torch)
    x_dtype = _x_dtype(args.x_dtype, torch)
    element_bytes = torch.tensor([], dtype=x_dtype).element_size()

    base_shapes = QUOKKA_BASE_SHAPES
    if args.quick:
        base_shapes = QUOKKA_BASE_SHAPES[: min(2, len(QUOKKA_BASE_SHAPES))]
        if len(bits_list) > 1:
            bits_list = bits_list[:1]
        quick_ms = tuple(m for m in m_list if m in (1, 3, 8))
        m_list = quick_ms or m_list[:3]
    if args.shape_filter:
        base_shapes = tuple(
            item for item in base_shapes if args.shape_filter in item[0]
        )
        if not base_shapes:
            print("shape filter matched no Quokka projections", file=sys.stderr)
            return 2
    shapes = build_quokka_shapes(base_shapes, tps, dedupe=not args.no_dedupe)
    if not shapes:
        print("no benchmark shapes selected", file=sys.stderr)
        return 2

    print(
        f"device={torch.cuda.get_device_name(device)} "
        f"sm={major}{minor} sms={properties.multi_processor_count} "
        f"shapes={len(shapes)} bits={bits_list} M={m_list}",
        file=sys.stderr,
    )
    records: list[dict] = []
    parity_records: list[dict] = []

    for shape_index, shape in enumerate(shapes, 1):
        k_dim, n_dim = shape.in_features, shape.out_features
        for compute_dtype in compute_dtypes:
            for bits in bits_list:
                print(
                    f"[{shape_index}/{len(shapes)}] {shape.label} "
                    f"K={k_dim} N={n_dim} bits={bits} "
                    f"compute={str(compute_dtype).removeprefix('torch.')}",
                    file=sys.stderr,
                    flush=True,
                )
                generator = torch.Generator(device=device).manual_seed(
                    0xC0FFEE ^ (k_dim * 131 + n_dim * 17 + bits * 7)
                )
                trellis = torch.randint(
                    -32768,
                    32767,
                    (k_dim // 16, n_dim // 16, 16 * bits),
                    generator=generator,
                    dtype=torch.int16,
                    device=device,
                )
                suh = torch.ones(k_dim, dtype=torch.float16, device=device)
                svh = torch.ones(n_dim, dtype=torch.float16, device=device)
                weight = trellis_linear.prepare_weight(
                    trellis,
                    suh,
                    svh,
                    codebook="mcg",
                    params_dtype=compute_dtype,
                )
                del trellis

                if args.verify_parity or args.check_parity:
                    parity_m = args.parity_m if args.parity_m in m_list else m_list[0]
                    rel_l2 = _check_parity(
                        trellis_linear,
                        weight=weight,
                        x_dtype=x_dtype,
                        device=device,
                        m=parity_m,
                        k_dim=k_dim,
                        n_dim=n_dim,
                        compute_dtype=compute_dtype,
                        compile_workers=args.workers,
                    )
                    parity_ok = rel_l2 <= args.parity_tolerance
                    parity_records.append(
                        {
                            "shape": shape.label,
                            "in_features": k_dim,
                            "out_features": n_dim,
                            "bits": bits,
                            "compute_dtype": str(compute_dtype).removeprefix("torch."),
                            "rows": parity_m,
                            "reference": "whole_tile",
                            "rel_l2": rel_l2,
                            "ok": parity_ok,
                        }
                    )
                    print(
                        f"    parity M={parity_m} rel_l2={rel_l2:.3e} "
                        f"{'OK' if parity_ok else 'FAIL'}",
                        file=sys.stderr,
                    )

                for m in m_list:
                    torch.manual_seed(20261220 + m)
                    x = (torch.randn((m, k_dim), device=device) * 0.1).to(x_dtype)
                    output = torch.empty((m, n_dim), dtype=x_dtype, device=device)
                    gemm_output = torch.empty(
                        (m, n_dim), dtype=compute_dtype, device=device
                    )
                    rotated_compute = torch.empty(
                        (m, k_dim), dtype=compute_dtype, device=device
                    )
                    kwargs = {
                        "output": output,
                        "gemm_output": gemm_output,
                        "rotated_compute": rotated_compute,
                    }
                    query = trellis_linear.query_from_weight(
                        weight,
                        max_rows=m,
                        input_dtype=x_dtype,
                        output_mode="provided",
                        c_tmp_mode="internal",
                        gemm_output_provided=True,
                        rotated_compute_provided=True,
                    )
                    plan = trellis_linear.plan(query, weight=weight)
                    request = plan.request(
                        name=f"quokka_{shape.label}_{bits}_{m}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(x, **kwargs)
                        ),
                    )
                    with PreparationSession(
                        device=device,
                        autotune=False,
                        compile_workers=args.workers,
                    ) as session:
                        session.prepare((request,))
                        latency_us = _time_prepared_call(
                            trellis_linear,
                            session=session,
                            plan=plan,
                            x=x,
                            kwargs=kwargs,
                            device=device,
                            graph_repeats=args.graph_reps,
                            timed_replays=args.replays,
                            warmup=args.warmup,
                        )
                    metrics = _effective_metrics(
                        m=m,
                        k_dim=k_dim,
                        n_dim=n_dim,
                        bits=bits,
                        latency_us=latency_us,
                        element_bytes=element_bytes,
                    )
                    record = {
                        "shape": shape.label,
                        "in_features": k_dim,
                        "out_features": n_dim,
                        "bits": bits,
                        "compute_dtype": str(compute_dtype).removeprefix("torch."),
                        "input_dtype": str(x_dtype).removeprefix("torch."),
                        "m": m,
                        "latency_us": latency_us,
                        **metrics,
                    }
                    records.append(record)
                    print(
                        f"    M={m:4d} {latency_us:9.2f} us "
                        f"{metrics['effective_gbs']:8.1f} GB/s "
                        f"{metrics['effective_tflops']:7.2f} TFLOPS",
                        file=sys.stderr,
                        flush=True,
                    )
                del weight, suh, svh

    m8_checks, m3_checks = _analyze_trends(
        records,
        m8_threshold=args.m8_cliff_ratio,
        m3_threshold=args.m3_regression_ratio,
    )
    cliff_failures = [
        ("M=8 cliff", item)
        for item in m8_checks
        if not item["ok"]
    ] + [
        ("M=3 regression", item)
        for item in m3_checks
        if not item["ok"]
    ]

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "device": torch.cuda.get_device_name(device),
                    "compute_capability": [major, minor],
                    "records": records,
                    "m8_checks": m8_checks,
                    "m3_checks": m3_checks,
                    "parity": parity_records,
                    "cliff_failures": len(cliff_failures),
                },
                indent=2,
            )
        )
    if args.csv:
        if records:
            fields = list(records[0].keys())
            with Path(args.csv).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)

    print("\n=== Quokka Trellis summary ===")
    print(
        f"records={len(records)} "
        f"m8_checks={len(m8_checks)} "
        f"m3_checks={len(m3_checks)} "
        f"parity={len(parity_records)}"
    )
    if m8_checks:
        worst8 = max(m8_checks, key=lambda item: item["m8_cliff_ratio"])
        print(
            f"worst M=8 cliff ratio={worst8['m8_cliff_ratio']:.3f} "
            f"(limit {args.m8_cliff_ratio:.3f}) at "
            f"{worst8['shape']} bits={worst8['bits']} "
            f"compute={worst8['compute_dtype']}: "
            f"M6={worst8['m6_us']:.2f}us M8={worst8['m8_us']:.2f}us "
            f"M16={worst8['m16_us']:.2f}us"
        )
    if m3_checks:
        worst3 = max(m3_checks, key=lambda item: item["m3_regression_ratio"])
        print(
            f"worst M=3 ratio={worst3['m3_regression_ratio']:.3f} "
            f"(limit {args.m3_regression_ratio:.3f}) at "
            f"{worst3['shape']} bits={worst3['bits']} "
            f"compute={worst3['compute_dtype']}: "
            f"M2={worst3['m2_us']:.2f}us M3={worst3['m3_us']:.2f}us "
            f"M4={worst3['m4_us']:.2f}us"
        )
    if parity_records:
        worst_parity = max(parity_records, key=lambda item: item["rel_l2"])
        print(
            f"worst parity rel_l2={worst_parity['rel_l2']:.3e} "
            f"(limit {args.parity_tolerance:.3e}) at "
            f"{worst_parity['shape']} bits={worst_parity['bits']}"
        )
    if cliff_failures:
        print(
            f"FAILED: {len(cliff_failures)} M=8/M=3 trend violations",
            file=sys.stderr,
        )
        for kind, item in cliff_failures[:10]:
            print(
                f"  {kind}: {item['shape']} bits={item['bits']} "
                f"compute={item['compute_dtype']} "
                "ratio="
                f"{item.get('m8_cliff_ratio', item.get('m3_regression_ratio')):.3f}",
                file=sys.stderr,
            )
        if not args.no_assert:
            return 1
    else:
        print("M=8 cliff: none; M=3 regression: none")

    if parity_records and any(not item["ok"] for item in parity_records):
        print("FAILED: parity tolerance exceeded", file=sys.stderr)
        if not args.no_assert:
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Quokka dense Trellis shapes (TP1/TP2/TP4, K4/K5/K6, "
            "M=1..2048) on SM120/SM121."
        )
    )
    parser.add_argument("--device", type=int, default=torch_device_default())
    parser.add_argument(
        "--compute-dtype",
        type=_normalize_compute_dtype_name,
        choices=("float16", "bfloat16", "both"),
        default="bfloat16",
    )
    parser.add_argument("--x-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--bits", type=_parse_int_list, default=DEFAULT_BITS,
        help="comma-separated Trellis rates (default: 4,5,6)",
    )
    parser.add_argument(
        "--m", type=_parse_int_list, default=DEFAULT_MS,
        help="comma-separated token counts (default: 1,2,3,4,6,8,16,...,2048)",
    )
    parser.add_argument(
        "--tp", type=_parse_int_list, default=DEFAULT_TPS,
        help="comma-separated tensor-parallel degrees (default: 1,2,4)",
    )
    parser.add_argument(
        "--shape-filter", default="",
        help="only benchmark base projections whose name contains this substring",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="keep duplicate TP shard shapes separate in the output",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run a tiny smoke subset (two base shapes, one bit, M=1/3/8)",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--graph-reps", type=int, default=20)
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help=(
            "compare each selected default plan against an independent "
            "whole-tile (schedule_whole_tiles=True) reference GEMM"
        ),
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="legacy alias for --verify-parity",
    )
    parser.add_argument("--parity-m", type=int, default=3)
    parser.add_argument("--parity-tolerance", type=float, default=1e-2)
    parser.add_argument("--m8-cliff-ratio", type=float, default=1.35)
    parser.add_argument("--m3-regression-ratio", type=float, default=1.25)
    parser.add_argument("--json", default="")
    parser.add_argument("--csv", default="")
    parser.add_argument(
        "--no-assert",
        action="store_true",
        help="report trend/parity violations without failing the process",
    )
    return parser


def torch_device_default() -> int:
    try:
        import torch

        return torch.cuda.current_device() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
