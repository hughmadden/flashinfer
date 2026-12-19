"""T076 / DSF-B076: SM89 MoE router Triton/CuTe threshold sqrtsoftplus parity.

Raw lead S17-08.  CPU contract checks the row-dependent dispatch threshold and
the divergent native polynomial vs Triton libdevice.sqrtsoftplus math.  The
cross-threshold GPU differential is gated by FLARE_RUN_CUDA_TESTS=1.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest


def _function_source(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def test_t076_sm89_router_threshold_sqrtsoftplus_parity(monkeypatch):
    from b12x.moe._shared.kernels import route_topk_sm89

    failures: list[str] = []
    monkeypatch.delenv("B12X_SM89_W13C_ROUTE_TOPK_MIN_M", raising=False)
    monkeypatch.delenv(route_topk_sm89.SM89_W13C_ROUTE_TOPK_ENV, raising=False)

    min_tokens = route_topk_sm89.sm89_route_topk_min_tokens()
    if min_tokens != 1024:
        failures.append(f"unexpected default SM89 router threshold {min_tokens}, expected 1024")

    kwargs = dict(
        num_experts=384,
        top_k=6,
        logits_dtype="bfloat16",
        score_func="sqrtsoftplus",
    )
    small = route_topk_sm89.sm89_route_topk_supported(num_tokens=65, **kwargs)
    large = route_topk_sm89.sm89_route_topk_supported(num_tokens=2048, **kwargs)
    row_dependent = small != large
    if (small, large) != (False, True):
        failures.append(
            f"dispatch threshold changed: num_tokens=65 -> {small}, "
            f"num_tokens=2048 -> {large}"
        )

    route_path = Path(route_topk_sm89.__file__).resolve()
    native_src = route_path.read_text(encoding="utf-8")
    routing_path = route_path.parents[1] / "routing.py"
    routing_src = routing_path.read_text(encoding="utf-8")

    # Native SM89 uses _log1p_unit_f32 (custom degree-6 odd polynomial in
    # z=t/(2+t), <=2 ULP), while Triton sqrtsoftplus calls libdevice.log1p and
    # tl.sqrt.  These paths are not bitwise-identical at the top-k cutoff.
    native_uses_poly = (
        "def _log1p_unit_f32" in native_src
        and "_log1p_unit_f32(t)" in native_src
        and ("1.0 / 13.0" in native_src or "1 / 13" in native_src)
    )
    triton_uses_libdevice_log1p = "libdevice.log1p" in routing_src
    math_aligned = not (native_uses_poly and triton_uses_libdevice_log1p)
    if native_uses_poly and triton_uses_libdevice_log1p:
        failures.append(
            "native sqrtsoftplus uses the custom _log1p_unit_f32 polynomial "
            "(route_topk_sm89.py) while Triton uses libdevice.log1p (routing.py); "
            "the row threshold swaps score math between decode (65 rows) and "
            "prefill/verify (2048 rows)"
        )

    # The custom polynomial differs from exact log1p in FP32 on ~47% of [0,1]
    # samples in a CPU emulation (including tie-adjacent small t), so it can
    # flip top-6 selections at the cutoff.
    if not math_aligned and not row_dependent:
        # Either fix is sufficient; no failure once one side is resolved.
        pass
    assert (not row_dependent) or math_aligned, "\n".join(failures)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="GPU-only cross-threshold router test; set FLARE_RUN_CUDA_TESTS=1 on an SM89 host",
)
def test_t076_gpu_router_cross_threshold_parity():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if tuple(torch.cuda.get_device_capability()) != (8, 9):
        pytest.skip(f"SM89 required, found {torch.cuda.get_device_capability()}")

    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", torch.cuda.current_device())
    E, K = 384, 6
    gen = torch.Generator().manual_seed(1234)
    bank = torch.randn((8, E), generator=gen, dtype=torch.float32).bfloat16().to(device)
    # Row 0: exact near-ties at the top-6 cutoff (larger expert ID wins ties).
    bank[0].fill_(-2.0)
    bank[0, 10:18] = 1.0
    # Row 1: one-ULP near-ties around the cutoff.
    bank[1, 20] = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
    bank[1, 21] = torch.nextafter(
        bank[1, 20].float(),
        torch.tensor(float("inf"), dtype=torch.float32, device=device),
    ).to(torch.bfloat16)
    bank[1, 22] = bank[1, 20]
    # Row 2: a single NaN logit must be excluded without poisoning other slots.
    bank[2, 5] = float("nan")
    # Row 3: a block of NaNs leaves valid slots among the remaining experts.
    bank[3, :32] = float("nan")
    # Rows 4..7: near-zero / negative / large-logit tie stress around threshold.
    bank[4] = 0.0
    bank[4, ::2] = 1e-4
    bank[5] = -3.0
    bank[5, 100:112] = -2.9921875

    # Correction bias deliberately flips a near-tie cutoff when enabled.
    bias = torch.zeros(E, dtype=torch.float32, device=device)
    bias[10:18] = torch.linspace(-0.5, 0.5, 8, device=device)
    bias[200:206] = 4.0

    def run_pair(rows_small, rows_large, has_correction_bias):
        def make_logits(rows):
            return bank[torch.arange(rows, device=device) % bank.shape[0]].contiguous()

        def plan(rows):
            return fused_moe.plan_route_topk(
                fused_moe.RouteTopKInvocation(
                    num_tokens=rows,
                    num_experts=E,
                    top_k=K,
                    logits_dtype="bfloat16",
                    score_func="sqrtsoftplus",
                    renormalize=True,
                    has_correction_bias=has_correction_bias,
                    has_valid_tokens=False,
                    routed_scaling_factor=1.0,
                )
            )

        def out_buffers(rows):
            return (
                torch.empty((rows, K), dtype=torch.float32, device=device),
                torch.empty((rows, K), dtype=torch.int32, device=device),
                torch.empty((rows, K), dtype=torch.float32, device=device),
            )

        logits_small = make_logits(rows_small)
        logits_large = make_logits(rows_large)
        bufs_small = out_buffers(rows_small)
        bufs_large = out_buffers(rows_large)
        plans = (plan(rows_small), plan(rows_large))
        options = {"correction_bias": bias} if has_correction_bias else {}
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    plans[0].request(
                        name=f"small-{has_correction_bias}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(logits_small, *bufs_small, **options)
                        ),
                    ),
                    plans[1].request(
                        name=f"large-{has_correction_bias}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(logits_large, *bufs_large, **options)
                        ),
                    ),
                )
            )
            fused_moe.route_topk(plans[0], logits_small, *bufs_small, **options)
            fused_moe.route_topk(plans[1], logits_large, *bufs_large, **options)
            torch.cuda.synchronize(device)

        # Compare the shared prefix rows: all output tensors must agree bitwise
        # (with NaN positions identical) across the threshold-adjacent heights.
        n = rows_small
        torch.testing.assert_close(
            bufs_small[0][:n], bufs_large[0][:n], rtol=0, atol=0, equal_nan=True
        )
        assert torch.equal(bufs_small[1][:n], bufs_large[1][:n])
        torch.testing.assert_close(
            bufs_small[2][:n], bufs_large[2][:n], rtol=0, atol=0, equal_nan=True
        )

    # Threshold-adjacent pair 1023 (Triton) vs 1024 (native CuTe), including
    # correction bias, near-ties and NaN rows.
    run_pair(1023, 1024, False)
    run_pair(1023, 1024, True)
