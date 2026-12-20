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
def test_t076_gpu_router_cross_threshold_parity(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if tuple(torch.cuda.get_device_capability()) != (8, 9):
        pytest.skip(f"SM89 required, found {torch.cuda.get_device_capability()}")

    monkeypatch.delenv("B12X_SM89_W13C_ROUTE_TOPK_MIN_M", raising=False)
    monkeypatch.delenv("B12X_SM89_W13C_ROUTE_TOPK", raising=False)
    monkeypatch.delenv("B12X_MOE_SM89_W12C", raising=False)

    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.route_topk_sm89 import Sm89RouteTopkLauncher
    from b12x.moe.fused_moe import _preparation as prep
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", torch.cuda.current_device())
    E, K = 384, 6

    def bf16_bits(bits: int) -> torch.Tensor:
        return torch.tensor(bits, dtype=torch.int16).view(torch.bfloat16)

    # Deterministic fixture with controlled BF16 cutoffs.  Row 1's cutoff lies
    # between two representably distinct BF16 values (1.0 = 0x3F80 and its
    # next BF16 up 1.0078125 = 0x3F81) and has no stray logits above 1.0
    # beyond the five deliberate high entries plus the unbiased cutoff winner.
    bank = torch.empty((8, E), dtype=torch.bfloat16)
    bank[0].fill_(-2.0)
    bank[0, 10:18] = 1.0  # exact top-6 cutoff ties -> larger expert ID wins

    bank[1].fill_(-3.0)
    bank[1, 0:5] = 2.5
    bank[1, 20] = bf16_bits(0x3F81)  # 1.0078125 (unbiased 6th)
    bank[1, 21] = bf16_bits(0x3F80)  # 1.0 (unbiased 8th; lost larger-ID tie to 22)
    bank[1, 22] = bf16_bits(0x3F80)  # 1.0 tie with 21; larger expert ID wins 7th
    bank[1, 23] = bf16_bits(0x3F7F)  # 0.99609375
    bank[1, 24] = bf16_bits(0x3F7E)  # 0.9921875
    assert int((bank[1].float() > 1.0).sum().item()) == 6

    bank[2].fill_(-3.0)
    bank[2, 0:5] = 2.0
    bank[2, 5] = float("nan")
    bank[2, 6] = bf16_bits(0x3F81)
    bank[2, 7] = bf16_bits(0x3F80)
    bank[2, 8] = bf16_bits(0x3F7F)

    bank[3].fill_(-3.0)
    bank[3, :32] = float("nan")
    bank[3, 40:46] = torch.tensor(
        [0x3F81, 0x3F80, 0x3F7F, 0x3F7E, 0x3F7D, 0x3F7C], dtype=torch.int16
    ).view(torch.bfloat16)

    bank[4].fill_(0.0)
    bank[4, ::2] = 1e-4
    bank[5].fill_(-3.0)
    # -2.984375 is the next BF16 value above -3.0; -2.9921875 would round
    # back to -3.0 in BF16 and erase the intended near-tie fixture.
    bank[5, 100:112] = -2.984375
    bank[6].fill_(-3.0)
    bank[6, 60:68] = torch.tensor(
        [0x3F81, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F7F, 0x3F7E],
        dtype=torch.int16,
    ).view(torch.bfloat16)
    bank[7] = bank[1]
    bank = bank.to(device)

    # Correction bias deliberately flips the near-tie cutoffs when enabled:
    # row 0's exact 1.0 tie at 10:18 uses the ramp.  For row 1, unbiased order
    # is 20 then 22 then 21 (larger-ID tie wins); +0.05 on expert 21 moves
    # expert 21 from eighth to sixth (biased order 21, 20, 22) while keeping
    # the first five winners 0..4.  A tiny targeted bias avoids making fixed
    # experts win every fixture row.
    bias = torch.zeros(E, dtype=torch.float32, device=device)
    bias[10:18] = torch.linspace(-0.5, 0.5, 8, device=device)
    bias[21] = 0.05

    def invocation(rows: int, has_correction_bias: bool):
        return fused_moe.RouteTopKInvocation(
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

    def assert_literal_bitwise_equal(a: torch.Tensor, b: torch.Tensor, label: str):
        assert a.shape == b.shape and a.dtype == b.dtype, label
        if a.dtype == torch.float32:
            # Literal bit equality (including any NaN payload), not a tolerance
            # comparison with equal_nan.
            assert torch.equal(
                a.contiguous().view(torch.int32),
                b.contiguous().view(torch.int32),
            ), label
        else:
            assert torch.equal(a, b), label

    def run_pair(rows_small: int, rows_large: int, has_correction_bias: bool):
        inv_small = invocation(rows_small, has_correction_bias)
        inv_large = invocation(rows_large, has_correction_bias)
        plan_small = fused_moe.plan_route_topk(inv_small)
        plan_large = fused_moe.plan_route_topk(inv_large)

        # Verify the prepared plans really select Triton below 1024 rows and
        # native SM89 CuTe at/above the threshold.
        for inv, rows, expect_native in (
            (inv_small, rows_small, False),
            (inv_large, rows_large, True),
        ):
            launcher = prep.compile_route_topk(
                prep.ROUTE_TUNING.encode_query(inv.query()), device.index
            )
            assert isinstance(launcher, Sm89RouteTopkLauncher) is expect_native, (
                f"num_tokens={rows}: expected native={expect_native}, "
                f"got {type(launcher).__name__}"
            )

        def make_logits(rows: int) -> torch.Tensor:
            return bank[torch.arange(rows, device=device) % bank.shape[0]].contiguous()

        def out_buffers(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty((rows, K), dtype=torch.float32, device=device),
                torch.empty((rows, K), dtype=torch.int32, device=device),
                torch.empty((rows, K), dtype=torch.float32, device=device),
            )

        logits_small = make_logits(rows_small)
        logits_large = make_logits(rows_large)
        bufs_small = out_buffers(rows_small)
        bufs_large = out_buffers(rows_large)
        options = {"correction_bias": bias} if has_correction_bias else {}
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    plan_small.request(
                        name=f"small-{has_correction_bias}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(logits_small, *bufs_small, **options)
                        ),
                    ),
                    plan_large.request(
                        name=f"large-{has_correction_bias}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(logits_large, *bufs_large, **options)
                        ),
                    ),
                )
            )
            fused_moe.route_topk(plan_small, logits_small, *bufs_small, **options)
            fused_moe.route_topk(plan_large, logits_large, *bufs_large, **options)
            torch.cuda.synchronize(device)

        # Compare all shared-prefix rows literally bit-for-bit across the
        # threshold-adjacent heights (logits, expert ids, weights).
        n = rows_small
        label = f"{rows_small} vs {rows_large} bias={has_correction_bias}"
        assert_literal_bitwise_equal(bufs_small[0][:n], bufs_large[0][:n], f"logits {label}")
        assert_literal_bitwise_equal(bufs_small[1][:n], bufs_large[1][:n], f"ids {label}")
        assert_literal_bitwise_equal(bufs_small[2][:n], bufs_large[2][:n], f"weights {label}")

    # Restore the previous 65/2048-row comparison alongside 1023/1024.
    for rows_small, rows_large in ((65, 2048), (1023, 1024)):
        for has_correction_bias in (False, True):
            run_pair(rows_small, rows_large, has_correction_bias)
