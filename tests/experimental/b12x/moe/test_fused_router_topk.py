"""SM120 single-launch fused Router GEMV + Top-K with PDL weight prefetch tests."""

from __future__ import annotations

import glob
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import cuda.bindings.driver as cu
import pytest
import torch

from b12x._lib import compiler as _b12x_compiler
from b12x._lib.compile_plan import load_programs, program_keys
from b12x.moe import fused_moe
from b12x.moe._shared.routing import route_topk

from ..conftest import require_b12x


def _reference_linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.mm(x.float(), weight.float().t())


def _run_reference_route(
    logits: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = logits.shape[0]
    dev = logits.device
    tl = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    rw = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    route_topk(
        logits,
        tl,
        ids,
        rw,
        renormalize=renormalize,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
        routed_scaling_factor=routed_scaling_factor,
        num_valid_tokens=num_valid_tokens,
    )
    return tl, ids, rw


@pytest.mark.parametrize("rows", [1, 2, 4, 7, 8, 16])
@pytest.mark.parametrize("score_func", ["sigmoid", "sqrtsoftplus", "softmax"])
def test_fused_router_topk_ds41_parity(rows: int, score_func: str) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 16, 5120, 384, 6):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(1234 + rows)
    h, e, k = 5120, 384, 6
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = torch.randn((e,), device=device, generator=gen, dtype=torch.float32) * 0.1

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=16,
        score_func=score_func,
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(16, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize()

    ref_logits = _reference_linear_fp32(x, w)
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        ref_logits,
        k,
        score_func=score_func,
        renormalize=True,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )

    assert torch.all(counter == 0), f"arrive_counter leaked: {counter}"
    assert (logits - ref_logits).abs().max().item() < 1e-4
    assert torch.equal(ids, ref_ids), f"ID mismatch:\n{ids}\nvs\n{ref_ids}"
    assert (tl - ref_tl).abs().max().item() < 1e-4
    assert (rw - ref_rw).abs().max().item() < 1e-5


@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("experts,split_k", [(384, None), (250, 1)])
def test_fused_router_topk_image_bias_and_valid_tokens(
    bias_dtype: torch.dtype, experts: int, split_k: int | None
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    h, rows, k = 1024, 6, 4
    if not fused_moe.supports_fused_router_topk(device, 8, h, experts, k):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(42)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((experts, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = (torch.randn((experts,), device=device, generator=gen) * 0.2).to(bias_dtype)
    ib = (torch.randn((experts,), device=device, generator=gen) * 0.2).to(bias_dtype)
    imask = torch.tensor(
        [False, True, False, True, True, False], dtype=torch.bool, device=device
    )
    n_valid = torch.tensor([4], dtype=torch.int32, device=device)

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        experts,
        k,
        max_rows=8,
        split_k=split_k,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=True,
        has_valid_tokens=True,
        bias_dtype=bias_dtype,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, experts, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(experts),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, experts), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        image_correction_bias=ib,
        image_mask=imask,
        num_valid_tokens=n_valid,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize()

    ref_logits = _reference_linear_fp32(x, w)
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        ref_logits,
        k,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=cb.float(),
        image_correction_bias=ib.float(),
        image_mask=imask,
        num_valid_tokens=n_valid,
        routed_scaling_factor=1.5,
    )
    assert torch.all(counter == 0)
    assert torch.equal(ids, ref_ids)
    assert (rw - ref_rw).abs().max().item() < 1e-5
    assert torch.all(ids[4:] == -1)
    assert torch.all(rw[4:] == 0.0)


def test_fused_router_topk_ties_and_nan_handling() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    h, e, k, rows = 256, 64, 6, 3
    if not fused_moe.supports_fused_router_topk(device, 8, h, e, k):
        pytest.skip("SM120 required for fused router top-k")

    x = torch.ones((rows, h), dtype=torch.bfloat16, device=device) * 0.1
    x[2].fill_(float("nan"))
    # Duplicate weight rows force exact ties -> descending expert ID tie-break.
    w = torch.zeros((e, h), dtype=torch.bfloat16, device=device)
    w[0:16].fill_(0.05)
    w[16:32].fill_(0.05)
    w[32:48].fill_(-0.02)
    w[48:64].fill_(0.05)

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=8,
        split_k=1,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(x, w, partials, counter, tl, ids, rw, router_logits=logits)
    torch.cuda.synchronize()

    ref_logits = _reference_linear_fp32(x, w)
    _, ref_ids, ref_rw = _run_reference_route(
        ref_logits, k, score_func="sigmoid", renormalize=True
    )
    assert torch.all(counter == 0)
    assert torch.equal(ids, ref_ids)
    # Row 0 & 1 highest tied experts are 63, 62, 61, 60, 59, 58.
    assert ids[0].tolist() == [63, 62, 61, 60, 59, 58]
    # Row 2 all NaN -> -1 ids and 0 weights.
    assert torch.all(ids[2] == -1)
    assert torch.all(rw[2] == 0.0)
    assert (rw[:2] - ref_rw[:2]).abs().max().item() < 1e-5


def test_fused_router_topk_cuda_graph_100x_replay() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    h, e, k, rows = 5120, 384, 6, 8
    if not fused_moe.supports_fused_router_topk(device, 8, h, e, k):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(99)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = torch.randn((e,), device=device, generator=gen, dtype=torch.float32) * 0.1

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=8,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    # Warmup outside graph.
    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize()
    expected_ids = ids.clone()
    expected_rw = rw.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ids,
            rw,
            router_logits=logits,
            correction_bias=cb,
            routed_scaling_factor=2.5,
        )

    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(100):
        ids.fill_(-1)
        rw.zero_()
        graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
    assert torch.all(counter == 0)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(rw, expected_rw)


def test_fused_router_topk_sass_prefetch_before_acqbulk_and_zero_spill() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 16, 5120, 384, 6):
        pytest.skip("SM120 required for fused router top-k")

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        5120,
        384,
        6,
        max_rows=16,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)
    pks = program_keys(runner)
    assert len(pks) == 1

    cache_dir = (
        str(_b12x_compiler._cute_compile_cache_dir())
        if hasattr(_b12x_compiler, "_cute_compile_cache_dir")
        else str(_b12x_compiler._disk_cache_root())
        if hasattr(_b12x_compiler, "_disk_cache_root")
        else os.path.expanduser("~/.cache/b12x")
    )
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    inspected = 0
    for pk in pks:
        for obj_path in glob.glob(
            os.path.join(cache_dir, "**", f"*{pk.key}*.o"), recursive=True
        ):
            data = Path(obj_path).read_bytes()
            pos = data.find(b"\x50\xed\x55\xba")
            if pos < 0:
                continue
            _, _, header_sz, fat_sz = struct.unpack_from("<IHHQ", data, pos)
            fatbin = data[pos : pos + header_sz + fat_sz]
            err, mod = cu.cuModuleLoadData(fatbin)
            assert err == cu.CUresult.CUDA_SUCCESS
            try:
                for nm in sorted(
                    set(re.findall(rb"[A-Za-z_][A-Za-z0-9_$]{6,200}", data))
                ):
                    e2, fn = cu.cuModuleGetFunction(mod, nm)
                    if e2 == cu.CUresult.CUDA_SUCCESS:
                        _, lmem = cu.cuFuncGetAttribute(
                            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                            fn,
                        )
                        assert lmem == 0, f"Unexpected local memory spill: {lmem} bytes"
                        inspected += 1
            finally:
                cu.cuModuleUnload(mod)

            if Path(cuobjdump).exists():
                with tempfile.NamedTemporaryFile(suffix=".fatbin") as fb_file:
                    fb_file.write(fatbin)
                    fb_file.flush()
                    sass_out = subprocess.check_output(
                        [cuobjdump, "--dump-sass", fb_file.name], text=True
                    )
                ldg_before_acq = 0
                saw_acqbulk = False
                for line in sass_out.splitlines():
                    if "ACQBULK" in line:
                        saw_acqbulk = True
                        break
                    if "LDG.E.NA" in line:
                        ldg_before_acq += 1
                assert saw_acqbulk, "Expected ACQBULK (griddepcontrol.wait) in SASS"
                assert ldg_before_acq >= 8, (
                    f"Expected >=8 prefetched weight LDGs before ACQBULK, got {ldg_before_acq}"
                )
                assert "MEMBAR" in sass_out, (
                    "Expected GPU-scope memory fence (MEMBAR) in SASS for cross-CTA arrival barriers"
                )
    assert inspected >= 1, (
        "Expected at least one compiled kernel function in disk cache"
    )


def test_fused_router_topk_run_validates_optional_tensors_dtypes_and_alignment() -> (
    None
):
    """FusedRouterTopK.run() rejects omitted compiled-in tensors, bad dtypes, and misaligned pointers."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 4, 5120, 384, 6):
        pytest.skip("SM120 required for fused router top-k")

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        5120,
        384,
        6,
        max_rows=4,
        score_func="softmax",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=True,
        has_valid_tokens=True,
        bias_dtype=torch.float32,
        use_pdl=False,
    )
    rows = 4
    x = torch.randn((rows, 5120), dtype=torch.bfloat16, device=device)
    w = torch.randn((384, 5120), dtype=torch.bfloat16, device=device)
    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(rows, 384, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(384),
        dtype=torch.int32,
        device=device,
    )
    rl = torch.empty((rows, 384), dtype=torch.float32, device=device)
    tl = torch.empty((rows, 6), dtype=torch.float32, device=device)
    ti = torch.empty((rows, 6), dtype=torch.int32, device=device)
    tw = torch.empty((rows, 6), dtype=torch.float32, device=device)
    cb = torch.zeros((384,), dtype=torch.float32, device=device)
    ib = torch.zeros((384,), dtype=torch.float32, device=device)
    im = torch.zeros((rows,), dtype=torch.uint8, device=device)
    vt = torch.tensor([rows], dtype=torch.int32, device=device)

    common = dict(
        router_logits=rl,
        correction_bias=cb,
        image_correction_bias=ib,
        image_mask=im,
        num_valid_tokens=vt,
    )
    for missing in (
        "correction_bias",
        "image_correction_bias",
        "image_mask",
        "num_valid_tokens",
    ):
        kw = dict(common)
        kw[missing] = None
        with pytest.raises(ValueError, match=missing):
            runner(x, w, partials, counter, tl, ti, tw, **kw)

    # Wrong bias dtype
    with pytest.raises(ValueError, match="correction_bias"):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ti,
            tw,
            **{**common, "correction_bias": cb.bfloat16()},
        )

    # Unaligned x (not 16-byte aligned)
    x_buf = torch.empty((rows * 5120 + 1,), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="16-byte alignment"):
        runner(x_buf[1:].view(rows, 5120), w, partials, counter, tl, ti, tw, **common)

    # 4B-aligned but non-16B-aligned router_logits must be rejected when vec4_e is active (E=384)
    rl_buf = torch.empty((rows * 384 + 1,), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="16-byte alignment"):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ti,
            tw,
            **{**common, "router_logits": rl_buf[1:].view(rows, 384)},
        )

    # Valid run with all-0 valid_tokens (all rows invalid/empty -> softmax guard yields no NaN)
    vt_zero = torch.tensor([0], dtype=torch.int32, device=device)
    runner(
        x, w, partials, counter, tl, ti, tw, **{**common, "num_valid_tokens": vt_zero}
    )
    torch.cuda.synchronize(device)
    assert not torch.isnan(tw).any()

    # split_k=1 never accesses partials_gmem, so an empty 16B-aligned partials tensor is accepted.
    runner_sk1 = fused_moe.compile_fused_router_topk(
        device.index,
        5120,
        384,
        6,
        max_rows=4,
        split_k=1,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
        use_pdl=False,
    )
    empty_partials = torch.empty((0,), dtype=torch.float32, device=device)
    runner_sk1(x, w, empty_partials, counter, tl, ti, tw, router_logits=rl)
    torch.cuda.synchronize(device)
    assert torch.isfinite(rl).all() and torch.isfinite(tw).all()


@pytest.mark.parametrize("score_func", ["sigmoid", "sqrtsoftplus", "softmax"])
def test_fused_router_topk_e192_4b_bias_align_and_exact_score_parity(
    score_func: str,
) -> None:
    """E=192 (experts_per_lane=6 -> vec4_e=False) allows 4B-aligned FP32 bias and matches route_topk."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 8, 5120, 192, 6):
        pytest.skip("SM120 required for fused router top-k")

    rows, h, e, k = 8, 5120, 192, 6
    gen = torch.Generator(device=device).manual_seed(3463)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    # Force 4B-aligned (non-16B-aligned) FP32 correction_bias slice for E=192 (vec4_e=False).
    cb_raw = (
        torch.randn((e + 1,), device=device, generator=gen, dtype=torch.float32) * 0.1
    )
    cb_4b = cb_raw[1:]
    assert cb_4b.data_ptr() % 4 == 0 and cb_4b.data_ptr() % 16 != 0

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=8,
        score_func=score_func,
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb_4b,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize(device)

    # Compare Top-K computed from the exact same router_logits produced by the kernel.
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        logits,
        k,
        score_func=score_func,
        renormalize=True,
        correction_bias=cb_4b,
        routed_scaling_factor=1.5,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(tl, ref_tl, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rw, ref_rw, atol=1e-6, rtol=1e-6)


def test_fused_router_topk_dsmem_multi_cta_final_graph_and_empty_partials(
    monkeypatch,
) -> None:
    """Exercise multi_cta_final (max_rows=32 > warps=10) DSMEM flag broadcast, empty partials, and CUDA-graph replay."""
    from b12x._lib.utils.device import get_active_sm_count
    from b12x._lib.utils.dsmem import SM120_DSMEM_AUTO_CLUSTER_SIZES

    require_b12x()
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    device = torch.device("cuda", torch.cuda.current_device())
    h, e, k, rows = 5120, 384, 8, 32
    if not fused_moe.supports_fused_router_topk(device, 32, h, e, k):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(321)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = torch.randn((e,), device=device, generator=gen, dtype=torch.float32) * 0.1

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=32,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)
    if not getattr(runner, "use_dsmem", False):
        pytest.skip("DSMEM cluster launch not enabled on this device")

    active_sms = int(get_active_sm_count(device.index))
    expected_sk = fused_moe.fused_router_topk_split_k(
        h, e, active_sms, allow_dsmem=True
    )
    assert runner.split_k == expected_sk
    assert runner.split_k in SM120_DSMEM_AUTO_CLUSTER_SIZES
    # DSMEM split-K consumes zero global partials scratch.
    partials = torch.empty((0,), dtype=torch.float32, device=device)
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize(device)
    ref_logits = _reference_linear_fp32(x, w)
    assert (logits - ref_logits).abs().max().item() < 1e-4
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        logits,
        k,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )
    assert torch.all(counter == 0)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(tl, ref_tl, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rw, ref_rw, atol=1e-6, rtol=1e-6)

    expected_ids = ids.clone()
    expected_tl = tl.clone()
    expected_rw = rw.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ids,
            rw,
            router_logits=logits,
            correction_bias=cb,
            routed_scaling_factor=2.5,
        )
    torch.cuda.synchronize(device)
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    for _ in range(100):
        ids.fill_(-1)
        tl.zero_()
        rw.zero_()
        graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    assert torch.all(counter == 0)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(tl, expected_tl)
    assert torch.equal(rw, expected_rw)
    graph.reset()


def test_fused_router_topk_dsmem_gating_and_fallback(monkeypatch) -> None:
    """Verify auto DSMEM gating, non-DSMEM fallback, and cache isolation across SM12x SM counts."""
    from b12x._lib.intrinsics.arch import get_sm_version
    from b12x._lib.utils.device import get_active_sm_count
    from b12x._lib.utils.dsmem import sm120_dsmem_cluster_feasible

    require_b12x()
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 32, 5120, 128, 8):
        pytest.skip("SM12x required for fused router top-k")

    # Pure split-K policy checks across representative SM12x SM counts.
    assert fused_moe.fused_router_topk_split_k(5120, 384, 170, allow_dsmem=True) == 4
    assert fused_moe.fused_router_topk_split_k(5120, 384, 170, allow_dsmem=False) == 5
    assert fused_moe.fused_router_topk_split_k(5120, 384, 84, allow_dsmem=True) == 2
    assert fused_moe.fused_router_topk_split_k(5120, 384, 48, allow_dsmem=True) == 2
    assert fused_moe.fused_router_topk_split_k(5120, 384, 48, allow_dsmem=False) == 1
    assert fused_moe.fused_router_topk_split_k(5120, 384, 46, allow_dsmem=True) == 1
    assert fused_moe.fused_router_topk_split_k(5120, 384, 46, allow_dsmem=False) == 1
    assert fused_moe.fused_router_topk_split_k(5120, 128, 48, allow_dsmem=True) == 4
    assert fused_moe.fused_router_topk_split_k(5120, 128, 48, allow_dsmem=False) == 5

    active_sms = int(get_active_sm_count(device.index))
    sm_ver = get_sm_version(device.index)

    # E=128 (n_blocks=8) has max_split >= 5 on all SM12x SKUs (>= 48 SMs).
    expected_sk_nodsmem_128 = fused_moe.fused_router_topk_split_k(
        5120, 128, active_sms, allow_dsmem=False
    )
    expected_sk_dsmem_128 = fused_moe.fused_router_topk_split_k(
        5120, 128, active_sms, allow_dsmem=True
    )

    # Explicit use_dsmem=False selects the global-scratch path.
    r_nodsmem = fused_moe.compile_fused_router_topk(
        device.index, 5120, 128, 8, max_rows=32, use_dsmem=False
    )
    assert r_nodsmem.use_dsmem is False
    assert r_nodsmem.split_k == expected_sk_nodsmem_128

    # split_k=8 must not auto-enable 8-CTA clusters when use_dsmem is None.
    r_sk8 = fused_moe.compile_fused_router_topk(
        device.index, 5120, 128, 8, max_rows=32, split_k=8
    )
    assert r_sk8.use_dsmem is False
    assert r_sk8.split_k == 8

    # Auto mode enables DSMEM on SM120/SM121 when cluster launch is feasible,
    # and B12X_SM120_DSMEM_SPLIT=0 must bypass the DSMEM cache entry cleanly.
    r_auto = fused_moe.compile_fused_router_topk(
        device.index, 5120, 128, 8, max_rows=32
    )
    want_auto = sm_ver in (120, 121) and sm120_dsmem_cluster_feasible(
        device.index, num_splits=expected_sk_dsmem_128
    )
    assert r_auto.use_dsmem is want_auto
    assert r_auto.split_k == (
        expected_sk_dsmem_128 if want_auto else expected_sk_nodsmem_128
    )

    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")
    r_env_off = fused_moe.compile_fused_router_topk(
        device.index, 5120, 128, 8, max_rows=32
    )
    assert r_env_off.use_dsmem is False
    assert r_env_off.split_k == expected_sk_nodsmem_128


def test_fused_router_topk_dsmem_feasibility_validation_and_sm121_isolation(
    monkeypatch,
) -> None:
    """CPU contract checks for SMEM sizing, non-DSMEM preservation, SM121 isolation, and cluster validation."""
    from types import SimpleNamespace

    from b12x.moe import _fused_router_topk as mod

    # 1. Dynamic SMEM formula matches CuTe SharedStorage.size_in_bytes() across shapes.
    for h, e, mr, sk in (
        (5120, 384, 1, 4),
        (5120, 384, 8, 4),
        (5120, 384, 16, 4),
        (5120, 384, 32, 4),
        (2048, 256, 24, 2),
    ):
        kern = mod.FusedRouterTopKKernel(
            h, e, 8, max_rows=mr, split_k=sk, use_dsmem=True
        )
        assert (
            mod._fused_router_dsmem_smem_bytes(kern.warps, mr)
            == kern._shared_storage_cls().size_in_bytes()
        )

    # 2. Non-DSMEM path preserves baseline _MAX_WARPS=8 warp and split_k selection.
    assert mod.fused_router_topk_split_k(5120, 384, 188) == 5
    assert mod.fused_router_topk_split_k(640, 384, 188) == 1
    k_nodsmem = mod.FusedRouterTopKKernel(640, 384, 8, split_k=1, use_dsmem=False)
    assert k_nodsmem.warps == 5
    k_nodsmem_5120 = mod.FusedRouterTopKKernel(5120, 384, 8, split_k=5, use_dsmem=False)
    assert k_nodsmem_5120.warps == 8
    k_dsmem_5120 = mod.FusedRouterTopKKernel(5120, 384, 8, split_k=4, use_dsmem=True)
    assert k_dsmem_5120.warps == 10

    # 3. Cache inspection helpers forward from compile_fused_router_topk.
    assert (
        mod.compile_fused_router_topk.cache_clear
        == mod._compile_fused_router_topk_cached.cache_clear
    )
    assert (
        mod.compile_fused_router_topk.cache_info
        == mod._compile_fused_router_topk_cached.cache_info
    )

    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    calls: list[tuple[int, bool]] = []

    def _fake_cached(
        ordinal,
        hidden,
        experts,
        top_k,
        max_rows,
        eff_split_k,
        score_func,
        renormalize,
        has_correction_bias,
        has_image_bias,
        has_valid_tokens,
        bias_dtype,
        use_pdl,
        eff_use_dsmem,
    ):
        del (
            ordinal,
            hidden,
            experts,
            top_k,
            max_rows,
            score_func,
            renormalize,
            has_correction_bias,
            has_image_bias,
            has_valid_tokens,
            bias_dtype,
            use_pdl,
        )
        calls.append((eff_split_k, eff_use_dsmem))
        return SimpleNamespace(split_k=eff_split_k, use_dsmem=eff_use_dsmem)

    monkeypatch.setattr(mod, "_compile_fused_router_topk_cached", _fake_cached)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _ord: 188)

    # 4. SM121 (48-SM GB10) enables auto DSMEM (E=384 -> split_k=2 across
    #    24 2-CTA clusters, E=128 -> split_k=4), honors B12X_SM120_DSMEM_SPLIT=0,
    #    and falls back to global split_k=1 on a partitioned 46-SM green context.
    from b12x._lib.utils import dsmem as dsmem_mod

    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _ord: 48)
    monkeypatch.setattr(
        mod, "sm120_dsmem_auto_enabled", dsmem_mod.sm120_dsmem_auto_enabled
    )
    monkeypatch.setattr(
        mod, "sm120_dsmem_cluster_feasible", dsmem_mod.sm120_dsmem_cluster_feasible
    )
    monkeypatch.setattr(dsmem_mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(dsmem_mod, "get_active_sm_count", lambda _ord, stream=None: 48)
    monkeypatch.setattr(dsmem_mod, "device_cluster_launch_supported", lambda _ord: True)
    monkeypatch.setattr(dsmem_mod, "device_sm_limits", lambda _ord: (102400, 65536))
    monkeypatch.setattr(dsmem_mod, "_cuda_device_ordinal", lambda _ord: 0)
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "1")
    calls.clear()
    r_sm121_384 = mod.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
    assert r_sm121_384.use_dsmem is True
    assert r_sm121_384.split_k == 2
    assert calls == [(2, True)]
    calls.clear()
    r_sm121_128 = mod.compile_fused_router_topk(0, 5120, 128, 8, max_rows=32)
    assert r_sm121_128.use_dsmem is True
    assert r_sm121_128.split_k == 4
    assert calls == [(4, True)]
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")
    calls.clear()
    r_sm121_env_off = mod.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
    assert r_sm121_env_off.use_dsmem is False
    assert r_sm121_env_off.split_k == 1
    assert calls == [(1, False)]
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _ord: 46)
    monkeypatch.setattr(dsmem_mod, "get_active_sm_count", lambda _ord, stream=None: 46)
    calls.clear()
    r_sm121_46 = mod.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
    assert r_sm121_46.use_dsmem is False
    assert r_sm121_46.split_k == 1
    assert calls == [(1, False)]
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _ord: 188)

    # 5. Explicit use_dsmem=True enforces sm120_dsmem_cluster_feasible (both split_k=None and explicit).
    monkeypatch.setattr(
        mod, "sm120_dsmem_cluster_feasible", lambda _ord, *, num_splits: False
    )
    with pytest.raises(ValueError, match="not supported"):
        mod.compile_fused_router_topk(0, 5120, 384, 8, max_rows=32, use_dsmem=True)
    with pytest.raises(ValueError, match="not supported"):
        mod.compile_fused_router_topk(
            0, 5120, 384, 8, max_rows=32, split_k=4, use_dsmem=True
        )

    # 6. Post-compile validate_launcher_dsmem_cluster failure:
    #    - auto mode with split_k=None falls back to allow_dsmem=False split_k (5).
    #    - auto mode with explicit split_k=4 falls back to split_k=4, use_dsmem=False.
    #    - explicit use_dsmem=True raises RuntimeError.
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 120)
    monkeypatch.setattr(mod, "sm120_dsmem_auto_enabled", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        mod, "sm120_dsmem_cluster_feasible", lambda _ord, *, num_splits: True
    )
    monkeypatch.setattr(mod, "sm120_dsmem_auto_requires_single_wave", lambda _ord: True)
    monkeypatch.setattr(
        mod, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: False
    )

    calls.clear()
    r_fb_auto = mod.compile_fused_router_topk(0, 5120, 384, 8, max_rows=32)
    assert r_fb_auto.use_dsmem is False
    assert r_fb_auto.split_k == 5
    assert calls == [(4, True), (5, False)]

    calls.clear()
    r_fb_sk4 = mod.compile_fused_router_topk(0, 5120, 384, 8, max_rows=32, split_k=4)
    assert r_fb_sk4.use_dsmem is False
    assert r_fb_sk4.split_k == 4
    assert calls == [(4, True), (4, False)]

    with pytest.raises(RuntimeError, match="cannot launch cluster_size=4"):
        mod.compile_fused_router_topk(
            0, 5120, 384, 8, max_rows=32, split_k=4, use_dsmem=True
        )

    # 7. Small green context (16 SMs) with explicit split_k=2 and n_blocks=24 is rejected
    #    by sm120_dsmem_auto_enabled single-wave gating.
    from b12x._lib.utils import dsmem as dsmem_mod

    monkeypatch.setattr(
        mod, "sm120_dsmem_auto_enabled", dsmem_mod.sm120_dsmem_auto_enabled
    )
    monkeypatch.setattr(dsmem_mod, "get_sm_version", lambda _ord: 120)
    monkeypatch.setattr(dsmem_mod, "device_cluster_launch_supported", lambda _ord: True)
    monkeypatch.setattr(dsmem_mod, "get_active_sm_count", lambda _ord, stream=None: 16)
    monkeypatch.setattr(dsmem_mod, "device_sm_limits", lambda _ord: (102400, 65536))
    monkeypatch.setattr(dsmem_mod, "_cuda_device_ordinal", lambda _ord: 0)
    assert mod._fused_router_auto_dsmem(0, 5120, 384, 32, 2) is False
    monkeypatch.setattr(dsmem_mod, "get_active_sm_count", lambda _ord, stream=None: 24)
    assert mod._fused_router_auto_dsmem(0, 5120, 384, 32, 2) is True


class _FakeRouterCudaTensor(torch.Tensor):
    _reported_device = torch.device("cuda", 0)

    @property
    def device(self) -> torch.device:
        return type(self)._reported_device

    @property
    def is_cuda(self) -> bool:
        return True


class _FakeRouterCuda0Tensor(_FakeRouterCudaTensor):
    _reported_device = torch.device("cuda", 0)


class _FakeRouterCuda1Tensor(_FakeRouterCudaTensor):
    _reported_device = torch.device("cuda", 1)


def _as_router_cuda(tensor: torch.Tensor, device_index: int = 0) -> torch.Tensor:
    cls = (
        _FakeRouterCuda0Tensor
        if int(device_index) == 0
        else _FakeRouterCuda1Tensor
    )
    return torch.Tensor._make_subclass(cls, tensor)


def test_fused_router_capability_allowlist_and_entrypoint_gates(monkeypatch) -> None:
    from types import SimpleNamespace

    import contextlib

    from b12x.moe import _fused_router_topk as mod

    assert mod.FUSED_ROUTER_TOPK_SUPPORTED_CAPABILITIES == ((12, 0), (12, 1))
    supported = {(12, 0), (12, 1)}
    real_cached = mod._compile_fused_router_topk_cached
    for major, minor in (
        (8, 9),
        (9, 0),
        (10, 0),
        (12, 0),
        (12, 1),
        (12, 2),
        (13, 0),
    ):
        cap = (major, minor)
        sm_ver = major * 10 + minor
        assert mod._capability_supports_fused_router_topk(cap) is (
            cap in supported
        )

        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda _device, cap=cap: cap,
        )
        device = torch.device("cuda", 0)
        assert mod.supports_fused_router_topk(
            device, 16, 5120, 384, 6
        ) is (cap in supported)
        assert mod.supports_fused_router_topk(
            torch.device("cpu"), 16, 5120, 384, 6
        ) is False

        monkeypatch.setattr(mod, "get_sm_version", lambda _ord, sm_ver=sm_ver: sm_ver)
        auto_probe = []
        monkeypatch.setattr(
            mod,
            "sm120_dsmem_auto_enabled",
            lambda *_a, **_k: auto_probe.append("auto") or True,
        )
        assert mod._fused_router_auto_dsmem(0, 5120, 384, 16, 2) is (
            cap in supported
        )
        assert (len(auto_probe) == 1) if (cap in supported) else (auto_probe == [])

        probe = []
        monkeypatch.setattr(
            mod,
            "get_active_sm_count",
            lambda _ord: probe.append("sm") or 48,
        )
        cached_calls = []

        def fake_cached(*args, **kwargs):
            cached_calls.append((args, kwargs))
            return SimpleNamespace(split_k=2, use_dsmem=False)

        monkeypatch.setattr(mod, "_compile_fused_router_topk_cached", fake_cached)
        if cap in supported:
            result = mod.compile_fused_router_topk(
                0, 5120, 384, 6, max_rows=16, split_k=2, use_dsmem=False
            )
            assert result.split_k == 2
            assert len(cached_calls) == 1
            assert probe == []
        else:
            with pytest.raises(ValueError):
                mod.compile_fused_router_topk(
                    0, 5120, 384, 6, max_rows=16, split_k=2, use_dsmem=False
                )
            with pytest.raises(ValueError):
                mod.compile_fused_router_topk(
                    0, 5120, 384, 6, max_rows=16
                )
            assert cached_calls == []
            assert probe == []

        compile_calls = []
        monkeypatch.setattr(
            mod,
            "b12x_compile",
            lambda *a, **k: compile_calls.append((a, k)) or "fake-prog",
        )
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        real_cached.cache_clear()
        if cap in supported:
            runner = real_cached(
                0,
                5120,
                384,
                6,
                16,
                2,
                "sigmoid",
                True,
                True,
                False,
                False,
                torch.float32,
                False,
                False,
            )
            assert callable(runner)
            assert len(compile_calls) == 1
        else:
            with pytest.raises(ValueError):
                real_cached(
                    0,
                    5120,
                    384,
                    6,
                    16,
                    2,
                    "sigmoid",
                    True,
                    True,
                    False,
                    False,
                    torch.float32,
                    False,
                    False,
                )
            assert compile_calls == []


def test_fused_router_run_device_and_stream_locality_rejected_before_ptrs(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    import contextlib

    from b12x.moe import _fused_router_topk as mod

    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda fn, *args, compile_spec=None, **kwargs: "fake-prog",
    )
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", lambda _s: 0)
    mod._compile_fused_router_topk_cached.cache_clear()
    runner = mod._compile_fused_router_topk_cached(
        0,
        5120,
        384,
        6,
        4,
        1,
        "sigmoid",
        True,
        True,
        True,
        True,
        torch.float32,
        False,
        False,
    )

    rows, hidden, experts, top_k = 2, 5120, 384, 6
    make_ptr_calls = []
    run_calls = []

    def spy_make_ptr(*args, **kwargs):
        make_ptr_calls.append((args, kwargs))
        return "ptr"

    monkeypatch.setattr(mod, "make_ptr", spy_make_ptr)
    monkeypatch.setattr(
        mod, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )

    def _operands(device_index: int = 0, rows_: int = rows):
        return {
            "x": _as_router_cuda(
                torch.zeros((rows_, hidden), dtype=torch.bfloat16), device_index
            ),
            "weight": _as_router_cuda(
                torch.zeros((experts, hidden), dtype=torch.bfloat16), device_index
            ),
            "partials": _as_router_cuda(
                torch.zeros(1, dtype=torch.float32), device_index
            ),
            "arrive_counter": _as_router_cuda(
                torch.zeros(25, dtype=torch.int32), device_index
            ),
            "router_logits": _as_router_cuda(
                torch.zeros((rows_, experts), dtype=torch.float32), device_index
            ),
            "topk_logits": _as_router_cuda(
                torch.zeros((rows_, top_k), dtype=torch.float32), device_index
            ),
            "topk_ids": _as_router_cuda(
                torch.zeros((rows_, top_k), dtype=torch.int32), device_index
            ),
            "topk_weights": _as_router_cuda(
                torch.zeros((rows_, top_k), dtype=torch.float32), device_index
            ),
            "correction_bias": _as_router_cuda(
                torch.zeros((experts,), dtype=torch.float32), device_index
            ),
            "image_correction_bias": _as_router_cuda(
                torch.zeros((experts,), dtype=torch.float32), device_index
            ),
            "image_mask": _as_router_cuda(
                torch.zeros((rows_,), dtype=torch.uint8), device_index
            ),
            "num_valid_tokens": _as_router_cuda(
                torch.tensor([rows_], dtype=torch.int32), device_index
            ),
        }

    def invoke(ops, stream=None):
        runner(
            ops["x"],
            ops["weight"],
            ops["partials"],
            ops["arrive_counter"],
            ops["topk_logits"],
            ops["topk_ids"],
            ops["topk_weights"],
            router_logits=ops["router_logits"],
            correction_bias=ops["correction_bias"],
            image_correction_bias=ops["image_correction_bias"],
            image_mask=ops["image_mask"],
            num_valid_tokens=ops["num_valid_tokens"],
            routed_scaling_factor=1.0,
            stream=stream,
        )

    valid = _operands()
    make_ptr_calls.clear()
    run_calls.clear()
    invoke(valid)
    assert len(run_calls) == 1
    assert len(make_ptr_calls) == 12

    def assert_rejected(ops, *, stream=None, match=None):
        make_ptr_calls.clear()
        run_calls.clear()
        with pytest.raises(ValueError, match=match):
            invoke(ops, stream=stream)
        assert make_ptr_calls == []
        assert run_calls == []

    bad_cpu_mask = _operands()
    bad_cpu_mask["image_mask"] = torch.zeros((rows,), dtype=torch.uint8)
    assert_rejected(
        bad_cpu_mask,
        match=r"image_mask must reside on cuda:0, got cpu",
    )

    foreign_templates = {
        "correction_bias": torch.zeros((experts,), dtype=torch.float32),
        "image_correction_bias": torch.zeros((experts,), dtype=torch.float32),
        "arrive_counter": torch.zeros(25, dtype=torch.int32),
        "partials": torch.zeros(1, dtype=torch.float32),
        "num_valid_tokens": torch.tensor([rows], dtype=torch.int32),
        "router_logits": torch.zeros((rows, experts), dtype=torch.float32),
        "topk_logits": torch.zeros((rows, top_k), dtype=torch.float32),
        "topk_ids": torch.zeros((rows, top_k), dtype=torch.int32),
        "topk_weights": torch.zeros((rows, top_k), dtype=torch.float32),
    }
    for name, template in foreign_templates.items():
        ops = _operands()
        ops[name] = _as_router_cuda(template, 1)
        assert_rejected(
            ops,
            match=rf"{name} must reside on cuda:0, got cuda:1",
        )

    assert_rejected(
        _operands(),
        stream=SimpleNamespace(device=torch.device("cuda", 1)),
        match=r"stream must reside on cuda:0, got cuda:1",
    )

    zero_rows = _operands(rows_=0)
    make_ptr_calls.clear()
    run_calls.clear()
    invoke(zero_rows)
    assert make_ptr_calls == [] and run_calls == []

    zero_foreign_stream = _operands(rows_=0)
    assert_rejected(
        zero_foreign_stream,
        stream=SimpleNamespace(device=torch.device("cuda", 1)),
        match=r"stream must reside on cuda:0",
    )
    zero_foreign_x = _operands(rows_=0)
    zero_foreign_x["x"] = _as_router_cuda(
        torch.zeros((0, hidden), dtype=torch.bfloat16), 1
    )
    assert_rejected(zero_foreign_x, match=r"x must reside on cuda:0")
    zero_cpu_weight = _operands(rows_=0)
    zero_cpu_weight["weight"] = torch.zeros(
        (experts, hidden), dtype=torch.bfloat16
    )
    assert_rejected(zero_cpu_weight, match=r"weight must reside on cuda:0")


def test_fused_router_run_w1_07_stream_locality_fails_closed(monkeypatch) -> None:
    import contextlib
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import cuda.bindings.driver as cu

    from b12x.moe import _fused_router_topk as mod

    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda fn, *args, compile_spec=None, **kwargs: "fake-prog",
    )
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    device_contexts: list[int] = []

    @contextlib.contextmanager
    def fake_cuda_device(ordinal):
        device_contexts.append(int(ordinal))
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    converted_streams: list[int | None] = []

    def fake_stream_from_int_or_current(stream_int):
        converted_streams.append(stream_int)
        return stream_int if stream_int is not None else 0

    monkeypatch.setattr(
        mod, "cuda_stream_from_int_or_current", fake_stream_from_int_or_current
    )
    mod._compile_fused_router_topk_cached.cache_clear()
    runner = mod._compile_fused_router_topk_cached(
        0,
        5120,
        384,
        6,
        4,
        1,
        "sigmoid",
        True,
        True,
        False,
        False,
        torch.float32,
        False,
        False,
    )

    rows, hidden, experts, top_k = 2, 5120, 384, 6
    ops = {
        "x": _as_router_cuda(
            torch.zeros((rows, hidden), dtype=torch.bfloat16)
        ),
        "weight": _as_router_cuda(
            torch.zeros((experts, hidden), dtype=torch.bfloat16)
        ),
        "partials": _as_router_cuda(torch.zeros(1, dtype=torch.float32)),
        "arrive_counter": _as_router_cuda(torch.zeros(25, dtype=torch.int32)),
        "router_logits": _as_router_cuda(
            torch.zeros((rows, experts), dtype=torch.float32)
        ),
        "topk_logits": _as_router_cuda(
            torch.zeros((rows, top_k), dtype=torch.float32)
        ),
        "topk_ids": _as_router_cuda(
            torch.zeros((rows, top_k), dtype=torch.int32)
        ),
        "topk_weights": _as_router_cuda(
            torch.zeros((rows, top_k), dtype=torch.float32)
        ),
        "correction_bias": _as_router_cuda(
            torch.zeros((experts,), dtype=torch.float32)
        ),
    }
    make_ptr_calls = []
    run_calls = []

    def spy_make_ptr(*args, **kwargs):
        make_ptr_calls.append((args, kwargs))
        return "ptr"

    monkeypatch.setattr(mod, "make_ptr", spy_make_ptr)
    monkeypatch.setattr(
        mod, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )

    def invoke(stream):
        runner(
            ops["x"],
            ops["weight"],
            ops["partials"],
            ops["arrive_counter"],
            ops["topk_logits"],
            ops["topk_ids"],
            ops["topk_weights"],
            router_logits=ops["router_logits"],
            correction_bias=ops["correction_bias"],
            routed_scaling_factor=1.0,
            stream=stream,
        )

    cuda_initialized = [True]
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: cuda_initialized[0])
    query_calls: list[int] = []

    def set_query(result):
        def fake_query(handle):
            query_calls.append(int(handle))
            return result

        monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", fake_query)

    def clear_spies():
        make_ptr_calls.clear()
        run_calls.clear()
        query_calls.clear()
        converted_streams.clear()
        device_contexts.clear()

    def assert_rejected(stream, match):
        clear_spies()
        with pytest.raises(ValueError, match=match):
            invoke(stream)
        assert make_ptr_calls == []
        assert run_calls == []
        assert converted_streams == []
        assert device_contexts == []

    def assert_accepted(stream, *, expected_stream_int):
        clear_spies()
        invoke(stream)
        assert len(make_ptr_calls) == 12
        assert len(run_calls) == 1
        assert converted_streams == [expected_stream_int]
        assert device_contexts == [0]

    success_0 = (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(0))
    foreign_1 = (cu.CUresult.CUDA_SUCCESS, cu.CUdevice(1))
    error_result = (cu.CUresult.CUDA_ERROR_INVALID_HANDLE, cu.CUdevice(0))

    # 1. Wrapper exposing only cuda_stream (no device metadata).
    stream_only_wrapper = SimpleNamespace(cuda_stream=0x1234)

    cuda_initialized[0] = False
    set_query(success_0)
    assert_rejected(stream_only_wrapper, "CUDA is not initialized")
    assert query_calls == []

    cuda_initialized[0] = True
    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
    assert_rejected(stream_only_wrapper, "cuStreamGetDevice is unavailable")

    set_query(error_result)
    assert_rejected(stream_only_wrapper, "cuStreamGetDevice returned")

    set_query(foreign_1)
    assert_rejected(
        stream_only_wrapper, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == [0x1234]

    set_query(success_0)
    assert_accepted(stream_only_wrapper, expected_stream_int=0x1234)
    assert query_calls == [0x1234]

    # 2. Wrapper with spoofed matching device metadata still requires driver
    # confirmation of the raw handle's locality.
    spoofed_wrapper = SimpleNamespace(
        device=torch.device("cuda", 0), cuda_stream=0x1234
    )
    cuda_initialized[0] = True
    set_query(foreign_1)
    assert_rejected(
        spoofed_wrapper, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == [0x1234]

    # 3. Raw int and CUstream handles.
    for raw_stream in (0x1234, cu.CUstream(0x1234)):
        cuda_initialized[0] = False
        set_query(success_0)
        assert_rejected(raw_stream, "CUDA is not initialized")
        assert query_calls == []

        cuda_initialized[0] = True
        monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
        assert_rejected(raw_stream, "cuStreamGetDevice is unavailable")

        set_query(error_result)
        assert_rejected(raw_stream, "cuStreamGetDevice returned")

        set_query(foreign_1)
        assert_rejected(
            raw_stream, "stream must reside on cuda:0, got cuda:1"
        )
        assert query_calls == [0x1234]

        set_query(success_0)
        assert_accepted(raw_stream, expected_stream_int=0x1234)
        assert query_calls == [0x1234]

    # Default null stream (raw 0 / CUstream(0)) is bound to expected_device via
    # torch.cuda.device(ordinal) and never queries the driver.
    cuda_initialized[0] = False
    zero_query_calls: list[int] = []

    def fake_zero_query(handle):
        zero_query_calls.append(int(handle))
        return success_0

    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", fake_zero_query)
    for zero_stream in (0, cu.CUstream(0)):
        assert_accepted(zero_stream, expected_stream_int=0)
    assert zero_query_calls == []

    # Invalid handle types and unrecognized stream objects fail closed.
    cuda_initialized[0] = True
    set_query(success_0)
    assert_rejected(-1, "invalid CUDA stream handle -1")
    for bool_stream in (True, False):
        assert_rejected(
            bool_stream,
            "stream must be None, a torch.cuda.Stream, CUstream, or non-negative int",
        )
    assert_rejected("cuda:0", "unsupported stream object of type str")
    assert_rejected(object(), "unsupported stream object of type object")
    assert_rejected(
        SimpleNamespace(device=torch.device("cuda", 0)),
        "unsupported stream object of type SimpleNamespace",
    )
    assert_rejected(
        SimpleNamespace(cuda_stream=True),
        "invalid cuda_stream=True",
    )
    assert_rejected(
        SimpleNamespace(cuda_stream=-1),
        "invalid CUDA stream handle -1",
    )

    # 4. torch.cuda.Stream validates .device metadata before any driver query,
    # and explicit nonzero handles still require driver confirmation.
    valid_stream = MagicMock(spec=torch.cuda.Stream)
    valid_stream.device = torch.device("cuda", 0)
    valid_stream.cuda_stream = 0x5678

    cuda_initialized[0] = False
    set_query(success_0)
    assert_rejected(valid_stream, "CUDA is not initialized")
    assert query_calls == []

    cuda_initialized[0] = True
    monkeypatch.setattr(mod.cuda, "cuStreamGetDevice", None)
    assert_rejected(valid_stream, "cuStreamGetDevice is unavailable")

    set_query(error_result)
    assert_rejected(valid_stream, "cuStreamGetDevice returned")
    assert query_calls == [0x5678]

    set_query(foreign_1)
    assert_rejected(
        valid_stream, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == [0x5678]

    set_query(success_0)
    assert_accepted(valid_stream, expected_stream_int=0x5678)
    assert query_calls == [0x5678]

    zero_handle_stream = MagicMock(spec=torch.cuda.Stream)
    zero_handle_stream.device = torch.device("cuda", 0)
    zero_handle_stream.cuda_stream = 0
    cuda_initialized[0] = False
    set_query(foreign_1)
    assert_accepted(zero_handle_stream, expected_stream_int=0)
    assert query_calls == []

    foreign_stream = MagicMock(spec=torch.cuda.Stream)
    foreign_stream.device = torch.device("cuda", 1)
    foreign_stream.cuda_stream = 0x5678
    cuda_initialized[0] = True
    set_query(success_0)
    assert_rejected(
        foreign_stream, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == []

    foreign_zero_stream = MagicMock(spec=torch.cuda.Stream)
    foreign_zero_stream.device = torch.device("cuda", 1)
    foreign_zero_stream.cuda_stream = 0
    assert_rejected(
        foreign_zero_stream, "stream must reside on cuda:0, got cuda:1"
    )
    assert query_calls == []

    missing_device_stream = MagicMock(spec=torch.cuda.Stream)
    missing_device_stream.device = None
    missing_device_stream.cuda_stream = 0x5678
    assert_rejected(
        missing_device_stream,
        "stream must expose a CUDA device matching cuda:0",
    )
    assert query_calls == []


def test_fused_router_sm121_48sm_kernel_geometry() -> None:
    from b12x.moe import _fused_router_topk as mod

    for m in (1, 8, 10, 11, 16):
        kernel = mod.FusedRouterTopKKernel(
            5120,
            384,
            6,
            max_rows=m,
            split_k=2,
            use_dsmem=True,
            has_image_bias=True,
        )
        assert kernel.n_blocks == 24
        assert kernel.total_ctas == 48
        assert kernel.total_ctas == kernel.n_blocks * kernel.split_k
        assert kernel.total_ctas % kernel.split_k == 0
        assert kernel.warps == 10
        assert kernel.chunks_per_warp == 4
        assert kernel.multi_cta_final == (m > 10)
        assert (
            mod._fused_router_dsmem_smem_bytes(kernel.warps, m)
            == kernel._shared_storage_cls().size_in_bytes()
        )


def test_fused_router_run_require_min_compute_sms_contract(monkeypatch) -> None:
    import contextlib

    from b12x._lib.utils import device as device_mod
    from b12x.moe import _fused_router_topk as mod

    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 121)
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda fn, *args, compile_spec=None, **kwargs: "fake-prog",
    )
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
    run_calls = []
    monkeypatch.setattr(
        mod, "run_compiled", lambda prog, args: run_calls.append((prog, args))
    )
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", lambda _stream: 0)

    rows, hidden, experts, top_k = 2, 5120, 384, 6
    x = _as_router_cuda(torch.zeros((rows, hidden), dtype=torch.bfloat16))
    weight = _as_router_cuda(torch.zeros((experts, hidden), dtype=torch.bfloat16))
    partials = _as_router_cuda(torch.zeros(1, dtype=torch.float32))
    counter = _as_router_cuda(torch.zeros(25, dtype=torch.int32))
    router_logits = _as_router_cuda(torch.zeros((rows, experts), dtype=torch.float32))
    topk_logits = _as_router_cuda(torch.zeros((rows, top_k), dtype=torch.float32))
    topk_ids = _as_router_cuda(torch.zeros((rows, top_k), dtype=torch.int32))
    topk_weights = _as_router_cuda(torch.zeros((rows, top_k), dtype=torch.float32))
    correction_bias = _as_router_cuda(torch.zeros((experts,), dtype=torch.float32))

    def _run(runner):
        runner(
            x,
            weight,
            partials,
            counter,
            topk_logits,
            topk_ids,
            topk_weights,
            router_logits=router_logits,
            correction_bias=correction_bias,
            routed_scaling_factor=1.0,
            stream=None,
        )

    active_sms = [48]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(device_mod, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(device_mod, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(
        device_mod,
        "_normalize_cuda_device",
        lambda _device: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_mod,
        "get_active_sm_count",
        lambda *_a, **_k: active_sms[0],
    )
    real_require = mod.require_min_compute_sms
    require_calls = []

    def recording_require(required_sms, **kwargs):
        require_calls.append((required_sms, kwargs))
        return real_require(required_sms, **kwargs)

    monkeypatch.setattr(mod, "require_min_compute_sms", recording_require)

    mod._compile_fused_router_topk_cached.cache_clear()
    dsmem_runner = mod._compile_fused_router_topk_cached(
        0,
        hidden,
        experts,
        top_k,
        16,
        2,
        "sigmoid",
        True,
        True,
        False,
        False,
        torch.float32,
        True,
        True,
    )
    with device_mod.track_capture_min_compute_sms() as box:
        _run(dsmem_runner)
    assert require_calls[-1][0] == 2
    assert require_calls[-1][1]["owner"] == "FusedRouterTopK(dsmem)"
    assert require_calls[-1][1]["device"] == x.device
    assert require_calls[-1][1]["stream"] is None
    assert box["min_compute_sms"] == 2
    assert len(run_calls) == 1

    # Fail closed when the active SM partition is smaller than eff_split_k.
    active_sms[0] = 1
    run_calls.clear()
    with pytest.raises(ValueError, match=r"FusedRouterTopK\(dsmem\) requires 2"):
        _run(dsmem_runner)
    assert run_calls == []

    # Non-DSMEM runner never invokes require_min_compute_sms.
    calls_before = len(require_calls)
    mod._compile_fused_router_topk_cached.cache_clear()
    nodsmem_runner = mod._compile_fused_router_topk_cached(
        0,
        hidden,
        experts,
        top_k,
        16,
        1,
        "sigmoid",
        True,
        True,
        False,
        False,
        torch.float32,
        True,
        False,
    )
    with device_mod.track_capture_min_compute_sms() as box_plain:
        _run(nodsmem_runner)
    assert len(require_calls) == calls_before
    assert box_plain["min_compute_sms"] == 0
    assert len(run_calls) == 1
