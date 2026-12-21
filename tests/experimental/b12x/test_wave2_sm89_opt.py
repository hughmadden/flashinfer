# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 2 SM89 optimization CPU contract tests and SM89 GPU parity/latency tests.

Covers:
1. C01 dense Split-K CTA threshold tightened unconditionally to ``int(sm_count)``.
2. Single-wave M-looping ``Sm89ReadOnlyFnPartial`` + ``Sm89SplitFinalize`` (1 <= M <= 256).
3. ``comm/pcie`` SM89 TP8 fixes:
   - Bug 1: ``sm89_w12d_hier4x2_quant_min_bytes`` fallthrough to ``tp8_hier4x2_quant_min_bytes``.
   - Bug 2: ``B12X_PCIE_DMA_TWIN_PAIRS`` strict cross-socket bijection & compile cache keys.
   - Bug 3: ``B12X_PCIE_DMA_RING_ORDER`` parsing, validation, and compile cache keys.
   - Bug 4: ``_collective_tuning.oneshot_alternatives`` locking SM89 TP8 untrimmed BF16
     ``>= 1 KiB`` (up to 2.5+ MiB) to ``hier4x2_sentinel_rsag``.
"""

from __future__ import annotations

import contextlib
import inspect
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch


def _require_sm89_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA SM89 GPU")
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip(f"requires SM89 GPU, found {torch.cuda.get_device_capability()}")
    return torch.device("cuda", torch.cuda.current_device())


# ---------------------------------------------------------------------------
# 1. C01: Dense Split-K CTA threshold
# ---------------------------------------------------------------------------


def test_c01_dense_splitk_cta_thresh_tightened_to_sm_count(monkeypatch):
    import cutlass
    from b12x._lib import gating, sm80_pipeline, sm89_fp8

    assert sm89_fp8._sm89_splitk_cta_thresh("auto", 114) == 114
    assert sm89_fp8._sm89_splitk_cta_thresh("0", 114) == 114
    assert sm89_fp8._sm89_splitk_cta_thresh("2", 114) == (1 << 30)
    assert sm89_fp8._sm89_splitk_cta_thresh("4", 114) == (1 << 30)

    monkeypatch.setattr(sm80_pipeline, "target_arch_major_minor", lambda: (8, 9))
    monkeypatch.setattr(gating, "get_compute_capability", lambda device=None: (8, 9))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 9))
    monkeypatch.setattr(sm89_fp8, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(sm89_fp8, "cuda_stream_from_int_or_current", lambda s: s)
    monkeypatch.setattr(sm89_fp8, "make_ptr", lambda dtype, ptr, *a, **kw: ptr)
    monkeypatch.setattr(sm89_fp8, "attach_programs", lambda f, *progs: f)

    calls: list[tuple[str, tuple]] = []

    def fake_compile(kernel, *args, **kwargs):
        tag = type(kernel).__name__
        return lambda *r_args: calls.append((tag, r_args))

    monkeypatch.setattr(sm89_fp8, "b12x_compile", fake_compile)
    scratch_buf = torch.empty(4 * 256 * 2112, dtype=torch.float32)
    monkeypatch.setattr(
        sm89_fp8,
        "_alloc_sm89_splitk_scratch",
        lambda dev, stream_int, num_floats, c_tensor: scratch_buf[:num_floats],
    )

    def _compile_n2112():
        return sm89_fp8.compile_sm89_mxfp8_dense(
            n=2112,
            k=5120,
            l=1,
            c_l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            c_dtype=cutlass.BFloat16,
            alpha_dtype=cutlass.Float32,
            mma_tiler_mn=(64, 64),
            split_k_slices=1,
            sm_count=114,
            alpha_is_one=True,
            plain_fp8=False,
            cached_alpha_one_fn=lambda dev: torch.ones(1),
        )

    def _run(runner, m: int):
        a = torch.empty((1, m, 5120), dtype=torch.float8_e4m3fn).permute(1, 2, 0)
        b = torch.empty((1, 2112, 5120), dtype=torch.float8_e4m3fn).permute(1, 2, 0)
        sfa = torch.full((1, m, 5120 // 32), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        sfb = torch.full((1, 2112, 5120 // 32), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        out = torch.empty((m, 2112, 1), dtype=torch.bfloat16)
        calls.clear()
        runner(a, b, sfa, sfb, out, stream_int=1)
        return [tag for tag, _ in calls]

    monkeypatch.delenv("B12X_SM89_W13D_SPLITK", raising=False)
    auto_runner = _compile_n2112()
    # M=256, N=2112 -> 4 * 33 = 132 CTAs >= 114 SMs -> single-slice (no Split-K2 regression).
    assert _run(auto_runner, 256) == ["Sm89Block32Gemm"]
    # M=192 -> 3 * 33 = 99 CTAs < 114 SMs -> Split-K2 activates.
    assert _run(auto_runner, 192) == ["Sm89Block32Gemm", "_Sm89SplitKReduceKernel"]
    # M=128 -> 2 * 33 = 66 CTAs < 114 SMs -> Split-K2 activates.
    assert _run(auto_runner, 128) == ["Sm89Block32Gemm", "_Sm89SplitKReduceKernel"]

    # Forced splitk_mode="2" still overrides at M=256.
    monkeypatch.setenv("B12X_SM89_W13D_SPLITK", "2")
    forced_runner = _compile_n2112()
    assert _run(forced_runner, 256) == ["Sm89Block32Gemm", "_Sm89SplitKReduceKernel"]


# ---------------------------------------------------------------------------
# 2. Bug 1: sm89_w12d_hier4x2_quant_min_bytes fallthrough
# ---------------------------------------------------------------------------


def test_bug1_w12d_hier4x2_quant_min_bytes_fallthrough_and_geometry(monkeypatch):
    from b12x.comm.pcie import pcie_oneshot as oneshot
    from b12x.comm.pcie._allreduce_policy import (
        SM89_W12D_HIER4X2_QUANT_DEFAULT_MIN_BYTES,
        TP8_HIER4X2_QUANT_AUTO_MIN_BYTES,
    )

    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.delenv("B12X_PCIE_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.delenv("B12X_PCIE_HIER4X2_BLOCKS", raising=False)
    monkeypatch.delenv("B12X_PCIE_HIER4X2_THREADS", raising=False)
    monkeypatch.setenv("B12X_PCIE_ONESHOT_W11B", "1")

    # Wave 3: SM89 W11B defaults ON at 65536 B (4096 packs).
    assert (
        oneshot.sm89_w12d_hier4x2_quant_min_bytes()
        == SM89_W12D_HIER4X2_QUANT_DEFAULT_MIN_BYTES
        == 65536
    )
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 4096
    assert oneshot._hier4x2_default_blocks(320 * 1024) == 32
    assert oneshot._hier4x2_default_threads(40 * 1024) == 128

    # Explicit B12X_ONESHOT_HIER4X2_QUANT=0 opts out to lossless BF16.
    monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", "0")
    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == 0
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 0
    assert oneshot._hier4x2_default_blocks(320 * 1024) == 16
    assert oneshot._hier4x2_default_threads(40 * 1024) == 128

    # Setting B12X_ONESHOT_HIER4X2_QUANT=auto falls through cleanly and activates INT7 geometries.
    monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", "auto")
    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == TP8_HIER4X2_QUANT_AUTO_MIN_BYTES
    assert (
        oneshot._resolve_sm89_w11b_quant_min_packs(None)
        == TP8_HIER4X2_QUANT_AUTO_MIN_BYTES // 16
    )
    assert oneshot._hier4x2_default_blocks(320 * 1024) == 32
    assert oneshot._hier4x2_default_threads(40 * 1024) == 256
    assert oneshot._hier4x2_default_blocks(40 * 1024) == 16
    assert oneshot._hier4x2_default_blocks(1280 * 1024) == 8

    # Explicit B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES overrides B12X_ONESHOT_HIER4X2_QUANT.
    monkeypatch.setenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", "81920")
    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == 81920
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 81920 // 16

    # Explicit "0" disables INT7 even when B12X_ONESHOT_HIER4X2_QUANT=auto.
    monkeypatch.setenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", "0")
    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == 0
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 0



# ---------------------------------------------------------------------------
# 3. Bug 2: B12X_PCIE_DMA_TWIN_PAIRS bijection & KernelCompileSpec cache keys
# ---------------------------------------------------------------------------


def test_bug2_twin_pairs_bijection_validation_and_compile_cache_keys(monkeypatch):
    from b12x.comm.pcie import _oneshot_cute as oneshot_cute
    from b12x.comm.pcie import pcie_oneshot as oneshot

    monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)
    sr_def, lane_def, partner_def = oneshot_cute.resolve_hier4x2_twin_topology()
    assert sr_def == ((0, 1, 2, 3), (4, 6, 5, 7))
    assert lane_def == (0, 1, 2, 3, 0, 2, 1, 3)
    assert partner_def == (4, 6, 5, 7, 0, 2, 1, 3)

    # Optimal dual-socket cross-socket twin pairs: 0:7,1:4,2:6,3:5 (and reversed-order equivalence).
    for raw in ("0:7,1:4,2:6,3:5", "5:3, 6:2, 4:1, 7:0", "0-7,1-4,2-6,3-5"):
        monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", raw)
        sr, lane, partner = oneshot_cute.resolve_hier4x2_twin_topology()
        assert sr == ((0, 1, 2, 3), (7, 4, 6, 5))
        assert lane == (0, 1, 2, 3, 1, 3, 2, 0)
        assert partner == (7, 4, 6, 5, 1, 3, 2, 0)
        for r in range(8):
            assert partner[partner[r]] == r
            assert (r < 4) != (partner[r] < 4)
            assert lane[r] == lane[partner[r]]
            assert sr[0 if r < 4 else 1][lane[r]] == r

    # Adverse invalid / same-socket / non-bijective pairs must raise ValueError.
    for bad in (
        "0:1,2:3,4:5,6:7",  # same-socket
        "0:1,2:6,3:5,4:7",  # mixed same-socket
        "0:4,0:5,2:6,3:7",  # duplicate / non-bijective
        "0:0,1:5,2:6,3:7",  # self-pair
        "0:4,1:6,2:5",  # too few pairs
        "0:8,1:6,2:5,3:7",  # out of range
        "0_4,1:6,2:5,3:7",  # bad separator
        "a:4,1:6,2:5,3:7",  # non-integer
        "0:4:1,1:6,2:5,3:7",  # too many parts
    ):
        monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", bad)
        with pytest.raises(ValueError, match="B12X_PCIE_DMA_TWIN_PAIRS"):
            oneshot_cute.resolve_hier4x2_twin_topology()

    # Verify KernelCompileSpec cache keys include the resolved partner tuple and
    # changing B12X_PCIE_DMA_TWIN_PAIRS never serves a stale cubin or cached launcher.
    specs_w11b = []
    specs_cute = []

    def fake_w11b_compile(launch, *args, compile_spec=None, **kwargs):
        specs_w11b.append((launch._partner, launch._socket_ranks, launch._lane, compile_spec))
        return lambda *a: None

    def fake_cute_compile(launch, *args, compile_spec=None, **kwargs):
        specs_cute.append(
            (
                launch._hier4x2_partner,
                launch._hier4x2_socket_ranks,
                launch._hier4x2_lane,
                compile_spec,
            )
        )
        return lambda *a: None

    monkeypatch.setattr(oneshot_cute, "b12x_compile", fake_cute_compile)
    monkeypatch.setattr(oneshot_cute, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(oneshot_cute, "attach_programs", lambda fn, *p: fn)
    oneshot_cute.get_oneshot_launcher.cache_clear()

    if oneshot._HAS_SM89_W11B_CUTE:
        monkeypatch.setattr(oneshot, "b12x_compile", fake_w11b_compile)
        monkeypatch.setattr(oneshot, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(oneshot, "attach_programs", lambda fn, *p: fn)
        oneshot.get_sm89_w11b_hier4x2_launcher.cache_clear()

    try:
        monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)
        oneshot_cute.get_oneshot_launcher(
            "bfloat16", 8, 0, True, True, 0, "hier4x2_sentinel_rsag", 256, 0
        )
        if oneshot._HAS_SM89_W11B_CUTE:
            oneshot.get_sm89_w11b_hier4x2_launcher(0, True, 0, 256, 0)

        monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", "0:7,1:4,2:6,3:5")
        oneshot_cute.get_oneshot_launcher(
            "bfloat16", 8, 0, True, True, 0, "hier4x2_sentinel_rsag", 256, 0
        )
        if oneshot._HAS_SM89_W11B_CUTE:
            oneshot.get_sm89_w11b_hier4x2_launcher(0, True, 0, 256, 0)

        assert len(specs_cute) == 2
        assert specs_cute[0][0] == (4, 6, 5, 7, 0, 2, 1, 3)
        assert specs_cute[1][0] == (7, 4, 6, 5, 1, 3, 2, 0)
        assert specs_cute[0][3] != specs_cute[1][3]
        assert specs_cute[0][3].hash_key != specs_cute[1][3].hash_key
        assert "hier4x2_partner" in specs_cute[1][3].json_key

        if oneshot._HAS_SM89_W11B_CUTE:
            assert len(specs_w11b) == 2
            assert specs_w11b[0][0] == (4, 6, 5, 7, 0, 2, 1, 3)
            assert specs_w11b[1][0] == (7, 4, 6, 5, 1, 3, 2, 0)
            assert specs_w11b[0][3] != specs_w11b[1][3]
            assert specs_w11b[0][3].hash_key != specs_w11b[1][3].hash_key
            assert "hier4x2_partner" in specs_w11b[1][3].json_key
    finally:
        oneshot_cute.get_oneshot_launcher.cache_clear()
        if oneshot._HAS_SM89_W11B_CUTE:
            oneshot.get_sm89_w11b_hier4x2_launcher.cache_clear()


# ---------------------------------------------------------------------------
# 4. Bug 3: _ring_gather_cute B12X_PCIE_DMA_RING_ORDER & compile cache keys
# ---------------------------------------------------------------------------


def test_bug3_ring_gather_ring_order_validation_and_compile_cache_key(monkeypatch):
    from b12x.comm.pcie import _ring_gather_cute as ring_gather
    from b12x.comm.pcie import _runtime_gather_cute as runtime_gather

    for var in (
        "B12X_PCIE_DMA_RING_ORDER",
        "B12X_PCIE_DMA_TWIN_PAIRS",
        "B12X_PCIE_DMA_SOCKET_RINGS",
        "B12X_PCIE_DMA_HIER4X2",
        "B12X_RING_GATHER_W11C",
        "B12X_RING_GATHER_W13B",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(ring_gather, "target_is_pre_hopper", lambda: True)
    assert ring_gather._resolve_sm89_tp8_ring_order() == (0, 1, 2, 3, 5, 7, 6, 4)

    opt_order = (0, 3, 1, 2, 7, 4, 6, 5)
    monkeypatch.setenv("B12X_PCIE_DMA_RING_ORDER", ",".join(map(str, opt_order)))
    assert ring_gather._resolve_sm89_tp8_ring_order() == opt_order
    for idx, rank in enumerate(opt_order):
        rg = ring_gather.RingGather(8, rank, 128, 128, 8, 1)
        assert rg._ring_order == opt_order
        assert rg._ring_pos == idx
        assert rg.next == opt_order[(idx + 1) % 8]
        assert rg.previous == opt_order[(idx - 1) % 8]
        vrg = ring_gather.VarlenRingGather(8, rank, 4096, 1024)
        assert vrg._ring_order == opt_order
        assert vrg.next == opt_order[(idx + 1) % 8]

    # Adverse invalid permutations must raise ValueError.
    for bad in (
        "0,0,1,2,3,4,5,6",  # duplicate
        "0,1,2,3,4,5,6",  # too short
        "0,1,2,3,4,5,6,8",  # out of range
        "-1,0,1,2,3,4,5,6",  # negative
        "0,1,x,3,4,5,6,7",  # non-int
    ):
        monkeypatch.setenv("B12X_PCIE_DMA_RING_ORDER", bad)
        with pytest.raises(ValueError, match="B12X_PCIE_DMA_RING_ORDER"):
            ring_gather._resolve_sm89_tp8_ring_order()

    # Verify compile cache keys in both compile_varlen_ring and compile_selected_gather react.
    varlen_specs = []
    selected_specs = []

    monkeypatch.setattr(
        ring_gather,
        "compile_kernel",
        lambda op, *a, compile_spec=None, **kw: (varlen_specs.append((op._ring_order, compile_spec)), lambda *x: None)[1],
    )
    monkeypatch.setattr(ring_gather, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(ring_gather, "attach_programs", lambda fn, *p: fn)
    monkeypatch.setattr(
        runtime_gather,
        "compile_kernel",
        lambda op, *a, compile_spec=None, **kw: (selected_specs.append((op._ring_order, compile_spec)), lambda *x: None)[1],
    )
    monkeypatch.setattr(runtime_gather, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(runtime_gather, "attach_programs", lambda fn, *p: fn)
    ring_gather.compile_varlen_ring.cache_clear()
    runtime_gather.compile_selected_gather.cache_clear()

    try:
        monkeypatch.delenv("B12X_PCIE_DMA_RING_ORDER", raising=False)
        ring_gather.compile_varlen_ring(8, 0, 4096, 1024)
        runtime_gather.compile_selected_gather(8, 0, 128, 128, 8, 1, "ring")

        monkeypatch.setenv("B12X_PCIE_DMA_RING_ORDER", "0,3,1,2,7,4,6,5")
        ring_gather.compile_varlen_ring(8, 0, 4096, 1024)
        runtime_gather.compile_selected_gather(8, 0, 128, 128, 8, 1, "ring")

        assert len(varlen_specs) == 2
        assert varlen_specs[0][0] == (0, 1, 2, 3, 5, 7, 6, 4)
        assert varlen_specs[1][0] == (0, 3, 1, 2, 7, 4, 6, 5)
        assert varlen_specs[0][1] != varlen_specs[1][1]
        assert varlen_specs[0][1].hash_key != varlen_specs[1][1].hash_key

        assert len(selected_specs) == 2
        assert selected_specs[0][0] == (0, 1, 2, 3, 5, 7, 6, 4)
        assert selected_specs[1][0] == (0, 3, 1, 2, 7, 4, 6, 5)
        assert selected_specs[0][1] != selected_specs[1][1]
        assert selected_specs[0][1].hash_key != selected_specs[1][1].hash_key
    finally:
        ring_gather.compile_varlen_ring.cache_clear()
        runtime_gather.compile_selected_gather.cache_clear()


# ---------------------------------------------------------------------------
# 5. Bug 4: _collective_tuning locking >= 1 KiB SM89 TP8 up to 2.5 MiB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "size_packs",
    [
        64,  # 1 KiB threshold
        640,  # 10 KiB (M=1, H=5120)
        20480,  # 320 KiB (M=32, H=5120)
        40960,  # 640 KiB (M=64, H=5120)
        143360,  # 2.19 MiB (C=32 DSpark draft: 224 x 5120 BF16)
        163840,  # 2.5 MiB
    ],
)
@pytest.mark.parametrize("w13c", [False, True])
def test_bug4_collective_tuning_locks_sm89_tp8_ge_1kib_to_hier4x2_up_to_2p5mib(
    monkeypatch, size_packs: int, w13c: bool
):
    from b12x.comm.pcie import _collective_tuning as collective
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping, autotune_effort

    monkeypatch.delenv("B12X_PCIE_TP8_TRANSPORT", raising=False)
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)

    capacity = (4 << 20) // 16  # 4 MiB eager capacity (> 2.5 MiB)
    world = 8
    setup = dict(
        shape=(size_packs // 640 or 1, 5120 if size_packs >= 640 else size_packs * 8),
        variants=((False, 0), (True, 0), (True, 1)),
        eager_buffer_bytes=capacity * 16,
        eager_storage_shards=1 + 2 * (world - 1) + world,
        sm89_w11b=True,
    )
    if w13c:
        setup["sm89_w13c_oneshot"] = True

    for initial_transport in ("hier4x2_sentinel_rsag", "pull"):
        q = PcieQuery(
            surface="OneshotAllReduce.all_reduce",
            world_size=world,
            rank=0,
            topology="pcie_ipc",
            call=FrozenMapping(
                dict(
                    dtype="bfloat16",
                    transport=initial_transport,
                    eager_transport="pull",
                    threads=256,
                    blocks=8,
                    eager_threads=256,
                    eager_blocks=8,
                    stage_input=True,
                    has_live_rows=False,
                    size_packs=size_packs,
                    remote_push_region_packs=capacity,
                    payload_ready_region_packs=(1 + 2 * (world - 1)) * capacity,
                )
            ),
            setup=FrozenMapping(setup),
        )
        alts = collective.oneshot_alternatives(
            q, SimpleNamespace(device=torch.device("cpu"))
        )
        assert list(alts.keys()) == ["hier4x2_sentinel_rsag"]

    sm89_dev = DeviceIdentity("nvidia", (8, 9), 114, "NVIDIA GeForce RTX 4090 D")
    aq0 = alts["hier4x2_sentinel_rsag"][0]
    logical_q = collective.CollectiveQuery(
        operation="all_reduce",
        world_size=world,
        rank=0,
        default=collective.CollectiveConfig(
            implementation="hier4x2_sentinel_rsag",
            threads=int(aq0.call["threads"]),
            blocks=int(aq0.call["blocks"]),
        ),
        alternatives=FrozenMapping(
            {
                k: FrozenMapping(
                    {
                        "surface": aq.surface,
                        "world_size": aq.world_size,
                        "rank": aq.rank,
                        "topology": aq.topology,
                        "call": aq.call,
                        "setup": aq.setup,
                    }
                )
                for k, (aq, _) in alts.items()
            }
        ),
    )
    with autotune_effort("default"):
        space = collective.TUNING.configure(logical_q, device=sm89_dev)
        configs = [c for _, c in collective.TUNING.iterate(space)]
        assert configs
        assert {c.implementation for c in configs} == {"hier4x2_sentinel_rsag"}
        for cfg in configs:
            collective.TUNING.validate_config(logical_q, cfg, sm89_dev)


@pytest.mark.parametrize("small_packs", [1, 16, 63])
def test_bug4_collective_tuning_leaves_sub_1kib_and_trimmed_untouched(
    monkeypatch, small_packs: int
):
    from b12x.comm.pcie import _collective_tuning as collective
    from b12x.comm.pcie._tuning import PcieQuery
    from b12x.preparation import FrozenMapping

    monkeypatch.delenv("B12X_PCIE_TP8_TRANSPORT", raising=False)
    capacity = 4096
    world = 8
    base = PcieQuery(
        surface="OneshotAllReduce.all_reduce",
        world_size=world,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                dtype="bfloat16",
                transport="pull",
                eager_transport="pull",
                threads=256,
                blocks=8,
                eager_threads=256,
                eager_blocks=8,
                stage_input=True,
                has_live_rows=False,
                size_packs=small_packs,
                remote_push_region_packs=capacity,
                payload_ready_region_packs=(1 + 2 * (world - 1)) * capacity,
            )
        ),
        setup=FrozenMapping(
            dict(
                shape=(1, small_packs * 8),
                variants=((False, 0), (True, 0), (True, 1)),
                eager_buffer_bytes=capacity * 16,
                eager_storage_shards=1 + 2 * (world - 1) + world,
                sm89_w11b=True,
            )
        ),
    )
    alts_small = collective.oneshot_alternatives(base, object())
    assert "pull" in alts_small
    assert "hier4x2_sentinel_rsag" in alts_small
    assert "remote_push_full" in alts_small

    # Trimmed live_rows >= 64 packs must NOT use hier4x2_sentinel_rsag.
    trimmed = replace(
        base,
        call=FrozenMapping({**base.call, "size_packs": 256, "has_live_rows": True}),
    )
    alts_trimmed = collective.oneshot_alternatives(trimmed, object())
    assert "hier4x2_sentinel_rsag" not in alts_trimmed
    assert "pull" in alts_trimmed

    # Explicit B12X_PCIE_TP8_TRANSPORT=pull debug override preserves pull.
    monkeypatch.setenv("B12X_PCIE_TP8_TRANSPORT", "pull")
    large = replace(base, call=FrozenMapping({**base.call, "size_packs": 1024}))
    assert "pull" in collective.oneshot_alternatives(large, object())


# ---------------------------------------------------------------------------
# 6. mHC SM89 single-wave M-looping contract (CPU)
# ---------------------------------------------------------------------------


def test_mhc_sm89_single_wave_contract_and_no_cross_cta_spin(monkeypatch):
    from b12x.norm.mhc import _split_lagged as mhc

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", "1")
    for hidden, expected_splits in ((4096, 64), (5120, 80), (7168, 112)):
        assert expected_splits <= 114  # strictly single-wave on 114-SM AD102
        for m in (1, 4, 8, 9, 16, 17, 24, 32, 33, 48, 64, 72, 95, 96, 127, 128, 256):
            assert mhc._sm89_partial_count(m, hidden, adaptive=True) == expected_splits
            assert mhc.split_lagged_partials_shape(
                m, hidden, device=torch.device("cuda:0")
            ) == (m, expected_splits, 32)
            assert mhc._sm89_partial_count(m, hidden, adaptive=False) == hidden // 32

    call_src = inspect.getsource(mhc.Sm89ReadOnlyFnPartial.__call__)
    kern_src = inspect.getsource(mhc.Sm89ReadOnlyFnPartial.kernel)
    assert "grid=(1, k_splits, 1)" in call_src
    assert "spin_wait" not in kern_src
    assert "_atom_acq_rel" not in kern_src


# ---------------------------------------------------------------------------
# 7. GPU Parity + CUDA-Graph + Latency Benchmarks (runnable on SM89 GPU 0)
# ---------------------------------------------------------------------------


def _fp32_mhc_sinkhorn_reference(
    residual_out: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-FP32 PyTorch reference for residual_out @ fn.T + Sinkhorn."""
    x = residual_out.to(torch.float32).reshape(residual_out.shape[0], -1)
    proj = x @ fn.to(torch.float32).T  # [M, 24]
    inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(proj[:, 0:4] * inv * scale[0] + bias[0:4]) + hc_eps
    post = 2.0 * torch.sigmoid(proj[:, 4:8] * inv * scale[1] + bias[4:8])
    c = (proj[:, 8:24] * inv * scale[2] + bias[8:24]).reshape(-1, 4, 4)
    c = torch.exp(c - c.amax(dim=-1, keepdim=True))
    c = c / c.sum(dim=-1, keepdim=True) + hc_eps
    c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, c


def test_gpu_sm89_mhc_readonly_fn_parity_cudagraph_and_latency(monkeypatch):
    """GPU parity (<1e-4 FP32 ref), dirty-0xFF partials, 100 CUDA-Graph replays & us timing."""
    device = _require_sm89_gpu()
    from b12x.norm.mhc import _split_lagged as mhc
    from b12x.preparation import load_programs

    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", "1")
    ordinal = device.index
    rms_eps, hc_eps, sinkhorn_iters = 1e-20, 1e-6, 20

    test_ms = (1, 4, 8, 9, 16, 17, 24, 32, 33, 64, 72, 95, 96, 127, 128)
    bench_ms = {1, 8, 16, 32, 64, 128}
    timings_us: dict[int, float] = {}

    hidden = 5120
    runner = mhc.compile_readonly_fn_sinkhorn(
        ordinal, hidden, rms_eps, hc_eps, sinkhorn_iters, max_tokens=256
    )
    load_programs(runner)

    torch.manual_seed(2026)
    fn_full = torch.randn((24, 4 * hidden), dtype=torch.float32, device=device) * 0.05
    scale = torch.tensor([0.12, 0.08, 0.15], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    for m in test_ms:
        shape = mhc.split_lagged_partials_shape(m, hidden, device=device)
        assert shape == (m, hidden // 64, 32)
        res = torch.randn((m, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
        guard = torch.full((m * shape[1] + 2, 32), -97.0, dtype=torch.float32, device=device)
        partials = guard[1:-1].view(shape)
        # Dirty 0xFF byte pattern (signaling/quiet NaN bits) before producer runs.
        partials.view(torch.uint8).fill_(0xFF)
        pre_out = torch.full((m, 4), float("nan"), dtype=torch.float32, device=device)
        post_out = torch.full((m, 4), float("nan"), dtype=torch.float32, device=device)
        comb_out = torch.full((m, 4, 4), float("nan"), dtype=torch.float32, device=device)

        runner(res, fn_full, scale, bias, partials, pre_out, post_out, comb_out)
        torch.cuda.synchronize(device)

        ref_pre, ref_post, ref_comb = _fp32_mhc_sinkhorn_reference(
            res, fn_full, scale, bias,
            rms_eps=rms_eps, hc_eps=hc_eps, sinkhorn_iters=sinkhorn_iters,
        )
        err_pre = (pre_out - ref_pre).abs().max().item()
        err_post = (post_out - ref_post).abs().max().item()
        err_comb = (comb_out - ref_comb).abs().max().item()
        assert max(err_pre, err_post, err_comb) < 1e-4, (
            f"M={m}: max_abs_err pre={err_pre:.2e} post={err_post:.2e} comb={err_comb:.2e}"
        )
        assert (guard[[0, -1]] == -97.0).all()

        # CUDA-Graph capture + 100 replays with dirty 0xFF partials buffer.
        expected = (pre_out.clone(), post_out.clone(), comb_out.clone())
        stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.device(device):
            for _ in range(3):
                runner(res, fn_full, scale, bias, partials, pre_out, post_out, comb_out, stream=stream)
            with torch.cuda.graph(graph, stream=stream):
                runner(res, fn_full, scale, bias, partials, pre_out, post_out, comb_out, stream=stream)
        stream.synchronize()

        partials.view(torch.uint8).fill_(0xFF)
        pre_out.fill_(float("nan"))
        post_out.fill_(float("nan"))
        comb_out.fill_(float("nan"))

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            start.record(stream)
            for _ in range(100):
                graph.replay()
            end.record(stream)
        stream.synchronize()

        assert torch.equal(pre_out, expected[0])
        assert torch.equal(post_out, expected[1])
        assert torch.equal(comb_out, expected[2])
        assert (guard[[0, -1]] == -97.0).all()

        if m in bench_ms:
            timings_us[m] = start.elapsed_time(end) * 1000.0 / 100.0

    # Also verify unaligned (4B-aligned, non-16B-aligned) fn pointer + H=4096/7168.
    fn_unaligned_backing = torch.randn(
        (24 * 4 * hidden + 1,), dtype=torch.float32, device=device
    ) * 0.05
    fn_unaligned = fn_unaligned_backing[1:].view(24, 4 * hidden)
    assert fn_unaligned.data_ptr() % 16 != 0
    res_u = torch.randn((33, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
    p_u = torch.empty(mhc.split_lagged_partials_shape(33, hidden, device=device), device=device)
    p_u.view(torch.uint8).fill_(0xFF)
    pre_u = torch.empty((33, 4), dtype=torch.float32, device=device)
    post_u = torch.empty((33, 4), dtype=torch.float32, device=device)
    comb_u = torch.empty((33, 4, 4), dtype=torch.float32, device=device)
    runner(res_u, fn_unaligned, scale, bias, p_u, pre_u, post_u, comb_u)
    torch.cuda.synchronize(device)
    ref_u = _fp32_mhc_sinkhorn_reference(res_u, fn_unaligned, scale, bias)
    for actual, ref in zip((pre_u, post_u, comb_u), ref_u, strict=True):
        assert (actual - ref).abs().max().item() < 1e-4

    for extra_h in (4096, 7168):
        r_h = mhc.compile_readonly_fn_sinkhorn(
            ordinal, extra_h, rms_eps, hc_eps, sinkhorn_iters, max_tokens=128
        )
        load_programs(r_h)
        res_h = torch.randn((65, 4, extra_h), dtype=torch.bfloat16, device=device) * 0.5
        fn_h = torch.randn((24, 4 * extra_h), dtype=torch.float32, device=device) * 0.05
        p_h = torch.empty(mhc.split_lagged_partials_shape(65, extra_h, device=device), device=device)
        p_h.view(torch.uint8).fill_(0xFF)
        pre_h = torch.empty((65, 4), dtype=torch.float32, device=device)
        post_h = torch.empty((65, 4), dtype=torch.float32, device=device)
        comb_h = torch.empty((65, 4, 4), dtype=torch.float32, device=device)
        r_h(res_h, fn_h, scale, bias, p_h, pre_h, post_h, comb_h)
        torch.cuda.synchronize(device)
        ref_h = _fp32_mhc_sinkhorn_reference(res_h, fn_h, scale, bias)
        for actual, ref in zip((pre_h, post_h, comb_h), ref_h, strict=True):
            assert (actual - ref).abs().max().item() < 1e-4

    print("\n[SM89 mHC Sm89ReadOnlyFnPartial+Finalize H=5120 CUDA-Graph 100-replay us]")
    for m in sorted(timings_us):
        extra = f"  ({38.2 / timings_us[m]:.2f}x vs 38.2 us baseline)" if m == 128 else ""
        print(f"  M={m:3d}: {timings_us[m]:6.2f} us{extra}")


def test_gpu_c01_dense_splitk_m256_n2112_k5120_parity_and_latency(monkeypatch):
    """GPU parity + A/B latency check for C01 at M=256, N=2112, K=5120."""
    device = _require_sm89_gpu()
    import cutlass
    from b12x._lib import sm89_fp8
    from b12x.preparation import load_programs

    m, n, k = 256, 2112, 5120
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    torch.manual_seed(42)

    # Quantize uniform FP8 activations/weights with unit E8M0 scales (exponent 127 -> 1.0).
    a_fp32 = (torch.randn((1, m, k), device=device) * 0.25).to(torch.float8_e4m3fn)
    b_fp32 = (torch.randn((1, n, k), device=device) * 0.25).to(torch.float8_e4m3fn)
    a = a_fp32.permute(1, 2, 0)
    b = b_fp32.permute(1, 2, 0)
    sfa = torch.full((1, m, k // 32), 127, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )
    sfb = torch.full((1, n, k // 32), 127, dtype=torch.uint8, device=device).view(
        torch.float8_e8m0fnu
    )
    ref = (
        a_fp32[0].to(torch.float32) @ b_fp32[0].to(torch.float32).T
    ).to(torch.bfloat16)

    alpha_one = torch.ones(1, dtype=torch.float32, device=device)

    def _bench_mode(mode_env: str) -> tuple[torch.Tensor, float]:
        monkeypatch.setenv("B12X_SM89_W13D_SPLITK", mode_env)
        runner = sm89_fp8.compile_sm89_mxfp8_dense(
            n=n,
            k=k,
            l=1,
            c_l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            c_dtype=cutlass.BFloat16,
            alpha_dtype=cutlass.Float32,
            mma_tiler_mn=(64, 64),
            split_k_slices=1,
            sm_count=sm_count,
            alpha_is_one=True,
            plain_fp8=False,
            cached_alpha_one_fn=lambda dev: alpha_one,
        )
        load_programs(runner)
        out = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
        for _ in range(10):
            runner(a, b, sfa, sfb, out)
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            runner(a, b, sfa, sfb, out)
        end.record()
        torch.cuda.synchronize(device)
        return out[:, :, 0].clone(), start.elapsed_time(end) * 1000.0 / 100.0

    out_auto, us_auto = _bench_mode("auto")
    out_sk2, us_sk2 = _bench_mode("2")

    cos_auto = torch.nn.functional.cosine_similarity(
        out_auto.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    max_diff_auto = (out_auto.float() - ref.float()).abs().max().item()
    assert cos_auto > 0.9999, f"cos_auto={cos_auto}"
    assert max_diff_auto < 0.5, f"max_diff_auto={max_diff_auto}"
    cos_sk2 = torch.nn.functional.cosine_similarity(
        out_sk2.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos_sk2 > 0.9999, f"cos_sk2={cos_sk2}"

    print(
        f"\n[SM89 C01 Dense MXFP8 M=256 N=2112 K=5120] "
        f"auto(no-SK2)={us_auto:.2f} us vs forced-SK2={us_sk2:.2f} us "
        f"({us_sk2 / us_auto:.3f}x)"
    )
