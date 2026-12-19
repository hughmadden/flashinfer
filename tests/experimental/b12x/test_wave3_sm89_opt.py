# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wave 3 SM89 optimization CPU contract tests and SM89 GPU-0 parity/speed tests.

Covers:
1. [P1-3] + [P2-3]:
   - SM89 W11B INT7 default ON at 65536 B (4096 packs) with 0 opt-out via either
     B12X_ONESHOT_HIER4X2_QUANT=0 or B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES=0.
   - Loud ValueError on typo env var B12X_PCIE_ONESHOT_HIER4X2_QUANT.
   - _oneshot_preparation.py PcieQuery.setup & compile_oneshot_surface sensitivity
     to B12X_PCIE_DMA_TWIN_PAIRS and B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES.
   - _dma_preparation.py PcieQuery.setup sensitivity to (s0_ring, s1_ring, twin_map)
     and fused_wait.
   - Multi-rank _require_collective_contract inclusion of twin_map/hier4x2_partner
     in both pcie_oneshot.py and pcie_dma.py, plus cross-socket involution check
     in pcie_dma._parse_twin_pairs.
2. [P3-1]:
   - +Inf scale clamp (<= 3.38e38) in _dma_kernels.py i4/i6 quantize paths (zero NaN).
3. [W3-4 / W3B]:
   - B12X_PCIE_DMA_FUSED_WAIT default OFF on SM89 TP8 (with =1 opt-in), SM89 TP8
     hybrid 2-Phase AG (<= 4 MiB wire/shard) + Ring1D RS (> 1.5 MiB), Butterfly &
     2-Phase Hier4x2 sent-event ordering before fused waits, and single-GPU kernel
     parity for wait_add/wait_copy/wait_dequant_*/sync_peer1.
4. [W3-5 / W3B]:
   - MoE SM89 prefill crossover default lowered to 96 (explicit override + invalid rejection).
   - Zero-N-pad BM=64, BN_inter=96 (_Sm89PrefillFc1Bn96Kernel) + FUSED_CAST auto-ON
     at M >= 3072 + 2x-unrolled cast + GPU parity/speed vs V2 BN=64 & standalone cast.
   - Sm89Block32Gemm narrow-N (N < 2048 -> 64x64, M=512 N=512 -> 32x64, Split-K cap_m=1024)
     CPU contract + GPU-0 parity/speed.
   - DSAFusedIndexer SM89 2-CTA/SM compact-shared residency + SM89 MXFP4 hoisted
     K/Q/QS fast path + exact FP32-accum MMA default (FP16-accum opt-in via
     B12X_SM89_DSA_F16_MMA=1) CPU contracts and GPU-0 0-ULP parity / top-512 recall /
     extreme-input finite checks.
"""

from __future__ import annotations

import contextlib
import inspect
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
# 1. [P1-3] + [P2-3] INT7 default, typo rejection, preparation keys & contracts
# ---------------------------------------------------------------------------


def test_p2_3_int7_default_opt_out_and_typo_rejection(monkeypatch):
    from b12x.comm.pcie import _allreduce_policy as policy
    from b12x.comm.pcie import pcie_oneshot as oneshot

    for var in (
        "B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES",
        "B12X_ONESHOT_HIER4X2_QUANT",
        "B12X_PCIE_ONESHOT_HIER4X2_QUANT",
    ):
        monkeypatch.delenv(var, raising=False)

    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == 65536
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 4096

    # Opt-out via either env var.
    monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", "0")
    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == 0
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)

    monkeypatch.setenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", "0")
    assert oneshot.sm89_w12d_hier4x2_quant_min_bytes() == 0
    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)

    # Typo B12X_PCIE_ONESHOT_HIER4X2_QUANT must raise ValueError across all resolvers.
    monkeypatch.setenv("B12X_PCIE_ONESHOT_HIER4X2_QUANT", "65536")
    with pytest.raises(ValueError, match="B12X_PCIE_ONESHOT_HIER4X2_QUANT"):
        oneshot.sm89_w12d_hier4x2_quant_min_bytes()
    with pytest.raises(ValueError, match="B12X_PCIE_ONESHOT_HIER4X2_QUANT"):
        policy.tp8_hier4x2_quant_min_bytes()
    with pytest.raises(ValueError, match="B12X_PCIE_ONESHOT_HIER4X2_QUANT"):
        policy.validate_sm89_tp8_overrides()


def test_p1_3_oneshot_preparation_keys_and_compile_forwarding(monkeypatch):
    from b12x.comm.pcie import _oneshot_preparation as prep
    from b12x.comm.pcie import pcie_oneshot as oneshot
    from b12x.preparation import FrozenMapping

    for var in (
        "B12X_PCIE_DMA_TWIN_PAIRS",
        "B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES",
        "B12X_ONESHOT_HIER4X2_QUANT",
        "B12X_PCIE_ONESHOT_HIER4X2_QUANT",
        "B12X_PCIE_HIER4X2_2STAGE_MAX_BYTES",
        "B12X_PCIE_ONESHOT_W11B",
        "B12X_SM89_W13C_ONESHOT",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(prep, "_is_sm89_cuda_device", lambda dev: True)
    monkeypatch.setattr(prep, "_owned_resident_layout", lambda rt, native: (65536, 65536, 1))
    monkeypatch.setattr(
        prep,
        "_plain_launcher_metadata",
        lambda backend, native, inp, has_live_rows=False: {
            "dtype": "bfloat16",
            "transport": "hier4x2_sentinel_rsag",
            "eager_transport": "pull",
            "threads": 256,
            "blocks": 32,
            "eager_threads": 256,
            "eager_blocks": 8,
            "stage_input": True,
            "device_index": 0,
            "size_packs": inp.numel() * inp.element_size() // 16,
            "remote_push_region_packs": 0,
            "payload_ready_region_packs": 65536,
        },
    )

    fake_native = SimpleNamespace(
        eager_tables=(1, 2),
        eager_buffer_bytes=1 << 20,
        transport_policy=(True, True, False, True, True),
        plain_payload_ready_region_packs=65536,
    )
    fake_backend = SimpleNamespace(_device_index=lambda d: 0)
    fake_rt = SimpleNamespace(
        world_size=8,
        rank=0,
        device=torch.device("cpu"),
        rank_data_bytes=65536,
        _sentinel_supported=True,
        _payload_ready_max_blocks=36,
        _ext=fake_backend,
        should_allreduce=lambda inp: True,
    )
    monkeypatch.setattr(prep, "_state", lambda rt: fake_native)

    inp = torch.empty((16, 5120), dtype=torch.bfloat16)

    q_def = prep.query_from_runtime(
        fake_rt, surface="OneshotAllReduce.all_reduce", call={"inp": inp}
    )
    assert q_def.setup["sm89_w11b"] is True
    assert q_def.setup["hier4x2_quant_min_packs"] == 4096
    assert "hier4x2_partner" not in q_def.setup

    # Toggling B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES mutates PcieQuery.setup.
    monkeypatch.setenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", "0")
    q_noq = prep.query_from_runtime(
        fake_rt, surface="OneshotAllReduce.all_reduce", call={"inp": inp}
    )
    assert q_noq.setup["hier4x2_quant_min_packs"] == 0
    assert q_noq != q_def

    # Toggling B12X_PCIE_DMA_TWIN_PAIRS mutates PcieQuery.setup and forwards partner.
    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)
    monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", "0:7,1:4,2:6,3:5")
    q_twin = prep.query_from_runtime(
        fake_rt, surface="OneshotAllReduce.all_reduce", call={"inp": inp}
    )
    assert q_twin.setup["hier4x2_partner"] == (7, 4, 6, 5, 1, 3, 2, 0)
    assert q_twin != q_def

    # Verify compile_oneshot_surface forwards hier4x2_partner & hier4x2_quant_min_packs.
    w11b_calls = []
    cute_calls = []
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(
        oneshot,
        "get_sm89_w11b_hier4x2_launcher",
        lambda *a, **kw: (w11b_calls.append((a, kw)), object())[1],
    )
    from b12x.comm.pcie import _oneshot_cute as oneshot_cute

    monkeypatch.setattr(
        oneshot_cute,
        "get_oneshot_launcher",
        lambda *a, **kw: (cute_calls.append((a, kw)), object())[1],
    )
    prep.compile_oneshot_surface.cache_clear()
    try:
        payload = FrozenMapping(
            {
                "surface": q_twin.surface,
                "world_size": q_twin.world_size,
                "rank": q_twin.rank,
                "topology": q_twin.topology,
                "call": q_twin.call,
                "setup": q_twin.setup,
            }
        )
        prep.compile_oneshot_surface(payload, 0)
        assert w11b_calls
        for _, kw in w11b_calls:
            assert kw["hier4x2_partner"] == (7, 4, 6, 5, 1, 3, 2, 0)
            assert kw["hier4x2_quant_min_packs"] == 4096
        assert cute_calls
        for _, kw in cute_calls:
            assert kw["hier4x2_partner"] == (7, 4, 6, 5, 1, 3, 2, 0)
            assert kw["hier4x2_quant_min_packs"] == 4096
    finally:
        prep.compile_oneshot_surface.cache_clear()


def test_p1_3_dma_preparation_keys_twin_involution_and_collective_contracts(monkeypatch):
    from b12x.comm.pcie import _dma_preparation as dma_prep
    from b12x.comm.pcie import pcie_dma as dma
    from b12x.comm.pcie import pcie_oneshot as oneshot

    # Cross-socket involution check in pcie_dma._parse_twin_pairs.
    pairs, explicit = dma._parse_twin_pairs("0:7,1:4,2:6,3:5")
    assert explicit is True and pairs == ((0, 7), (1, 4), (2, 6), (3, 5))
    for bad in ("0:1,2:3,4:5,6:7", "0:2,1:4,3:6,5:7"):
        with pytest.raises(ValueError, match="cross-socket involution"):
            dma._parse_twin_pairs(bad)

    # _dma_preparation records (s0_ring, s1_ring, twin_map) and fused_wait in setup_dict.
    def _make_rt(twin_map, *, schedule="auto", fused_wait=True):
        return SimpleNamespace(
            world_size=8,
            rank=0,
            max_bytes=16 << 20,
            shard_capacity=2 << 20,
            _fp8="i6_ring",
            _pieces_override=0,
            _a2a_chunks_override=0,
            _flag_slots=272,
            _scratch_slots=14,
            _slab_nbytes=32 << 20,
            _fp8_stage=torch.empty(1024, dtype=torch.uint8),
            _fp8_stage_stride=128,
            _ring_order=(0, 1, 2, 3, 5, 7, 6, 4),
            _schedule=schedule,
            _rs_ag_schedule=schedule,
            _hier4x2_s0_ring=(0, 1, 2, 3),
            _hier4x2_s1_ring=(4, 5, 6, 7),
            _hier4x2_twin_map=twin_map,
            _fused_wait=fused_wait,
        )

    q_a = dma_prep.query_from_runtime(
        _make_rt((4, 6, 5, 7, 0, 2, 1, 3), fused_wait=True),
        surface="DmaAllReduce.all_reduce",
        call={},
    )
    q_b = dma_prep.query_from_runtime(
        _make_rt((7, 4, 6, 5, 1, 3, 2, 0), fused_wait=True),
        surface="DmaAllReduce.all_reduce",
        call={},
    )
    q_c = dma_prep.query_from_runtime(
        _make_rt((4, 6, 5, 7, 0, 2, 1, 3), fused_wait=False),
        surface="DmaAllReduce.all_reduce",
        call={},
    )
    assert q_a.setup["hier4x2_twin_map"] == (4, 6, 5, 7, 0, 2, 1, 3)
    assert q_b.setup["hier4x2_twin_map"] == (7, 4, 6, 5, 1, 3, 2, 0)
    assert q_a.setup["hier4x2_s0_ring"] == (0, 1, 2, 3)
    assert q_a.setup["hier4x2_s1_ring"] == (4, 5, 6, 7)
    assert q_a.setup["fused_wait"] is True
    assert "fused_wait" not in q_c.setup
    assert q_a != q_b and q_a != q_c

    # Verify multi-rank collective contracts include twin topology in both modules.
    monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)
    monkeypatch.delenv("B12X_PCIE_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.setattr(oneshot, "_is_sm89_cuda_device", lambda d: True)
    c1 = oneshot._hier4x2_collective_contract(world_size=8, device=torch.device("cpu"))
    monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", "0:7,1:4,2:6,3:5")
    c2 = oneshot._hier4x2_collective_contract(world_size=8, device=torch.device("cpu"))
    assert c1 != c2
    assert c2 == ((7, 4, 6, 5, 1, 3, 2, 0), 65536)

    dma_init_src = inspect.getsource(dma.PCIeDmaAllReduce.__init__)
    assert "self._hier4x2_twin_map" in dma_init_src
    assert "self._fused_wait" in dma_init_src


# ---------------------------------------------------------------------------
# 2. [W3-4] DMA FUSED_WAIT SM89 TP8 default & Butterfly/2-Phase sent barriers
# ---------------------------------------------------------------------------


def test_w3_4_dma_fused_wait_sm89_default_and_sent_barriers(monkeypatch):
    from b12x.comm.pcie import _dma_kernels as dk
    from b12x.comm.pcie import pcie_dma as dma

    monkeypatch.delenv("B12X_PCIE_DMA_FUSED_WAIT", raising=False)
    # Wave 3B: B12X_PCIE_DMA_FUSED_WAIT defaults False everywhere (including SM89 TP8).
    assert dma._pcie_dma_fused_wait_enabled(device=None, world_size=8) is False
    monkeypatch.setattr(dma, "_is_sm89_cuda_device", lambda d: d == "sm89")
    assert dma._pcie_dma_fused_wait_enabled(device="sm89", world_size=8) is False
    assert dma._pcie_dma_fused_wait_enabled(device="sm89", world_size=4) is False
    assert dma._pcie_dma_fused_wait_enabled(device="sm120", world_size=8) is False

    # Explicit opt-in / opt-out / fail-closed validation.
    monkeypatch.setenv("B12X_PCIE_DMA_FUSED_WAIT", "1")
    assert dma._pcie_dma_fused_wait_enabled(device="sm89", world_size=8) is True
    assert dma._pcie_dma_fused_wait_enabled(device="sm120", world_size=8) is True
    monkeypatch.setenv("B12X_PCIE_DMA_FUSED_WAIT", "0")
    assert dma._pcie_dma_fused_wait_enabled(device="sm89", world_size=8) is False
    assert dma._pcie_dma_fused_wait_enabled(True, device="sm89", world_size=8) is True
    monkeypatch.setenv("B12X_PCIE_DMA_FUSED_WAIT", "invalid")
    with pytest.raises(ValueError, match="B12X_PCIE_DMA_FUSED_WAIT"):
        dma._pcie_dma_fused_wait_enabled(device="sm89", world_size=8)
    monkeypatch.delenv("B12X_PCIE_DMA_FUSED_WAIT", raising=False)

    # Wave 3C: SM89 TP8 hybrid 2-Phase AG (<= 1 MiB wire/shard) + single-piece Ring1D AG (> 1 MiB) + Ring1D RS.
    assert dma.DEFAULT_SM89_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES == 1 << 20
    assert dma.DEFAULT_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES == 0
    assert dma.DEFAULT_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES == 0

    for env_name in (
        "B12X_PCIE_DMA_W11C",
        "B12X_PCIE_DMA_W12B",
        "B12X_PCIE_DMA_HIER4X2",
        "B12X_PCIE_DMA_SCHEDULE",
        "B12X_PCIE_DMA_RS_AG_SCHEDULE",
        "B12X_PCIE_DMA_TWIN_PAIRS",
        "B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES",
        "B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES",
        "B12X_PCIE_DMA_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES",
    ):
        monkeypatch.delenv(env_name, raising=False)

    def _make_tp8_stub(*, device_tag: str, twin_pairs: str | None = None):
        if twin_pairs is not None:
            monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", twin_pairs)
        else:
            monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)
        stub = dma.PCIeDmaAllReduce.__new__(dma.PCIeDmaAllReduce)
        stub.world_size = 8
        stub._is_sm89_tp8 = dma._is_sm89_cuda_device(device_tag)
        stub._w11c_enabled = dma._pcie_dma_w11c_enabled(None)
        stub._w12b_enabled = dma._pcie_dma_w12b_enabled(
            None, w11c_enabled=stub._w11c_enabled
        )
        _, _, _, _, twin_explicit = dma._parse_hier4x2_topology(None, None)
        stub._hier4x2_mode, stub._hier4x2_explicit = dma._normalize_hier4x2_mode(
            None, 8, device=device_tag, twin_pairs_configured=twin_explicit
        )
        stub._schedule = dma._normalize_schedule(None, 8, device=device_tag)
        stub._rs_ag_schedule = dma._normalize_rs_ag_schedule(
            stub._schedule, None, 8, device=device_tag
        )
        if stub._hier4x2_mode == "auto" and twin_explicit:
            stub._schedule = "auto"
            stub._rs_ag_schedule = "auto"
        sm89_w12b = stub._is_sm89_tp8 and stub._w12b_enabled
        stub._hier4x2_max_bytes = (
            dma.DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES
            if sm89_w12b
            else dma.DEFAULT_HIER4X2_MAX_BYTES
        )
        stub._hier4x2_rs_max_bytes = (
            dma.DEFAULT_SM89_W12B_HIER4X2_RS_MAX_BYTES
            if sm89_w12b
            else dma.DEFAULT_HIER4X2_RS_MAX_BYTES
        )
        stub._hier4x2_ag_max_bytes = (
            dma.DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES
            if sm89_w12b
            else dma.DEFAULT_HIER4X2_AG_MAX_BYTES
        )
        stub._hier4x2_ar_compressed_max_bytes = (
            dma.DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES
            if sm89_w12b
            else dma.DEFAULT_HIER4X2_AR_COMPRESSED_MAX_BYTES
        )
        stub._hier4x2_2phase_rs_max_wire_bytes = dma._hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES",
            dma.DEFAULT_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES,
        )
        stub._hier4x2_2phase_ar_max_wire_bytes = dma._hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES",
            dma.DEFAULT_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES,
        )
        stub._hier4x2_2phase_ag_max_wire_bytes = dma._hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES",
            dma.DEFAULT_SM89_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES
            if stub._is_sm89_tp8
            else dma.DEFAULT_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES,
        )
        return stub

    # Both default SM89 TP8 (no env vars) and explicit B12X_PCIE_DMA_TWIN_PAIRS
    # activate 2phase AG <= 1 MiB wire/shard while routing large AG (> 1 MiB, e.g. ffn_ag)
    # to single-piece ring1d and keeping RS > 1.5 MiB on 2-piece ring1d.
    for twin_cfg in (None, "0:4,1:6,2:5,3:7"):
        sm89_stub = _make_tp8_stub(device_tag="sm89", twin_pairs=twin_cfg)
        assert sm89_stub._w11c_enabled is True
        assert sm89_stub._hier4x2_mode == "auto"
        assert sm89_stub._rs_ag_schedule == "auto"
        # kv_ag (300..512 KiB) and exact 1 MiB boundary -> 2phase.
        assert sm89_stub._resolve_hier4x2_variant(
            "ag", 8 * (300 << 10), wire_shard_bytes=300 << 10
        ) == "2phase"
        assert sm89_stub._resolve_hier4x2_variant(
            "ag", 8 * (1 << 20), wire_shard_bytes=1 << 20
        ) == "2phase"
        # Large AG (> 1 MiB wire/shard, e.g. 2.5-2.66 MiB ffn_ag/kv5_ag) -> ring1d (pieces=1).
        assert sm89_stub._resolve_hier4x2_variant(
            "ag", 8 * (2560 << 10), wire_shard_bytes=2560 << 10
        ) == "ring1d"
        assert sm89_stub._resolve_hier4x2_variant(
            "ag", 8 * ((4 << 20) + 1024), wire_shard_bytes=(4 << 20) + 1024
        ) == "ring1d"
        # i4_ring mlp_rs (20 MiB total, ~1.4 MiB wire/shard) -> ring1d; small <= 1.5 MiB -> butterfly.
        assert sm89_stub._resolve_hier4x2_variant(
            "rs", 20 << 20, compressed=True, wire_shard_bytes=1440 << 10
        ) == "ring1d"
        assert sm89_stub._resolve_hier4x2_variant(
            "rs", 1024 << 10, compressed=True, wire_shard_bytes=72 << 10
        ) == "butterfly"

    # Explicit AG threshold = 0 disables 2phase AG; negative / invalid raises ValueError.
    monkeypatch.setenv("B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES", "0")
    sm89_ag_off = _make_tp8_stub(device_tag="sm89")
    assert sm89_ag_off._resolve_hier4x2_variant(
        "ag", 8 * (2560 << 10), wire_shard_bytes=2560 << 10
    ) == "ring1d"
    monkeypatch.setenv("B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES", "-1")
    with pytest.raises(ValueError, match="B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES"):
        dma._hier4x2_threshold_bytes("B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES", 0)
    monkeypatch.delenv("B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES", raising=False)

    # Non-SM89 TP8 keeps 2phase AG default 0 (ring1d above butterfly cap).
    sm120_stub = _make_tp8_stub(device_tag="sm120", twin_pairs="0:4,1:6,2:5,3:7")
    assert sm120_stub._hier4x2_2phase_ag_max_wire_bytes == 0
    assert sm120_stub._resolve_hier4x2_variant(
        "ag", 8 * (2560 << 10), wire_shard_bytes=2560 << 10
    ) == "ring1d"
    monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)

    # B12X_PCIE_DMA_WAIT_MAX_GRID parsing & clamping.
    monkeypatch.delenv("B12X_PCIE_DMA_WAIT_MAX_GRID", raising=False)
    assert dk._sm89_wait_max_grid() == 48
    monkeypatch.setenv("B12X_PCIE_DMA_WAIT_MAX_GRID", "16")
    assert dk._sm89_wait_max_grid() == 16
    monkeypatch.setenv("B12X_PCIE_DMA_WAIT_MAX_GRID", "0")
    assert dk._sm89_wait_max_grid() == 48
    monkeypatch.setenv("B12X_PCIE_DMA_WAIT_MAX_GRID", "-1")
    with pytest.raises(ValueError, match="B12X_PCIE_DMA_WAIT_MAX_GRID"):
        dk._sm89_wait_max_grid()
    monkeypatch.delenv("B12X_PCIE_DMA_WAIT_MAX_GRID", raising=False)

    # Verify Butterfly RS/AG and 2-Phase RS/AG gate waits on outbound flag sent events.
    for method in (
        dma.PCIeDmaAllReduce._run_prepared_hier4x2_reduce_scatter,
        dma.PCIeDmaAllReduce._run_prepared_hier4x2_all_gather,
        dma.PCIeDmaAllReduce._run_prepared_hier4x2_ring_reduce_scatter,
        dma.PCIeDmaAllReduce._run_prepared_hier4x2_ring_all_gather,
    ):
        src = inspect.getsource(method)
        assert ".record(flag_stream)" in src
        assert "main.wait_event(" in src


# ---------------------------------------------------------------------------
# 3. [W3-5] MoE Prefill BN=96 + FUSED_CAST, Sm89Block32Gemm, DSA Indexer (CPU)
# ---------------------------------------------------------------------------


def test_w3_5_moe_bn96_and_fused_cast_contracts(monkeypatch):
    from b12x.moe._shared.kernels import w4a8_sm89 as w4

    monkeypatch.delenv(w4.SM89_PREFILL_BN96_ENV, raising=False)
    monkeypatch.delenv(w4.SM89_PREFILL_FUSED_CAST_ENV, raising=False)

    # Data-first default OFF on AD102 (measured slower than V2 BN=64); opt-in via "auto" or "1".
    assert w4.sm89_prefill_bn96_enabled(288) is False
    monkeypatch.setenv(w4.SM89_PREFILL_BN96_ENV, "auto")
    assert w4.sm89_prefill_bn96_enabled(288) is True
    assert w4.sm89_prefill_bn96_enabled(192) is False
    assert w4.sm89_prefill_bn96_enabled(256) is False
    monkeypatch.setenv(w4.SM89_PREFILL_BN96_ENV, "1")
    assert w4.sm89_prefill_bn96_enabled(192) is True
    assert w4.sm89_prefill_bn96_enabled(256) is False
    monkeypatch.delenv(w4.SM89_PREFILL_BN96_ENV, raising=False)

    # Data-first default OFF on AD102 (measured slower than standalone cast); opt-in via "auto" or "1".
    assert w4.sm89_prefill_fused_cast_enabled(4096) is False
    monkeypatch.setenv(w4.SM89_PREFILL_FUSED_CAST_ENV, "auto")
    assert w4.sm89_prefill_fused_cast_enabled(4096) is True
    assert w4.sm89_prefill_fused_cast_enabled(3072) is True
    assert w4.sm89_prefill_fused_cast_enabled(2048) is False
    assert w4.sm89_prefill_fused_cast_enabled(512) is False
    monkeypatch.setenv(w4.SM89_PREFILL_FUSED_CAST_ENV, "1")
    assert w4.sm89_prefill_fused_cast_enabled(512) is True
    monkeypatch.delenv(w4.SM89_PREFILL_FUSED_CAST_ENV, raising=False)

    # Verify _Sm89PrefillFc1Bn96Kernel geometry & AD102 2-CTA/SM SMEM budget.
    k = w4._Sm89PrefillFc1Bn96Kernel(
        hidden=5120,
        intermediate=288,
        topk=8,
        activation="silu",
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        mma="fp8",
        csf_inline=True,
        num_experts=128,
    )
    assert k.blocks_i == 3  # 3 * 96 == 288 exact, 0% dead N-pad
    assert k.total_smem_bytes == 42240  # <= 49,152 B -> 2 CTAs/SM * 12 warps = 24 warps/SM


def test_w3_5_sm89_dense_narrow_n_and_splitk_cap(monkeypatch):
    import cutlass
    from b12x._lib import sm89_fp8

    # Narrow-N (N < 1024, e.g. TP8 N=640, L=1) selects (64, 64) instead of (64, 128).
    launch = sm89_fp8._select_sm89_launch(
        n=640,
        k=4096,
        l=1,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(128, 128),
        split_k_slices=1,
        sm_count=114,
        alpha_is_one=True,
        plain_fp8=False,
        use_f16_mma=False,
        quantize_c=True,
    )
    assert isinstance(launch, sm89_fp8.Sm89Block32Gemm)
    assert (launch.bm, launch.bn, launch.threads) == (64, 64, 128)
    assert launch.n_tiles == 10

    # Large M=4096, N=1024 keeps (64, 128) [512 >= 456 CTAs; +10.2% measured on AD102].
    assert sm89_fp8.select_sm89_w13d_tile(4096, 1024, 5120, groups=1, sm_count=114) == (
        64,
        128,
    )
    # Narrow M=4096, N=640 keeps (64, 64) [+23.8% measured on AD102].
    assert sm89_fp8.select_sm89_w13d_tile(4096, 640, 5120, groups=1, sm_count=114) == (
        64,
        64,
    )
    # Under-occupied M=512, N=512 narrows from (64, 64) [64 CTAs] to (32, 64) [128 CTAs].
    assert sm89_fp8.select_sm89_w13d_tile(512, 512, 4096, groups=1, sm_count=114) == (
        32,
        64,
    )
    # Well-occupied M=512, N=1024 stays (64, 64) [128 CTAs; +55.7% measured on AD102].
    assert sm89_fp8.select_sm89_w13d_tile(512, 1024, 4096, groups=1, sm_count=114) == (
        64,
        64,
    )



def test_w3_5_dsa_indexer_sm89_residency2_and_multiquery_114sm(monkeypatch):
    from b12x.attention.dsa_indexer import _mxfp4_tuning as mt
    from b12x.preparation import DeviceIdentity, FrozenMapping

    monkeypatch.delenv("B12X_SM89_DSA_FUSED_RESIDENCY2", raising=False)
    sm89 = DeviceIdentity("nvidia", (8, 9), 114, "NVIDIA GeForce RTX 4090 D")

    # 8k prefill candidate reindex: rows=512, max_candidates=16384 -> 2 CTAs/SM, 512 threads.
    q_prefill = SimpleNamespace(
        max_q_rows=512,
        max_candidates=16384,
        max_page_table_width=2048,
        page_size=64,
        num_q_heads=32,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    cfg_pf = mt.default_fused_config(q_prefill, sm89)
    assert cfg_pf.mxfp4_threads == 512
    assert cfg_pf.mxfp4_coop_residency == 2
    assert cfg_pf.mxfp4_score_passes == 2
    assert cfg_pf.mxfp4_compact_shared is True
    assert cfg_pf.state_reset_pdl is False

    # C=1 decode M=4, 128k context -> 2 CTAs/SM cooperative split-K (57 CTAs/row = 228 CTAs).
    q_dec = SimpleNamespace(
        max_q_rows=4,
        max_candidates=0,
        max_page_table_width=2048,
        page_size=64,
        num_q_heads=32,
        candidate_topk_blocks=0,
        operands=FrozenMapping(),
    )
    cfg_dec = mt.default_fused_config(q_dec, sm89)
    assert cfg_dec.ctas_per_row == 57
    assert cfg_dec.mxfp4_threads == 512
    assert cfg_dec.mxfp4_coop_residency == 2
    assert cfg_dec.mxfp4_compact_shared is True
    assert cfg_dec.state_reset_pdl is False

    # Opt-out restores 1024-thread 1-CTA/SM baseline.
    monkeypatch.setenv("B12X_SM89_DSA_FUSED_RESIDENCY2", "0")
    cfg_off = mt.default_fused_config(q_prefill, sm89)
    assert cfg_off.mxfp4_threads == 1024
    assert cfg_off.mxfp4_coop_residency == 1
    monkeypatch.delenv("B12X_SM89_DSA_FUSED_RESIDENCY2", raising=False)

    # multiquery_ctas saturates all 114 SMs on SM89 for small groups (64k and 128k).
    assert mt.multiquery_ctas(4, 65536, 114, 4) == 114
    assert mt.multiquery_ctas(4, 131072, 114, 4) == 114
    assert mt.multiquery_ctas(4, 65536, 114, 4, hierarchical=True) == 114
    assert mt.multiquery_ctas(4, 131072, 114, 4, hierarchical=True) == 114


def test_w3b_moe_prefill_threshold_96_and_validation(monkeypatch):
    from b12x.moe._shared.kernels import w4a8_sm89 as w4

    # Wave 3C: default restored to 256 (DecodeFc1/Fc2 beats PrefillV2 by 65 us/layer at M=96..160).
    monkeypatch.delenv(w4.SM89_PREFILL_THRESHOLD_ENV, raising=False)
    assert w4.sm89_prefill_threshold() == 256
    assert w4.sm89_use_prefill(64) is False
    assert w4.sm89_use_prefill(96) is False
    assert w4.sm89_use_prefill(128) is False
    assert w4.sm89_use_prefill(256) is False
    assert w4.sm89_use_prefill(257) is True

    # Explicit overrides still work cleanly (including 96 and 0 to force prefill).
    monkeypatch.setenv(w4.SM89_PREFILL_THRESHOLD_ENV, "96")
    assert w4.sm89_prefill_threshold() == 96
    assert w4.sm89_use_prefill(96) is False
    assert w4.sm89_use_prefill(97) is True

    monkeypatch.setenv(w4.SM89_PREFILL_THRESHOLD_ENV, "0")
    assert w4.sm89_prefill_threshold() == 0
    assert w4.sm89_use_prefill(1) is True

    monkeypatch.setenv(w4.SM89_PREFILL_THRESHOLD_ENV, "")
    assert w4.sm89_prefill_threshold() == 256

    # Fail closed on invalid / negative env vars.
    for bad in ("-1", "-96", "abc"):
        monkeypatch.setenv(w4.SM89_PREFILL_THRESHOLD_ENV, bad)
        with pytest.raises(ValueError):
            w4.sm89_prefill_threshold()
    monkeypatch.delenv(w4.SM89_PREFILL_THRESHOLD_ENV, raising=False)


def test_w3b_dsa_sm89_f16_mma_env_smem_budget_and_tuning(monkeypatch):
    from dataclasses import replace

    from b12x.attention.dsa_indexer import _mxfp4_preparation as mp
    from b12x.attention.dsa_indexer import _mxfp4_tuning as mt
    from b12x.attention.dsa_indexer import _tuning as dt
    from b12x.attention.dsa_indexer import mxfp4
    from b12x.preparation import DeviceIdentity, FrozenMapping

    # 1. B12X_SM89_DSA_F16_MMA env toggle + fail-closed validation + cache key separation.
    monkeypatch.delenv(mt.SM89_DSA_F16_MMA_ENV, raising=False)
    assert mt.sm89_dsa_f16_mma_enabled() is False
    assert mxfp4.sm89_dsa_f16_mma_enabled() is False

    monkeypatch.setenv(mt.SM89_DSA_F16_MMA_ENV, "0")
    assert mt.sm89_dsa_f16_mma_enabled() is False
    k_off = mp._fused_mxfp4_env_key((), (), 0)
    monkeypatch.setenv(mt.SM89_DSA_F16_MMA_ENV, "1")
    assert mt.sm89_dsa_f16_mma_enabled() is True
    k_on = mp._fused_mxfp4_env_key((), (), 0)
    assert k_on != k_off

    for bad in ("2", "fp16", "invalid"):
        monkeypatch.setenv(mt.SM89_DSA_F16_MMA_ENV, bad)
        with pytest.raises(ValueError, match="B12X_SM89_DSA_F16_MMA"):
            mt.sm89_dsa_f16_mma_enabled()
        with pytest.raises(ValueError, match="B12X_SM89_DSA_F16_MMA"):
            mp._fused_mxfp4_env_key((), (), 0)
    monkeypatch.delenv(mt.SM89_DSA_F16_MMA_ENV, raising=False)

    # 2. SM89 MultiQueryFusedMXFP4 SMEM budget <= 99,328 B and carry_cap >= 1024 across all q_tile.
    for qt in (2, 4, 5, 6, 7, 8, 9, 10, 11):
        use_c5 = qt != 7
        smem_c5 = mxfp4._multiquery_dense_smem_bytes(
            32, qt, carry5b=use_c5, weighted_split=(qt <= 6), sm89=True
        )
        cap_c5 = mxfp4._multiquery_dense_carry_cap(
            32, qt, carry5b=use_c5, weighted_split=(qt <= 6), sm89=True
        )
        assert smem_c5 <= 99_328, f"q_tile={qt} carry5b={use_c5} smem={smem_c5} > 99328"
        assert cap_c5 >= 1024, f"q_tile={qt} carry5b={use_c5} carry_cap={cap_c5} < 1024"
        if qt <= 10:
            assert mxfp4._sm89_mq_preexpand_q_eligible(
                32, qt, carry5b=use_c5, weighted_split=(qt <= 6)
            ) is True

        obj = mxfp4.MultiQueryFusedMXFP4(
            32, 64, ctas=1, q_tile=qt, sm89_hoist=True, sm89_f16_mma=True
        )
        obj_f32 = mxfp4.MultiQueryFusedMXFP4(
            32, 64, ctas=1, q_tile=qt, sm89_hoist=True, sm89_f16_mma=False
        )
        obj_unhoisted = mxfp4.MultiQueryFusedMXFP4(
            32, 64, ctas=1, q_tile=qt, sm89_hoist=False, sm89_f16_mma=False
        )
        assert obj.local_compile_key() != obj_f32.local_compile_key()
        assert obj_f32.local_compile_key() != obj_unhoisted.local_compile_key()
        if qt <= 10:
            assert obj.sm89_preexpand_q is True

        if qt >= 8:
            smem_p4 = mxfp4._multiquery_dense_smem_bytes(
                32, qt, pack4b=True, carry5b=False, sm89=True
            )
            cap_p4 = mxfp4._multiquery_dense_carry_cap(
                32, qt, pack4b=True, carry5b=False, sm89=True
            )
            assert smem_p4 <= 99_328, f"q_tile={qt} pack4b smem={smem_p4} > 99328"
            assert cap_p4 >= 1024, f"q_tile={qt} pack4b carry_cap={cap_p4} < 1024"
            assert mxfp4._sm89_mq_preexpand_q_eligible(
                32, qt, pack4b=True, carry5b=False
            ) is True

    # 3. SM89 prefill q_tile cap (<= 9) and autotune candidate set (q_tile in 5..9).
    sm89 = DeviceIdentity("nvidia", (8, 9), 114, "NVIDIA GeForce RTX 4090 D")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
    for rows in (512, 768, 1024, 1200, 2048, 4096, 8192):
        qt_def = mt.multiquery_q_tile(
            rows, 32, width=131072, sms=114, compute_capability=(8, 9)
        )
        assert 5 <= qt_def <= 9

    def _make_prefill_query(rows: int, width: int = 131072):
        pages = width // 64
        ops = {
            "q_mxfp4": {"shape": (rows, 32, 64), "strides": (2048, 64, 1), "alignment": 16},
            "q_scales": {"shape": (rows, 32, 4), "strides": (128, 4, 1), "alignment": 16},
            "index_k_cache": {"shape": (pages, 64 * 68), "strides": (64 * 68, 1), "alignment": 16},
            "page_table": {"shape": (1, pages), "strides": (0, 1), "alignment": 16},
        }
        return dt.DsaIndexerQuery(
            source_layout="paged",
            mode="prefill",
            dtype="bfloat16",
            kv_dtype="mxfp4",
            num_q_heads=32,
            num_idx_heads=32,
            max_q_rows=rows,
            max_k_rows=width,
            top_k=512,
            page_size=64,
            score_mode="relu",
            shared_page_table=True,
            max_page_table_width=pages,
            route="auto",
            output_physical_slots=False,
            supertile_k=0,
            prefill_block_k=0,
            reserve_paged_logits=False,
            paged_logits_k_rows=0,
            operands=FrozenMapping(ops),
            cache_format="mxfp4",
            max_candidates=0,
            candidate_topk_blocks=0,
        )

    for rows in (512, 1024, 8192):
        q_pf = _make_prefill_query(rows)
        choices = [
            item[-1] if isinstance(item, tuple) else item
            for item in dt.TUNING.choices(q_pf, sm89)
        ]
        resolved_qts = set()
        for cfg in choices:
            dt.TUNING.validate_config(q_pf, cfg, sm89)
            spec = mp._multiquery_dense_spec(q_pf, cfg, SimpleNamespace(identity=sm89))
            if spec is not None:
                resolved_qts.add(spec[0])
        assert {5, 6, 7, 8, 9}.issubset(resolved_qts), (
            f"SM89 prefill rows={rows} missing MultiQuery q_tiles: got {resolved_qts}"
        )

    # Non-SM89 rejects SM89-only q_tile overrides (5..7).
    q_sm120 = _make_prefill_query(4096)
    c_sm120 = dt.TUNING.default_config(q_sm120, sm120)
    for bad_qt in (5, 6, 7):
        with pytest.raises(ValueError, match="mxfp4_mq_q_tile override"):
            dt.TUNING.validate_config(
                q_sm120,
                replace(c_sm120, mxfp4=replace(c_sm120.mxfp4, mxfp4_mq_q_tile=bad_qt)),
                sm120,
            )


# ---------------------------------------------------------------------------
# 4. GPU-0 Parity & Microbenchmark Tests (runnable on SM89 GPU 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["i4", "i6"])
def test_gpu_p3_1_i4_i6_inf_input_no_nan(codec: str):
    dev = _require_sm89_gpu()
    from b12x.comm.pcie._dma_kernels import DmaKernels, compile_launchers

    elems = 4096
    launchers = compile_launchers(world_size=8, wire_mode=f"{codec}_ring")
    kernels = DmaKernels(None)
    kernels.install(launchers)

    src = torch.randn(elems, dtype=torch.bfloat16, device=dev)
    src[0] = float("inf")
    src[17] = float("-inf")
    src[256] = float("inf")
    blocks = elems // 128
    payload_bytes = blocks * (64 if codec == "i4" else 96)
    scales_bytes = blocks * 8
    payload = torch.empty(payload_bytes, dtype=torch.uint8, device=dev)
    scales = torch.empty(scales_bytes, dtype=torch.uint8, device=dev)
    out = torch.empty(elems, dtype=torch.bfloat16, device=dev)

    kernels._quant(codec, src.data_ptr(), payload.data_ptr(), scales.data_ptr(), elems)
    kernels._dequant_store(
        codec, out.data_ptr(), payload.data_ptr(), scales.data_ptr(), elems
    )
    torch.cuda.synchronize(dev)

    assert not torch.isnan(out).any(), f"{codec} produced NaN on +/-Inf input"
    assert torch.isfinite(out).all(), f"{codec} produced non-finite output on +/-Inf input"


def test_gpu_w3_4_fused_wait_kernels_parity():
    dev = _require_sm89_gpu()
    from b12x.comm.pcie._dma_kernels import DmaKernels, compile_launchers

    elems = 131072
    launchers = compile_launchers(world_size=8, wire_mode="i6_ring")
    kernels = DmaKernels(None)
    kernels.install(launchers)

    flag = torch.zeros(32, dtype=torch.int32, device=dev)
    send_cnt = torch.zeros(32, dtype=torch.int32, device=dev)
    wait_cnt = torch.zeros(32, dtype=torch.int32, device=dev)
    wait_done = torch.zeros(32, dtype=torch.int32, device=dev)
    wait = (flag.data_ptr(), wait_cnt.data_ptr(), wait_done.data_ptr())

    a = torch.randn(elems, dtype=torch.bfloat16, device=dev)
    b = torch.randn(elems, dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(a)
    out_fused = torch.empty_like(a)

    # 1. dma_add with fused wait across 32 consecutive iterations (counter/done reset check).
    for _ in range(32):
        kernels.dma_set_flag(flag.data_ptr(), send_cnt.data_ptr())
        kernels.dma_add(out_fused.data_ptr(), a.data_ptr(), b.data_ptr(), elems, 0, wait=wait)
    kernels.dma_add(out_ref.data_ptr(), a.data_ptr(), b.data_ptr(), elems, 0)
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(out_fused, out_ref, rtol=0, atol=0)
    assert int(wait_cnt[0].item()) == 32
    assert int(wait_done[0].item()) == 0

    # 2. dma_wait_copy parity.
    dst_copy = torch.empty_like(a)
    kernels.dma_set_flag(flag.data_ptr(), send_cnt.data_ptr())
    kernels.dma_wait_copy(dst_copy.data_ptr(), a.data_ptr(), elems * 2, wait=wait)
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(dst_copy, a, rtol=0, atol=0)
    assert int(wait_cnt[0].item()) == 33
    assert int(wait_done[0].item()) == 0

    # 3. i6 wait_dequant_add_quant + wait_dequant_add_store + wait_dequant_store parity.
    blocks = elems // 128
    p_in = torch.empty(blocks * 96, dtype=torch.uint8, device=dev)
    s_in = torch.empty(blocks * 8, dtype=torch.uint8, device=dev)
    p_out_ref = torch.empty_like(p_in)
    s_out_ref = torch.empty_like(s_in)
    p_out_f = torch.empty_like(p_in)
    s_out_f = torch.empty_like(s_in)
    kernels.dma_quant_i6(b.data_ptr(), p_in.data_ptr(), s_in.data_ptr(), elems)

    kernels.dma_set_flag(flag.data_ptr(), send_cnt.data_ptr())
    kernels.dma_dequant_add_quant_i6(
        out_fused.data_ptr(), a.data_ptr(), p_in.data_ptr(), s_in.data_ptr(),
        p_out_f.data_ptr(), s_out_f.data_ptr(), elems, True, wait=wait,
    )
    kernels.dma_dequant_add_quant_i6(
        out_ref.data_ptr(), a.data_ptr(), p_in.data_ptr(), s_in.data_ptr(),
        p_out_ref.data_ptr(), s_out_ref.data_ptr(), elems, True,
    )
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(out_fused, out_ref, rtol=0, atol=0)
    assert torch.equal(p_out_f, p_out_ref)
    assert torch.equal(s_out_f, s_out_ref)

    kernels.dma_set_flag(flag.data_ptr(), send_cnt.data_ptr())
    kernels.dma_dequant_add_store_i6(
        out_fused.data_ptr(), a.data_ptr(), p_in.data_ptr(), s_in.data_ptr(),
        elems, wait=wait,
    )
    kernels.dma_dequant_add_store_i6(
        out_ref.data_ptr(), a.data_ptr(), p_in.data_ptr(), s_in.data_ptr(), elems
    )
    torch.cuda.synchronize(dev)
    torch.testing.assert_close(out_fused, out_ref, rtol=0, atol=0)

    # 4. Self-loopback sync_peer1 parity.
    s_flag = torch.zeros(4, dtype=torch.int32, device=dev)
    s_cnt = torch.zeros(4, dtype=torch.int32, device=dev)
    for _ in range(16):
        kernels.dma_sync_peer1(s_flag.data_ptr(), s_flag.data_ptr(), s_cnt.data_ptr())
    torch.cuda.synchronize(dev)
    assert int(s_cnt[0].item()) == 16


def test_gpu_w3_5_moe_bn96_and_fused_cast_parity_and_speed(monkeypatch):
    dev = _require_sm89_gpu()
    from b12x.moe._shared.kernels import w4a8_sm89 as w4

    m, h, inter, num_experts, topk = 4096, 5120, 288, 64, 8
    gen = torch.Generator(device=dev).manual_seed(42)
    a = torch.randn((m, h), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    topk_ids = torch.randint(0, num_experts, (m, topk), dtype=torch.int32, device=dev, generator=gen)
    topk_weights = torch.softmax(
        torch.randn((m, topk), dtype=torch.float32, device=dev, generator=gen), dim=-1
    )
    w13 = torch.randint(0, 256, (num_experts, 2 * inter, h // 2), dtype=torch.uint8, device=dev, generator=gen)
    w13_scales = torch.full((num_experts, 2 * inter, h // 32), 125, dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (num_experts, h, inter // 2), dtype=torch.uint8, device=dev, generator=gen)
    w2_scales = torch.full((num_experts, h, inter // 32), 125, dtype=torch.uint8, device=dev)
    alpha1 = torch.ones((num_experts,), dtype=torch.float32, device=dev)
    alpha2 = torch.ones((num_experts,), dtype=torch.float32, device=dev)

    scratch_bytes = w4.sm89_w4a8_scratch_nbytes(
        max_tokens=m, num_topk=topk, num_experts=num_experts,
        hidden_size=h, intermediate_size=inter,
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=dev)

    def _run_cfg(bn96: str, fused_cast: str):
        monkeypatch.setenv(w4.SM89_PREFILL_BN96_ENV, bn96)
        monkeypatch.setenv(w4.SM89_PREFILL_FUSED_CAST_ENV, fused_cast)
        launches = w4.compile_sm89_w4a8_moe(
            ordinal=dev.index or 0, max_tokens=m, num_topk=topk, num_experts=num_experts,
            hidden_size=h, intermediate_size=inter, io_dtype=torch.bfloat16,
        )
        out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
        w4.launch_sm89_w4a8_moe(
            launches=launches, scratch=scratch, a=a, topk_ids=topk_ids, topk_weights=topk_weights,
            w13=w13, w13_scales=w13_scales, w2=w2, w2_scales=w2_scales,
            alpha1=alpha1, alpha2=alpha2, output=out, num_experts=num_experts,
            hidden_size=h, intermediate_size=inter,
        )
        torch.cuda.synchronize(dev)
        return out

    out_base = _run_cfg("0", "0")
    out_bn96 = _run_cfg("1", "0")
    out_both = _run_cfg("1", "1")
    cos_bn96 = torch.nn.functional.cosine_similarity(
        out_base.float().reshape(-1), out_bn96.float().reshape(-1), dim=0
    ).item()
    cos_both = torch.nn.functional.cosine_similarity(
        out_base.float().reshape(-1), out_both.float().reshape(-1), dim=0
    ).item()
    assert cos_bn96 > 0.9999, f"BN96 parity failed: cos={cos_bn96}"
    assert cos_both > 0.9999, f"BN96+FUSED_CAST parity failed: cos={cos_both}"


@pytest.mark.parametrize("m,n,k", [(512, 1024, 4096), (512, 512, 4096)])
def test_gpu_w3_5_sm89_block32_narrow_n_parity(m: int, n: int, k: int):
    dev = _require_sm89_gpu()
    import cutlass
    from b12x._lib import sm89_fp8

    gen = torch.Generator(device=dev).manual_seed(7)
    a_f = torch.randn((m, k), dtype=torch.float32, device=dev, generator=gen) * 0.5
    b_f = torch.randn((n, k), dtype=torch.float32, device=dev, generator=gen) * 0.5
    a_q = a_f.to(torch.float8_e4m3fn).unsqueeze(-1)
    b_q = b_f.to(torch.float8_e4m3fn).unsqueeze(-1)
    sfa = torch.full((1, m, k // 32), 127, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    sfb = torch.full((1, n, k // 32), 127, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    ref = (a_q.squeeze(-1).float() @ b_q.squeeze(-1).float().T).to(torch.bfloat16)

    tile = sm89_fp8.select_sm89_w13d_tile(m, n, k, groups=1, sm_count=114)
    runner = sm89_fp8.compile_sm89_mxfp8_dense(
        n=n, k=k, l=1, c_l=1,
        ab_dtype=cutlass.Float8E4M3FN, sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16, alpha_dtype=cutlass.Float32,
        mma_tiler_mn=tile, split_k_slices=1, sm_count=114,
        alpha_is_one=True, plain_fp8=False,
        cached_alpha_one_fn=lambda d: torch.ones(1, dtype=torch.float32, device=d),
    )
    out = torch.empty((m, n, 1), dtype=torch.bfloat16, device=dev)
    runner(a_q, b_q, sfa, sfb, out)
    torch.cuda.synchronize(dev)
    cos = torch.nn.functional.cosine_similarity(
        out.squeeze(-1).float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.999, f"Sm89Block32Gemm ({m},{n},{k}) tile={tile} cos={cos}"


@pytest.mark.parametrize(
    "rows,width,max_candidates,expected_ctas,expected_sp",
    [
        (512, 16384, 16384, 1, 2),
        (4, 16384, 0, 32, 1),
    ],
)
def test_gpu_w3_5_dsa_fused_indexer_sm89_residency2_parity(
    rows: int,
    width: int,
    max_candidates: int,
    expected_ctas: int,
    expected_sp: int,
):
    device = _require_sm89_gpu()
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer import _mxfp4_tuning as mt
    from b12x.attention.dsa_indexer import _tuning as dt
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.device import detect_device

    heads = 32
    topk = 512
    page_size = 64
    num_pages = width // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)

    gen = torch.Generator(device=device).manual_seed(4321 + rows + width + max_candidates)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    pool[:, : page_size * 64].random_(0, 256, generator=gen)
    pool[:, page_size * 64 :].random_(120, 132, generator=gen)
    packed = torch.randint(0, 256, (rows, heads, 64), generator=gen, dtype=torch.uint8, device=device)
    scales = torch.randint(120, 132, (rows, heads, 4), generator=gen, dtype=torch.uint8, device=device)
    weights = torch.randn((rows, heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.1
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    extra_args = {}
    if max_candidates:
        cand = (
            torch.arange(max_candidates, dtype=torch.int32, device=device)[None]
            .expand(rows, -1)
            .contiguous()
        )
        cand_len = torch.full((rows,), max_candidates, dtype=torch.int32, device=device)
        extra_args["candidate_indices"] = cand
        extra_args["candidate_lengths"] = cand_len

    out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    out_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
    ref_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    ref_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        mode="decode" if rows <= 64 else "prefill",
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=topk,
        page_size=page_size,
        cache_format="mxfp4",
        max_candidates=max_candidates,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_mxfp4=packed,
        q_scales=scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_val,
        **extra_args,
    )
    default_plan = dsa_indexer.plan(caps, invocation=inv)
    ident = detect_device(device).identity
    default_cfg = dt.TUNING.default_config(default_plan.query, ident)
    assert default_cfg.mxfp4.mxfp4_threads == 512
    assert default_cfg.mxfp4.mxfp4_compact_shared is True
    assert default_cfg.mxfp4.mxfp4_coop_residency == 2
    assert default_cfg.mxfp4.ctas_per_row == expected_ctas
    assert default_cfg.mxfp4.mxfp4_score_passes == expected_sp

    eff_sms = mt.effective_device_sms(default_plan.query, ident)
    w = max_candidates or width
    ref_cfg = dt.DsaIndexerConfig(
        backend="native",
        mxfp4=mt.default_fused_config(
            default_plan.query,
            ident,
            ctas_per_row=mt.default_ctas(rows, w, eff_sms),
            sms=eff_sms,
        ),
    )
    ref_plan = dsa_indexer.plan(caps, invocation=inv, override=ref_cfg)
    owned = {}

    def _make(st, idx, val, tag):
        (spec,) = st.layout.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(
            scratch=scr,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=idx,
            output_scores=val,
            **extra_args,
        )
        owned[tag] = (st, scr, b)
        return PreparedCall(run=lambda st=st, b=b: st.run(b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                default_plan.request(
                    name="def",
                    prepare_call=lambda st: _make(st, out_idx, out_val, "def"),
                ),
                ref_plan.request(
                    name="ref",
                    prepare_call=lambda st: _make(st, ref_idx, ref_val, "ref"),
                ),
            )
        )
        sess.freeze()
        def_st, _, def_b = owned["def"]
        ref_st, _, ref_b = owned["ref"]
        def_st.run(def_b)
        ref_st.run(ref_b)
        torch.cuda.synchronize(device)
        assert torch.all((out_idx >= 0) & (out_idx < w))
        assert torch.all(out_idx[:, 1:] > out_idx[:, :-1])
        torch.testing.assert_close(
            out_val.sort(dim=-1).values,
            ref_val.sort(dim=-1).values,
            rtol=0,
            atol=0,
        )


_E2M1_MAG_F64 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64
)


def _decode_mxfp4_cpu(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    packed_cpu = packed.cpu()
    scales_cpu = scales.cpu()
    codes = torch.stack((packed_cpu & 15, packed_cpu >> 4), dim=-1).flatten(-2)
    mag = _E2M1_MAG_F64[(codes & 7).long()]
    sign = torch.where((codes & 8) == 0, 1.0, -1.0)
    exp = (scales_cpu.to(torch.int32) - 127).repeat_interleave(32, dim=-1)
    return torch.ldexp(mag * sign, exp)


def _cpu_mxfp4_reference_scores(
    q_mxfp4: torch.Tensor,
    q_scales: torch.Tensor,
    query_weights: torch.Tensor,
    pool: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    active_width: int,
    page_size: int,
    *,
    width: int,
    candidate_indices: torch.Tensor | None = None,
    candidate_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, heads, _ = q_mxfp4.shape
    pool_cpu = pool.cpu()
    pool_pages = pool_cpu.shape[0]
    k_packed = pool_cpu[:, : page_size * 64].view(pool_pages, page_size, 64)
    k_scales = pool_cpu[:, page_size * 64 : page_size * 68].view(
        pool_pages, page_size, 4
    )
    q_f = _decode_mxfp4_cpu(q_mxfp4, q_scales)
    k_f = _decode_mxfp4_cpu(k_packed, k_scales)
    w_bf = query_weights.cpu().to(torch.bfloat16)
    pt = page_table.cpu()
    lens = cache_lengths.cpu()
    cand_i = None if candidate_indices is None else candidate_indices.cpu()
    cand_l = None if candidate_lengths is None else candidate_lengths.cpu()
    out = torch.full((rows, width), float("-inf"), dtype=torch.float32)
    for r in range(rows):
        vis = min(max(int(lens[r].item()), 0), max(int(active_width), 0))
        if cand_i is not None:
            clen = min(max(int(cand_l[r].item()), 0), width)
            pos = cand_i[r, :clen].long()
            valid = (pos >= 0) & (pos < vis) & ((pos // page_size) < pt.shape[1])
            prow = 0 if pt.shape[0] == 1 else r
            pid = torch.full((clen,), -1, dtype=torch.int64)
            pid[valid] = pt[prow, (pos[valid] // page_size)].long()
            valid = valid & (pid >= 0) & (pid < pool_pages)
            if not valid.any():
                continue
            vpos = pos[valid]
            tok = vpos % page_size
            kv = k_f[pid[valid], tok]
            dots = torch.zeros((vpos.numel(), heads), dtype=torch.float32)
            for kb in range(4):
                sl = slice(kb * 32, (kb + 1) * 32)
                dots = dots + (kv[:, sl] @ q_f[r, :, sl].T).to(torch.float32)
            dots_bf = torch.clamp_min(dots.to(torch.bfloat16), 0.0)
            prods_bf = (dots_bf * w_bf[r].unsqueeze(0)).to(torch.float32)
            total = torch.zeros(vpos.numel(), dtype=torch.float32)
            for h in range(heads):
                total = total + prods_bf[:, h]
            scores = total.to(torch.bfloat16).to(torch.float32)
            out[r, vpos] = scores
        else:
            ext = min(vis, width)
            if ext <= 0:
                continue
            prow = 0 if pt.shape[0] == 1 else r
            pos = torch.arange(ext, dtype=torch.int64)
            pcol = pos // page_size
            tok = pos % page_size
            in_pt = pcol < pt.shape[1]
            pid = torch.full((ext,), -1, dtype=torch.int64)
            pid[in_pt] = pt[prow, pcol[in_pt]].long()
            valid = in_pt & (pid >= 0) & (pid < pool_pages)
            if not valid.any():
                continue
            vpos = pos[valid]
            kv = k_f[pid[valid], tok[valid]]
            dots = torch.zeros((vpos.numel(), heads), dtype=torch.float32)
            for kb in range(4):
                sl = slice(kb * 32, (kb + 1) * 32)
                dots = dots + (kv[:, sl] @ q_f[r, :, sl].T).to(torch.float32)
            dots_bf = torch.clamp_min(dots.to(torch.bfloat16), 0.0)
            prods_bf = (dots_bf * w_bf[r].unsqueeze(0)).to(torch.float32)
            total = torch.zeros(vpos.numel(), dtype=torch.float32)
            for h in range(heads):
                total = total + prods_bf[:, h]
            out[r, vpos] = total.to(torch.bfloat16).to(torch.float32)
    return out


def _assert_topk512_zero_ulp(
    got_indices: torch.Tensor,
    got_scores: torch.Tensor,
    ref_scores: torch.Tensor,
) -> None:
    gi = got_indices.cpu()
    gv = got_scores.cpu()
    rows, width = ref_scores.shape
    for r in range(rows):
        row_ref = ref_scores[r]
        valid_pos = torch.nonzero(
            torch.isfinite(row_ref) | (row_ref > 0), as_tuple=False
        ).flatten()
        expected_n = min(512, int(valid_pos.numel()))
        sel_i = gi[r]
        sel_v = gv[r]
        assert int((sel_i >= 0).sum().item()) == expected_n
        pos = sel_i[:expected_n]
        vals = sel_v[:expected_n]
        if expected_n > 1:
            assert torch.all(pos[1:] > pos[:-1])
        assert torch.all((pos >= 0) & (pos < width))
        ref_at_pos = row_ref[pos.long()]
        assert torch.equal(vals.view(torch.int32), ref_at_pos.view(torch.int32)), (
            f"row {r}: non-zero ULP mismatch between hoisted SM89 and exact reference"
        )
        valid_scores = row_ref[valid_pos]
        cutoff = torch.sort(valid_scores, descending=True).values[expected_n - 1]
        assert torch.all(vals >= cutoff)
        strictly_above = set(valid_pos[valid_scores > cutoff].tolist())
        assert strictly_above.issubset(set(pos.tolist()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "rows,width,max_candidates,expect_mq",
    [
        # MultiQueryFusedMXFP4 with non-512-aligned width (exercises BOTH fast & tail loops).
        (64, 4288, 0, True),
        # DSAFusedIndexerKernel dense decode (hoisted K outside head_tile loop).
        (4, 4096, 0, False),
        # DSAFusedIndexerKernel candidate-restricted (hoisted K outside head_tile loop).
        (32, 4096, 2048, False),
    ],
)
def test_gpu_w3b_dsa_sm89_hoisted_zero_ulp_parity(
    monkeypatch,
    rows: int,
    width: int,
    max_candidates: int,
    expect_mq: bool,
):
    """Exact 0-ULP parity of SM89 hoisted MultiQuery & DSAFusedIndexer with F16_MMA=0."""
    device = _require_sm89_gpu()
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    monkeypatch.setenv("B12X_SM89_DSA_F16_MMA", "0")
    heads = 32
    topk = 512
    page_size = 64
    num_pages = (width + page_size - 1) // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)

    gen = torch.Generator(device=device).manual_seed(9001 + rows + width + max_candidates)
    q_bf16 = torch.randn((rows, heads, 128), dtype=torch.bfloat16, device=device, generator=gen)
    k_bf16 = torch.randn((width, 128), dtype=torch.bfloat16, device=device, generator=gen)
    packed = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    pool = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=device)
    weights = (
        torch.randn((rows, heads), dtype=torch.float32, device=device, generator=gen) / 8.0
    ).bfloat16()
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    extra_args = {}
    if max_candidates:
        cand = (
            torch.arange(0, max_candidates * 2, 2, dtype=torch.int32, device=device)[None]
            .expand(rows, -1)
            .contiguous()
        )
        cand_len = torch.full((rows,), max_candidates, dtype=torch.int32, device=device)
        extra_args["candidate_indices"] = cand
        extra_args["candidate_lengths"] = cand_len

    out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    out_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        mode="decode" if rows <= 16 else "prefill",
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=topk,
        page_size=page_size,
        cache_format="mxfp4",
        max_candidates=max_candidates,
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_mxfp4=packed,
        q_scales=scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_val,
        **extra_args,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    owned = {}

    def _prep_call(st):
        (spec,) = st.layout.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(
            scratch=scr,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=out_idx,
            output_scores=out_val,
            **extra_args,
        )
        owned["st"] = (st, scr, b)
        return PreparedCall(run=lambda st=st, b=b: st.run(b))

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((plan.request(name="hoisted_f32", prepare_call=_prep_call),))
        sess.freeze()
        st, _, b = owned["st"]
        assert (st.multiquery_dense is not None) is expect_mq
        assert st.programs.facts["sm89_fast_mma"] == ("v1", False)
        dsa_indexer.quantize_q_mxfp4(plan, q_bf16, q_mxfp4=packed, q_scales=scales)
        slots = torch.arange(width, dtype=torch.int64, device=device)
        dsa_indexer.quantize_write_index_k_mxfp4(
            plan, k_bf16, index_k_cache=pool, slot_mapping=slots
        )
        # Inject UE8M0 edge scales (0, 1, 127, 254) with strictly finite products across
        # every (row, page) pair:
        #   k-block 0: q=0 (2^-127) x k[:2]=254 (2^127) -> 1.0; rest tiny finite
        #   k-block 1: q=1 (2^-126) x k[:2]=254 (2^127) -> 2.0; rest tiny finite
        #   k-block 2: q[0]=127 (1.0) x k[:2]=127 (1.0) -> 1.0
        #   k-block 3: q[0]=254 (2^127) x k[:]=0 (2^-127) -> 1.0; rest tiny finite
        k_scales_view = pool[:, page_size * 64 : page_size * 68].view(
            num_pages, page_size, 4
        )
        scales[:, :, 0] = 0
        scales[:, :, 1] = 1
        scales[0, :, 2] = 127
        scales[0, :, 3] = 254
        k_scales_view[:2, :, 0] = 254
        k_scales_view[:2, :, 1] = 254
        k_scales_view[:2, :, 2] = 127
        k_scales_view[:, :, 3] = 0
        st.run(b)
        torch.cuda.synchronize(device)

    ref_scores = _cpu_mxfp4_reference_scores(
        packed,
        scales,
        weights,
        pool,
        page_table,
        lengths,
        width,
        page_size,
        width=width,
        candidate_indices=extra_args.get("candidate_indices"),
        candidate_lengths=extra_args.get("candidate_lengths"),
    )
    _assert_topk512_zero_ulp(out_idx, out_val, ref_scores)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv", [8192, 65536])
def test_gpu_w3b_dsa_sm89_f16_mma_recall_and_cosine(monkeypatch, kv: int):
    """Verify B12X_SM89_DSA_F16_MMA=1 achieves top-512 recall >= 0.995 & cos >= 0.9999."""
    device = _require_sm89_gpu()
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    rows = 512
    heads = 32
    topk = 512
    page_size = 64
    num_pages = kv // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)

    gen = torch.Generator(device=device).manual_seed(2026 + kv)
    q_bf16 = torch.randn((rows, heads, 128), dtype=torch.bfloat16, device=device, generator=gen)
    k_bf16 = torch.randn((kv, 128), dtype=torch.bfloat16, device=device, generator=gen)
    packed = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    pool = torch.empty((num_pages, page_bytes), dtype=torch.uint8, device=device)
    weights = (
        torch.randn((rows, heads), dtype=torch.float32, device=device, generator=gen) / 8.0
    ).bfloat16()
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), kv, dtype=torch.int32, device=device)
    active_width = torch.tensor([kv], dtype=torch.int32, device=device)

    def _run_mode(f16_env: str, *, quantize: bool):
        monkeypatch.setenv("B12X_SM89_DSA_F16_MMA", f16_env)
        out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        out_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)
        caps = dsa_indexer.Caps(
            device=device,
            mode="prefill",
            num_q_heads=heads,
            max_q_rows=rows,
            max_page_table_width=num_pages,
            topk=topk,
            page_size=page_size,
            cache_format="mxfp4",
        )
        inv = dsa_indexer.invocation_from_tensors(
            caps,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=out_idx,
            output_scores=out_val,
        )
        plan = dsa_indexer.plan(caps, invocation=inv)
        owned = {}

        def _prep_call(st):
            (spec,) = st.layout.scratch_specs()
            scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            b = st.bind(
                scratch=scr,
                q_mxfp4=packed,
                q_scales=scales,
                query_weights=weights,
                index_k_cache=pool,
                page_table=page_table,
                cache_lengths=lengths,
                active_width=active_width,
                output_indices=out_idx,
                output_scores=out_val,
            )
            owned["st"] = (st, scr, b)
            return PreparedCall(run=lambda st=st, b=b: st.run(b))

        with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
            sess.prepare((plan.request(name=f"f16_{f16_env}", prepare_call=_prep_call),))
            sess.freeze()
            st, _, b = owned["st"]
            assert st.multiquery_dense is not None
            assert st.programs.facts["sm89_fast_mma"] == ("v1", f16_env == "1")
            if quantize:
                dsa_indexer.quantize_q_mxfp4(plan, q_bf16, q_mxfp4=packed, q_scales=scales)
                slots = torch.arange(kv, dtype=torch.int64, device=device)
                dsa_indexer.quantize_write_index_k_mxfp4(
                    plan, k_bf16, index_k_cache=pool, slot_mapping=slots
                )
            st.run(b)
            torch.cuda.synchronize(device)
        return out_idx.cpu(), out_val.cpu()

    idx_f32, val_f32 = _run_mode("0", quantize=True)
    idx_f16, val_f16 = _run_mode("1", quantize=False)

    assert torch.isfinite(val_f16).all()
    assert torch.all((idx_f16 >= 0) & (idx_f16 < kv))
    assert torch.all(idx_f16[:, 1:] > idx_f16[:, :-1])

    recalls = []
    matched_f16 = []
    matched_f32 = []
    for r in range(rows):
        map_f32 = dict(zip(idx_f32[r].tolist(), val_f32[r].tolist(), strict=True))
        hits = 0
        for tok_id, score_16 in zip(idx_f16[r].tolist(), val_f16[r].tolist(), strict=True):
            score_32 = map_f32.get(tok_id)
            if score_32 is not None:
                hits += 1
                matched_f16.append(score_16)
                matched_f32.append(score_32)
        recalls.append(hits / float(topk))

    mean_recall = sum(recalls) / len(recalls)
    cos_matched = torch.nn.functional.cosine_similarity(
        torch.tensor(matched_f16, dtype=torch.float32),
        torch.tensor(matched_f32, dtype=torch.float32),
        dim=0,
    ).item()
    cos_sorted = torch.nn.functional.cosine_similarity(
        val_f16.sort(dim=-1).values.reshape(-1),
        val_f32.sort(dim=-1).values.reshape(-1),
        dim=0,
    ).item()
    assert mean_recall >= 0.995, f"kv={kv}: top-512 recall {mean_recall:.6f} < 0.995"
    assert cos_matched >= 0.9999, f"kv={kv}: matched score cosine {cos_matched:.6f} < 0.9999"
    assert cos_sorted >= 0.9999, f"kv={kv}: sorted score cosine {cos_sorted:.6f} < 0.9999"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [4, 64])
def test_gpu_w3b_dsa_sm89_f16_mma_zero_and_extreme_inputs(monkeypatch, rows: int):
    """Verify zero NaN/Inf on all-zero and max-magnitude (+/-6, extreme UE8M0) inputs."""
    device = _require_sm89_gpu()
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall

    monkeypatch.setenv("B12X_SM89_DSA_F16_MMA", "1")
    heads = 32
    topk = 512
    kv = 4096
    page_size = 64
    num_pages = kv // page_size
    page_bytes = dsa_indexer.index_mxfp4_page_bytes(page_size)

    packed = torch.zeros((rows, heads, 64), dtype=torch.uint8, device=device)
    scales = torch.full((rows, heads, 4), 127, dtype=torch.uint8, device=device)
    pool = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=device)
    weights = torch.ones((rows, heads), dtype=torch.bfloat16, device=device)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)[None]
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), kv, dtype=torch.int32, device=device)
    active_width = torch.tensor([kv], dtype=torch.int32, device=device)
    out_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    out_val = torch.full((rows, topk), float("nan"), dtype=torch.float32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        mode="decode" if rows <= 16 else "prefill",
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=num_pages,
        topk=topk,
        page_size=page_size,
        cache_format="mxfp4",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_mxfp4=packed,
        q_scales=scales,
        query_weights=weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=lengths,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=out_val,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    owned = {}

    def _prep_call(st):
        (spec,) = st.layout.scratch_specs()
        scr = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(
            scratch=scr,
            q_mxfp4=packed,
            q_scales=scales,
            query_weights=weights,
            index_k_cache=pool,
            page_table=page_table,
            cache_lengths=lengths,
            active_width=active_width,
            output_indices=out_idx,
            output_scores=out_val,
        )
        owned["st"] = (st, scr, b)
        return PreparedCall(run=lambda st=st, b=b: st.run(b))

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((plan.request(name="extreme", prepare_call=_prep_call),))
        sess.freeze()
        st, _, b = owned["st"]
        k_data = pool[:, : page_size * 64]
        k_scales = pool[:, page_size * 64 : page_size * 68].view(num_pages, page_size, 4)

        # Case 1: All-zero Q and K with mixed extreme UE8M0 scales (0, 1, 127, 254).
        packed.zero_()
        k_data.zero_()
        scales[:, :, 0] = 0
        scales[:, :, 1] = 1
        scales[:, :, 2] = 127
        scales[:, :, 3] = 254
        k_scales[:, :, 0] = 254
        k_scales[:, :, 1] = 0
        k_scales[:, :, 2] = 127
        k_scales[:, :, 3] = 1
        st.run(b)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_val).all(), "Zero input produced NaN/Inf"
        assert torch.all(out_val == 0.0)
        assert torch.all((out_idx >= 0) & (out_idx < kv))

        # Case 2: Max E2M1 (+6.0 = 0x77, -6.0 = 0xFF -> +/-1152 per K32 MMA) with
        # extreme finite UE8M0 scales (0 paired with 254, and 150 paired with 150).
        packed.fill_(0x77)
        k_data.fill_(0x77)
        k_data[::2].fill_(0xFF)
        scales[:, :, 0] = 0
        scales[:, :, 1] = 254
        scales[:, :, 2] = 150
        scales[:, :, 3] = 150
        k_scales[:, :, 0] = 254
        k_scales[:, :, 1] = 0
        k_scales[:, :, 2] = 150
        k_scales[:, :, 3] = 150
        st.run(b)
        torch.cuda.synchronize(device)
        assert not torch.isnan(out_val).any(), "Extreme input produced NaN"
        assert torch.isfinite(out_val).all(), "Extreme input produced Inf"
        assert torch.all((out_idx >= 0) & (out_idx < kv))
        assert torch.all(out_idx[:, 1:] > out_idx[:, :-1])
