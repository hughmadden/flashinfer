# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM89 safety tests for Wave 2B Slices B & C ports."""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie._allreduce_policy import (
    TP8_HIER4X2_MAX_BYTES,
    tp8_bf16_transport,
    tp8_dma_hier4x2_mode,
    validate_oneshot_policy,
)
from b12x.comm.pcie import _collective_tuning as collective
from b12x.comm.pcie import _oneshot_cute as oneshot_cute
from b12x.comm.pcie import _ring_gather_cute as ring_gather
from b12x.comm.pcie import pcie_dma as dma
from b12x.comm.pcie import pcie_oneshot as oneshot
from b12x.preparation import DeviceIdentity, FrozenMapping


_SM89_DEVICE = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=114,
    product_name="NVIDIA GeForce RTX 4090 D",
)
_SM120_DEVICE = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000",
)


def test_tp8_bf16_transport_and_dma_hier4x2_defaults(monkeypatch):
    monkeypatch.delenv("B12X_PCIE_TP8_TRANSPORT", raising=False)
    monkeypatch.delenv("B12X_PCIE_DMA_HIER4X2", raising=False)
    monkeypatch.delenv("B12X_PCIE_DMA_FUSED_WAIT", raising=False)

    assert TP8_HIER4X2_MAX_BYTES == 640 * 1024
    # <= 640 KiB with payload storage -> hier4x2_sentinel_rsag; > 640 KiB -> dma (when DMA available).
    assert tp8_bf16_transport(10240, payload_ready=True, dma_available=True) == "hier4x2_sentinel_rsag"
    assert tp8_bf16_transport(TP8_HIER4X2_MAX_BYTES, payload_ready=True, dma_available=True) == "hier4x2_sentinel_rsag"
    assert tp8_bf16_transport(TP8_HIER4X2_MAX_BYTES + 16, payload_ready=True, dma_available=True) == "dma"
    # Without payload storage, <= 640 KiB falls back to pull and > 640 KiB still uses dma.
    assert tp8_bf16_transport(10240, payload_ready=False, dma_available=True) == "pull"
    assert tp8_bf16_transport(TP8_HIER4X2_MAX_BYTES + 16, payload_ready=False, dma_available=True) == "dma"

    # Explicit pull opt-out overrides non-DMA transports.
    monkeypatch.setenv("B12X_PCIE_TP8_TRANSPORT", "pull")
    assert tp8_bf16_transport(10240, payload_ready=True, dma_available=False) == "pull"
    assert tp8_bf16_transport(TP8_HIER4X2_MAX_BYTES + 1024, payload_ready=True, dma_available=False) == "pull"
    monkeypatch.delenv("B12X_PCIE_TP8_TRANSPORT", raising=False)

    # DMA Hier4x2 mode defaults to "auto" and DMA FUSED_WAIT defaults to False (incl. SM89 TP8).
    assert tp8_dma_hier4x2_mode() == "auto"
    assert dma._pcie_dma_fused_wait_enabled() is False
    monkeypatch.setattr(dma, "_is_sm89_cuda_device", lambda d: d == "sm89")
    assert dma._pcie_dma_fused_wait_enabled(device="sm89", world_size=8) is False
    assert dma.DEFAULT_SM89_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES == 1 << 20
    assert dma.SM89_TP8_DEFAULT_RING_ORDER == (0, 1, 2, 3, 5, 7, 6, 4)

    # i6_ring (default production codec) and i4_ring (opt-in overdrive) wire codecs.
    assert dma._normalize_fp8_mode("i6_ring") == "i6_ring"
    assert dma._normalize_fp8_mode("i4_ring") == "i4_ring"
    assert dma._normalize_fp8_mode("bf16") == ""
    assert dma._normalize_fp8_mode("lossless") == ""
    assert dma._wire_codec_for_mode("i6_ring") == "i6"
    assert dma._wire_codec_for_mode("i4_ring") == "i4"
    # 128-element block wire footprint: i6 = 96B payload + 8B scales = 104B; i4 = 64B + 8B = 72B.
    assert dma._compressed_wire_bytes(128, "i6") == 104
    assert dma._compressed_wire_bytes(128, "i4") == 72


def test_validate_oneshot_policy_and_ring_gather_w13b_resolvers(monkeypatch):
    # validate_oneshot_policy must accept hier4x2_sentinel_rsag on TP8 BF16.
    valid_q = SimpleNamespace(
        world_size=8,
        call=dict(
            transport="hier4x2_sentinel_rsag",
            eager_transport="pull",
            dtype="bfloat16",
            stage_input=True,
            has_live_rows=False,
        ),
        setup={},
    )
    validate_oneshot_policy(valid_q)
    # Trimmed (has_live_rows=True) is still rejected for hier4x2_sentinel_rsag.
    trimmed_q = SimpleNamespace(
        world_size=8,
        call={**valid_q.call, "has_live_rows": True},
        setup={},
    )
    with pytest.raises(ValueError, match="hier4x2_sentinel_rsag"):
        validate_oneshot_policy(trimmed_q)

    # Wave 3: SM89 W11B defaults to INT7 at >= 64 KiB (4096 packs) with explicit 0 opt-out.
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)
    monkeypatch.delenv("B12X_PCIE_ONESHOT_HIER4X2_QUANT", raising=False)
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 4096
    monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", "0")
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 0
    monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", "1")
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 1
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)

    # 4-band bidirectional RingGather resolvers activate on SM89 TP8.
    monkeypatch.delenv("B12X_RING_GATHER_W11C", raising=False)
    monkeypatch.delenv("B12X_RING_GATHER_W13B", raising=False)
    monkeypatch.delenv("B12X_PCIE_DMA_HIER4X2", raising=False)
    monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)
    monkeypatch.delenv("B12X_PCIE_DMA_SOCKET_RINGS", raising=False)
    monkeypatch.delenv("B12X_RING_GATHER_HIER4X2_MAX_SHARD_BYTES", raising=False)
    monkeypatch.delenv("B12X_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES", raising=False)
    w11c_mode, _ = ring_gather._resolve_ring_gather_w11c_config()
    w13b_mode, w13b_thresh = ring_gather._resolve_ring_gather_w13b_config(
        w11c_mode=w11c_mode
    )
    hier_enabled, s0, s1, twin_map = ring_gather._resolve_hier4x2_ring_config()
    assert w11c_mode in ("auto", "bidir_ring", "hier4x2")
    assert w13b_mode == "auto"
    assert isinstance(w13b_thresh, int)
    assert hier_enabled is True
    assert set(s0) | set(s1) == set(range(8))
    assert len(twin_map) == 8


def test_collective_tuning_enables_dcp_ring_and_small_blocks_on_sm89():
    from b12x.comm.pcie._tuning import PcieQuery

    dcp_base = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=8,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                dtype="torch.bfloat16",
                shape=(64, 512),
                threads=256,
                block_limit=1,
                gather_transport="barrier",
                word_aligned=True,
                disjoint_output=True,
            )
        ),
        setup=FrozenMapping(
            dict(
                threads_override=0,
                blocks_override=0,
                exchange_chunks=1,
            )
        ),
    )
    ring_alt = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=8,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                dtype="torch.bfloat16",
                shape=(64, 512),
                threads=128,
                block_limit=8,
                gather_transport="selected_ring",
                submode="barrier",
                active_blocks=8,
                word_aligned=True,
                disjoint_output=True,
            )
        ),
        setup=FrozenMapping(
            dict(
                threads_override=0,
                blocks_override=0,
                exchange_chunks=1,
            )
        ),
    )
    phased_alt = PcieQuery(
        surface="DcpAllToAll.all_gather_heads",
        world_size=8,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                dtype="torch.bfloat16",
                shape=(64, 512),
                threads=128,
                block_limit=8,
                gather_transport="selected_phased_barrier",
                submode="barrier",
                active_blocks=8,
                word_aligned=True,
                disjoint_output=True,
            )
        ),
        setup=FrozenMapping(
            dict(
                threads_override=0,
                blocks_override=0,
                exchange_chunks=1,
            )
        ),
    )
    from b12x.comm.pcie._tuning import TUNING as NATIVE_TUNING

    query = collective.CollectiveQuery(
        operation="all_gather_heads",
        world_size=8,
        rank=0,
        default=collective.CollectiveConfig(implementation="dcp", threads=256, blocks=1),
        alternatives=FrozenMapping(
            dict(
                dcp=NATIVE_TUNING.encode_query(dcp_base),
                dcp_ring=NATIVE_TUNING.encode_query(ring_alt),
                dcp_phased=NATIVE_TUNING.encode_query(phased_alt),
            )
        ),
    )
    configs = list(collective._configs(query, _SM89_DEVICE))
    impls = {c.implementation for c in configs}
    # SM89 must allow dcp_ring (4-band RingGather, zero clusters) and reject dcp_phased (cluster=(8,1,1)).
    assert "dcp_ring" in impls
    assert "dcp_phased" not in impls
    # SM89 dcp includes small blocks (1, 2, 4) to avoid BAR1 fragmentation.
    dcp_blocks = {c.blocks for c in configs if c.implementation == "dcp"}
    assert {1, 2, 4}.issubset(dcp_blocks)


def test_slice_b_sm89_decode_gemv_tuning_spaces_restored():
    from b12x.gemm.bf16_gemv import _tuning as bf16_tuning
    from b12x.gemm.blockscaled import _tuning as bs_tuning
    from b12x.gemm.wo_projection import _tuning as wo_tuning

    # 1. BF16 GEMV exposes SM89 tc_n8 / tc_streamk / simt_streamk candidates.
    bf16_q = bf16_tuning.GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        out_features=512,
        in_features=5120,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        autotune_effort="default",
    )
    bf16_cfgs = [c for _, c in bf16_tuning.TUNING.choices(bf16_q, _SM89_DEVICE)]
    bf16_backends = {c.backend for c in bf16_cfgs}
    assert "tc_n8" in bf16_backends
    assert "tc_streamk" in bf16_backends
    assert "simt_streamk" in bf16_backends

    # 2. Blockscaled MXFP8 decode enables BOTH tc_gemv (including BN=8 / Stream-K) and simt_gemv on SM89!
    bs_q = bs_tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        out_features=512,
        in_features=5120,
        padded_in_features=5120,
        activation_mode="a16",
        autotune_effort="default",
    )
    bs_cfgs = [c for _, c in bs_tuning.TUNING.choices(bs_q, _SM89_DEVICE)]
    bs_a16 = {c.a16_backend for c in bs_cfgs}
    assert "tc_gemv" in bs_a16
    assert "simt_gemv" in bs_a16
    assert any(c.a16_backend == "tc_gemv" and c.tile_n == 8 for c in bs_cfgs)
    assert any(c.a16_backend == "tc_gemv" and c.split_k < 0 for c in bs_cfgs)

    # 3. WO projection (DeepSeek V4.1 inv_rope) exposes SM89 wo_a_tile_n=8 and Stream-K split_k.
    wo_q = wo_tuning.WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=4,
        dynamic_tokens=False,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int64",
        cos_sin_dtype="float32",
        autotune_effort="default",
    )
    wo_cfgs = [c for _, c in wo_tuning.TUNING.choices(wo_q, _SM89_DEVICE)]
    assert any(c.wo_a_tile_n == 8 for c in wo_cfgs)
    assert any(c.wo_a_split_k < 0 or c.wo_b_split_k < 0 for c in wo_cfgs)


def test_sm89_static_safety_audit_cluster_v8_and_pdl():
    """Verify zero unguarded cluster=(1,1,1) in comm/pcie & gemm, and safe SM89 v8/PDL guards."""
    b12x_root = pathlib.Path(oneshot.__file__).resolve().parents[2]
    audit_dirs = (
        b12x_root / "comm" / "pcie",
        b12x_root / "gemm" / "bf16_gemv",
        b12x_root / "gemm" / "blockscaled",
        b12x_root / "gemm" / "wo_projection",
    )
    bad_clusters: list[str] = []
    for d in audit_dirs:
        for path in sorted(d.glob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg != "cluster":
                            continue
                        expr = ast.unparse(kw.value)
                        # Allowed forms:
                        # - cluster=None
                        # - cluster=None if target_is_pre_hopper() else ...
                        # - cluster=(1, self.split_k, 1) (DSMEM-only branch, gated False on SM89)
                        # - cluster=(8, 1, 1) in _phased_gather_cute.py (SM120-only phased gather)
                        if expr == "None":
                            continue
                        if "target_is_pre_hopper()" in expr:
                            continue
                        if expr == "(1, self.split_k, 1)":
                            continue
                        if path.name == "_phased_gather_cute.py" and expr == "(8, 1, 1)":
                            continue
                        bad_clusters.append(f"{path.relative_to(b12x_root)}:{kw.lineno}: cluster={expr}")
    assert not bad_clusters, f"Unguarded cluster= on SM89: {bad_clusters}"

    # Verify _mxfp8_tc_gemv._load_weight_v8_u32 explicitly guards pre-Hopper/SM89 against .v8.b32.
    mxfp8_tc_src = (b12x_root / "gemm" / "blockscaled" / "_mxfp8_tc_gemv.py").read_text()
    assert "if cutlass.const_expr(is_sm89 or target_is_pre_hopper()):" in mxfp8_tc_src
    # Verify _quant_cute.py fixed unguarded cluster=(1,1,1).
    quant_cute_src = (b12x_root / "gemm" / "wo_projection" / "_quant_cute.py").read_text()
    assert "cluster=None if target_is_pre_hopper() else (1, 1, 1)" in quant_cute_src


def test_p0_1_and_p1_1_hier4x2_sentinel_canonicalization_and_lamport_epoch():
    """Verify P0-1 canonical BF16 zero stripping and P1-1 _OneshotLaunch/Lamport epoch wiring."""
    import inspect

    # P1-1: _OneshotLaunch accepts hier4x2_sentinel_rsag on world=8 and rejects non-8.
    assert "hier4x2_sentinel_rsag" in oneshot_cute._LAMPORT_TRANSPORTS
    launch = oneshot_cute._OneshotLaunch(
        dtype_name="bfloat16",
        world_size=8,
        rank=0,
        stage_input=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="hier4x2_sentinel_rsag",
        threads=256,
    )
    assert launch._transport == "hier4x2_sentinel_rsag"
    with pytest.raises(ValueError, match="Payload-ready push"):
        oneshot_cute._OneshotLaunch(
            dtype_name="bfloat16",
            world_size=4,
            rank=0,
            stage_input=True,
            device_slot_selection=True,
            slot_bias=0,
            transport="hier4x2_sentinel_rsag",
            threads=256,
        )

    # P0-1 + P1-1 on _Sm89Hier4x2OneshotLaunch (pcie_oneshot.py).
    if oneshot._HAS_SM89_W11B_CUTE:
        w11b_cls = oneshot._Sm89Hier4x2OneshotLaunch
        pack_src = inspect.getsource(w11b_cls._pack_acc_raw_word)
        assert "pack_reduced_bf16x2(" in pack_src
        assert "pack_f32x2_to_bf16x2(" not in pack_src
        store_src = inspect.getsource(w11b_cls._store_final_pack)
        assert "canonical_bf16x2(w0)" in store_src
        assert "canonical_bf16x2(w3)" in store_src
        epoch_src = inspect.getsource(w11b_cls._epoch_arrive_in_shadow)
        assert "_LAMPORT_GRAPH_EPOCH_OFFSET" in epoch_src
        assert "_LAMPORT_GRAPH_ARRIVED_OFFSET" in epoch_src
        assert "_PLAIN_GRAPH_" not in epoch_src
        kern_src = inspect.getsource(w11b_cls.kernel)
        assert "_LAMPORT_GRAPH_EPOCH_OFFSET" in kern_src
        assert "_PLAIN_GRAPH_" not in kern_src
        compile_src = inspect.getsource(oneshot._get_sm89_w11b_hier4x2_launcher_cached)
        assert '"comm.pcie.oneshot_sm89_w11b", 5,' in compile_src

    # P0-1 on _OneshotLaunch (_oneshot_cute.py).
    rsag_src = inspect.getsource(oneshot_cute._OneshotLaunch._hier4x2_rsag_3stage)
    assert "canonical_bf16x2(gathered[0])" in rsag_src
    assert "canonical_bf16x2(gathered[3])" in rsag_src
    assert rsag_src.count("pack_reduced_bf16x2(") >= 2
    okern_src = inspect.getsource(oneshot_cute._OneshotLaunch.kernel)
    hier_section = okern_src.split('self._transport == "hier4x2_sentinel_rsag"', 1)[1]
    assert hier_section.count("pack_reduced_bf16x2(") >= 2
    oneshot_compile_src = inspect.getsource(oneshot_cute._get_oneshot_launcher_cached)
    assert '"comm.pcie.oneshot", 16,' in oneshot_compile_src


def test_p1_2_ring_gather_and_dcp_compile_facts_cache_sensitivity(monkeypatch):
    """Verify P1-2 _ring_gather_compile_facts and pre_hopper cache key sensitivity."""
    from b12x.comm.pcie import _dcp_a2a_cute as dcp_cute
    from b12x.comm.pcie import _dcp_preparation as dcp_prep
    from b12x.comm.pcie import _runtime_gather_cute as runtime_gather

    for var in (
        "B12X_RING_GATHER_W11C",
        "B12X_RING_GATHER_W13B",
        "B12X_PCIE_DMA_HIER4X2",
        "B12X_PCIE_DMA_TWIN_PAIRS",
        "B12X_PCIE_DMA_RING_ORDER",
        "B12X_PCIE_DMA_SOCKET_RINGS",
        "B12X_RING_GATHER_HIER4X2_MAX_SHARD_BYTES",
        "B12X_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(ring_gather, "target_is_pre_hopper", lambda: True)
    base8 = ring_gather._ring_gather_compile_facts(8)
    assert len(base8) == 10
    assert base8[0] is True
    assert ring_gather._ring_gather_compile_facts(4) == (True,)

    monkeypatch.setattr(ring_gather, "target_is_pre_hopper", lambda: False)
    assert ring_gather._ring_gather_compile_facts(8)[0] is False
    assert ring_gather._ring_gather_compile_facts(8) != base8
    assert ring_gather._ring_gather_compile_facts(4) == (False,)

    monkeypatch.setattr(ring_gather, "target_is_pre_hopper", lambda: True)
    monkeypatch.setenv("B12X_RING_GATHER_W11C", "ring_flat")
    assert ring_gather._ring_gather_compile_facts(8) != base8
    monkeypatch.delenv("B12X_RING_GATHER_W11C", raising=False)

    monkeypatch.setenv("B12X_RING_GATHER_W13B", "bidir_ring")
    assert ring_gather._ring_gather_compile_facts(8) != base8
    monkeypatch.delenv("B12X_RING_GATHER_W13B", raising=False)

    monkeypatch.setenv("B12X_PCIE_DMA_HIER4X2", "0")
    assert ring_gather._ring_gather_compile_facts(8) != base8
    monkeypatch.delenv("B12X_PCIE_DMA_HIER4X2", raising=False)

    monkeypatch.setenv("B12X_PCIE_DMA_TWIN_PAIRS", "0:4,1:5,2:6,3:7")
    assert ring_gather._ring_gather_compile_facts(8) != base8
    monkeypatch.delenv("B12X_PCIE_DMA_TWIN_PAIRS", raising=False)

    monkeypatch.setenv("B12X_PCIE_DMA_RING_ORDER", "0,3,1,2,7,4,6,5")
    assert ring_gather._ring_gather_compile_facts(8) != base8
    monkeypatch.delenv("B12X_PCIE_DMA_RING_ORDER", raising=False)

    # Verify @program_cache context keys react to topology/arch changes.
    assert runtime_gather._selected_gather_context_key(8, 0, 128, 128, 8, 1, "ring") == base8
    assert runtime_gather._selected_gather_context_key(8, 0, 128, 128, 8, 1, "recursive") == ()
    assert ring_gather._varlen_ring_context_key(8, 0, 4096, 1024) == base8

    # Verify _dcp_a2a_cute context key and launcher key track target_is_pre_hopper().
    monkeypatch.setattr(dcp_cute, "target_is_pre_hopper", lambda: True)
    ctx_sm89 = dcp_cute._gather_pull_context_key(8, 0, 256, True)
    lkey_sm89 = dcp_cute._gather_launcher_key(8, 0, 256, True)
    monkeypatch.setattr(dcp_cute, "target_is_pre_hopper", lambda: False)
    ctx_sm120 = dcp_cute._gather_pull_context_key(8, 0, 256, True)
    lkey_sm120 = dcp_cute._gather_launcher_key(8, 0, 256, True)
    assert ctx_sm89 != ctx_sm120
    assert lkey_sm89 != lkey_sm120

    # Verify _dcp_preparation query setup captures ring_gather_compile_facts.
    monkeypatch.setattr(ring_gather, "target_is_pre_hopper", lambda: True)
    owner = SimpleNamespace(
        device=torch.device("cpu"),
        world_size=8,
        rank=0,
        max_batch_size=8,
        total_heads=16,
        heads_per_rank=2,
        head_dim=128,
        query_head_dim=128,
        _slot_bytes=4096,
        _signal_ptrs=(0,) * 8,
        _threads_override=0,
        _block_limit_override=0,
        _slab=torch.empty(4096, dtype=torch.uint8),
        _lse_offset=0,
        _exchange_offset=0,
        _exchange_counter_offset=0,
        _resolve_launch_config=lambda *, threads, block_limit, max_threads=512, **_kwargs: (
            threads,
            block_limit,
        ),
    )
    q = dcp_prep.query_from_runtime(
        owner,
        surface="DcpAllToAll.all_gather_heads",
        call={
            "local_input": torch.zeros((4, 2, 128), dtype=torch.bfloat16),
            "out": torch.zeros((4, 16, 128), dtype=torch.bfloat16),
            "threads": 256,
        },
    )
    assert q.setup["ring_gather_compile_facts"] == base8


def test_p2_3_and_p2_4_simt_equivalence_and_sm89_plain_wo_tuning():
    """Verify P2-3 simt_gemv _equivalence and P2-4 SM89 plain WO A16 TC-GEMV + Stream-K guard."""
    import inspect
    from b12x.gemm.blockscaled import _tuning as bs_tuning
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc_gemv
    from b12x.gemm.wo_projection import _tuning as wo_tuning

    # P2-3: blockscaled _equivalence handles simt_gemv explicitly.
    bs_q = bs_tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        out_features=512,
        in_features=5120,
        padded_in_features=5120,
        activation_mode="a16",
        autotune_effort="default",
    )
    simt_cfg = next(
        c
        for _, c in bs_tuning.TUNING.choices(bs_q, _SM89_DEVICE)
        if c.a16_backend == "simt_gemv"
    )
    eq = bs_tuning._equivalence(bs_q, _SM89_DEVICE, simt_cfg)
    assert eq["mode"] == "a16"
    assert eq["backend"] == "simt_gemv"
    assert eq["tile_m"] == simt_cfg.tile_m
    assert eq["tile_n"] == simt_cfg.tile_n
    assert eq["split_k"] == simt_cfg.split_k
    assert eq["warps"] == simt_cfg.mma_warps

    # P2-4: SM89 operation="plain" WO projection admits a16_tc_gemv default & candidates.
    wo_plain_q = wo_tuning.WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=8,
        dynamic_tokens=False,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
        operation="plain",
        autotune_effort="default",
    )
    default_cfg = wo_tuning.TUNING.default_config(wo_plain_q, _SM89_DEVICE)
    assert default_cfg.backend == "a16_tc_gemv"
    wo_tuning.TUNING.validate_config(wo_plain_q, default_cfg, _SM89_DEVICE)
    choices = [c for _, c in wo_tuning.TUNING.choices(wo_plain_q, _SM89_DEVICE)]
    assert default_cfg in choices
    assert any(c.backend == "a16_tc_gemv" and c.wo_a_tile_n == 8 for c in choices)
    assert any(c.backend == "mxfp8" for c in choices)
    # SM120 plain remains unchanged (mxfp8).
    assert wo_tuning.TUNING.default_config(wo_plain_q, _SM120_DEVICE).backend == "mxfp8"

    # P2-4: Stream-K WO-A run() guards scratch/flags is None when max_contrib > 1.
    sk_src = inspect.getsource(wo_tc_gemv._compile_grouped_woa_streamk_tc_gemv_cached)
    assert "if kernel.max_contrib > 1 and (scratch is None or flags is None):" in sk_src
    assert "raise ValueError(" in sk_src


def test_w2c_sm89_pcie_dma_piece_sizing_handshake_and_recursive_barriers(monkeypatch):
    """Verify Commit 2 SM89 piece sizing, opt-in fused_wait handshake, and RecursiveGather barriers."""
    import inspect
    from b12x.comm.pcie import _dcp_cute_common as dcp_common
    from b12x.comm.pcie import _recursive_gather_cute as rec_gather
    from b12x.comm.pcie import _runtime_gather_cute as runtime_gather

    # Guardrails: DMA FUSED_WAIT defaults False; B12X_PCIE_DMA_RING_ORDER parsing intact.
    monkeypatch.delenv("B12X_PCIE_DMA_FUSED_WAIT", raising=False)
    assert dma._pcie_dma_fused_wait_enabled() is False
    monkeypatch.setenv("B12X_PCIE_DMA_RING_ORDER", "0,2,1,3,5,7,6,4")
    assert dma._parse_ring_order(None, 8) == (0, 2, 1, 3, 5, 7, 6, 4)
    monkeypatch.delenv("B12X_PCIE_DMA_RING_ORDER", raising=False)

    # _pick_a2a_pieces keeps 256 KiB floor on SM89 TP8; _pick_ag_pieces keeps pieces=1 <= 3 MiB (Wave 3C).
    sm89_rt = dma.PCIeDmaAllReduce.__new__(dma.PCIeDmaAllReduce)
    sm89_rt._pieces_override = 0
    sm89_rt._is_sm89_tp8 = True
    sm89_rt._w11c_enabled = True
    sm89_rt._min_wire_piece_bytes = None
    sm89_rt._min_wire_piece_bytes_explicit = False
    assert sm89_rt._pick_a2a_pieces(512 << 10) == 2
    assert sm89_rt._pick_a2a_pieces(256 << 10) == 1
    assert sm89_rt._pick_ag_pieces(256 << 10, 512 << 10) == 1
    assert sm89_rt._pick_ag_pieces(1332 << 10, 2664 << 10) == 1
    assert sm89_rt._pick_ag_pieces(2048 << 10, 4096 << 10) == 2
    assert sm89_rt._pick_pieces(1440 << 10, 1440 << 10) == 2
    sm89_rt._pieces_override = 2
    assert sm89_rt._pick_a2a_pieces(64) == 2

    sm120_rt = dma.PCIeDmaAllReduce.__new__(dma.PCIeDmaAllReduce)
    sm120_rt._pieces_override = 0
    sm120_rt._is_sm89_tp8 = False
    sm120_rt._min_wire_piece_bytes = None
    sm120_rt._min_wire_piece_bytes_explicit = False
    assert sm120_rt._pick_a2a_pieces(512 << 10) == 1
    assert sm120_rt._pick_a2a_pieces(1024 << 10) == 2
    assert sm120_rt._pick_ag_pieces(1024 << 10, 2048 << 10) == 1
    assert sm120_rt._pick_ag_pieces(2048 << 10, 4096 << 10) == 2

    # _finish_done_barrier routes through _ring_done_handshake for both default and opt-in fused_wait.
    ops = []
    stub = dma.PCIeDmaAllReduce.__new__(dma.PCIeDmaAllReduce)
    stub.rank = 1
    stub.world_size = 8
    stub._ring_prev = 0
    stub._copy_stream = object()
    stub._flag_stream = object()
    stub._flag_ptr = lambda r, s: (r, s)
    stub._send_counter_ptr = lambda s: ("send", s)
    stub._wait_counter_ptr = lambda s: ("wait", s)
    stub._kernels = SimpleNamespace(
        dma_set_flag=lambda fp, cp: ops.append(("set", fp, cp)),
        dma_wait_flag=lambda fp, cp: ops.append(("wait", fp, cp)),
        dma_sync_peer1=lambda dst, src, cp: ops.append(("sync1", dst, src, cp)),
    )
    main = SimpleNamespace(wait_stream=lambda s: ops.append(("wait_stream", s)))
    stub._finish_done_barrier(main, use_memop=False, fused_wait=False)
    assert ("set", (0, dma.FLAG_SLOTS - 2), ("send", dma.FLAG_SLOTS - 2)) in ops
    assert ("wait", (1, dma.FLAG_SLOTS - 2), ("wait", dma.FLAG_SLOTS - 2)) in ops
    ops.clear()
    stub._finish_done_barrier(main, use_memop=False, fused_wait=True)
    assert (
        "sync1",
        (0, dma._RING_FUSED_DONE_SLOT),
        (1, dma._RING_FUSED_DONE_SLOT),
        ("send", dma._RING_FUSED_DONE_SLOT),
    ) in ops

    # Hier4x2 midpoint / partner sync helpers remain intact on PCIeDmaAllReduce.
    assert hasattr(dma.PCIeDmaAllReduce, "_hier4x2_ring_sync2")
    assert hasattr(dma.PCIeDmaAllReduce, "_hier4x2_sync3")
    assert "_DONE_CROSS_SLOT" in inspect.getsource(dma.PCIeDmaAllReduce._run_prepared_hier4x2)

    # RecursiveGather inherits all 5 strengthened barriers from SelectedGather,
    # with SM89-safe _fence_acquire_sys -> _fence_acq_rel_sys fallback.
    assert issubclass(rec_gather.RecursiveGather, runtime_gather.SelectedGather)
    for method in ("_flag", "_signal_arrive", "_signal_wait", "_pair_barrier", "_switch4_barrier"):
        assert hasattr(rec_gather.RecursiveGather, method)
    wait_src = inspect.getsource(runtime_gather.SelectedGather._signal_wait)
    assert "_load_acquire_sys_u32" in wait_src and "_fence_acquire_sys" in wait_src
    sw4_src = inspect.getsource(runtime_gather.SelectedGather._switch4_barrier)
    assert "_fence_acq_rel_sys" in sw4_src and "_store_release_sys_u32" in sw4_src
    fence_src = inspect.getsource(dcp_common._fence_acquire_sys)
    assert "if target_is_pre_hopper():" in fence_src and "_fence_acq_rel_sys" in fence_src
