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

    # DMA Hier4x2 mode defaults to "auto" and DMA FUSED_WAIT defaults to False.
    assert tp8_dma_hier4x2_mode() == "auto"
    assert dma._pcie_dma_fused_wait_enabled() is False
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

    # Lossless BF16 default on SM89 W11B unless B12X_ONESHOT_HIER4X2_QUANT opts in.
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)
    monkeypatch.delenv("B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES", raising=False)
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) == 0
    monkeypatch.setenv("B12X_ONESHOT_HIER4X2_QUANT", "1")
    assert oneshot._resolve_sm89_w11b_quant_min_packs(None) > 0
    monkeypatch.delenv("B12X_ONESHOT_HIER4X2_QUANT", raising=False)

    # 4-band bidirectional RingGather resolvers activate on SM89 TP8.
    monkeypatch.delenv("B12X_PCIE_RING_GATHER_W11C", raising=False)
    monkeypatch.delenv("B12X_PCIE_RING_GATHER_W13B", raising=False)
    monkeypatch.delenv("B12X_PCIE_RING_GATHER_HIER4X2", raising=False)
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
