"""Check device admission before native sparse attention lowering."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import gating
from b12x._lib.intrinsics import arch
from b12x.attention import compressed_sparse_mla as mla
from b12x.attention import dsa_indexer as dsa
from b12x.attention._shared.mla.api import _use_sm120_sparse_mla
from b12x.attention.dsa_indexer._tuning import DsaIndexerQuery, TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping

_CAPS = [(8, 9), (9, 0), (10, 0), (10, 3), (11, 0), (12, 0), (12, 1)]


@pytest.mark.parametrize("cap", _CAPS)
@pytest.mark.parametrize("cache_format", ["fp8", "mxfp4"])
def test_dsa_cache_format_device_contract(monkeypatch, cap, cache_format):
    device = DeviceIdentity("nvidia", cap, 114, "test device")
    query = DsaIndexerQuery(
        source_layout="paged",
        mode="decode",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=16,
        num_idx_heads=1,
        max_q_rows=1,
        max_k_rows=512 * 64,
        top_k=512,
        page_size=64,
        score_mode="dsa",
        shared_page_table=False,
        max_page_table_width=512,
        route="auto",
        output_physical_slots=False,
        supertile_k=0,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping(),
        cache_format=cache_format,
    )
    monkeypatch.setattr(gating, "get_compute_capability", lambda _: cap)
    supported = cap in ((12, 0), (12, 1)) or (cap == (8, 9) and cache_format == "mxfp4")
    assert dsa.is_supported(cache_format=cache_format) is supported
    if cache_format == "fp8":
        assert dsa.is_supported() is supported
    if supported:
        TUNING.validate_query(query, device)
    else:
        for route in ("auto", "paged_tiled", "packed_contiguous", "paged_fused"):
            with pytest.raises(ValueError, match="SM120"):
                TUNING.configure(replace(query, route=route), device=device)
        # Compile jobs may be reconstructed directly from a saved selection.
        from b12x.attention.dsa_indexer import _preparation as prep

        monkeypatch.setattr(
            prep, "detect_device", lambda _: SimpleNamespace(identity=device)
        )
        with pytest.raises(ValueError, match="SM120"):
            prep.compile_indexer(
                TUNING.encode_query(query),
                TUNING.encode_config(prep.DsaIndexerConfig(backend="native")),
                0,
            )


@pytest.mark.parametrize("cap", _CAPS)
def test_compressed_mla_device_contract(monkeypatch, cap):
    monkeypatch.setattr(gating, "get_compute_capability", lambda _: cap)
    monkeypatch.setattr(arch, "get_sm_version", lambda _: cap[0] * 10 + cap[1])
    supported = cap in ((8, 9), (12, 0), (12, 1))
    assert mla.is_supported() is supported
    assert (
        _use_sm120_sparse_mla(backend=None, device=torch.device("cuda:0")) is supported
    )
    q = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    plan = mla.plan(
        mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=1,
            max_width=128,
            swa_width=128,
            indexed_width=0,
            cache_format="deepseek_v41",
        ),
        invocation=mla.invocation_from_tensors(
            q=q,
            swa_k_cache=torch.empty((2, 64 * 528), dtype=torch.uint8),
            out=torch.empty_like(q),
        ),
    )
    device = DeviceIdentity("nvidia", cap, 114, "test device")
    if not supported:
        # Cross-arch tuning contracts stay conservative on non-SM12x devices,
        # while native lowering fails closed before kernel compilation.
        assert plan.contract.configure(plan.query, device=device).default.single_pass is False
        from b12x.attention.compressed_sparse_mla import _preparation as prep

        monkeypatch.setattr(
            prep.preparation_device,
            "detect_device",
            lambda _: SimpleNamespace(identity=device),
        )
        monkeypatch.setattr(prep, "sm120_consumer_pdl_enabled", lambda *a, **kw: False)
        config = prep.SparseMlaConfig(
            max_chunks_per_row=1, split_chunk_size=1, single_pass=True
        )
        with pytest.raises(ValueError, match="SM120"):
            prep.compile_compressed_sparse_mla(
                plan.contract.encode_query(plan.query),
                plan.contract.encode_config(config),
                0,
            )
        return
    if cap == (8, 9):
        with pytest.raises(ValueError, match="Fused MLA"):
            plan.contract.configure(
                replace(plan.query, fused_mxfp8_wo=True), device=device
            )
    with pytest.raises(ValueError, match="'auto' or 'bf16'"):
        plan.contract.configure(replace(plan.query, compute_mode="fp8"), device=device)
    assert {
        c.v41_compute_mode for _, c in plan.contract.choices(plan.query, device)
    } == {
        "fp8",
        "bf16",
    }
