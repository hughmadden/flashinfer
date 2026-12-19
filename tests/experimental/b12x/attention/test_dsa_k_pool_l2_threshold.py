"""CPU tests for architecture-aware DSA K-pool streaming eviction thresholds."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from b12x.attention.dsa_indexer import _mxfp4_preparation
from b12x.attention.dsa_indexer._mxfp4_tuning import (
    mxfp4_k_pool_evict_threshold_bytes,
)
from b12x.attention.dsa_indexer.hierarchical_fused import (
    MultiQueryHierarchicalMXFP4,
)
from b12x.attention.dsa_indexer.mxfp4 import MultiQueryFusedMXFP4
from b12x.preparation import DeviceIdentity


def test_k_pool_evict_threshold_follows_device_l2(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")

    sm121_threshold = mxfp4_k_pool_evict_threshold_bytes(gb10)
    assert sm121_threshold == (18 << 20)
    assert sm121_threshold <= (18 << 20)
    assert sm121_threshold < (24 << 20)

    assert mxfp4_k_pool_evict_threshold_bytes(sm120) == (96 << 20)
    assert mxfp4_k_pool_evict_threshold_bytes(
        gb10, l2_cache_bytes=24 << 20
    ) == (18 << 20)
    # Non-SM120/SM121 devices derive their own budget instead of inheriting SM89's.
    assert mxfp4_k_pool_evict_threshold_bytes(
        DeviceIdentity("nvidia", (8, 9), 128, "AD102"),
        l2_cache_bytes=72 << 20,
    ) == (54 << 20)
    # Unknown devices keep the historical conservative 96 MiB bound.
    assert mxfp4_k_pool_evict_threshold_bytes(
        DeviceIdentity("nvidia", (10, 3), 148, "B300")
    ) == (96 << 20)


def test_k_pool_threshold_is_constructor_input_for_both_kernels() -> None:
    threshold = 18 << 20
    dense = MultiQueryFusedMXFP4(
        32, 64, ctas=4, q_tile=8, k_pool_evict_threshold_bytes=threshold
    )
    assert dense.k_pool_evict_threshold_bytes == threshold
    dense_default = MultiQueryFusedMXFP4(32, 64, ctas=4, q_tile=8)
    assert dense_default.k_pool_evict_threshold_bytes == (96 << 20)
    assert ("k_evict_bytes", threshold) in dense.local_compile_key()

    hier = MultiQueryHierarchicalMXFP4(
        32, 64, ctas=4, q_tile=8, k_pool_evict_threshold_bytes=threshold
    )
    assert hier.k_pool_evict_threshold_bytes == threshold
    hier_default = MultiQueryHierarchicalMXFP4(32, 64, ctas=4, q_tile=8)
    assert hier_default.k_pool_evict_threshold_bytes == (96 << 20)

    for cls in (MultiQueryFusedMXFP4, MultiQueryHierarchicalMXFP4):
        with pytest.raises(ValueError, match="k_pool_evict_threshold_bytes"):
            cls(32, 64, ctas=4, q_tile=8, k_pool_evict_threshold_bytes=0)


def test_k_pool_evict_predicates_use_configured_threshold() -> None:
    root = Path(_mxfp4_preparation.__file__).resolve().parent
    for filename in ("hierarchical_fused.py", "mxfp4.py"):
        source = (root / filename).read_text()
        assert "Int64(96 * 1024 * 1024)" not in source
        assert "Int64(self.k_pool_evict_threshold_bytes)" in source

    prep = Path(_mxfp4_preparation.__file__).read_text()
    assert "k_pool_evict_threshold_bytes" in prep
    assert 'facts.get("k_pool_evict_threshold_bytes"' in prep
    assert '"k_pool_evict_threshold_bytes": mxfp4_k_pool_evict_threshold_bytes' in prep
    assert "k_pool_evict_threshold_bytes=k_pool_evict_threshold_bytes" in prep
