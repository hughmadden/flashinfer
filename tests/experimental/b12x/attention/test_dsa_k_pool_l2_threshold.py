"""CPU tests for the experimental architecture-aware DSA K-pool eviction policy."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.attention.dsa_indexer import _mxfp4_preparation, _mxfp4_tuning
from b12x.attention.dsa_indexer._mxfp4_tuning import (
    K_POOL_EVICT_POLICY_STATUS,
    mxfp4_k_pool_evict_decision,
    mxfp4_k_pool_evict_threshold_bytes,
)
from b12x.attention.dsa_indexer.hierarchical_fused import (
    MultiQueryHierarchicalMXFP4,
)
from b12x.attention.dsa_indexer.mxfp4 import MultiQueryFusedMXFP4
from b12x.preparation import DeviceIdentity


def test_k_pool_evict_policy_is_marked_experimental() -> None:
    assert K_POOL_EVICT_POLICY_STATUS == "experimental"
    doc = mxfp4_k_pool_evict_threshold_bytes.__doc__ or ""
    assert "experimental" in doc.lower()
    assert "a/b" in doc.lower()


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
    assert dense.const_evict_false is True
    dense_default = MultiQueryFusedMXFP4(32, 64, ctas=4, q_tile=8)
    assert dense_default.k_pool_evict_threshold_bytes == (96 << 20)
    assert ("k_evict_bytes", threshold) in dense.local_compile_key()
    dense_decode = MultiQueryFusedMXFP4(
        32, 64, ctas=4, q_tile=6, k_pool_evict_threshold_bytes=threshold
    )
    assert dense_decode.const_evict_false is False
    assert dense_decode.k_pool_evict_threshold_bytes == threshold

    hier = MultiQueryHierarchicalMXFP4(
        32, 64, ctas=4, q_tile=8, k_pool_evict_threshold_bytes=threshold
    )
    assert hier.k_pool_evict_threshold_bytes == threshold
    assert not hasattr(hier, "const_evict_false")
    hier_default = MultiQueryHierarchicalMXFP4(32, 64, ctas=4, q_tile=8)
    assert hier_default.k_pool_evict_threshold_bytes == (96 << 20)

    for cls in (MultiQueryFusedMXFP4, MultiQueryHierarchicalMXFP4):
        with pytest.raises(ValueError, match="k_pool_evict_threshold_bytes"):
            cls(32, 64, ctas=4, q_tile=8, k_pool_evict_threshold_bytes=0)


def test_k_pool_evict_decisions_cover_both_kernel_families() -> None:
    # Exact boundary: pool_bytes == threshold does not evict; one byte more does.
    for family in ("dense", "hierarchical"):
        base = dict(
            family=family,
            num_groups=1,
            max_extent=100,
            max_requests=1,
        )
        assert (
            mxfp4_k_pool_evict_decision(threshold_bytes=6800, **base) is False
        )
        assert (
            mxfp4_k_pool_evict_decision(threshold_bytes=6799, **base) is True
        )

    # Dense q_tile >= 8 defaults to const_evict_false and bypasses the threshold.
    assert (
        mxfp4_k_pool_evict_decision(
            family="dense",
            threshold_bytes=18 << 20,
            num_groups=8,
            max_extent=262144,
            max_requests=8,
            const_evict_false=True,
        )
        is False
    )
    assert (
        mxfp4_k_pool_evict_decision(
            family="dense",
            threshold_bytes=18 << 20,
            num_groups=8,
            max_extent=262144,
            max_requests=8,
            const_evict_false=False,
        )
        is True
    )

    # q_tile <= 6 dense decode uses the distinct-request footprint: one packed
    # request at 50k tokens stays below 18 MiB (3.4 MB) while 300k tokens
    # crosses it (20.4 MB) and stays below 96 MiB.
    dense_50k = dict(
        family="dense",
        threshold_bytes=18 << 20,
        num_groups=8,
        max_extent=50000,
        max_requests=1,
        const_evict_false=False,
    )
    dense_300k = dict(dense_50k, max_extent=300000)
    assert mxfp4_k_pool_evict_decision(**dense_50k) is False
    assert mxfp4_k_pool_evict_decision(**dense_300k) is True
    assert mxfp4_k_pool_evict_decision(
        **dict(dense_300k, threshold_bytes=96 << 20)
    ) is False

    # Hierarchical counts packed query groups: 8 groups * 50k tokens (27.2 MB)
    # exceeds 18 MiB even though dense with one request does not.
    hier_50k = dict(
        family="hierarchical",
        threshold_bytes=18 << 20,
        num_groups=8,
        max_extent=50000,
        max_requests=1,
    )
    assert mxfp4_k_pool_evict_decision(**hier_50k) is True
    assert mxfp4_k_pool_evict_decision(
        **dict(dense_50k, max_extent=50000)
    ) is False
    assert mxfp4_k_pool_evict_decision(
        **dict(hier_50k, threshold_bytes=96 << 20)
    ) is False

    # Shared page-table prefill collapses both families to one pool group.
    assert mxfp4_k_pool_evict_decision(
        **dict(hier_50k, shared_page_table=True)
    ) is False
    assert mxfp4_k_pool_evict_decision(
        **dict(hier_50k, shared_page_table=True, threshold_bytes=3 << 20)
    ) is True

    # Low-reuse predicate (num_groups <= 2 and max_extent > 16384) fires for
    # both families regardless of threshold.
    for family in ("dense", "hierarchical"):
        low = dict(
            family=family,
            threshold_bytes=96 << 20,
            num_groups=2,
            max_requests=1,
            max_extent=16384,
        )
        assert mxfp4_k_pool_evict_decision(**low) is False
        assert (
            mxfp4_k_pool_evict_decision(**dict(low, max_extent=16385)) is True
        )

    with pytest.raises(ValueError, match="unsupported"):
        mxfp4_k_pool_evict_decision(
            family="unknown",
            threshold_bytes=18 << 20,
            num_groups=1,
            max_extent=1,
        )


def test_offline_worker_receives_detected_l2_capacity(monkeypatch) -> None:
    monkeypatch.setattr(
        _mxfp4_tuning,
        "_probe_l2_cache_bytes",
        lambda _device: None,
    )
    assert mxfp4_k_pool_evict_threshold_bytes(
        DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    ) == (18 << 20)
    assert mxfp4_k_pool_evict_threshold_bytes(
        DeviceIdentity("nvidia", (10, 3), 148, "B300")
    ) == (96 << 20)

    probe_code = """
import json, multiprocessing, sys
from b12x._lib import compile_pool
from b12x.attention.dsa_indexer._mxfp4_tuning import mxfp4_k_pool_evict_threshold_bytes
from b12x.preparation.device import detect_device

cap = tuple(json.loads(sys.argv[1]))
sms = int(sys.argv[2])
l2 = None if sys.argv[3] == "none" else int(sys.argv[3])
activity = multiprocessing.Array("q", (0, 0), lock=False)
compile_pool._initialize_worker(
    0, cap, "GPU-00000000-0000-0000-0000-000000000000", "offline-test",
    sms, 101376, 101376, activity, (), sms, l2,
)
detected = detect_device(0)
print(json.dumps({
    "threshold": mxfp4_k_pool_evict_threshold_bytes(detected),
    "l2": detected.l2_cache_size,
}))
"""
    def _probe(cap, sms, l2):
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, json.dumps(list(cap)), str(sms),
             "none" if l2 is None else str(l2)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    no_l2 = _probe((12, 1), 48, None)
    assert no_l2 == {"threshold": 18 << 20, "l2": 24 << 20}
    with_l2 = _probe((12, 1), 48, 24 << 20)
    assert with_l2 == {"threshold": 18 << 20, "l2": 24 << 20}
    # A synthetic architecture without known-map coverage matches live probing
    # only when the worker receives its device L2 capacity.
    synthetic = _probe((10, 3), 148, 64 << 20)
    assert synthetic == {"threshold": 48 << 20, "l2": 64 << 20}


def test_k_pool_evict_decision_uses_shared_kernel_predicate() -> None:
    from b12x.attention.dsa_indexer._mxfp4_tuning import k_pool_evict_predicate

    # Exercise the same predicate helper the CuTeDSL kernels call at trace time.
    assert k_pool_evict_predicate(1, 100, 1, 6800) is False
    assert k_pool_evict_predicate(1, 100, 1, 6799) is True
    assert k_pool_evict_predicate(2, 16384, 2, 96 << 20) is False
    assert k_pool_evict_predicate(2, 16385, 2, 96 << 20) is True
    assert k_pool_evict_predicate(8, 50000, 8, 18 << 20) is True
    assert k_pool_evict_predicate(8, 50000, 1, 18 << 20) is False

    for family, pool_groups in (("dense", 8), ("hierarchical", 8)):
        for threshold in (18 << 20, 96 << 20):
            for extent in (16384, 16385, 50000, 300000):
                expected = k_pool_evict_predicate(
                    8, extent, pool_groups, threshold
                )
                assert (
                    mxfp4_k_pool_evict_decision(
                        family=family,
                        threshold_bytes=threshold,
                        num_groups=8,
                        max_extent=extent,
                        max_requests=8,
                        shared_page_table=False,
                    )
                    is expected
                )

    # Dense q_tile >= 8 remains an explicit const_evict_false bypass.
    assert (
        mxfp4_k_pool_evict_decision(
            family="dense",
            threshold_bytes=18 << 20,
            num_groups=8,
            max_extent=300000,
            max_requests=8,
            const_evict_false=True,
        )
        is False
    )


def test_k_pool_evict_predicates_use_shared_kernel_helper() -> None:
    root = Path(_mxfp4_preparation.__file__).resolve().parent
    for filename in ("hierarchical_fused.py", "mxfp4.py"):
        source = (root / filename).read_text()
        tree = ast.parse(source)
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.endswith("_mxfp4_tuning")
            for alias in node.names
        }
        assert "k_pool_evict_predicate" in imports, filename
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "k_pool_evict_predicate"
        ]
        assert calls, filename
        assert "Int64(96 * 1024 * 1024)" not in source
        assert "Int64(self.k_pool_evict_threshold_bytes)" in source
        assert "experimental" in source.lower()
        if filename == "mxfp4.py":
            assert "const_evict_false" in source

    prep = Path(_mxfp4_preparation.__file__).read_text()
    assert "k_pool_evict_threshold_bytes" in prep
    assert 'facts.get("k_pool_evict_threshold_bytes"' in prep
    assert '"k_pool_evict_threshold_bytes": mxfp4_k_pool_evict_threshold_bytes' in prep
    assert "k_pool_evict_threshold_bytes=k_pool_evict_threshold_bytes" in prep


def test_k_pool_evict_threshold_ab_env_gate(monkeypatch) -> None:
    """Preparation uses respect_env=True so L2 scaling is strictly opt-in A/B-gated."""
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    ad102 = DeviceIdentity("nvidia", (8, 9), 114, "RTX 4090 D")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Default / off stays on the legacy 96 MiB bound.
    monkeypatch.delenv(_mxfp4_tuning.K_POOL_EVICT_THRESHOLD_ENV, raising=False)
    assert mxfp4_k_pool_evict_threshold_bytes(gb10, respect_env=True) == (96 << 20)
    assert mxfp4_k_pool_evict_threshold_bytes(ad102, respect_env=True) == (96 << 20)

    # Opt-in auto derives 3/4 L2 per architecture.
    monkeypatch.setenv(_mxfp4_tuning.K_POOL_EVICT_THRESHOLD_ENV, "auto")
    assert mxfp4_k_pool_evict_threshold_bytes(gb10, respect_env=True) == (18 << 20)
    assert mxfp4_k_pool_evict_threshold_bytes(ad102, respect_env=True) == (54 << 20)

    # Explicit positive byte override works; invalid values fail closed.
    monkeypatch.setenv(_mxfp4_tuning.K_POOL_EVICT_THRESHOLD_ENV, str(32 << 20))
    assert mxfp4_k_pool_evict_threshold_bytes(gb10, respect_env=True) == (32 << 20)
    monkeypatch.setenv(_mxfp4_tuning.K_POOL_EVICT_THRESHOLD_ENV, "bogus")
    with pytest.raises(ValueError, match="B12X_DSA_K_POOL_L2_THRESHOLD"):
        mxfp4_k_pool_evict_threshold_bytes(gb10, respect_env=True)
