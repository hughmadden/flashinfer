"""CPU contract tests for the process-scoped active SM budget on SM121 GB10."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import compiler
from b12x._lib.utils import device as device_utils

SimpleNamespace = SimpleNamespace


def test_limit_active_sm_count_caps_device_preparation_and_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import (
        active_sm_count_limit,
        effective_cooperative_sms,
        get_active_sm_count,
        get_visible_sm_count,
        limit_active_sm_count,
        require_min_compute_sms,
        track_capture_min_compute_sms,
    )
    from b12x.norm.mhc import _split_lagged
    from b12x.preparation import _cache as prep_cache, device as prep_device

    props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        name="NVIDIA GB10",
        uuid="GPU-00000000-0000-0000-0000-000000000000",
        shared_memory_per_block_optin=101376,
        shared_memory_per_multiprocessor=101376,
    )
    offline_active = {"flag": False}
    monkeypatch.setattr(
        device_utils, "_offline_compile_active", lambda: offline_active["flag"]
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "NVIDIA GB10")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    monkeypatch.setattr(prep_device, "_DEVICE_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_UUID_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {})

    for bad in (0, -2, True, False):
        with pytest.raises(ValueError, match="max_sms"):
            with limit_active_sm_count(bad, device=0):
                pass
    with pytest.raises(ValueError, match="CUDA device"):
        with limit_active_sm_count(46, device="cpu"):
            pass

    assert active_sm_count_limit(0) is None
    with limit_active_sm_count(None, device=0) as eff:
        assert eff is None
        assert get_active_sm_count(0) == 48

    with limit_active_sm_count(46, device=0) as outer:
        assert outer == 46
        assert active_sm_count_limit(0) == 46
        assert active_sm_count_limit(1) is None
        assert get_active_sm_count(0) == 46
        assert get_active_sm_count(1) == 48
        assert get_visible_sm_count(0) == 46
        assert get_visible_sm_count(1) == 48
        assert effective_cooperative_sms(0, reserve_sms=4) == 42
        assert get_active_sm_count(0, available_sms=48) == 46
        assert get_active_sm_count(1, available_sms=48) == 48
        assert get_active_sm_count(0, available_sms=40) == 40
        assert effective_cooperative_sms(0, reserve_sms=4, available_sms=48) == 42
        assert _split_lagged._available_sm_count(0) == 46
        assert _split_lagged._available_sm_count(1) == 48
        assert _split_lagged._available_sm_count(0, available_sms=48) == 46
        assert _split_lagged._available_sm_count(1, available_sms=48) == 48
        assert _split_lagged._available_sm_count(0, available_sms=40) == 40

        offline_active["flag"] = True
        try:
            assert get_active_sm_count(0) == 46
            assert get_visible_sm_count(0) == 46
        finally:
            offline_active["flag"] = False

        assert device_utils.get_num_sm(torch.device("cuda", 0)) == 48
        detected_capped = prep_device.detect_device(0)
        assert detected_capped.identity.sm_count == 46
        assert detected_capped.physical_sm_count == 48
        assert prep_cache.cache_identity({"k": "v"}, 0)["sm_count"] == 46
        assert prep_cache.cache_identity({"k": "v"}, 1)["sm_count"] == 48

        with track_capture_min_compute_sms() as tracker:
            require_min_compute_sms(46, device=0, owner="gb10-test")
        assert tracker["min_compute_sms"] == 46
        with pytest.raises(
            ValueError, match=r"requires 48 co-resident SMs.*exposes 46"
        ):
            require_min_compute_sms(48, device=0, owner="gb10-test")

        with limit_active_sm_count(47, device=0) as looser:
            assert looser == 46
            assert get_active_sm_count(0) == 46
        with limit_active_sm_count(40) as tighter:
            assert tighter == 40
            assert get_active_sm_count(0) == 40
            assert get_active_sm_count(1) == 40

        with limit_active_sm_count(40, device=0):
            with limit_active_sm_count(None) as noop_nested:
                assert noop_nested == 40
            with limit_active_sm_count(46) as looser_global:
                assert looser_global == 40
        assert get_active_sm_count(0) == 46
        assert get_active_sm_count(1) == 48

    assert active_sm_count_limit(0) is None
    assert get_active_sm_count(0) == 48
    detected_uncapped = prep_device.detect_device(0)
    assert detected_uncapped.identity.sm_count == 48
    assert detected_uncapped.physical_sm_count == 48
    assert prep_device.detect_device(-1).ordinal is None
    assert prep_cache.cache_identity({"k": "v"}, 0)["sm_count"] == 48

    with pytest.raises(RuntimeError, match="boom"):
        with limit_active_sm_count(46, device=0):
            assert get_active_sm_count(0) == 46
            raise RuntimeError("boom")
    assert active_sm_count_limit(0) is None
    assert get_active_sm_count(0) == 48


def test_explicit_available_sms_clamps_under_active_sm_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import (
        effective_cooperative_sms,
        get_active_sm_count,
        limit_active_sm_count,
    )
    from b12x.norm.mhc import _split_lagged

    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _dev=None: (12, 1),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=48),
    )
    monkeypatch.setattr(
        _split_lagged, "_stream_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(_split_lagged, "_device_sm_count", lambda _dev: 48)

    with limit_active_sm_count(46, device=0):
        # Explicit bounds larger than the active partition must not admit a
        # 48-SM grid; tighter explicit bounds remain effective.
        assert get_active_sm_count(0, available_sms=48) == 46
        assert get_active_sm_count(1, available_sms=48) == 48
        assert get_active_sm_count(0, available_sms=40) == 40
        assert effective_cooperative_sms(0, reserve_sms=0, available_sms=48) == 46
        assert effective_cooperative_sms(0, reserve_sms=4, available_sms=48) == 42
        assert _split_lagged._available_sm_count(0, available_sms=48) == 46
        assert _split_lagged._available_sm_count(1, available_sms=48) == 48
        assert _split_lagged._available_sm_count(0, available_sms=40) == 40
        assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
            torch.device("cuda", 0),
            48,
            5120,
            torch.bfloat16,
            4,
            cluster_size=1,
            available_sms=48,
        )
        assert _split_lagged.supports_cluster_allreduce_post_y_norm(
            torch.device("cuda", 0),
            46,
            5120,
            torch.bfloat16,
            4,
            cluster_size=1,
            available_sms=48,
        )

    # Outside the budget the explicit bound is preserved.
    assert get_active_sm_count(0, available_sms=48) == 48
    assert _split_lagged._available_sm_count(0, available_sms=48) == 48


def test_explicit_available_sms_clamps_against_green_context_and_process_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import (
        effective_cooperative_sms,
        get_active_sm_count,
        limit_active_sm_count,
    )
    from b12x.norm.mhc import _split_lagged

    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: 44
    )
    monkeypatch.setattr(
        _split_lagged, "_stream_green_ctx_sm_count", lambda *_a, **_kw: 44
    )
    monkeypatch.setattr(_split_lagged, "_device_sm_count", lambda _dev: 48)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _dev=None: (12, 1)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=48),
    )

    device = torch.device("cuda", 0)
    with limit_active_sm_count(46, device=0):
        # Explicit bounds must be clamped by both the process-scoped cap (46)
        # and the smaller active CUDA Green Context partition (44).
        assert get_active_sm_count(0, stream=4) == 44
        assert get_active_sm_count(0, stream=4, available_sms=48) == 44
        assert get_active_sm_count(0, stream=4, available_sms=40) == 40
        assert effective_cooperative_sms(0, 0, 4, available_sms=48) == 44
        assert effective_cooperative_sms(0, 4, 4, available_sms=48) == 40
        assert _split_lagged._available_sm_count(0, stream=4) == 44
        assert _split_lagged._available_sm_count(0, stream=4, available_sms=48) == 44
        assert _split_lagged._available_sm_count(0, stream=4, available_sms=40) == 40

        # A 46-row cluster must not be admitted by an explicit 48-SM bound when
        # the 44-SM Green Context cannot co-reside it (Lamport deadlock risk).
        assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
            device,
            46,
            5120,
            torch.bfloat16,
            4,
            cluster_size=1,
            available_sms=48,
            stream=4,
        )
        assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
            device,
            46,
            5120,
            torch.bfloat16,
            4,
            cluster_size=1,
            available_sms=40,
            stream=4,
        )
        # A grid inside the 44-SM Green Context remains admissible.
        assert _split_lagged.supports_cluster_allreduce_post_y_norm(
            device,
            44,
            5120,
            torch.bfloat16,
            4,
            cluster_size=1,
            available_sms=48,
            stream=4,
        )


def test_effective_device_sms_preserves_target_ordinal_across_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention.dsa_indexer._mxfp4_tuning import effective_device_sms
    from b12x.preparation.device import DetectedDevice
    from b12x.preparation.types import DeviceIdentity

    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _dev=None: (12, 1)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=48),
    )

    identity = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    dev0 = DetectedDevice(0, identity, physical_sm_count=48)
    dev1 = DetectedDevice(1, identity, physical_sm_count=48)
    query = SimpleNamespace(active_sm_count=0, reserve_sms=0)

    with limit_active_sm_count(46, device=0):
        # Current device 0 is capped at 46, but device 1 remains uncapped at 48.
        assert effective_device_sms(query, dev0) == 46
        assert effective_device_sms(query, dev1) == 48


@pytest.mark.parametrize("planning_api", ["memory_requirements", "plan_indexer_scratch"])
def test_dsa_planning_api_preserves_target_device_budget_across_devices(
    monkeypatch: pytest.MonkeyPatch,
    planning_api: str,
) -> None:
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention.dsa_indexer import Caps, plan as plan_indexer
    from b12x.attention.dsa_indexer.scratch import (
        B12XIndexerScratchCaps,
        plan_indexer_scratch,
    )
    from b12x.preparation import device as prep_device

    props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        name="NVIDIA GB10",
        uuid="GPU-00000000-0000-0000-0000-000000000001",
        shared_memory_per_block_optin=101376,
        shared_memory_per_multiprocessor=101376,
        L2_cache_size=24 << 20,
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(device_utils, "_num_sm_cache", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _dev=None: (12, 1)
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev=None: props
    )
    monkeypatch.setattr(prep_device, "_DEVICE_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_UUID_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_L2_CACHE", {})

    def planning_shape(device: object, reserve_sms: int) -> tuple[int, ...]:
        common = dict(
            device=device,
            num_q_heads=32,
            max_q_rows=1,
            max_page_table_width=384,
            topk=512,
            mode="decode",
            page_size=64,
            cache_format="mxfp4",
            reserve_sms=reserve_sms,
        )
        if planning_api == "memory_requirements":
            plan = plan_indexer(Caps(**common))
            (spec,) = plan.memory_requirements().scratch
        else:
            scratch = plan_indexer_scratch(
                B12XIndexerScratchCaps(source_layout="paged", **common)
            )
            (spec,) = scratch.scratch_specs()
        return tuple(spec.shape)

    # 48-SM device-1 budget, and 48 - reserve_sms(46) = 2 SMs.
    assert planning_shape("cuda:1", 0) == (234783,)
    assert planning_shape("cuda:1", 46) == (46367,)

    with limit_active_sm_count(46, device=0):
        # Device 0's process cap must not leak into device-1 DSA planning,
        # including when reserve_sms consumes all but two of device 1's SMs.
        assert planning_shape("cuda:1", 46) == (46367,)
        assert planning_shape("cuda:1", 0) == (234783,)
        # The cap still applies to device 0 itself.
        assert planning_shape(torch.device("cuda", 0), 0) == (136479,)
        with pytest.raises(
            ValueError, match=r"reserve_sms must be in \[0, 46\), got 46"
        ):
            planning_shape(torch.device("cuda", 0), 46)


def test_dsmem_and_offline_worker_parity_under_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import subprocess
    import sys

    from b12x._lib.utils import dsmem
    from b12x._lib.utils.device import limit_active_sm_count

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(dsmem, "_stream_green_ctx_sm_count", lambda *_a, **_kw: None)
    monkeypatch.setattr(dsmem, "device_cluster_launch_supported", lambda _d: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    gb10_props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        shared_memory_per_multiprocessor=101376,
        regs_per_multiprocessor=65536,
    )
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d: 121)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _d: 121)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: gb10_props)

    assert dsmem.get_active_sm_count(0) == 48
    assert dsmem.sm120_dsmem_context_key(0) == (True, 48)
    assert dsmem.sm120_dsmem_auto_requires_single_wave(0) is False
    assert dsmem.sm120_dsmem_occupancy_ok(0, n_blocks=24, num_splits=4) is True
    assert (
        dsmem.sm120_dsmem_auto_enabled(0, n_blocks=24, split_k=4, warps=4, max_rows=8)
        is True
    )

    with limit_active_sm_count(46, device=0):
        parent_gb10 = {
            "active_sms": dsmem.get_active_sm_count(0),
            "context_key": list(dsmem.sm120_dsmem_context_key(0)),
            "single_wave": dsmem.sm120_dsmem_auto_requires_single_wave(0),
            "occ_24_sk4": dsmem.sm120_dsmem_occupancy_ok(0, n_blocks=24, num_splits=4),
            "auto_22_sk4": dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=22, split_k=4, warps=4, max_rows=8
            ),
            "auto_24_sk4": dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=24, split_k=4, warps=4, max_rows=8
            ),
        }
    assert parent_gb10 == {
        "active_sms": 46,
        "context_key": [True, 46],
        "single_wave": True,
        "occ_24_sk4": False,
        "auto_22_sk4": True,
        "auto_24_sk4": False,
    }

    sm120_props = SimpleNamespace(
        major=12,
        minor=0,
        multi_processor_count=188,
        shared_memory_per_multiprocessor=101376,
        regs_per_multiprocessor=65536,
    )
    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d: 120)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _d: 120)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: sm120_props)

    assert (
        dsmem.sm120_dsmem_auto_enabled(0, n_blocks=92, split_k=4, warps=4, max_rows=8)
        is True
    )
    with limit_active_sm_count(180, device=0):
        assert dsmem.sm120_dsmem_context_key(0) == (True, 180)
        assert (
            dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=92, split_k=4, warps=4, max_rows=8
            )
            is False
        )
        assert (
            dsmem.sm120_dsmem_auto_enabled(
                0, n_blocks=90, split_k=4, warps=4, max_rows=8
            )
            is True
        )

    pytest.importorskip("triton")
    probe_code = """
import json, multiprocessing, os, torch
os.environ["B12X_TC_GEMV_DSMEM_SPLIT"] = "1"
from b12x._lib import compile_pool, compiler
from b12x._lib.utils import device as device_utils, dsmem
from b12x.preparation import detect_device

activity = multiprocessing.Array("q", (0, 0), lock=False)
compile_pool._initialize_worker(
    0, (12, 1), "GPU-00000000-0000-0000-0000-000000000000", "NVIDIA GB10",
    46, 101376, 101376, activity, (), 48,
)
det = detect_device(0)
out = {
    "arch_key": [compiler._device_arch_key(0)[0], list(compiler._device_arch_key(0)[1]), compiler._device_arch_key(0)[2]],
    "num_sm": device_utils.get_num_sm(torch.device("cuda", 0)),
    "dev_active": device_utils.get_active_sm_count(0),
    "dev_visible": device_utils.get_visible_sm_count(0),
    "limit_none": device_utils.active_sm_count_limit(None),
    "limit_0": device_utils.active_sm_count_limit(0),
    "clamp_none": device_utils.clamp_sm_count(None, 48),
    "det_sm": det.identity.sm_count,
    "det_phys": det.physical_sm_count,
    "dsmem": {
        "active_sms": dsmem.get_active_sm_count(0),
        "context_key": list(dsmem.sm120_dsmem_context_key(0)),
        "single_wave": dsmem.sm120_dsmem_auto_requires_single_wave(0),
        "occ_24_sk4": dsmem.sm120_dsmem_occupancy_ok(0, n_blocks=24, num_splits=4),
        "auto_22_sk4": dsmem.sm120_dsmem_auto_enabled(0, n_blocks=22, split_k=4, warps=4, max_rows=8),
        "auto_24_sk4": dsmem.sm120_dsmem_auto_enabled(0, n_blocks=24, split_k=4, warps=4, max_rows=8),
    },
}
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        check=True,
        capture_output=True,
        text=True,
    )
    worker_gb10 = json.loads(proc.stdout.strip().splitlines()[-1])
    assert worker_gb10["arch_key"] == ["cuda", [12, 1], 46]
    assert worker_gb10["num_sm"] == 48
    assert worker_gb10["dev_active"] == 46
    assert worker_gb10["dev_visible"] == 46
    assert worker_gb10["limit_none"] == 46
    assert worker_gb10["limit_0"] == 46
    assert worker_gb10["clamp_none"] == 46
    assert worker_gb10["det_sm"] == 46
    assert worker_gb10["det_phys"] == 48
    assert worker_gb10["dsmem"] == parent_gb10


def test_dense_gemm_preparation_respects_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x._lib.dense_gemm import preparation as dense_prep
    from b12x._lib.utils.device import limit_active_sm_count

    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 48)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    with FakeTensorMode():
        dev = torch.device("cuda", 0)
        a = torch.empty((4096, 2048, 1), dtype=torch.float8_e4m3fn, device=dev)
        sfa = torch.empty((4096, 64, 1), dtype=torch.uint8, device=dev)
        b = torch.empty((2048, 2048, 1), dtype=torch.float8_e4m3fn, device=dev)
        sfb = torch.empty((2048, 64, 1), dtype=torch.uint8, device=dev)

        uncapped = dense_prep._lower_dense_gemm(
            (a, sfa),
            (b, sfb),
            ab_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            sf_vec_size=32,
            c_dtype="bfloat16",
        )
        assert uncapped.sm_count == 48

        with limit_active_sm_count(46, device=dev):
            capped = dense_prep._lower_dense_gemm(
                (a, sfa),
                (b, sfb),
                ab_dtype="float8_e4m3fn",
                sf_dtype="float8_e8m0fnu",
                sf_vec_size=32,
                c_dtype="bfloat16",
            )
            assert capped.sm_count == 46


@pytest.mark.parametrize("explicit", [False, True])
def test_device_arch_and_cache_keys_respect_limit_active_sm_count(
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    from b12x._lib.utils.device import limit_active_sm_count

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 0)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    probes = {"count": 0}

    def _props(_device):
        probes["count"] += 1
        return SimpleNamespace(major=12, minor=1, multi_processor_count=48)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _props)

    callable_ = object()
    spec = (
        compiler.KernelCompileSpec.from_facts("test.sm_budget", 1, ("rows", 8))
        if explicit
        else None
    )
    args = (
        callable_,
        test_device_arch_and_cache_keys_respect_limit_active_sm_count,
        (),
        {},
        spec,
    )

    uncapped_arch = compiler._device_arch_key(0)
    uncapped_disk = compiler._build_compile_disk_cache_key(*args)
    uncapped_mem = compiler._compile_memory_cache_key(*args)
    assert uncapped_arch == ("cuda", (12, 1), 48)
    assert compiler._DEVICE_ARCH_KEYS == {0: ("cuda", (12, 1), 48)}
    assert probes["count"] == 1

    with limit_active_sm_count(46, device=0):
        capped_arch = compiler._device_arch_key(0)
        capped_disk = compiler._build_compile_disk_cache_key(*args)
        capped_mem = compiler._compile_memory_cache_key(*args)
        assert capped_arch == ("cuda", (12, 1), 46)
        assert compiler._DEVICE_ARCH_KEYS == {0: ("cuda", (12, 1), 48)}
        assert capped_disk != uncapped_disk
        assert capped_mem != uncapped_mem

    assert compiler._device_arch_key(0) == ("cuda", (12, 1), 48)
    assert compiler._build_compile_disk_cache_key(*args) == uncapped_disk
    assert compiler._compile_memory_cache_key(*args) == uncapped_mem
    assert probes["count"] == 1

    with monkeypatch.context() as worker_mp:
        worker_mp.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
        worker_mp.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
        worker_mp.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        worker_mp.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
        compiler._configure_offline_compile_target(0, (12, 1), 46)
        assert compiler._device_arch_key(0) == ("cuda", (12, 1), 46)
        assert compiler._build_compile_disk_cache_key(*args) == capped_disk


def test_compile_pool_validates_and_propagates_physical_sm_count() -> None:
    from b12x._lib.compile_pool import CompilePool

    with pytest.raises(ValueError, match="physical_sm_count"):
        CompilePool(
            device_ordinal=0,
            compute_capability=(12, 1),
            device_uuid="GPU-00000000-0000-0000-0000-000000000000",
            product_name="NVIDIA GB10",
            sm_count=46,
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=101376,
            workers=1,
            physical_sm_count=45,
        )
