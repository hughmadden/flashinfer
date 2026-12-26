"""Regression tests for b12x comm spin-barrier min_compute_sms and Green Context occupancy."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import (
    get_num_sm,
    get_visible_sm_count,
    require_min_compute_sms,
    track_capture_min_compute_sms,
)


def _require_sm120() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")


def _stub_compile(recorded: list[tuple[object, ...]]):
    def fake_compile(*_args, **_kwargs):
        def raw(*call_args):
            recorded.append(call_args)

        return raw

    return fake_compile


def test_pcie_spin_barrier_launchers_record_min_compute_sms_and_reject_undersized_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.interleaved_topk import _cute as interleaved_topk_cute
    from b12x.comm.pcie import (
        _dcp_a2a_cute,
        _dcp_topk_cute,
        _hierarchical_cute,
        _island_rs_cute,
        _island_v4_mix,
        _island_v4_wide,
        _kimi_route_cute,
        _oneshot_cute,
        _ring_gather_cute,
        _runtime_gather_cute,
        _tp8_ro_fused_cute,
        _twoshot_bf16_cute,
        _twoshot_cute,
        _vocab_argmax_cute,
        _word_exchange,
    )

    active_sms = {"value": 188}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )

    fake_stream = 0
    for mod in (
        _island_v4_wide,
        _island_v4_mix,
        _island_rs_cute,
        _tp8_ro_fused_cute,
        _oneshot_cute,
        _twoshot_cute,
        _twoshot_bf16_cute,
        _dcp_a2a_cute,
        _dcp_topk_cute,
        _hierarchical_cute,
        _vocab_argmax_cute,
        _word_exchange,
        _runtime_gather_cute,
        _ring_gather_cute,
        _kimi_route_cute,
        interleaved_topk_cute,
    ):
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: fake_stream)
        if hasattr(mod, "cuda_stream_from_int_or_current"):
            monkeypatch.setattr(
                mod, "cuda_stream_from_int_or_current", lambda _s: fake_stream
            )
        if hasattr(mod, "b12x_compile"):
            monkeypatch.setattr(mod, "b12x_compile", _stub_compile([]))
        if hasattr(mod, "compile_kernel"):
            monkeypatch.setattr(mod, "compile_kernel", _stub_compile([]))

    monkeypatch.setattr(torch.cuda, "device", lambda _idx: pytest.MonkeyPatch.context())

    slabs16 = tuple(256 * (i + 1) for i in range(16))
    slabs8 = tuple(256 * (i + 1) for i in range(8))

    cases: list[tuple[str, int, object]] = []

    # _island_v4_wide
    _island_v4_wide.get_island_resnorm7168_wide_launcher.cache_clear()
    _island_v4_wide.get_island_norm3584_wide_launcher.cache_clear()
    _island_v4_wide.get_island_mix7168_wide_launcher.cache_clear()
    try:
        r_wide_res = _island_v4_wide.get_island_resnorm7168_wide_launcher(
            0, 48, 0, blocks=64
        )
        cases.append(
            (
                "island_v4_resnorm7168_wide",
                64,
                lambda fn=r_wide_res: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    64,
                ),
            )
        )
        r_wide_n3584 = _island_v4_wide.get_island_norm3584_wide_launcher(
            0, 40, 0, blocks=48
        )
        cases.append(
            (
                "island_v4_norm3584_wide",
                48,
                lambda fn=r_wide_n3584: fn(
                    slabs16, 16, 32, 48, 64, 256, 512, 768, 1024, 1e-6, 48
                ),
            )
        )
        r_wide_mix = _island_v4_wide.get_island_mix7168_wide_launcher(
            0, 48, 2, 0, 1, False, False, 0, blocks=60
        )
        cases.append(
            (
                "island_v4_mix7168_wide",
                60,
                lambda fn=r_wide_mix: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    1e-6,
                    60,
                ),
            )
        )

        # _island_v4_mix
        _island_v4_mix.get_island_mix7168_launcher.cache_clear()
        r_mix = _island_v4_mix.get_island_mix7168_launcher(
            0, 8, 2, 0, 1, False, False, 0, blocks=40
        )
        cases.append(
            (
                "island_v4_mix7168",
                40,
                lambda fn=r_mix: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    1e-6,
                    40,
                ),
            )
        )

        # _island_rs_cute
        _island_rs_cute.get_island_rs_launcher.cache_clear()
        _island_rs_cute.get_island_norm3584_launcher.cache_clear()
        _island_rs_cute.get_island_resnorm7168_launcher.cache_clear()
        r_rs = _island_rs_cute.get_island_rs_launcher(16, 0, 0)
        cases.append(
            (
                "island_rs",
                32,
                lambda fn=r_rs: fn(slabs16, 16, 32, 256, 512, 768, 1024, 7168, 32),
            )
        )
        r_n3584 = _island_rs_cute.get_island_norm3584_launcher(0, 8, 0, blocks=24)
        cases.append(
            (
                "island_v4_norm3584",
                24,
                lambda fn=r_n3584: fn(
                    slabs16, 16, 32, 48, 64, 256, 512, 768, 1024, 1e-6, 24
                ),
            )
        )
        r_res7168 = _island_rs_cute.get_island_resnorm7168_launcher(0, 8, 0, blocks=28)
        cases.append(
            (
                "island_v4_resnorm7168",
                28,
                lambda fn=r_res7168: fn(
                    slabs16,
                    16,
                    32,
                    48,
                    64,
                    80,
                    256,
                    512,
                    768,
                    1024,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    28,
                ),
            )
        )

        # _tp8_ro_fused_cute (grid = ab + rows)
        _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher.cache_clear()
        _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher.cache_clear()
        _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher.cache_clear()
        r_tp8_mix = _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher(
            0, 16, 12, 256, "remote_push_full", True, 0, 2, 0, 1, False, False, 0
        )
        cases.append(
            (
                "tp8_ro_mix7168",
                28,
                lambda fn=r_tp8_mix: fn(
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    144,
                    160,
                    176,
                    1024,
                    2048,
                    7168,
                    7168,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    1e-6,
                    0,
                ),
            )
        )
        r_tp8_n3584 = _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher(
            0, 12, 8, 256, "remote_push_full", True, 0, 0
        )
        cases.append(
            (
                "tp8_ro_norm3584",
                20,
                lambda fn=r_tp8_n3584: fn(
                    16, 32, 48, 64, 80, 96, 112, 1024, 2048, 1e-6, 0
                ),
            )
        )
        r_tp8_res = _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher(
            0, 20, 16, 256, "remote_push_full", True, 0, 0
        )
        cases.append(
            (
                "tp8_ro_resnorm7168",
                36,
                lambda fn=r_tp8_res: fn(
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    1024,
                    2048,
                    7168,
                    7168,
                    7168,
                    1e-6,
                    0,
                ),
            )
        )

        # _oneshot_cute
        _oneshot_cute.get_oneshot_launcher.cache_clear()
        _oneshot_cute.get_fused_oneshot_launcher.cache_clear()
        r_one = _oneshot_cute.get_oneshot_launcher(
            "bfloat16", 4, 0, True, True, 0, "pull", 256, 0
        )
        cases.append(
            (
                "pcie_oneshot",
                36,
                lambda fn=r_one: fn(16, 32, 48, 64, 512, 0, 0, 0, 0, 0, 0, 36),
            )
        )
        r_fused = _oneshot_cute.get_fused_oneshot_launcher(
            "bfloat16", 4, 0, "stage_pull", False, False, True, 0, 256, 0
        )
        cases.append(
            (
                "pcie_oneshot_fused",
                44,
                lambda fn=r_fused: fn(
                    16, 32, 48, 64, 80, 96, 112, 640, 4, 1, 2560, 0, 1e-6, 44
                ),
            )
        )

        # _twoshot_cute + _twoshot_bf16_cute
        _twoshot_cute.get_twoshot_launcher.cache_clear()
        r_ts = _twoshot_cute.get_twoshot_launcher(
            "reduce_scatter", 4, 0, True, 0, 256, 128, 0
        )
        cases.append(
            (
                "pcie_twoshot",
                64,
                lambda fn=r_ts: fn(
                    16, 32, slabs8, slabs8, 64, 0, 8, 0, 1, 256, 4, 128, 64
                ),
            )
        )
        _twoshot_bf16_cute.get_twoshot_bf16_launcher.cache_clear()
        _twoshot_bf16_cute.get_twoshot_bf16_allreduce_launcher.cache_clear()
        r_ts16 = _twoshot_bf16_cute.get_twoshot_bf16_launcher(
            "reduce_scatter", 4, 0, True, 0, 256, 128, 0
        )
        cases.append(
            (
                "pcie_twoshot_bf16",
                56,
                lambda fn=r_ts16: fn(16, slabs16, slabs16, 64, 0, 8, 256, 64, 256, 56),
            )
        )
        r_ts16_ar = _twoshot_bf16_cute.get_twoshot_bf16_allreduce_launcher(
            4, 0, True, 0, 256, 128, 0
        )
        cases.append(
            (
                "pcie_twoshot_bf16_ar",
                52,
                lambda fn=r_ts16_ar: fn(
                    16, slabs16, slabs16, 64, 0, 256, 512, 64, 256, 52
                ),
            )
        )

        # _dcp_a2a_cute + _dcp_topk_cute
        _dcp_a2a_cute._get_compiled_lse_reduce_scatter.cache_clear()
        _dcp_a2a_cute._get_compiled_all_gather_heads.cache_clear()
        _dcp_a2a_cute._get_compiled_all_gather_pair.cache_clear()
        r_lse = _dcp_a2a_cute._get_compiled_lse_reduce_scatter(
            4, 0, "bfloat16", 256, True
        )
        cases.append(
            (
                "pcie_dcp_lse",
                64,
                lambda fn=r_lse: fn(
                    16,
                    32,
                    48,
                    slabs8[:4],
                    slabs8[:4],
                    256,
                    4,
                    16,
                    128,
                    2048,
                    128,
                    512,
                    128,
                    True,
                    1,
                    64,
                ),
            )
        )
        r_agh = _dcp_a2a_cute._get_compiled_all_gather_heads(4, 0, 256, True)
        cases.append(
            (
                "pcie_dcp_agh",
                48,
                lambda fn=r_agh: fn(
                    16, 32, slabs8[:4], slabs8[:4], 4, 4, 128, 2, 1, 48
                ),
            )
        )
        r_agp = _dcp_a2a_cute._get_compiled_all_gather_pair(
            4, 0, 256, True, False, row_blocks=32
        )
        cases.append(
            (
                "pcie_dcp_agp",
                24,
                lambda fn=r_agp: fn(
                    16, 32, 48, 64, 80, 96, slabs8[:4], slabs8[:4], 24, 32, 16, 1
                ),
            )
        )
        _dcp_topk_cute._get_compiled_topk_stage.cache_clear()
        r_topk = _dcp_topk_cute._get_compiled_topk_stage(4, 0, 8, 256)
        cases.append(
            (
                "pcie_dcp_topk",
                40,
                lambda fn=r_topk: fn(
                    16, 32, None, slabs8[:4], slabs8[:4], 4, 64, 40, False
                ),
            )
        )

        # _hierarchical_cute, _vocab_argmax_cute, _word_exchange, _runtime_gather_cute, _ring_gather_cute, _kimi_route_cute, interleaved_topk
        _hierarchical_cute.get_hierarchical_launcher.cache_clear()
        r_hier = _hierarchical_cute.get_hierarchical_launcher(16, 0, 0)
        cases.append(
            (
                "pcie_hierarchical",
                32,
                lambda fn=r_hier: fn(
                    slabs16, 16, 32, 256, 512, 768, 1024, 1280, 1536, 4096, 32
                ),
            )
        )
        _vocab_argmax_cute.get_vocab_argmax_launcher.cache_clear()
        r_va = _vocab_argmax_cute.get_vocab_argmax_launcher(
            8, 0, 0, wait_nanosleep_cycles=0
        )
        cases.append(
            (
                "pcie_vocab_argmax",
                8,
                lambda fn=r_va: fn(slabs8, 16, 32, 48, 1024, 1024, 1024, 8),
            )
        )
        _word_exchange.compile_word_exchange.cache_clear()
        r_wx = _word_exchange.compile_word_exchange(0, 4, 1024, 256, 16, 128)
        cases.append(
            (
                "pcie_word_exchange",
                16,
                lambda fn=r_wx: fn(16, 32, slabs8[:4], 4096, 256, 512, 8),
            )
        )
        _runtime_gather_cute.compile_selected_gather.cache_clear()
        r_sg_phased = _runtime_gather_cute.compile_selected_gather(
            8, 0, 128, 256, 8, 1, "phased_barrier"
        )
        cases.append(
            (
                "pcie_selected_gather_phased",
                8,
                lambda fn=r_sg_phased: fn(
                    16, 65536, 32, slabs8, slabs8, 2, 4096, 0, 512
                ),
            )
        )
        r_sg_ring = _runtime_gather_cute.compile_selected_gather(
            8, 0, 128, 128, 8, 1, "ring"
        )
        cases.append(
            (
                "pcie_selected_gather_ring",
                8,
                lambda fn=r_sg_ring: fn(16, 65536, 32, slabs8, slabs8, 2, 4096, 0, 512),
            )
        )
        _ring_gather_cute.compile_varlen_ring.cache_clear()
        r_vr = _ring_gather_cute.compile_varlen_ring(8, 0, 4096, 1024)
        cases.append(
            ("pcie_varlen_ring", 8, lambda fn=r_vr: fn(16, 32, slabs8, slabs8, 4096))
        )
        _kimi_route_cute.compile_row_route_tp8.cache_clear()
        _kimi_route_cute.compile_row_route.cache_clear()
        r_kr8 = _kimi_route_cute.compile_row_route_tp8(0, True, rows=12)
        cases.append(
            (
                "pcie_kimi_route_tp8",
                12,
                lambda fn=r_kr8: fn(16, 32, 48, 64, 80, 96, 112, slabs8, slabs8, 1),
            )
        )
        r_kr16 = _kimi_route_cute.compile_row_route(0, True, rows=16)
        cases.append(
            (
                "pcie_kimi_route_tp16",
                16,
                lambda fn=r_kr16: fn(16, 32, 48, 64, 80, 96, 112, slabs16, slabs16, 1),
            )
        )
        interleaved_topk_cute.compile_interleaved_topk_slots.cache_clear()
        r_itk = interleaved_topk_cute.compile_interleaved_topk_slots(4, 0)
        dummy = torch.zeros((18, 4), dtype=torch.int32)
        cases.append(
            (
                "pcie_interleaved_topk",
                18,
                lambda fn=r_itk, t=dummy: fn(
                    t, t, t, t, t, t, t, slabs8[:4], slabs8[:4], 256, 0, 4
                ),
            )
        )

        for name, expected_sms, invoke in cases:
            active_sms["value"] = 188
            with track_capture_min_compute_sms() as tracker:
                invoke()
            assert tracker["min_compute_sms"] == expected_sms, (
                f"{name}: expected min_compute_sms={expected_sms}, got {tracker['min_compute_sms']}"
            )

            active_sms["value"] = expected_sms - 1
            with track_capture_min_compute_sms() as rejected_tracker:
                with pytest.raises(ValueError, match="co-resident SMs"):
                    invoke()
            assert rejected_tracker["min_compute_sms"] == 0, (
                f"{name}: rejected launch must not record min_compute_sms"
            )
    finally:
        for fn in (
            _island_v4_wide.get_island_resnorm7168_wide_launcher,
            _island_v4_wide.get_island_norm3584_wide_launcher,
            _island_v4_wide.get_island_mix7168_wide_launcher,
            _island_v4_mix.get_island_mix7168_launcher,
            _island_rs_cute.get_island_rs_launcher,
            _island_rs_cute.get_island_norm3584_launcher,
            _island_rs_cute.get_island_resnorm7168_launcher,
            _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher,
            _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher,
            _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher,
            _oneshot_cute.get_oneshot_launcher,
            _oneshot_cute.get_fused_oneshot_launcher,
            _twoshot_cute.get_twoshot_launcher,
            _twoshot_bf16_cute.get_twoshot_bf16_launcher,
            _twoshot_bf16_cute.get_twoshot_bf16_allreduce_launcher,
            _dcp_a2a_cute._get_compiled_lse_reduce_scatter,
            _dcp_a2a_cute._get_compiled_all_gather_heads,
            _dcp_a2a_cute._get_compiled_all_gather_pair,
            _dcp_topk_cute._get_compiled_topk_stage,
            _hierarchical_cute.get_hierarchical_launcher,
            _vocab_argmax_cute.get_vocab_argmax_launcher,
            _word_exchange.compile_word_exchange,
            _runtime_gather_cute.compile_selected_gather,
            _ring_gather_cute.compile_varlen_ring,
            _kimi_route_cute.compile_row_route_tp8,
            _kimi_route_cute.compile_row_route,
            interleaved_topk_cute.compile_interleaved_topk_slots,
        ):
            fn.cache_clear()


def test_roce_spin_barrier_launchers_record_min_compute_sms_and_reject_undersized_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.roce import (
        _allgather_cute,
        _oneshot_cute,
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _twoshot_cute,
        _varlen_cute,
    )

    active_sms = {"value": 48}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )

    for mod in (
        _oneshot_cute,
        _ring2_cute,
        _twoshot_cute,
        _allgather_cute,
        _scatter_gather_cute,
        _ring_scatter_gather_cute,
        _varlen_cute,
    ):
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(mod, "b12x_compile", _stub_compile([]))
        mod.get_launcher.cache_clear()

    try:
        r_one = _oneshot_cute.get_launcher("bfloat16", 4, 0, 512, 2, 64, 1, 0)
        r_r2 = _ring2_cute.get_launcher("bfloat16", 4, 0, 512, 2, 64, 1, 0)
        r_ts = _twoshot_cute.get_launcher("bfloat16", 4, 0, 512, 64, 1, 8, 0)
        r_ag = _allgather_cute.get_launcher(4, 0, 512, 2, 64, 1, 0)
        r_sg = _scatter_gather_cute.get_launcher(
            "reduce_scatter", "bfloat16", 4, 0, 512, 64, 1, 8, 0
        )
        r_rsg = _ring_scatter_gather_cute.get_launcher(
            "ring_rsag", "bfloat16", 4, 0, 512, 64, 1, 8, 0
        )
        r_vl = _varlen_cute.get_launcher(4, 0, 512, 64, 1, 8, 0)

        cases = [
            (
                "roce_oneshot",
                8,
                lambda: r_one(
                    16, 32, 64, 1024, 64, 128, 192, 256, 4096, 16, 32, 48, 64, 1000, 8
                ),
            ),
            (
                "roce_ring2",
                4,
                lambda: r_r2(
                    16,
                    16,
                    32,
                    0,
                    64,
                    1024,
                    64,
                    128,
                    192,
                    256,
                    4096,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    1000,
                    4,
                ),
            ),
            (
                "roce_twoshot",
                6,
                lambda: r_ts(
                    16,
                    32,
                    64,
                    1024,
                    16,
                    4,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    6,
                ),
            ),
            (
                "roce_allgather",
                8,
                lambda: r_ag(
                    16,
                    32,
                    16,
                    256,
                    16,
                    64,
                    128,
                    192,
                    256,
                    4096,
                    16,
                    32,
                    48,
                    64,
                    1000,
                    8,
                ),
            ),
            (
                "roce_scatter_gather",
                4,
                lambda: r_sg(
                    16,
                    32,
                    64,
                    1024,
                    16,
                    4,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
            (
                "roce_ring_scatter_gather",
                4,
                lambda: r_rsg(
                    16,
                    32,
                    64,
                    1024,
                    16,
                    4,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
            (
                "roce_varlen",
                4,
                lambda: r_vl(
                    16, 32, 48, 64, 1024, 1, 16, 64, 128, 1024, 256, 16, 32, 48, 1000, 4
                ),
            ),
        ]

        for name, expected_sms, invoke in cases:
            active_sms["value"] = 48
            with track_capture_min_compute_sms() as tracker:
                invoke()
            assert tracker["min_compute_sms"] == expected_sms, (
                f"{name}: expected min_compute_sms={expected_sms}, got {tracker['min_compute_sms']}"
            )

            active_sms["value"] = expected_sms - 1
            with track_capture_min_compute_sms() as rejected_tracker:
                with pytest.raises(ValueError, match="co-resident SMs"):
                    invoke()
            assert rejected_tracker["min_compute_sms"] == 0, (
                f"{name}: rejected launch must not record min_compute_sms"
            )
    finally:
        for mod in (
            _oneshot_cute,
            _ring2_cute,
            _twoshot_cute,
            _allgather_cute,
            _scatter_gather_cute,
            _ring_scatter_gather_cute,
            _varlen_cute,
        ):
            mod.get_launcher.cache_clear()


def test_residency_and_capability_checks_respect_green_context_sm_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _dma_kernels, island_row
    from b12x.comm.pcie.pcie_oneshot import _require_full_grid_residency

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=188),
    )
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, stream=None: 32
    )
    assert get_visible_sm_count(torch.device("cuda", 0)) == 32
    with pytest.raises(RuntimeError, match="requires at least 64 visible SMs"):
        _require_full_grid_residency(
            owner="test green context",
            required_sms=64,
            device=torch.device("cuda", 0),
            exchange_group=None,
        )

    # Verify DmaKernels.dma_wait_flag and TP8RoRowReduction.resolve_slot emit and enforce SM floors.
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: 32,
    )
    monkeypatch.setattr(_dma_kernels, "current_cuda_stream", lambda: 0)

    called = []
    dma = _dma_kernels.DmaKernels.__new__(_dma_kernels.DmaKernels)
    dma._launchers = SimpleNamespace(wait_flag=lambda *args: called.append(args))
    with track_capture_min_compute_sms() as dma_tracker:
        dma.dma_wait_flag(64, 128)
    assert dma_tracker["min_compute_sms"] == 1
    assert len(called) == 1

    fake_state = SimpleNamespace(
        device_slot_selection=True,
        slot_bias=0,
        eager_tables=(64,),
        signal_table_address=128,
    )
    fake_owner = SimpleNamespace(
        device=torch.device("cuda", 0),
        _ptr=0,
        _ext=SimpleNamespace(_state=lambda _p: fake_state),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp8_row = island_row.TP8RoRowReduction(
        owner=fake_owner,
        width=7168,
        rows=12,
        transport="remote_push_full",
        plain_region_packs=64,
        plain_capacity_packs=128,
        ar_blocks=16,
        ar_threads=256,
    )
    with track_capture_min_compute_sms() as tp8_tracker:
        assert tp8_row.resolve_slot() == (True, 0, 0, 64, 128)
    assert tp8_tracker["min_compute_sms"] == 28

    tp8_oversized = island_row.TP8RoRowReduction(
        owner=fake_owner,
        width=7168,
        rows=12,
        transport="remote_push_full",
        plain_region_packs=64,
        plain_capacity_packs=128,
        ar_blocks=24,
        ar_threads=256,
    )
    with pytest.raises(ValueError, match="co-resident SMs"):
        tp8_oversized.resolve_slot()


def test_active_green_ctx_sm_count_rejects_unrecognized_stream_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )

    class _BadStreamWrapper:
        pass

    with pytest.raises(TypeError):
        device_utils._active_green_ctx_sm_count(0, stream=_BadStreamWrapper())

    with pytest.raises(TypeError):
        require_min_compute_sms(
            1,
            device=torch.device("cuda", 0),
            stream=_BadStreamWrapper(),
            owner="bad stream test",
        )


def test_multi_channel_pool_capture_enforces_and_records_full_grid_floors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import pcie_dcp_a2a, pcie_oneshot

    # _payload_ready_capability divides visible SMs across max_concurrent_channels.
    monkeypatch.setattr(
        pcie_oneshot,
        "_broadcast_gather_object",
        lambda value, _group: [value, value],
    )
    for visible_sms, max_channels, expected in (
        (188, 2, (True, 64)),
        (108, 2, (True, 54)),
        (96, 2, (True, 48)),
        (64, 2, (False, pcie_oneshot.ONESHOT_REQUIRED_SMS)),
    ):
        monkeypatch.setattr(
            pcie_oneshot,
            "_run_collective_preallocation_setup",
            lambda **kwargs: kwargs["setup"](),
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
        monkeypatch.setattr(
            pcie_oneshot,
            "get_visible_sm_count",
            lambda _dev, _sms=visible_sms: _sms,
        )
        assert (
            pcie_oneshot._payload_ready_capability(
                device=torch.device("cuda", 0),
                exchange_group=object(),
                world_size=2,
                max_concurrent_channels=max_channels,
            )
            == expected
        )

    active_sms = {"value": 128}
    seen_streams: list[object] = []
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )

    def fake_active_sm_count(_dev=None, stream=None, available_sms=None):
        seen_streams.append(stream)
        return int(available_sms) if available_sms is not None else active_sms["value"]

    monkeypatch.setattr(device_utils, "get_active_sm_count", fake_active_sm_count)

    fake_stream = SimpleNamespace(cuda_stream=4096)

    class _FakeChannel:
        def _bind_stream_key(self, _stream_key) -> None:
            pass

        def capture(self, stream=None):
            return nullcontext(self)

        def close(self) -> None:
            pass

    monkeypatch.setattr(pcie_oneshot, "_current_stream_key", lambda _d, _s=None: 4096)
    monkeypatch.setattr(pcie_oneshot, "_is_current_stream_capturing", lambda _d: False)
    oneshot_pool = pcie_oneshot.PCIeOneshotAllReducePool(
        rank=0,
        world_size=2,
        device=torch.device("cuda", 0),
        max_concurrent_channels=2,
        channel_factory=lambda _stream_key: _FakeChannel(),
    )
    oneshot_pool._payload_ready_max_blocks = 64

    with track_capture_min_compute_sms() as ok_tracker:
        with oneshot_pool.capture(stream=fake_stream):
            pass
    assert ok_tracker["min_compute_sms"] == 128
    assert seen_streams[-1] is fake_stream

    active_sms["value"] = 96
    with track_capture_min_compute_sms() as fail_tracker:
        with pytest.raises(ValueError, match="co-resident SMs"):
            with oneshot_pool.capture(stream=fake_stream):
                pass
    assert fail_tracker["min_compute_sms"] == 0
    assert oneshot_pool._capture_channel_stack == []
    assert oneshot_pool._channels == {}

    oneshot_pool._payload_ready_max_blocks = 48
    with track_capture_min_compute_sms() as capped_tracker:
        with oneshot_pool.capture(stream=fake_stream):
            pass
    assert capped_tracker["min_compute_sms"] == 96

    monkeypatch.setattr(pcie_dcp_a2a, "_current_stream_key", lambda _d, _s=None: 4096)
    monkeypatch.setattr(pcie_dcp_a2a, "_is_current_stream_capturing", lambda _d: False)
    dcp_pool = pcie_dcp_a2a.PCIeDCPA2APool(
        rank=0,
        world_size=2,
        max_batch_size=8,
        total_heads=16,
        head_dim=64,
        device=torch.device("cuda", 0),
        max_concurrent_channels=2,
        block_limit=64,
        channel_factory=lambda _stream_key: _FakeChannel(),
    )

    active_sms["value"] = 128
    with track_capture_min_compute_sms() as dcp_ok_tracker:
        with dcp_pool.capture(stream=fake_stream):
            pass
    assert dcp_ok_tracker["min_compute_sms"] == 128
    assert seen_streams[-1] is fake_stream

    active_sms["value"] = 96
    with track_capture_min_compute_sms() as dcp_fail_tracker:
        with pytest.raises(ValueError, match="co-resident SMs"):
            with dcp_pool.capture(stream=fake_stream):
                pass
    assert dcp_fail_tracker["min_compute_sms"] == 0
    assert dcp_pool._capture_channel_stack == []
    assert dcp_pool._channels == {}

    # A 2-channel DCP pool on a 36-SM RTX 5060 Ti with block_limit=16 needs 32 SMs,
    # and an unpinned pool checks each launched grid * max_concurrent_channels.
    dcp_pool_16 = pcie_dcp_a2a.PCIeDCPA2APool(
        rank=0,
        world_size=2,
        max_batch_size=8,
        total_heads=16,
        head_dim=64,
        device=torch.device("cuda", 0),
        max_concurrent_channels=2,
        block_limit=16,
        channel_factory=lambda _stream_key: _FakeChannel(),
    )
    active_sms["value"] = 36
    with track_capture_min_compute_sms() as dcp_36_tracker:
        with dcp_pool_16.capture(stream=fake_stream):
            pass
    assert dcp_36_tracker["min_compute_sms"] == 32

    dcp_pool_unpinned = pcie_dcp_a2a.PCIeDCPA2APool(
        rank=0,
        world_size=2,
        max_batch_size=8,
        total_heads=16,
        head_dim=64,
        device=torch.device("cuda", 0),
        max_concurrent_channels=2,
        channel_factory=lambda _stream_key: _FakeChannel(),
    )
    with track_capture_min_compute_sms() as dcp_unpinned_tracker:
        with dcp_pool_unpinned.capture(stream=fake_stream) as ch:
            assert ch._max_concurrent_channels == 2
            ch.device = torch.device("cuda", 0)
            with pcie_dcp_a2a.PCIeDCPA2A._concurrent_residency_scope(ch):
                require_min_compute_sms(
                    16,
                    device=ch.device,
                    stream=fake_stream,
                    owner="PCIe dcp_a2a.all_gather_heads",
                )
    assert dcp_unpinned_tracker["min_compute_sms"] == 32

    with pytest.raises(ValueError, match="requires 40 co-resident SMs.*exposes 36"):
        with dcp_pool_unpinned.capture(stream=fake_stream) as ch:
            ch.device = torch.device("cuda", 0)
            with pcie_dcp_a2a.PCIeDCPA2A._concurrent_residency_scope(ch):
                require_min_compute_sms(
                    20,
                    device=ch.device,
                    stream=fake_stream,
                    owner="PCIe dcp_a2a.all_gather_heads",
                )

    # Unpinned pool capture still enforces the 1 * max_concurrent_channels floor at entry.
    with track_capture_min_compute_sms() as dcp_empty_tracker:
        with dcp_pool_unpinned.capture(stream=fake_stream):
            pass
    assert dcp_empty_tracker["min_compute_sms"] == 2

    active_sms["value"] = 1
    with pytest.raises(ValueError, match="requires 2 co-resident SMs.*exposes 1"):
        with dcp_pool_unpinned.capture(stream=fake_stream):
            pass
    assert dcp_pool_unpinned._capture_channel_stack == []


def test_island_copy_checks_min_compute_sms_once_per_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _island_copy

    active_sms = {"value": 16}
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )

    require_calls: list[tuple[int, object, str]] = []

    def spy_require(
        required_sms: int,
        *,
        device=None,
        stream=None,
        available_sms=None,
        owner: str = "spin-barrier collective",
    ) -> None:
        require_calls.append((int(required_sms), stream, owner))
        require_min_compute_sms(
            required_sms,
            device=device,
            stream=stream,
            available_sms=available_sms,
            owner=owner,
        )

    monkeypatch.setattr(_island_copy, "require_min_compute_sms", spy_require)
    monkeypatch.setattr(
        _island_copy, "cuda_stream_from_int_or_current", lambda raw: int(raw or 0)
    )
    monkeypatch.setattr(_island_copy, "_compile", _stub_compile([]))

    class _FakeEvent:
        def record(self, _stream) -> None:
            pass

    class _FakeStream:
        def __init__(self, handle: int) -> None:
            self.cuda_stream = handle
            self.device = torch.device("cuda", 0)

        def wait_event(self, _ev) -> None:
            pass

    class _FakeIPC:
        def cudaMemcpyAsync(self, _dst, _src, _nbytes, _stream) -> None:
            pass

    main_stream = _FakeStream(101)
    transport_stream = _FakeStream(202)
    link = SimpleNamespace(
        stream=transport_stream,
        started=_FakeEvent(),
        finished=_FakeEvent(),
        ipc=_FakeIPC(),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_stream)
    slabs16 = tuple(256 * (i + 1) for i in range(16))

    _island_copy.get_packet_programs.cache_clear()
    try:
        programs = _island_copy.get_packet_programs(0, 256, 0)
        with track_capture_min_compute_sms() as pkt_tracker:
            programs.run(
                link,
                slabs16,
                16,
                32,
                0,
                4096,
                8192,
                256,
                128,
                8,
                stream=None,
            )
        assert pkt_tracker["min_compute_sms"] == 1
        assert len(require_calls) == 1
        assert require_calls[0][0] == 1

        require_calls.clear()
        rendezvous_calls: list[tuple[object, ...]] = []
        rendezvous3_calls: list[tuple[object, ...]] = []
        with track_capture_min_compute_sms() as ctx_tracker:
            ctx = _island_copy._setup_packet_context(
                0,
                link,
                slabs16,
                8192,
                256,
                8,
                8,
                None,
                0,
                lambda *args: rendezvous_calls.append(args),
                lambda *args: rendezvous3_calls.append(args),
            )
            barrier, barrier_local, barrier_cross = ctx[-3:]
            barrier()
            barrier_local()
            barrier_cross()
            barrier()
        assert ctx_tracker["min_compute_sms"] == 1
        assert len(require_calls) == 1
        assert len(rendezvous_calls) == 2
        assert len(rendezvous3_calls) == 2

        active_sms["value"] = 0
        with track_capture_min_compute_sms() as rej_pkt_tracker:
            with pytest.raises(ValueError, match="co-resident SMs"):
                programs.run(
                    link,
                    slabs16,
                    16,
                    32,
                    0,
                    4096,
                    8192,
                    256,
                    128,
                    8,
                    stream=None,
                )
        assert rej_pkt_tracker["min_compute_sms"] == 0

        with track_capture_min_compute_sms() as rej_ctx_tracker:
            with pytest.raises(ValueError, match="co-resident SMs"):
                _island_copy._setup_packet_context(
                    0,
                    link,
                    slabs16,
                    8192,
                    256,
                    8,
                    8,
                    None,
                    0,
                    lambda *_args: None,
                    lambda *_args: None,
                )
        assert rej_ctx_tracker["min_compute_sms"] == 0
    finally:
        _island_copy.get_packet_programs.cache_clear()


def test_row_reduction_arguments_tp8_stream_and_dma_wait_add_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _dma_kernels, island_row, pcie_island_rs

    active_sms = {"value": 32}
    seen_streams: list[object] = []
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def fake_active_sm_count(_dev=None, stream=None, available_sms=None):
        seen_streams.append(stream)
        return int(available_sms) if available_sms is not None else active_sms["value"]

    monkeypatch.setattr(device_utils, "get_active_sm_count", fake_active_sm_count)
    monkeypatch.setattr(pcie_island_rs, "_validate_output_overlap", lambda _s, _d: None)

    fake_stream = SimpleNamespace(cuda_stream=8192)
    cuda_dev = torch.device("cuda", 0)

    class _FakeTensor:
        def __init__(self, ptr: int, shape: tuple[int, int]) -> None:
            self._ptr = ptr
            self.shape = shape
            self.dtype = torch.bfloat16
            self.device = cuda_dev

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return True

    row_owner = SimpleNamespace(
        rank=0,
        blocks=16,
        device=cuda_dev,
        _slab_ptrs=tuple(256 * (i + 1) for i in range(16)),
        stage_offset=64,
        part_offset=128,
        final_offset=256,
        quarter_capacity=512,
        should_allreduce=lambda _t: True,
    )
    row_red = island_row.RowReduction(
        owner=row_owner,
        width=7168,
        rows=4,
    )
    src = _FakeTensor(1024, (4, 7168))
    dst = _FakeTensor(2048, (4, 7168))

    with track_capture_min_compute_sms() as row_tracker:
        args = row_red.arguments(src, dst, stream=fake_stream)
    assert len(args) == 12
    assert row_tracker["min_compute_sms"] == 16
    assert seen_streams[-1] is fake_stream

    active_sms["value"] = 15
    with track_capture_min_compute_sms() as row_rej_tracker:
        with pytest.raises(ValueError, match="co-resident SMs"):
            row_red.arguments(src, dst, stream=fake_stream)
    assert row_rej_tracker["min_compute_sms"] == 0

    # TP8RoRowReduction.resolve_slot must reject before mutating eager_slot / device_slot_selection.
    eager_state = SimpleNamespace(
        device_slot_selection=False,
        slot_bias=0,
        eager_slot=0,
        eager_tables=(64,),
        signal_table_address=128,
    )
    tp8_owner = SimpleNamespace(
        device=cuda_dev,
        _ptr=0,
        _ext=SimpleNamespace(_state=lambda _p: eager_state),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp8_row = island_row.TP8RoRowReduction(
        owner=tp8_owner,
        width=7168,
        rows=12,
        transport="remote_push_full",
        plain_region_packs=64,
        plain_capacity_packs=128,
        ar_blocks=16,
        ar_threads=256,
    )
    active_sms["value"] = 27
    with pytest.raises(ValueError, match="co-resident SMs"):
        tp8_row.resolve_slot(stream=fake_stream)
    assert seen_streams[-1] is fake_stream
    assert eager_state.eager_slot == 0
    assert eager_state.device_slot_selection is False

    active_sms["value"] = 28
    with track_capture_min_compute_sms() as tp8_ok_tracker:
        assert tp8_row.resolve_slot(stream=fake_stream) == (False, 0, 0, 64, 128)
    assert tp8_ok_tracker["min_compute_sms"] == 28
    assert eager_state.eager_slot == 1

    # DmaKernels.dma_add guards wait_add (wait is not None) without affecting plain add.
    monkeypatch.setattr(_dma_kernels, "current_cuda_stream", lambda: fake_stream)
    add_calls: list[tuple[object, ...]] = []
    wait_add_calls: list[tuple[object, ...]] = []
    dma = _dma_kernels.DmaKernels.__new__(_dma_kernels.DmaKernels)
    dma._launchers = SimpleNamespace(
        add=(lambda *args: add_calls.append(args),),
        wait_add=(lambda *args: wait_add_calls.append(args),),
    )

    active_sms["value"] = 1
    with track_capture_min_compute_sms() as plain_add_tracker:
        dma.dma_add(1024, 2048, 3072, 64, 0, wait=None)
    assert plain_add_tracker["min_compute_sms"] == 0
    assert len(add_calls) == 1

    with track_capture_min_compute_sms() as wait_add_tracker:
        dma.dma_add(1024, 2048, 3072, 64, 0, wait=(64, 128, 192))
    assert wait_add_tracker["min_compute_sms"] == 1
    assert len(wait_add_calls) == 1
    assert seen_streams[-1] is fake_stream

    active_sms["value"] = 0
    with track_capture_min_compute_sms() as wait_add_rej_tracker:
        with pytest.raises(ValueError, match="co-resident SMs"):
            dma.dma_add(1024, 2048, 3072, 64, 0, wait=(64, 128, 192))
    assert wait_add_rej_tracker["min_compute_sms"] == 0
    assert len(wait_add_calls) == 1


def test_dma_wait_add_uses_launch_partition_and_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _dma_kernels as dma

    # Exercise the real stream-handle conversion and SM guard. Only the CUDA
    # queries and the final kernel launch need stand-ins on a CPU test host.
    ordinal = 1
    stream = SimpleNamespace(cuda_stream=8192)
    green_sms = None
    devices = {1: (8, 9, 114), 0: (12, 0, 188)}
    queries = []
    calls = []

    def properties(device):
        index = device.index if isinstance(device, torch.device) else device
        major, minor, sms = devices[index]
        return SimpleNamespace(major=major, minor=minor, multi_processor_count=sms)

    def partition(index, *, stream):
        queries.append((index, int(stream)))
        return green_sms

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: ordinal)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", partition)
    monkeypatch.setattr(device_utils, "_num_sm_cache", {})
    kernels = dma.DmaKernels(None)
    kernels._launchers = SimpleNamespace(
        add=(lambda *args: calls.append(args),),
        wait_add=(lambda *args: calls.append(args),),
    )

    def launch(expected_grid, expected_floor, *, grid_cap=None, wait=(64, 128, 192)):
        queries.clear()
        calls.clear()
        with track_capture_min_compute_sms() as tracker:
            kernels.dma_add(1024, 2048, 3072, 262144, 0, wait=wait, grid_cap=grid_cap)
        assert tracker["min_compute_sms"] == expected_floor
        assert len(calls) == 1
        assert calls[0][-2] == expected_grid
        assert int(calls[0][-1]) == stream.cuda_stream
        assert queries == ([] if wait is None else [(ordinal, stream.cuda_stream)])

    dma._device_ordinal_is_pre_hopper.cache_clear()
    try:
        launch(48, 98)
        stream.cuda_stream = 16384
        green_sms = 32
        launch(15, 32)
        launch(5, 12, grid_cap=5)
        launch(15, 32, grid_cap=64)
        launch(128, 0, wait=None)
        ordinal = 0
        launch(64, 1)
        ordinal = 1
        green_sms = 1
        launch(1, 1)
        green_sms = 0
        calls.clear()
        with track_capture_min_compute_sms() as rejected:
            with pytest.raises(ValueError, match="co-resident SMs"):
                kernels.dma_add(1024, 2048, 3072, 262144, 0, wait=(64, 128, 192))
        assert rejected["min_compute_sms"] == 0
        assert not calls
    finally:
        dma._device_ordinal_is_pre_hopper.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_green_context_enforces_spin_barrier_occupancy_and_tracks_min_compute_sms() -> (
    None
):
    _require_sm120()
    import cuda.bindings.driver as cu
    from b12x.comm.pcie.pcie_oneshot import _require_full_grid_residency
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    device = torch.device("cuda", 0)
    total_sms = get_num_sm(device)
    assert total_sms > 16
    streams, resources = split_device_green_ctx_by_sm_count(device, [16])
    small_sms = int(resources[0].sm.smCount)
    assert 8 <= small_sms < total_sms

    assert get_visible_sm_count(device, stream=streams[0]) == small_sms
    with track_capture_min_compute_sms() as tracker:
        require_min_compute_sms(small_sms, device=device, stream=streams[0])
    assert tracker["min_compute_sms"] == small_sms

    with track_capture_min_compute_sms() as failed_tracker:
        with pytest.raises(ValueError, match="co-resident SMs"):
            require_min_compute_sms(small_sms + 1, device=device, stream=streams[0])
    assert failed_tracker["min_compute_sms"] == 0

    st, gctx = cu.cuStreamGetGreenCtx(cu.CUstream(streams[0].cuda_stream))
    assert st == cu.CUresult.CUDA_SUCCESS
    st, green_cu_ctx = cu.cuCtxFromGreenCtx(gctx)
    assert st == cu.CUresult.CUDA_SUCCESS
    st = cu.cuCtxPushCurrent(green_cu_ctx)[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        _require_full_grid_residency(
            owner="SM120 green context check",
            required_sms=small_sms,
            device=device,
            exchange_group=None,
        )
        with pytest.raises(RuntimeError, match="visible SMs"):
            _require_full_grid_residency(
                owner="SM120 green context check",
                required_sms=small_sms + 1,
                device=device,
                exchange_group=None,
            )
    finally:
        cu.cuCtxPopCurrent()


def test_pcie_dcp_and_sibling_residency_gates_track_resolved_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import (
        _dcp_preparation,
        _twoshot_preparation,
        pcie_dcp_a2a,
        pcie_oneshot,
        pcie_twoshot,
        pcie_twoshot_bf16,
        pcie_wire_mxfp8,
    )

    visible_sms = {"value": 36}
    monkeypatch.delenv("B12X_PCIE_TEST_VISIBLE_SM_COUNT", raising=False)
    monkeypatch.delenv("B12X_PCIE_DCP_BLOCK_LIMIT", raising=False)
    monkeypatch.setattr(
        pcie_oneshot,
        "get_visible_sm_count",
        lambda _dev: visible_sms["value"],
    )

    # 1. Resident block capacity across 36-SM RTX 5060 Ti, 12-SM slice, and 148-SM control.
    dev = torch.device("cuda", 0)
    visible_sms["value"] = 36
    assert pcie_dcp_a2a._resident_block_capacity(dev) == 36
    assert pcie_dcp_a2a._resident_block_capacity(dev, max_concurrent_channels=2) == 18

    visible_sms["value"] = 12
    assert pcie_dcp_a2a._resident_block_capacity(dev) == 12

    visible_sms["value"] = 148
    assert pcie_dcp_a2a._resident_block_capacity(dev) == pcie_dcp_a2a._MAX_BLOCKS

    # 2. PCIeDCPA2A construction residency gate checks explicit block_limit only.
    visible_sms["value"] = 36
    assert pcie_dcp_a2a._construction_required_sms(None) == 1
    assert pcie_dcp_a2a._construction_required_sms(16) == 16
    assert pcie_dcp_a2a._construction_required_sms(16, max_concurrent_channels=2) == 32
    assert pcie_dcp_a2a._construction_required_sms(24, max_concurrent_channels=2) == 48
    assert pcie_dcp_a2a._construction_required_sms(100) == pcie_dcp_a2a._MAX_BLOCKS

    # 36-SM RTX 5060 Ti accepts default unpinned construction and 16-block TP2 pool,
    # while rejecting an explicit 48-block channel or 2x24-block pool before IPC setup.
    pcie_oneshot._require_full_grid_residency(
        owner="PCIe DCP A2A",
        required_sms=pcie_dcp_a2a._construction_required_sms(None),
        device=dev,
        exchange_group=None,
    )
    pcie_oneshot._require_full_grid_residency(
        owner="PCIe DCP A2A pool",
        required_sms=pcie_dcp_a2a._construction_required_sms(
            16, max_concurrent_channels=2
        ),
        device=dev,
        exchange_group=None,
    )
    with pytest.raises(RuntimeError, match="requires at least 48 visible SMs.*36"):
        pcie_oneshot._require_full_grid_residency(
            owner="PCIe DCP A2A pool",
            required_sms=pcie_dcp_a2a._construction_required_sms(
                24, max_concurrent_channels=2
            ),
            device=dev,
            exchange_group=None,
        )

    # 3. _resolve_launch_config: clamp un-overridden grids; reject overrides above capacity
    #    naming both numbers; never grow past _MAX_BLOCKS on 148 SMs.
    def _make_dcp_channel(*, block_limit_override: int = 0, channels: int = 1):
        ch = object.__new__(pcie_dcp_a2a.PCIeDCPA2A)
        ch.device = dev
        ch.world_size = 2
        ch.rank = 0
        ch.max_batch_size = 8
        ch.total_heads = 16
        ch.heads_per_rank = 8
        ch.head_dim = 64
        ch.query_head_dim = 64
        ch._slot_bytes = 4096
        ch._signal_ptrs = (0, 0)
        ch._threads_override = 0
        ch._block_limit_override = block_limit_override
        ch._max_concurrent_channels = channels
        return ch

    visible_sms["value"] = 36
    ch36 = _make_dcp_channel()
    assert ch36._resolve_launch_config(threads=256, block_limit=16) == (256, 16)
    assert ch36._resolve_launch_config(threads=256, block_limit=64) == (256, 36)
    with pytest.raises(ValueError, match="block_limit=48.*36"):
        ch36._resolve_launch_config(
            threads=256, block_limit=48, explicit_block_limit=True
        )
    ch36_override = _make_dcp_channel(block_limit_override=48)
    with pytest.raises(ValueError, match="block_limit=48.*36"):
        ch36_override._resolve_launch_config(threads=256, block_limit=16)

    # 36-SM 2-channel pool: capacity is 18 per channel.
    ch36_pool = _make_dcp_channel(channels=2)
    assert ch36_pool._resolve_launch_config(threads=256, block_limit=16) == (256, 16)
    assert ch36_pool._resolve_launch_config(threads=256, block_limit=32) == (256, 18)
    with pytest.raises(ValueError, match="block_limit=24.*18"):
        ch36_pool._resolve_launch_config(
            threads=256, block_limit=24, explicit_block_limit=True
        )

    # 12-SM MIG slice: default 16 clamps to 12; explicit 16 raises naming 16 and 12.
    visible_sms["value"] = 12
    ch12 = _make_dcp_channel()
    assert ch12._resolve_launch_config(threads=256, block_limit=16) == (256, 12)
    with pytest.raises(ValueError, match="block_limit=16.*12"):
        ch12._resolve_launch_config(
            threads=256, block_limit=16, explicit_block_limit=True
        )

    # 148-SM control: capacity stays capped at _MAX_BLOCKS (64).
    visible_sms["value"] = 148
    ch148 = _make_dcp_channel()
    assert ch148._resolve_launch_config(threads=256, block_limit=64) == (256, 64)
    with pytest.raises(ValueError, match=r"block_limit must be in \[1, 64\]"):
        ch148._resolve_launch_config(threads=256, block_limit=65)

    # _dcp_preparation passes explicit_block_limit faithfully.
    visible_sms["value"] = 12
    fake_tensor = SimpleNamespace(
        dtype=torch.bfloat16,
        shape=(1, 16, 64),
        stride=lambda: (1024, 64, 1),
        data_ptr=lambda: 0x1000,
        nbytes=2048,
    )
    fake_lse = SimpleNamespace(
        dtype=torch.float32,
        shape=(1, 16),
        stride=lambda: (16, 1),
    )
    q_default = _dcp_preparation.query_from_runtime(
        ch12,
        surface="DcpAllToAll.lse_reduce_scatter",
        call={"partial_output": fake_tensor, "partial_lse": fake_lse},
    )
    assert q_default.call["block_limit"] == 12
    with pytest.raises(ValueError, match="block_limit=16.*12"):
        _dcp_preparation.query_from_runtime(
            ch12,
            surface="DcpAllToAll.lse_reduce_scatter",
            call={
                "partial_output": fake_tensor,
                "partial_lse": fake_lse,
                "block_limit": 16,
            },
        )

    # 4. Sibling two-shot and wire-mxfp8 modules clamp defaults to 36 SMs and reject
    #    explicit overrides above 36 SMs rather than statically requiring 64 SMs.
    visible_sms["value"] = 36
    assert pcie_twoshot._twoshot_construction_required_sms(None) == 1
    assert pcie_twoshot._twoshot_construction_required_sms(16) == 16
    assert pcie_twoshot._twoshot_resident_block_capacity(dev) == 36
    assert pcie_twoshot_bf16._twoshot_construction_required_sms(None) == 1

    ts_runtime = SimpleNamespace(
        device=dev,
        world_size=2,
        rank=0,
        max_rows=64,
        row_elems=128,
        _pack_stride=64 * 16,
        _scale_stride=64,
        _scale_offset=0,
        _slot_bytes=4096,
        _signal_ptrs=(0, 0),
        _staging_ptrs=((0, 0), (0, 0)),
        _owned_buffers=(),
    )
    ts_payload = SimpleNamespace(
        device=dev,
        dtype=torch.bfloat16,
        shape=(8, 128),
        ndim=2,
        stride=lambda: (128, 1),
        numel=lambda: 8 * 128,
        element_size=lambda: 2,
        data_ptr=lambda: 0x2000,
        is_contiguous=lambda: True,
    )
    monkeypatch.setattr(
        _twoshot_preparation, "_validate_geometry", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        _twoshot_preparation, "_runtime_slab_metadata", lambda _rt: (2, 2, 4096)
    )
    monkeypatch.setattr(_twoshot_preparation, "_tensor", lambda v, k: v[k])
    q_ts_default = _twoshot_preparation.query_from_runtime(
        ts_runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        call={"inp": ts_payload},
    )
    assert q_ts_default.call["block_limit"] == 36
    q_ts_meta = _twoshot_preparation.query_from_metadata(
        ts_runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        shape=ts_payload.shape,
        dtype=ts_payload.dtype,
    )
    assert q_ts_meta.call["block_limit"] == 36
    ts_runtime._block_limit = 16
    assert (
        _twoshot_preparation.query_from_runtime(
            ts_runtime,
            surface="PCIeTwoShotBF16.all_reduce",
            call={"inp": ts_payload},
        ).call["block_limit"]
        == 16
    )
    assert (
        _twoshot_preparation.query_from_metadata(
            ts_runtime,
            surface="PCIeTwoShotBF16.all_reduce",
            shape=ts_payload.shape,
            dtype=ts_payload.dtype,
        ).call["block_limit"]
        == 16
    )
    ts_runtime._block_limit = None
    with pytest.raises(ValueError, match="block_limit=48.*36"):
        _twoshot_preparation.query_from_runtime(
            ts_runtime,
            surface="PCIeTwoShotBF16.all_reduce",
            call={"inp": ts_payload, "block_limit": 48},
        )

    # Wire-MXFP8 launch clamps default grid_x=None to 36 and rejects explicit grid_x=48
    # when the resolved CTA count exceeds 36.
    wire_launches: list[int] = []
    monkeypatch.setattr(
        pcie_wire_mxfp8,
        "launch_wire_mxfp8_rsag",
        lambda **kwargs: wire_launches.append(int(kwargs["grid_x"])),
    )
    monkeypatch.setattr(pcie_wire_mxfp8, "_device_guard", lambda _d: nullcontext())
    monkeypatch.setattr(
        pcie_wire_mxfp8, "_is_current_stream_capturing", lambda _d: False
    )
    rt_wire = object.__new__(pcie_wire_mxfp8.PCIeWireMxfp8RSAG)
    rt_wire.rank = 0
    rt_wire.world_size = 2
    rt_wire.device = dev
    rt_wire.max_rows = 128
    rt_wire.row_elems = 128
    rt_wire.rs_wire = "bf16"
    rt_wire.pairwise = False
    rt_wire.threads = pcie_wire_mxfp8._DEFAULT_THREADS
    rt_wire._layout = pcie_wire_mxfp8._make_layout(128, 128, 2, rs_wire="bf16")
    rt_wire._closed = False
    rt_wire._capture_context_depth = 0
    rt_wire._staging_ptrs = (0, 0)
    rt_wire._signal_ptrs = (0, 0)

    def _fake_cuda_tensor(shape, dtype, ptr):
        el = torch.empty((), dtype=dtype).element_size()
        n = 1
        for d in shape:
            n *= d
        return SimpleNamespace(
            device=dev,
            dtype=dtype,
            shape=shape,
            ndim=len(shape),
            is_contiguous=lambda: True,
            numel=lambda: n,
            element_size=lambda: el,
            nbytes=n * el,
            data_ptr=lambda: ptr,
        )

    inp_w = _fake_cuda_tensor((96, 128), torch.bfloat16, 0x100000)
    norm_w = _fake_cuda_tensor((128,), torch.bfloat16, 0x200000)
    out_v = _fake_cuda_tensor((96, 128), torch.float8_e4m3fn, 0x300000)
    out_sf = _fake_cuda_tensor((96, 4), torch.uint8, 0x400000)
    out_mma = _fake_cuda_tensor(
        (pcie_wire_mxfp8.scale_mma_num_bytes(96, 128),), torch.uint8, 0x500000
    )
    rt_wire.rs_rmsnorm_mxfp8_ag(
        inp_w, norm_w, out_values=out_v, out_scale_rows=out_sf, out_scale_mma=out_mma
    )
    assert wire_launches == [24]
    # Persisted constructor _grid_x is honored when call-site grid_x is omitted.
    rt_wire._grid_x = 16
    rt_wire.rs_rmsnorm_mxfp8_ag(
        inp_w, norm_w, out_values=out_v, out_scale_rows=out_sf, out_scale_mma=out_mma
    )
    assert wire_launches == [24, 16]
    rt_wire._grid_x = None
    with pytest.raises(ValueError, match="resolved grid_x=48.*36"):
        rt_wire.rs_rmsnorm_mxfp8_ag(
            inp_w,
            norm_w,
            out_values=out_v,
            out_scale_rows=out_sf,
            out_scale_mma=out_mma,
            grid_x=48,
        )


def test_pooled_dcp_surfaces_scale_min_compute_sms_and_avoid_overcheck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-channel SM scaling across word_exchange, varlen, interleaved_topk, pair, and tuning."""
    from b12x.comm import interleaved_topk
    from b12x.comm.pcie import (
        _collective_tuning,
        _dcp_a2a_cute,
        _dcp_preparation,
        _gather_preparation,
        _word_exchange,
        pcie_dcp_a2a,
        pcie_oneshot,
    )
    from b12x.preparation import DeviceIdentity, FrozenMapping, autotune_effort

    active_sms = {"value": 36}
    visible_sms = {"value": 36}
    monkeypatch.delenv("B12X_PCIE_TEST_VISIBLE_SM_COUNT", raising=False)
    monkeypatch.delenv("B12X_PCIE_DCP_BLOCK_LIMIT", raising=False)
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )
    monkeypatch.setattr(
        pcie_oneshot,
        "get_visible_sm_count",
        lambda _dev, stream=None: visible_sms["value"],
    )

    class _DummyCudaDevice:
        def __init__(self, _dev) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *_exc) -> bool:
            return False

    monkeypatch.setattr(torch.cuda, "device", _DummyCudaDevice)
    monkeypatch.setattr(pcie_dcp_a2a, "_current_stream_key", lambda _d, _s=None: 0)
    monkeypatch.setattr(pcie_dcp_a2a, "_is_current_stream_capturing", lambda _d: False)
    monkeypatch.setattr(_word_exchange, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_dcp_a2a_cute, "current_cuda_stream", lambda: 0)

    dev = torch.device("cuda", 0)

    def _fake_tensor(shape, dtype, ptr):
        el = torch.empty((), dtype=dtype).element_size()
        n = 1
        for d in shape:
            n *= d
        strides = []
        s = 1
        for d in reversed(shape):
            strides.append(s)
            s *= d
        strides.reverse()
        strides_tuple = tuple(strides)
        return SimpleNamespace(
            device=dev,
            dtype=dtype,
            shape=shape,
            ndim=len(shape),
            stride=lambda: strides_tuple,
            is_contiguous=lambda: True,
            numel=lambda: n,
            element_size=lambda: el,
            nbytes=n * el,
            data_ptr=lambda: ptr,
        )

    def _make_pooled_channel(*, channels: int = 2, block_limit_override: int = 0):
        ch = object.__new__(pcie_dcp_a2a.PCIeDCPA2A)
        ch.device = dev
        ch.world_size = 2
        ch.rank = 0
        ch.max_batch_size = 8
        ch.total_heads = 16
        ch.heads_per_rank = 8
        ch.head_dim = 64
        ch.query_head_dim = 64
        ch._slot_bytes = 65536
        ch._signal_ptrs = (0x1000, 0x2000)
        ch._staging_ptrs = ((0x3000, 0x4000), (0x5000, 0x6000))
        ch._staging0_ptrs = (0x3000, 0x4000)
        ch._exchange_chunks = 64
        ch._exchange_offset = 0
        ch._exchange_counter_offset = 131072
        ch._output_capacity_elems = 8 * 16 * 64
        ch._threads_override = 0
        ch._block_limit_override = block_limit_override
        ch._max_concurrent_channels = channels
        ch._stream_affine = False
        ch._owner_stream_key = None
        ch._closed = False
        ch._next_slot = 0
        ch._device_slot_selection = False
        ch._graph_base_slot = 0
        return ch

    # 1. word_exchange rejects mismatched/clamped block_limit and scales actual launched grid by channels.
    ch = _make_pooled_channel(channels=2)
    wx_launches: list[int] = []

    def fake_wx_launcher(src, out_ptr, staging, stride, offset, counter, rows):
        grid = 16
        require_min_compute_sms(grid, device=dev, stream=0, owner="PCIe word_exchange")
        wx_launches.append(grid)

    wx_state = SimpleNamespace(
        query=SimpleNamespace(
            call={
                "threads": 32,
                "block_limit": 16,
                "gather_transport": "word_exchange",
                "dtype": "torch.bfloat16",
            },
            setup={
                "exchange_chunks": 64,
                "exchange_offset": 0,
                "exchange_counter_offset": 131072,
                "slot_bytes": 65536,
            },
        ),
        launcher=lambda _dss: fake_wx_launcher,
    )
    local_in = _fake_tensor((1, 8, 64), torch.bfloat16, 0x100000)
    out_buf = _fake_tensor((1, 16, 64), torch.bfloat16, 0x200000)

    # Prepared for 16 blocks on 36-SM 2-channel pool -> records 16 * 2 = 32 SMs.
    with track_capture_min_compute_sms() as wx_ok:
        ch._all_gather_heads_on_device(
            local_in, out_buf, state=wx_state, threads=None, block_limit=None
        )
    assert wx_ok["min_compute_sms"] == 32
    assert wx_launches == [16]

    # Explicit smaller block_limit=1 must be rejected as grid mismatch rather than bypassing check.
    with pytest.raises(ValueError, match="differs from the prepared word exchange"):
        ch._all_gather_heads_on_device(
            local_in, out_buf, state=wx_state, threads=None, block_limit=1
        )

    # Reduced 24-SM partition (capacity 12 < 16) with block_limit=None clamps to 12 != 16 and rejects.
    visible_sms["value"] = 24
    active_sms["value"] = 24
    with pytest.raises(ValueError, match="differs from the prepared word exchange"):
        ch._all_gather_heads_on_device(
            local_in, out_buf, state=wx_state, threads=None, block_limit=None
        )

    # 2. VarlenGatherState.run scales 8-CTA varlen ring by max_concurrent_channels without mutating slot on rejection.
    visible_sms["value"] = 36
    active_sms["value"] = 12
    varlen_launches: list[int] = []

    def fake_varlen_launcher(*_args):
        require_min_compute_sms(8, device=dev, stream=0, owner="PCIe varlen_ring")
        varlen_launches.append(8)

    varlen_state = _gather_preparation.VarlenGatherState(
        query=SimpleNamespace(call={"capacity": 64}),
        runtime=ch,
        launcher=fake_varlen_launcher,
    )
    v_out = _fake_tensor((2, 64), torch.uint8, 0x300000)
    v_counts = _fake_tensor((2,), torch.int64, 0x400000)
    with pytest.raises(ValueError, match="requires 16 co-resident SMs.*exposes 12"):
        varlen_state.run(out=v_out, counts=v_counts)
    assert varlen_launches == []
    assert ch._device_slot_selection is False

    active_sms["value"] = 16
    with track_capture_min_compute_sms() as varlen_ok:
        varlen_state.run(out=v_out, counts=v_counts)
    assert varlen_ok["min_compute_sms"] == 16
    assert varlen_launches == [8]
    assert ch._device_slot_selection is True

    # 3. interleaved_topk._State.run scales rows by max_concurrent_channels.
    ch_itk = _make_pooled_channel(channels=2)
    ch_itk.world_size = 4
    ch_itk._staging_ptrs = ((0x1000, 0x2000, 0x3000, 0x4000),) * 2
    ch_itk._signal_ptrs = (0x5000, 0x6000, 0x7000, 0x8000)
    ch_itk._slot_bytes = 24 * interleaved_topk.STAGE_ITEMS * 8
    itk_launches: list[int] = []

    def fake_itk_kernel(ids, *_args):
        require_min_compute_sms(
            int(ids.shape[0]),
            device=dev,
            stream=0,
            owner="PCIe interleaved_topk_slots",
        )
        itk_launches.append(int(ids.shape[0]))

    itk_state = interleaved_topk._State(fake_itk_kernel, ch_itk, cache_pages=16)
    monkeypatch.setattr(interleaved_topk, "_validate_run_inputs", lambda *a, **kw: None)
    ids24 = _fake_tensor((24, interleaved_topk.K), torch.int32, 0x500000)
    active_sms["value"] = 36
    with pytest.raises(ValueError, match="requires 48 co-resident SMs.*exposes 36"):
        itk_state.run(ids24, ids24, ids24, ids24, ids24, ids24, ids24)
    assert itk_launches == []
    assert ch_itk._device_slot_selection is False

    active_sms["value"] = 48
    with track_capture_min_compute_sms() as itk_ok:
        itk_state.run(ids24, ids24, ids24, ids24, ids24, ids24, ids24)
    assert itk_ok["min_compute_sms"] == 48
    assert itk_launches == [24]

    # 4. all_gather_pair uses actual grid_x = min(batch, row_blocks) and ignores _block_limit_override.
    visible_sms["value"] = 24
    active_sms["value"] = 24
    ch_pair = _make_pooled_channel(channels=2, block_limit_override=16)
    ch_pair.query_head_dim = 64
    pair_launches: list[int] = []

    def fake_pair_run(_f, _s, _cb, _of, _os, _oi, _stg, _sig, batch, _fp, _sp, _delta):
        grid_x = min(int(batch), 20)
        require_min_compute_sms(
            grid_x, device=dev, stream=0, owner="PCIe dcp_a2a.all_gather_pair"
        )
        pair_launches.append(grid_x)

    pair_state = SimpleNamespace(
        query=SimpleNamespace(call={"row_blocks": 20, "load_batch": 1}),
        launcher=lambda _dss: fake_pair_run,
    )
    p_first = _fake_tensor((1, 16), torch.bfloat16, 0x600000)
    p_second = _fake_tensor((1, 16), torch.bfloat16, 0x700000)
    p_out_first = _fake_tensor((1, 32), torch.bfloat16, 0x800000)
    p_out_second = _fake_tensor((1, 32), torch.bfloat16, 0x900000)
    with track_capture_min_compute_sms() as pair_ok:
        ch_pair._all_gather_pair_on_device(
            p_first, p_second, p_out_first, p_out_second, state=pair_state
        )
    assert pair_ok["min_compute_sms"] == 2
    assert pair_launches == [1]
    assert ch_pair._next_slot == 1

    # Rejected all_gather_pair does not mutate _next_slot.
    active_sms["value"] = 1
    with pytest.raises(ValueError, match="requires 2 co-resident SMs.*exposes 1"):
        ch_pair._all_gather_pair_on_device(
            p_first, p_second, p_out_first, p_out_second, state=pair_state
        )
    assert ch_pair._next_slot == 1

    # 5. Collective autotuning caps candidates by device.sm_count // max_concurrent_channels.
    for sm_count, channels, expected_max in (
        (36, 1, 36),
        (36, 2, 18),
        (64, 2, 32),
        (12, 1, 12),
    ):
        setup = dict(total_heads=16, threads_override=0, blocks_override=0)
        if channels > 1:
            setup["max_concurrent_channels"] = channels
        default_blocks = min(16, sm_count // channels)
        native_dcp = dict(
            surface="DcpAllToAll.all_gather_heads",
            world_size=2,
            rank=0,
            topology="pcie_ipc",
            call=dict(threads=256, block_limit=default_blocks, shape=(16, 8, 64)),
            setup=setup,
        )
        cquery = _collective_tuning.CollectiveQuery(
            operation="all_gather_heads",
            world_size=2,
            rank=0,
            alternatives=FrozenMapping({"dcp": native_dcp}),
            default=_collective_tuning.CollectiveConfig(
                implementation="dcp", threads=256, blocks=default_blocks
            ),
        )
        dev_id = DeviceIdentity("nvidia", (12, 0), sm_count, "test")
        with autotune_effort("default"):
            cfgs = [
                cfg
                for _, cfg in _collective_tuning.TUNING.iterate(
                    _collective_tuning.TUNING.configure(cquery, device=dev_id)
                )
            ]
        assert cfgs
        assert all(cfg.blocks <= expected_max for cfg in cfgs), (
            sm_count,
            channels,
            cfgs,
        )
        assert any(cfg == cquery.default for cfg in cfgs)


def test_scale_min_compute_sms_restores_on_exception_and_nesting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.utils.device import scale_min_compute_sms

    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )

    with pytest.raises(RuntimeError, match="boom"):
        with scale_min_compute_sms(4):
            with track_capture_min_compute_sms() as inner:
                require_min_compute_sms(
                    8, device=torch.device("cuda", 0), available_sms=64
                )
            assert inner["min_compute_sms"] == 32
            raise RuntimeError("boom")

    with track_capture_min_compute_sms() as restored:
        require_min_compute_sms(8, device=torch.device("cuda", 0), available_sms=64)
    assert restored["min_compute_sms"] == 8

    with scale_min_compute_sms(2):
        with scale_min_compute_sms(3):
            with track_capture_min_compute_sms() as nested:
                require_min_compute_sms(
                    5, device=torch.device("cuda", 0), available_sms=64
                )
            assert nested["min_compute_sms"] == 30
        with track_capture_min_compute_sms() as outer:
            require_min_compute_sms(5, device=torch.device("cuda", 0), available_sms=64)
        assert outer["min_compute_sms"] == 10


def test_selected_gather_defers_slot_commit_on_launcher_failure() -> None:
    from b12x.comm.pcie import _gather_preparation

    runtime = SimpleNamespace(
        _device_slot_selection=False,
        _graph_base_slot=0,
        _next_slot=1,
        _staging_ptrs=((0x1000, 0x2000), (0x3000, 0x4000)),
        _signal_ptrs=(0x5000, 0x6000),
        _slot_bytes=4096,
        _exchange_offset=0,
        _exchange_counter_offset=8192,
    )
    should_fail = {"value": True}
    launches: list[tuple[int, int]] = []

    def fake_launcher(
        _src, _out, _sel, staging, _sig, rows, slot_stride, _ex_off, _cnt_off
    ):
        if should_fail["value"]:
            raise ValueError("insufficient SMs")
        launches.append((rows, slot_stride))

    state = _gather_preparation.SelectedGatherState(
        query=SimpleNamespace(call={"shape": (4, 2, 16), "dtype": "torch.bfloat16"}),
        runtime=runtime,
        launcher=fake_launcher,
        selector=SimpleNamespace(data_ptr=lambda: 0x7000),
    )
    source = SimpleNamespace(
        shape=(4, 2, 16), dtype=torch.bfloat16, data_ptr=lambda: 0x8000
    )
    output = SimpleNamespace(
        shape=(4, 4, 16), dtype=torch.bfloat16, data_ptr=lambda: 0x9000
    )

    with pytest.raises(ValueError, match="insufficient SMs"):
        state.run_selected(source, output)
    assert runtime._device_slot_selection is False
    assert runtime._graph_base_slot == 0
    assert launches == []

    should_fail["value"] = False
    assert state.run_selected(source, output) is output
    assert runtime._device_slot_selection is True
    assert runtime._graph_base_slot == 1
    assert launches == [(4, -4096)]


def test_pcie_dcp_pool_init_wires_construction_residency_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import pcie_dcp_a2a

    events: list[tuple[str, object]] = []
    monkeypatch.setattr(pcie_dcp_a2a.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dcp_a2a.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        pcie_dcp_a2a,
        "_run_collective_preallocation_setup",
        lambda **kwargs: kwargs["setup"](),
    )
    monkeypatch.setattr(
        pcie_dcp_a2a,
        "_require_collective_contract",
        lambda **kwargs: events.append(("contract", kwargs["contract"])),
    )
    monkeypatch.setattr(
        pcie_dcp_a2a,
        "_require_full_grid_residency",
        lambda **kwargs: events.append(("residency", int(kwargs["required_sms"]))),
    )

    pool_unpinned = pcie_dcp_a2a.PCIeDCPA2APool(
        rank=0,
        world_size=2,
        device=torch.device("cuda", 0),
        max_batch_size=8,
        total_heads=16,
        head_dim=64,
        exchange_group=object(),
        max_concurrent_channels=2,
    )
    pool_unpinned._closed = True

    pool_pinned = pcie_dcp_a2a.PCIeDCPA2APool(
        rank=0,
        world_size=2,
        device=torch.device("cuda", 0),
        max_batch_size=8,
        total_heads=16,
        head_dim=64,
        exchange_group=object(),
        max_concurrent_channels=2,
        block_limit=16,
    )
    pool_pinned._closed = True

    capacity = pcie_dcp_a2a._resident_block_capacity(
        torch.device("cuda", 0),
        max_concurrent_channels=2,
    )
    assert events == [
        ("residency", 2),
        ("contract", (2, capacity, 0)),
        ("residency", 32),
        ("contract", (2, capacity, 16)),
    ]


def test_dcp_query_from_runtime_skips_block_limit_check_for_non_block_limit_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _dcp_preparation, pcie_dcp_a2a, pcie_oneshot

    dev = torch.device("cuda", 0)
    monkeypatch.setattr(pcie_oneshot, "get_visible_sm_count", lambda _d: 24)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=188),
    )

    ch = object.__new__(pcie_dcp_a2a.PCIeDCPA2A)
    ch.device = dev
    ch.world_size = 8
    ch.rank = 0
    ch.max_batch_size = 64
    ch.total_heads = 16
    ch.heads_per_rank = 2
    ch.head_dim = 64
    ch.query_head_dim = (3584 * 2 + 896 * 4) // 8
    ch._slot_bytes = 65536
    ch._signal_ptrs = (0,) * 8
    ch._threads_override = 0
    ch._block_limit_override = 16
    ch._max_concurrent_channels = 2
    ch._exchange_chunks = 0
    ch._exchange_offset = 0
    ch._exchange_counter_offset = 0

    def _fake_tensor(shape, dtype, ptr):
        el = torch.empty((), dtype=dtype).element_size()
        n = 1
        for d in shape:
            n *= d
        return SimpleNamespace(
            device=dev,
            dtype=dtype,
            shape=shape,
            ndim=len(shape),
            is_contiguous=lambda: True,
            stride=lambda: tuple(
                1
                if i == len(shape) - 1
                else (
                    shape[i + 1] if i == len(shape) - 2 else shape[i + 1] * shape[i + 2]
                )
                for i in range(len(shape))
            ),
            numel=lambda: n,
            element_size=lambda: el,
            nbytes=n * el,
            data_ptr=lambda: ptr,
        )

    # _block_limit_override=16 exceeds capacity=12 (24 SMs // 2 channels), so
    # all_gather_heads must still reject while paired/Kimi/local surfaces succeed.
    head_in = _fake_tensor((1, 2, 64), torch.bfloat16, 0x100000)
    head_out = _fake_tensor((1, 16, 64), torch.bfloat16, 0x200000)
    with pytest.raises(
        ValueError, match="block_limit=16 exceeds resident SM capacity 12"
    ):
        _dcp_preparation.query_from_runtime(
            ch,
            surface="DcpAllToAll.all_gather_heads",
            call={"local_input": head_in, "out": head_out},
        )

    p_first = _fake_tensor((1, 16), torch.bfloat16, 0x300000)
    p_second = _fake_tensor((1, 16), torch.bfloat16, 0x400000)
    q_pair = _dcp_preparation.query_from_runtime(
        ch,
        surface="DcpAllToAll.all_gather_pair",
        call={"local_first": p_first, "local_second": p_second, "row_blocks": 1},
    )
    assert q_pair.call["row_blocks"] == 1
    assert q_pair.setup["visible_sms"] == 24

    monkeypatch.setattr(pcie_dcp_a2a, "_check_four_row_route", lambda *a, **kw: None)
    q_kimi = _dcp_preparation.query_from_runtime(
        ch,
        surface="DcpAllToAll.all_gather_pair_kimi_topk",
        call={
            "local_down": _fake_tensor((4, 16), torch.bfloat16, 0x500000),
            "local_router": _fake_tensor((4, 16), torch.bfloat16, 0x600000),
            "correction_bias": _fake_tensor((16,), torch.float32, 0x700000),
        },
    )
    assert q_kimi.call["rows"] == 4
    assert q_kimi.call["route_transport"] == "separate"
    assert q_kimi.setup["visible_sms"] == 24

    q_local = _dcp_preparation.query_from_runtime(
        ch,
        surface="DcpAllToAll.kimi_topk16",
        call={"threads": 256},
    )
    assert q_local.call["threads"] == 256


def test_collective_tuning_caps_dcp_route_row_and_green_context_partitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import (
        _collective_tuning,
        _dcp_preparation,
        _twoshot_preparation,
        pcie_dcp_a2a,
        pcie_oneshot,
    )
    from b12x.preparation import DeviceIdentity, FrozenMapping, autotune_effort

    # 1. dcp_route_row is gated by _resident_block_cap (channels and visible_sms).
    def _route_impls(sm_count: int, rows: int, *, channels: int = 1, visible_sms=None):
        setup = dict(
            max_batch_size=64,
            query_head_dim=(3584 * 2 + 896 * 4) // 8,
            threads_override=0,
            blocks_override=0,
        )
        if channels > 1:
            setup["max_concurrent_channels"] = channels
        if visible_sms is not None:
            setup["visible_sms"] = visible_sms
        base_call = dict(
            threads=512,
            rows=rows,
            row_blocks=1,
            load_batch=1,
        )
        cquery = _collective_tuning.CollectiveQuery(
            operation="all_gather_pair_kimi_topk",
            world_size=8,
            rank=0,
            alternatives=FrozenMapping(
                {
                    "dcp_route_separate": dict(
                        surface="DcpAllToAll.all_gather_pair_kimi_topk",
                        world_size=8,
                        rank=0,
                        topology="pcie_ipc",
                        call=dict(base_call, route_transport="separate", block_limit=1),
                        setup=setup,
                    ),
                    "dcp_route_row": dict(
                        surface="DcpAllToAll.all_gather_pair_kimi_topk",
                        world_size=8,
                        rank=0,
                        topology="pcie_ipc",
                        call=dict(base_call, route_transport="row", block_limit=rows),
                        setup=setup,
                    ),
                }
            ),
            default=_collective_tuning.CollectiveConfig(
                implementation="dcp_route_separate", threads=512, blocks=1
            ),
        )
        dev_id = DeviceIdentity("nvidia", (12, 0), sm_count, "test")
        with autotune_effort("default"):
            return {
                cfg.implementation
                for _, cfg in _collective_tuning.TUNING.iterate(
                    _collective_tuning.TUNING.configure(cquery, device=dev_id)
                )
            }

    assert _route_impls(64, rows=40, channels=2) == {"dcp_route_separate"}
    assert _route_impls(188, rows=48, channels=4) == {"dcp_route_separate"}
    assert _route_impls(188, rows=32, channels=1, visible_sms=24) == {
        "dcp_route_separate"
    }
    assert _route_impls(64, rows=32, channels=2) == {
        "dcp_route_separate",
        "dcp_route_row",
    }

    # 2. Partitioned CUDA Green Context records setup["visible_sms"] (and omits it when
    #    unpartitioned) in both DCP and two-shot query builders, caps tuning candidates,
    #    and isolates collective signature / all_reduce bucket keys.
    dev = torch.device("cuda", 0)
    visible = {"value": 188}
    monkeypatch.setattr(
        pcie_oneshot, "get_visible_sm_count", lambda _d: visible["value"]
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=188),
    )

    ch = object.__new__(pcie_dcp_a2a.PCIeDCPA2A)
    ch.device = dev
    ch.world_size = 4
    ch.rank = 0
    ch.max_batch_size = 16
    ch.total_heads = 16
    ch.heads_per_rank = 4
    ch.head_dim = 64
    ch.query_head_dim = 64
    ch._slot_bytes = 262144
    ch._signal_ptrs = (0,) * 4
    ch._threads_override = 0
    ch._block_limit_override = 0
    ch._max_concurrent_channels = 2
    ch._exchange_chunks = 64
    ch._exchange_offset = 0
    ch._exchange_counter_offset = 524288
    inp = SimpleNamespace(
        dtype=torch.bfloat16,
        shape=(16, 4, 64),
        stride=lambda: (256, 64, 1),
        data_ptr=lambda: 0x10000,
        nbytes=16 * 4 * 64 * 2,
    )
    out = SimpleNamespace(
        dtype=torch.bfloat16,
        shape=(16, 16, 64),
        stride=lambda: (1024, 64, 1),
        data_ptr=lambda: 0x20000,
        nbytes=16 * 16 * 64 * 2,
    )

    q_full = _dcp_preparation.query_from_runtime(
        ch,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": inp, "out": out},
    )
    assert "visible_sms" not in q_full.setup

    visible["value"] = 24
    q_part = _dcp_preparation.query_from_runtime(
        ch,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": inp, "out": out},
    )
    assert q_part.setup["visible_sms"] == 24
    assert q_part.call["block_limit"] == 12

    dev_188 = DeviceIdentity("nvidia", (12, 0), 188, "test")
    dcp_part_query = _collective_tuning.CollectiveQuery(
        operation="all_gather_heads",
        world_size=4,
        rank=0,
        alternatives=FrozenMapping(
            {
                "dcp": q_part.__dict__,
                "dcp_word": dict(
                    q_part.__dict__,
                    call=dict(
                        q_part.call,
                        gather_transport="word_exchange",
                        threads=32,
                        block_limit=1,
                    ),
                ),
            }
        ),
        default=_collective_tuning.CollectiveConfig(
            implementation="dcp", threads=256, blocks=12
        ),
    )
    with autotune_effort("default"):
        part_cfgs = [
            cfg
            for _, cfg in _collective_tuning.TUNING.iterate(
                _collective_tuning.TUNING.configure(dcp_part_query, device=dev_188)
            )
        ]
    assert part_cfgs
    assert all(cfg.blocks <= 12 for cfg in part_cfgs), part_cfgs

    ts_runtime = SimpleNamespace(
        device=dev,
        world_size=2,
        rank=0,
        max_rows=64,
        row_elems=128,
        _pack_stride=64 * 16,
        _scale_stride=64,
        _scale_offset=0,
        _slot_bytes=4096,
        _signal_ptrs=(0, 0),
        _staging_ptrs=((0, 0), (0, 0)),
        _owned_buffers=(),
    )
    ts_payload = SimpleNamespace(
        device=dev,
        dtype=torch.bfloat16,
        shape=(8, 128),
        ndim=2,
        stride=lambda: (128, 1),
        numel=lambda: 8 * 128,
        element_size=lambda: 2,
        data_ptr=lambda: 0x30000,
        is_contiguous=lambda: True,
    )
    monkeypatch.setattr(
        _twoshot_preparation, "_validate_geometry", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        _twoshot_preparation, "_runtime_slab_metadata", lambda _rt: (2, 2, 4096)
    )
    monkeypatch.setattr(_twoshot_preparation, "_tensor", lambda v, k: v[k])

    visible["value"] = 188
    ts_full = _twoshot_preparation.query_from_runtime(
        ts_runtime, surface="PCIeTwoShotBF16.all_reduce", call={"inp": ts_payload}
    )
    ts_full_meta = _twoshot_preparation.query_from_metadata(
        ts_runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        shape=ts_payload.shape,
        dtype=ts_payload.dtype,
    )
    assert "visible_sms" not in ts_full.setup
    assert "visible_sms" not in ts_full_meta.setup

    visible["value"] = 24
    ts_part = _twoshot_preparation.query_from_runtime(
        ts_runtime, surface="PCIeTwoShotBF16.all_reduce", call={"inp": ts_payload}
    )
    ts_part_meta = _twoshot_preparation.query_from_metadata(
        ts_runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        shape=ts_payload.shape,
        dtype=ts_payload.dtype,
    )
    assert ts_part.setup["visible_sms"] == 24
    assert ts_part_meta.setup["visible_sms"] == 24
    assert ts_part.call["block_limit"] == 24
    assert ts_part_meta.call["block_limit"] == 24

    def _ts_cquery(native):
        return _collective_tuning.CollectiveQuery(
            operation="all_reduce",
            world_size=2,
            rank=0,
            alternatives=FrozenMapping({"twoshot": native.__dict__}),
            default=_collective_tuning.CollectiveConfig(
                implementation="twoshot",
                threads=512,
                blocks=int(native.call["block_limit"]),
            ),
        )

    cq_full = _ts_cquery(ts_full)
    cq_part = _ts_cquery(ts_part)
    assert _collective_tuning._collective_signature(
        cq_full
    ) != _collective_tuning._collective_signature(cq_part)
    assert _collective_tuning._bucket(cq_full) != _collective_tuning._bucket(cq_part)
    with autotune_effort("default"):
        ts_part_cfgs = [
            cfg
            for _, cfg in _collective_tuning.TUNING.iterate(
                _collective_tuning.TUNING.configure(cq_part, device=dev_188)
            )
        ]
    assert ts_part_cfgs
    assert all(cfg.blocks <= 24 for cfg in ts_part_cfgs), ts_part_cfgs

    # 3. _legal_configs / _validate_config reflect mid-process B12X_PCIE_TEST_VISIBLE_SM_COUNT.
    cfg_64 = _collective_tuning.CollectiveConfig(
        implementation="twoshot", threads=512, blocks=64
    )
    monkeypatch.delenv("B12X_PCIE_TEST_VISIBLE_SM_COUNT", raising=False)
    _collective_tuning._validate_config(cq_full, cfg_64, dev_188)
    monkeypatch.setenv("B12X_PCIE_TEST_VISIBLE_SM_COUNT", "24")
    with pytest.raises(
        ValueError, match="outside the native collective parameter space"
    ):
        _collective_tuning._validate_config(cq_full, cfg_64, dev_188)


def test_pcie_collective_contracts_reject_asymmetric_sm_and_override_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PCIe constructors agree on resident CTA capacity and grid overrides before IPC allocation."""
    from contextlib import nullcontext

    from b12x.comm.pcie import (
        pcie_dcp_a2a,
        pcie_oneshot,
        pcie_twoshot,
        pcie_twoshot_bf16,
        pcie_wire_mxfp8,
    )

    dev = torch.device("cuda", 0)
    visible_sms = {"value": 36}
    peer_contract_override: dict[str, object] = {"value": None}

    class _FakeIPC:
        def cudaSetDevice(self, _dev: int) -> None:
            pass

    monkeypatch.delenv("B12X_PCIE_TEST_VISIBLE_SM_COUNT", raising=False)
    monkeypatch.delenv("B12X_PCIE_DCP_BLOCK_LIMIT", raising=False)
    monkeypatch.setattr(
        pcie_oneshot, "get_visible_sm_count", lambda _d: visible_sms["value"]
    )
    monkeypatch.setattr(
        pcie_oneshot,
        "_broadcast_gather_object",
        lambda local, _group: (
            [local, local]
            if local == () or peer_contract_override["value"] is None
            else [local, peer_contract_override["value"]]
        ),
    )

    for mod in (pcie_dcp_a2a, pcie_twoshot, pcie_twoshot_bf16, pcie_wire_mxfp8):
        monkeypatch.setattr(mod.dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(mod.dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(
            mod,
            "_run_collective_preallocation_setup",
            lambda **kwargs: kwargs["setup"](),
        )
        monkeypatch.setattr(mod, "_cuda_device_index", lambda _d: 0)
        monkeypatch.setattr(mod, "CudaRTLibrary", _FakeIPC)

    monkeypatch.setattr(pcie_wire_mxfp8, "_device_guard", lambda _d: nullcontext())
    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        classmethod(
            lambda cls, *args, **kwargs: pytest.fail(
                "IPC slab allocation must not start after contract mismatch"
            )
        ),
    )

    def _capture_contract(fn) -> tuple:
        captured: list[object] = []

        def _record(local, _group):
            if local != ():
                captured.append(local)
            return [local, local]

        with monkeypatch.context() as ctx:
            ctx.setattr(pcie_oneshot, "_broadcast_gather_object", _record)
            ctx.setattr(
                pcie_oneshot.PCIeOneshotAllReduce,
                "_allocate_shared_buffer",
                classmethod(
                    lambda cls, *args, **kwargs: (_ for _ in ()).throw(
                        StopIteration("stop before allocation")
                    )
                ),
            )
            try:
                fn()
            except StopIteration:
                pass
        assert len(captured) == 1
        return captured[0]

    # 1. PCIeDCPA2A.from_exchange_group: 36-SM rank vs 188-SM rank diverges, while 110 vs 188 agrees.
    visible_sms["value"] = 36
    dcp_36 = _capture_contract(
        lambda: pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
            exchange_group=object(),
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
        )
    )
    visible_sms["value"] = 110
    dcp_110 = _capture_contract(
        lambda: pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
            exchange_group=object(),
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
        )
    )
    visible_sms["value"] = 188
    dcp_188 = _capture_contract(
        lambda: pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
            exchange_group=object(),
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
        )
    )
    dcp_188_pinned = _capture_contract(
        lambda: pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
            exchange_group=object(),
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
            block_limit=16,
        )
    )
    assert dcp_110 == dcp_188
    assert dcp_36 != dcp_188
    assert dcp_188 != dcp_188_pinned

    visible_sms["value"] = 36
    peer_contract_override["value"] = dcp_188
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
            exchange_group=object(),
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
        )

    visible_sms["value"] = 188
    peer_contract_override["value"] = dcp_188_pinned
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
            exchange_group=object(),
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
        )

    # 2. PCIeDCPA2A direct constructor rejects mismatched resident capacity and block_limit.
    visible_sms["value"] = 36
    direct_kwargs = dict(
        rank=0,
        world_size=2,
        device=dev,
        signal_ptrs=(100, 200),
        staging0_ptrs=(300, 400),
        staging1_ptrs=(500, 600),
        max_batch_size=8,
        total_heads=16,
        head_dim=64,
        output_capacity_elems=8 * 16 * 64,
        lse_offset=8 * 16 * 64 * 2,
        lse_capacity=8 * 16,
        exchange_group=object(),
    )
    peer_contract_override["value"] = (
        2,
        8,
        16,
        64,
        64,
        8 * 16 * 64,
        8 * 16 * 64 * 2,
        8 * 16,
        64,
        0,
    )
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_dcp_a2a.PCIeDCPA2A(**direct_kwargs)

    visible_sms["value"] = 188
    peer_contract_override["value"] = (
        2,
        8,
        16,
        64,
        64,
        8 * 16 * 64,
        8 * 16 * 64 * 2,
        8 * 16,
        64,
        16,
    )
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_dcp_a2a.PCIeDCPA2A(**direct_kwargs)

    # 3. PCIeDCPA2APool: rejects asymmetric 110 vs 188 SMs for 2 concurrent channels
    # (55 vs 64 per channel), rejects mismatched block_limit, and fails via coordinated
    # residency exchange when visible_sms < max_concurrent_channels.
    visible_sms["value"] = 110
    peer_contract_override["value"] = (2, 64, 0)
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_dcp_a2a.PCIeDCPA2APool(
            rank=0,
            world_size=2,
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
            exchange_group=object(),
            max_concurrent_channels=2,
        )

    visible_sms["value"] = 188
    peer_contract_override["value"] = (2, 64, 16)
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_dcp_a2a.PCIeDCPA2APool(
            rank=0,
            world_size=2,
            device=dev,
            max_batch_size=8,
            total_heads=16,
            head_dim=64,
            exchange_group=object(),
            max_concurrent_channels=2,
        )

    visible_sms["value"] = 1
    peer_contract_override["value"] = None
    with monkeypatch.context() as ctx:
        ctx.setattr(
            pcie_dcp_a2a,
            "_require_collective_contract",
            lambda **kwargs: pytest.fail(
                "pool residency exchange must fail before contract evaluation"
            ),
        )
        with pytest.raises(RuntimeError, match="requires at least 2 visible SMs"):
            pcie_dcp_a2a.PCIeDCPA2APool(
                rank=0,
                world_size=2,
                device=dev,
                max_batch_size=8,
                total_heads=16,
                head_dim=64,
                exchange_group=object(),
                max_concurrent_channels=2,
            )

    # 4. PCIeTwoShotSP and PCIeTwoShotBF16 reject asymmetric <64-SM ranks and mismatched block_limit.
    for cls, extra_kwargs in (
        (pcie_twoshot.PCIeTwoShotSP, {}),
        (pcie_twoshot_bf16.PCIeTwoShotBF16, {}),
    ):
        visible_sms["value"] = 36
        c_36 = _capture_contract(
            lambda cls=cls, extra_kwargs=extra_kwargs: cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=16,
                row_elems=128,
                **extra_kwargs,
            )
        )
        visible_sms["value"] = 110
        c_110 = _capture_contract(
            lambda cls=cls, extra_kwargs=extra_kwargs: cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=16,
                row_elems=128,
                **extra_kwargs,
            )
        )
        visible_sms["value"] = 188
        c_188 = _capture_contract(
            lambda cls=cls, extra_kwargs=extra_kwargs: cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=16,
                row_elems=128,
                **extra_kwargs,
            )
        )
        c_188_pinned = _capture_contract(
            lambda cls=cls, extra_kwargs=extra_kwargs: cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=16,
                row_elems=128,
                block_limit=16,
                **extra_kwargs,
            )
        )
        assert c_110 == c_188
        assert c_36 != c_188
        assert c_188 != c_188_pinned

        visible_sms["value"] = 36
        peer_contract_override["value"] = c_188
        with pytest.raises(RuntimeError, match="contract differs across ranks"):
            cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=16,
                row_elems=128,
                **extra_kwargs,
            )

        visible_sms["value"] = 188
        peer_contract_override["value"] = c_188_pinned
        with pytest.raises(RuntimeError, match="contract differs across ranks"):
            cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=16,
                row_elems=128,
                **extra_kwargs,
            )

    # 5. PCIeWireMxfp8RSAG rejects asymmetric <64-SM ranks and mismatched grid_x overrides.
    visible_sms["value"] = 36
    wire_36 = _capture_contract(
        lambda: pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
            rank=0,
            world_size=2,
            max_rows=128,
            row_elems=128,
            rs_wire="bf16",
            exchange_group=object(),
            device=dev,
        )
    )
    visible_sms["value"] = 110
    wire_110 = _capture_contract(
        lambda: pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
            rank=0,
            world_size=2,
            max_rows=128,
            row_elems=128,
            rs_wire="bf16",
            exchange_group=object(),
            device=dev,
        )
    )
    visible_sms["value"] = 188
    wire_188 = _capture_contract(
        lambda: pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
            rank=0,
            world_size=2,
            max_rows=128,
            row_elems=128,
            rs_wire="bf16",
            exchange_group=object(),
            device=dev,
        )
    )
    wire_188_pinned = _capture_contract(
        lambda: pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
            rank=0,
            world_size=2,
            max_rows=128,
            row_elems=128,
            rs_wire="bf16",
            exchange_group=object(),
            device=dev,
            grid_x=16,
        )
    )
    assert wire_110 == wire_188
    assert wire_36 != wire_188
    assert wire_188 != wire_188_pinned

    visible_sms["value"] = 36
    peer_contract_override["value"] = wire_188
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
            rank=0,
            world_size=2,
            max_rows=128,
            row_elems=128,
            rs_wire="bf16",
            exchange_group=object(),
            device=dev,
        )

    visible_sms["value"] = 188
    peer_contract_override["value"] = wire_188_pinned
    with pytest.raises(RuntimeError, match="contract differs across ranks"):
        pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
            rank=0,
            world_size=2,
            max_rows=128,
            row_elems=128,
            rs_wire="bf16",
            exchange_group=object(),
            device=dev,
        )
