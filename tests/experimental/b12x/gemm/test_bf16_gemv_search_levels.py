"""Host-only effort and backend legality contracts for BF16 projection search."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.bf16_gemv._tensor_core import TC_MAX_ROWS
from b12x.gemm.bf16_gemv._tuning import (
    _PREFILL_TK128_TILES,
    GemvConfig,
    GemvQuery,
    TUNING,
    _tc_split_k_candidates,
)
from b12x.preparation import DetectedDevice, DeviceIdentity


def query(**changes):
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=256,
        in_features=5120,
        out_features=32,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        **changes,
    )


def choices(q):
    return {config for _, config in TUNING.choices(q, None)}


def test_effort_capture_and_selection_identity(monkeypatch):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low = query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    high = query()
    assert low.autotune_effort == "default"
    assert high.autotune_effort == "audit"
    assert TUNING.encode_query(low) != TUNING.encode_query(high)
    assert TUNING.parameter_space(low, None).autotune_effort == "default"
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError):
        query()


@pytest.mark.parametrize("backend", ["simt", "mma", "prefill"])
def test_effort_does_not_change_compile_jobs(backend):
    from b12x.gemm.bf16_gemv._preparation import plan

    low = query(autotune_effort="off")
    maximum = replace(low, autotune_effort="audit")
    low_plan, maximum_plan = plan(low), plan(maximum)
    config = GemvConfig(backend=backend)
    device = SimpleNamespace(ordinal=0)
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    jobs = low_plan._compile_jobs(config, device)
    assert jobs == maximum_plan._compile_jobs(config, device)
    assert jobs[0].args[0]["autotune_effort"] == "default"


@pytest.mark.parametrize(
    "n,k", [(32, 5120), (384, 5120), (512, 5120), (1024, 5120), (17, 8)]
)
@pytest.mark.parametrize("rows", [1, 8, 256])
def test_nested_tiers_and_natural_heuristic_membership(n, k, rows):
    q = replace(query(), out_features=n, in_features=k, max_rows=rows)
    default = TUNING.default_config(q, None)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, None)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in list(space.configurations())
        selected = choices(active)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        previous = selected


def test_audit_restores_small_projection_backends_and_preserves_pins():
    q = query()
    for backend in ("mma", "prefill"):
        config = GemvConfig(backend=backend)
        TUNING.validate_config(q, config, None)
        assert config not in choices(q)
        pinned = TUNING.configure(q, device=None, override=config)
        assert pinned.default == pinned.pinned == config
        assert config in choices(replace(q, autotune_effort="audit"))


@pytest.mark.parametrize(
    "backend,changes",
    [
        ("mma", {"source_dtype": "float32"}),
        ("mma", {"weight_dtype": "float32"}),
        ("prefill", {"in_features": 513}),
        ("prefill", {"source_dtype": "float32"}),
        ("prefill", {"bias_dtype": "bfloat16"}),
        *[
            ("prefill", {name: False})
            for name in (
                "source_contiguous",
                "source_aligned",
                "weight_contiguous",
                "weight_aligned",
                "output_contiguous",
                "output_aligned",
            )
        ],
        ("tc", {"max_rows": TC_MAX_ROWS + 1}),
        ("tc", {"max_rows": 8, "in_features": 65}),
        ("tc", {"max_rows": 8, "source_dtype": "float32"}),
        ("tc", {"max_rows": 8, "weight_dtype": "float32"}),
        ("tc", {"max_rows": 8, "bias_dtype": "bfloat16"}),
        ("tc", {"max_rows": 8, "bias_dtype": "float32"}),
        *[
            ("tc", {"max_rows": 8, name: False})
            for name in (
                "source_contiguous",
                "source_aligned",
                "weight_contiguous",
                "weight_aligned",
                "output_contiguous",
            )
        ],
    ],
)
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_audit_keeps_backend_support_mandatory(backend, changes, output_dtype):
    q = replace(query(), autotune_effort="audit", output_dtype=output_dtype, **changes)
    config = GemvConfig(backend=backend)
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(q, config, None)
    assert config not in choices(q)


@pytest.mark.parametrize("n", [240, 304, 368, 432, 496])
@pytest.mark.parametrize("rows", [1, 8])
def test_tensor_core_fp32_joins_existing_projection_candidates(n, rows):
    import torch

    q = replace(query(), max_rows=rows, in_features=4096, out_features=n)
    expected = {
        GemvConfig(backend="simt", rows_per_tile=tile, block_threads=threads)
        for tile in (1, 2, 4, 8)
        for threads in (128, 256)
    }
    for sk in _tc_split_k_candidates(q):
        expected.add(GemvConfig(backend="tc", split_k=sk))
    if n >= 256:
        expected.add(GemvConfig(backend="mma"))
    for output_dtype in ("bfloat16", "float32"):
        active = replace(q, output_dtype=output_dtype, autotune_effort="default")
        TUNING.validate_config(active, GemvConfig(backend="tc"), None)
        assert choices(active) == expected
        audit_expected = set(expected) | {
            GemvConfig(backend="mma"),
            GemvConfig(backend="prefill"),
        }
        if output_dtype == "bfloat16" or hasattr(torch.ops.aten.mm, "dtype_out"):
            audit_expected.add(GemvConfig(backend="torch"))
        assert choices(replace(active, autotune_effort="audit")) == audit_expected
        assert TUNING.default_config(active, None).backend == "simt"


def test_default_preserves_projection_defaults():
    q = query()
    assert TUNING.default_config(q, None).backend == "torch"
    # The prefill GEMM lost every race on the shapes it used to be chosen for.
    assert TUNING.default_config(replace(q, out_features=384), None).backend == "torch"
    assert TUNING.default_config(replace(q, max_rows=1), None) == GemvConfig(
        backend="simt", rows_per_tile=2
    )


@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_tensor_core_projection_needs_no_workspace(output_dtype):
    from b12x.gemm.bf16_gemv._preparation import plan

    q = replace(query(output_dtype=output_dtype), max_rows=8)
    requirements = plan(q)._memory_requirements(
        GemvConfig(backend="tc"), SimpleNamespace(ordinal=0)
    )
    assert requirements.scratch_nbytes == 0
    assert not requirements.persistent


def test_sm121_wide_n_decode_defaults_to_256_simt_threads():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    wide = replace(
        query(),
        max_rows=8,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
    )
    assert TUNING.default_config(wide, gb10) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=256
    )
    assert TUNING.default_config(wide, rtx) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    narrow = replace(wide, out_features=384)
    assert TUNING.default_config(narrow, gb10) == GemvConfig(
        backend="simt", rows_per_tile=4, block_threads=128
    )


def test_large_n_prefill_exposes_tk128_tiles_and_validates_prefill_tile():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    q_prefill = replace(
        query(),
        max_rows=256,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
        autotune_effort="default",
    )
    prefill_choices = {
        cfg
        for cfg in {c for _, c in TUNING.choices(q_prefill, gb10)}
        if cfg.backend == "prefill"
    }
    assert prefill_choices == {
        GemvConfig(backend="prefill", prefill_tile=tile)
        for tile in _PREFILL_TK128_TILES
    }
    assert any(cfg.backend == "torch" for _, cfg in TUNING.choices(q_prefill, gb10))

    q_small_m = replace(q_prefill, max_rows=16)
    assert not any(
        cfg.backend == "prefill" for _, cfg in TUNING.choices(q_small_m, gb10)
    )

    for bad_backend in ("simt", "tc", "mma", "torch"):
        with pytest.raises(ValueError, match="prefill_tile"):
            TUNING.validate_config(
                q_prefill,
                GemvConfig(backend=bad_backend, prefill_tile=_PREFILL_TK128_TILES[0]),
                gb10,
            )
    with pytest.raises(ValueError, match="prefill_tile"):
        TUNING.validate_config(
            replace(q_prefill, in_features=5120 - 64),
            GemvConfig(backend="prefill", prefill_tile=_PREFILL_TK128_TILES[0]),
            gb10,
        )


def test_device_sm_count_accepts_detected_device_and_partial_stubs():
    pro6000_id = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    detected = DetectedDevice(0, pro6000_id)
    stub = SimpleNamespace(compute_capability=(12, 0))
    q = replace(
        query(),
        max_rows=8,
        in_features=10240,
        out_features=336,
        autotune_effort="default",
    )
    assert TUNING.default_config(q, detected) == TUNING.default_config(q, pro6000_id)
    assert {c for _, c in TUNING.choices(q, detected)} == {
        c for _, c in TUNING.choices(q, pro6000_id)
    }
    stub_default = TUNING.default_config(q, stub)
    stub_selected = {c for _, c in TUNING.choices(q, stub)}
    assert stub_default in stub_selected


def test_high_sm_wide_n_default_stays_in_choices_and_effort_off():
    from b12x.gemm.bf16_gemv._tuning import _weight_bytes

    pro6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    for n in (1536, 2048, 4096):
        for rows in (9, 12, 16):
            q = replace(
                query(),
                max_rows=rows,
                in_features=2560,
                out_features=n,
                autotune_effort="default",
            )
            default = TUNING.default_config(q, pro6000)
            selected = {c for _, c in TUNING.choices(q, pro6000)}
            assert default == GemvConfig(backend="tc", split_k=1)
            assert default in selected
            off_selected = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="off"), pro6000)
            }
            assert off_selected == {default}

    q_fp32 = replace(query(), in_features=512, out_features=512, weight_dtype="float32")
    assert _weight_bytes(q_fp32) == 512 * 512 * 4
    q_bf16 = replace(q_fp32, weight_dtype="bfloat16")
    assert _weight_bytes(q_bf16) == 512 * 512 * 2


def test_sm_count_96_threshold_and_1mib_boundary():
    sm95 = DeviceIdentity("nvidia", (12, 0), 95, "SM95 Test")
    sm96 = DeviceIdentity("nvidia", (12, 0), 96, "SM96 Test")
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    q_dram = replace(
        query(),
        max_rows=8,
        in_features=10240,
        out_features=336,
        autotune_effort="default",
    )
    tc_splits_95 = {
        c.split_k for _, c in TUNING.choices(q_dram, sm95) if c.backend == "tc"
    }
    tc_splits_96 = {
        c.split_k for _, c in TUNING.choices(q_dram, sm96) if c.backend == "tc"
    }
    tc_splits_gb10 = {
        c.split_k for _, c in TUNING.choices(q_dram, gb10) if c.backend == "tc"
    }
    assert 2 in tc_splits_95
    assert 2 in tc_splits_gb10
    assert tc_splits_96 and all(21 * sk >= 96 for sk in tc_splits_96)
    assert TUNING.default_config(q_dram, sm96) == GemvConfig(backend="tc", split_k=5)

    # 1 MiB boundary: 512 * 896 * 2 = 917,504 B (< 1 MiB) vs 512 * 1024 * 2 = 1 MiB.
    q_below_1mib = replace(
        query(),
        max_rows=8,
        in_features=896,
        out_features=512,
        autotune_effort="default",
    )
    q_at_1mib = replace(q_below_1mib, in_features=1024)
    below_splits = {
        c.split_k for _, c in TUNING.choices(q_below_1mib, sm96) if c.backend == "tc"
    }
    at_splits = {
        c.split_k for _, c in TUNING.choices(q_at_1mib, sm96) if c.backend == "tc"
    }
    assert {1, 2} <= below_splits
    assert 1 in at_splits
    assert 2 not in at_splits
    assert any(32 * sk >= 96 for sk in at_splits if sk > 1)


def test_dram_split_k_floor_exempts_split_k_1_and_preserves_simt():
    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    pro6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    for device in (pro5000, pro6000):
        for n, k, expect_sk1, expect_pruned_sk2 in (
            (336, 10240, False, True),
            (512, 2560, True, True),
            (384, 5120, False, True),
            (1024, 512, True, False),
            (752, 2560, True, True),
        ):
            n_blocks = (n + 15) // 16
            for rows in (6, 8, 12, 16):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=k,
                    out_features=n,
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, device)
                selected = {c for _, c in TUNING.choices(q, device)}
                off_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="off"), device
                    )
                }
                audit_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="audit"), device
                    )
                }
                assert default in selected
                assert off_selected == {default}
                assert selected <= audit_selected

                tc_splits = {c.split_k for c in selected if c.backend == "tc"}
                audit_tc_splits = {
                    c.split_k for c in audit_selected if c.backend == "tc"
                }
                assert (1 in tc_splits) is expect_sk1
                assert all(n_blocks * sk >= 96 for sk in tc_splits if sk > 1)
                if expect_pruned_sk2:
                    assert 2 not in tc_splits
                    assert 2 in audit_tc_splits

                # SIMT configs remain unpruned (beats TC on 384x5120 M=6,8).
                simt_rows = {c.rows_per_tile for c in selected if c.backend == "simt"}
                assert {1, 2, 4, 8} <= simt_rows


def test_low_sm_and_none_default_membership_across_tc_pruned_regime():
    from b12x.gemm.bf16_gemv._tuning import _tc_eligible, _torch_eligible

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")
    sm95 = DeviceIdentity("nvidia", (12, 0), 95, "SM95 Test")
    devices = (
        None,
        DetectedDevice(None, None),
        DetectedDevice(0, gb10),
        SimpleNamespace(),
        SimpleNamespace(compute_capability=(12, 0)),
        SimpleNamespace(sm_count=48),
        SimpleNamespace(identity=SimpleNamespace(sm_count=48)),
        gb10,
        rtx5080,
        sm95,
    )
    shapes = (
        # N <= 496 (n_blocks < 32) with 1 not in tc_splits (including real MoE routers)
        (32, 5120),
        (336, 10240),
        (384, 5120),
        (496, 4096),
        # N <= 496 with K=32 (chunks=1 -> fallback tc_splits == (1,))
        (384, 32),
        # 497 <= N <= 4096 (n_blocks >= 32, 1 in tc_splits -> tc_splits[0] == 1)
        (497, 4096),
        (512, 2560),
        (1024, 512),
        (4096, 2560),
        # N > 4096 (outside torch-pruned band)
        (4097, 2560),
        (8192, 5120),
    )

    for device in devices:
        for n, k in shapes:
            for rows in (1, 8, 9, 12, 16, 17, 256):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=k,
                    out_features=n,
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, device)
                TUNING.validate_config(q, default, device)
                space = TUNING.parameter_space(q, device)
                space.validate(TUNING.config_payload(default))
                selected = {c for _, c in TUNING.choices(q, device)}
                off_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="off"), device
                    )
                }
                audit_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="audit"), device
                    )
                }
                assert default in selected
                assert off_selected == {default}
                assert selected <= audit_selected

                torch_pruned = _tc_eligible(q) and rows <= 16 and n <= 4096
                if torch_pruned:
                    assert GemvConfig(backend="torch") not in selected
                    if _torch_eligible(q):
                        assert GemvConfig(backend="torch") in audit_selected
                    if rows > 8:
                        tc_splits = _tc_split_k_candidates(q, device)
                        assert default == GemvConfig(backend="tc", split_k=tc_splits[0])
                elif rows > 8 and _torch_eligible(q):
                    assert default == GemvConfig(backend="torch")
                    assert default in selected

    # Spot-check exact splits on GB10 and device=None (including N <= 496 where 1 not in tc_splits).
    for device in (gb10, None):
        q_router = replace(
            query(),
            max_rows=12,
            in_features=5120,
            out_features=384,
            autotune_effort="default",
        )
        assert 1 not in _tc_split_k_candidates(q_router, device)
        assert TUNING.default_config(q_router, device) == GemvConfig(
            backend="tc", split_k=2
        )
        q_k32 = replace(q_router, in_features=32)
        assert _tc_split_k_candidates(q_k32, device) == (1,)
        assert TUNING.default_config(q_k32, device) == GemvConfig(
            backend="tc", split_k=1
        )
        q_wide = replace(q_router, in_features=2560, out_features=512)
        assert TUNING.default_config(q_wide, device) == GemvConfig(
            backend="tc", split_k=1
        )
        # M <= 8 defaults remain SIMT on <96-SM / None.
        assert TUNING.default_config(replace(q_router, max_rows=8), device) == (
            GemvConfig(backend="simt", rows_per_tile=4, block_threads=128)
        )


def test_low_sm_and_none_default_membership_fp32_output_and_unaligned_output():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    stub = SimpleNamespace(compute_capability=(12, 0))
    for device in (gb10, None, stub):
        for output_dtype in ("bfloat16", "float32"):
            for output_aligned in (True, False):
                for n, k in (
                    (336, 10240),
                    (384, 5120),
                    (384, 32),
                    (512, 2560),
                    (4096, 2560),
                ):
                    for rows in (9, 12, 16):
                        q = replace(
                            query(),
                            max_rows=rows,
                            in_features=k,
                            out_features=n,
                            output_dtype=output_dtype,
                            output_aligned=output_aligned,
                            autotune_effort="default",
                        )
                        default = TUNING.default_config(q, device)
                        selected = {c for _, c in TUNING.choices(q, device)}
                        off_selected = {
                            c
                            for _, c in TUNING.choices(
                                replace(q, autotune_effort="off"), device
                            )
                        }
                        assert default.backend == "tc"
                        assert default == GemvConfig(
                            backend="tc",
                            split_k=_tc_split_k_candidates(q, device)[0],
                        )
                        assert default in selected
                        assert off_selected == {default}
                        assert GemvConfig(backend="torch") not in selected


def test_hyperconnection_gate_non_sm12x_default_stays_in_space():
    from b12x.gemm.hyperconnection_gate._tuning import (
        TUNING as GATE_TUNING,
        Query as GateQuery,
    )

    for device in (
        DeviceIdentity("nvidia", (8, 0), 80, "A100-80"),
        SimpleNamespace(compute_capability=(10, 3)),
    ):
        for rows in (9, 12, 16):
            for hidden, streams, rank in ((64, 1, 32), (384, 1, 320), (512, 2, 320)):
                q = GateQuery(
                    max_rows=rows,
                    hidden_size=hidden,
                    streams=streams,
                    rank=rank,
                )
                default = GATE_TUNING.default_config(q, device)
                GATE_TUNING.validate_config(q, default, device)
                space = GATE_TUNING.parameter_space(q, device)
                space.validate(GATE_TUNING.config_payload(default))
                selected = {c for _, c in GATE_TUNING.choices(q, device)}
                assert default in selected
