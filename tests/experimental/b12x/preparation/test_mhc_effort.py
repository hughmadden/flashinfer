"""MHC effort tiers preserve heuristic geometry and kernel legality."""

from dataclasses import replace

import pytest

from b12x.norm.mhc import _preparation, _tuning
from b12x.preparation import DetectedDevice, DeviceIdentity, FrozenMapping


def query(tokens=8192, hidden=5120, effort="default", pin=None):
    controls = {"B12X_AUTOTUNE_EFFORT": effort}
    if pin is not None:
        controls["B12X_MHC_PREFILL_TF32_MMA"] = str(int(pin))
    return _tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=hidden,
        split_k=hidden // 64,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
        rms_eps=1e-20,
        norm_eps=1e-20,
        smem_limit=100 << 10,
        controls=FrozenMapping(controls),
    )


def assignment(config):
    values = {k: v for k, v in config.to_dict().items() if k != "projection_tile_m"}
    values["fused_tile_m"] = (
        config.projection_tile_m if config.backend == "tf32_fused" else 16
    )
    values["fused_k_splits"] = (
        config.projection_k_splits if config.backend == "tf32_fused" else 16
    )
    values["gram_proj_tile_m"] = (
        config.projection_tile_m if config.backend == "tf32_gram_proj" else 16
    )
    values["gram_proj_k_splits"] = (
        config.projection_k_splits if config.backend == "tf32_gram_proj" else 1
    )
    for knob in _tuning.TUNING.knobs:
        if not knob.active(values):
            values[knob.name] = knob.otherwise
    return values


@pytest.mark.parametrize("effort", ["default", "audit"])
@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize(
    "tokens", [1, 64, 128, 384, 1024, 2048, 2304, 3072, 3584, 4096, 8192]
)
@pytest.mark.parametrize("pin", [None, True, False])
def test_heuristic_naturally_survives(effort, hidden, tokens, pin):
    q = query(tokens, hidden, effort, pin)
    device = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    config = _tuning.TUNING.default_config(q, device)
    _tuning.TUNING.parameter_space(q, device).validate(assignment(config))


@pytest.mark.parametrize(
    "changes",
    [
        {"projection_num_n_warps": 3},
        {"projection_num_stages": 1},
        {"projection_k_splits": 16},
    ],
)
def test_audit_explores_broad_prefill_tradeoffs(changes):
    q = query(tokens=4096)
    config = replace(_tuning._projection_default_config(q, None), **changes)
    choice = assignment(config)
    with pytest.raises(ValueError, match="efficiency predicates"):
        _tuning.TUNING.parameter_space(q, None).validate(choice)
    space = _tuning.TUNING.parameter_space(query(tokens=4096, effort="audit"), None)
    space.validate(choice)


@pytest.mark.parametrize("effort", ["default", "audit"])
def test_effort_preserves_hard_constraints(effort):
    q = query(effort=effort)
    config = replace(_tuning._projection_default_config(q, None), projection_tile_k=16)
    with pytest.raises(ValueError, match="correctness predicates"):
        _tuning.TUNING.parameter_space(q, None).validate(assignment(config))


@pytest.mark.parametrize("effort", ["default", "audit"])
def test_unsliceable_projection_layout_is_always_illegal(effort):
    q = query(tokens=4096, effort=effort)
    config = replace(_tuning._projection_default_config(q, None), projection_tile_n=48)
    with pytest.raises(ValueError, match="correctness predicates"):
        _tuning.TUNING.parameter_space(q, None).validate(assignment(config))
    with pytest.raises(ValueError, match="cannot slice tile_n=48"):
        _tuning.TUNING.validate_config(q, config, None)


def test_projection_constructor_rejects_unsliceable_layout():
    from b12x.norm.mhc._kernels import MHCPrefillTf32ProjectTmaKernel

    with pytest.raises(ValueError, match="cannot slice tile_n=48"):
        MHCPrefillTf32ProjectTmaKernel(
            hidden_size=5120,
            tile_m=16,
            tile_n=48,
            tile_k=32,
            num_stages=1,
            num_m_warps=1,
            num_n_warps=1,
            k_splits=2,
        )


def test_worker_compiles_legal_mhc_projection_tiles():
    from .test_compile_pool_fake_indexing import _run_offline_worker

    _run_offline_worker(
        """
        from dataclasses import replace
        from tempfile import TemporaryDirectory
        import os
        from b12x.norm import mhc
        from b12x.preparation import autotune_effort
        from b12x.preparation.device import detect_device
        from b12x._lib.compile_plan import compiled_program_available
        from b12x._lib.compile_pool import CompilePool

        compile_pool._initialize_worker(
            0, (12, 0), "synthetic", "RTX PRO 6000", 188, 101376, 102400,
            multiprocessing.get_context("spawn").Array("q", (0, 0)),
        )
        device = detect_device("cuda:0")
        jobs = []
        for operation in ("pre", "post_pre"):
            with autotune_effort("audit"):
                plan = mhc.plan(
                    mhc.Caps(device="cuda:0", max_tokens=4096, hidden_size=5120),
                    invocation=dict(operation=operation, has_norm_weight=True,
                                    lagged_mix=True, expanded_residual=operation == "pre",
                                    rms_eps=1e-20, hc_eps=1e-6, norm_eps=1e-20,
                                    sinkhorn_iters=20),
                )
            default = mhc._tuning._projection_default_config(plan.query, device.identity)
            for tile_n in (24, 32, 64):
                config = replace(default, projection_tile_m=16,
                                 projection_num_m_warps=1, projection_num_n_warps=1,
                                 projection_tile_n=tile_n, projection_tile_k=32,
                                 projection_num_stages=1, projection_k_splits=2)
                plan.contract.validate_config(plan.query, config, device.identity)
                jobs.extend(plan._compile_jobs(config, device))
        with TemporaryDirectory() as cache:
            os.environ["B12X_COMPILE_CACHE_DIR"] = cache
            with CompilePool(device_ordinal=0, compute_capability=(12, 0),
                             device_uuid="synthetic", product_name="RTX PRO 6000",
                             sm_count=188, max_shared_memory_per_block=101376,
                             max_shared_memory_per_multiprocessor=102400,
                             workers=1) as engine:
                descriptions = engine.plan(jobs)
                programs = engine.submit_plans(descriptions)
                engine.wait(programs)
                assert all(compiled_program_available(p) for p in programs)
                assert engine.summary().cute_compilations > 0
        assert not torch.cuda.is_initialized()
        """
    )


def test_effort_captured_and_removed_from_compile_cache_key(monkeypatch):
    from b12x.norm import mhc

    invocation = FrozenMapping({"operation": "collapse"})
    caps = mhc.Caps(device="cpu", max_tokens=1, hidden_size=5120)
    plans = []
    for effort in ("default", "audit"):
        monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", effort)
        plans.append(mhc.plan(caps, invocation=invocation))
    assert plans[0].query.controls["B12X_AUTOTUNE_EFFORT"] == "default"
    assert plans[1].query.controls["B12X_AUTOTUNE_EFFORT"] == "audit"
    assert _tuning.TUNING.encode_query(plans[0].query) != _tuning.TUNING.encode_query(
        plans[1].query
    )
    monkeypatch.setattr(_preparation, "_compile_mhc", lambda *args: args)
    keys = [
        _preparation.compile_mhc(_tuning.TUNING.encode_query(plan.query), {}, {}, 0)
        for plan in plans
    ]
    assert keys[0] == keys[1]


def test_off_selects_only_heuristic():
    q = query(effort="off")
    configuration = _tuning.TUNING.configure(q, device=None)
    candidates = list(_tuning.TUNING.iterate(configuration))
    assert len(candidates) == 1
    assert candidates[0][1] == configuration.default


def test_missing_effort_control_selects_the_default_tier():
    q = replace(query(), controls=FrozenMapping())
    assert _tuning.TUNING.parameter_space(q, None).autotune_effort.value == "default"


def test_padding_tiles_are_never_raced_and_resource_limits_hold():
    config = replace(
        _tuning._projection_default_config(query(tokens=4096), None),
        projection_tile_n=64,
    )
    for effort in ("default", "audit"):
        q = query(tokens=4096, effort=effort)
        with pytest.raises(ValueError, match="correctness predicates"):
            _tuning.TUNING.parameter_space(q, None).validate(assignment(config))
    config = replace(config, projection_tile_k=256, projection_num_stages=4)
    with pytest.raises(ValueError, match="correctness predicates"):
        _tuning.TUNING.parameter_space(q, None).validate(assignment(config))


def test_off_returns_lowerable_assignment_for_materialized_default():
    q = query(tokens=128, effort="off")
    configuration = _tuning.TUNING.configure(q, device=None)
    [(choice, config)] = list(_tuning.TUNING.iterate(configuration))
    assert config == configuration.default
    assert "projection_tile_m" not in choice
    assert _tuning.TUNING.lower(q, None, choice) == config


@pytest.mark.parametrize("tokens", [128, 255, 256, 512, 1024])
@pytest.mark.parametrize("operation", ["pre", "post_pre"])
@pytest.mark.parametrize("with_norm", [False, True])
def test_lagged_search_uses_fused_until_tma_prefill(tokens, operation, with_norm):
    q = replace(
        query(tokens=tokens),
        operation=operation,
        expanded_residual=operation == "pre",
        has_norm_weight=with_norm,
    )
    configurations = [config for _, config in _tuning.TUNING.choices(q, None)]
    expected = {"tf32_fused"}
    if with_norm and 256 <= tokens < 1024:
        expected.update({"tf32_tma", "tf32_gram_proj"})
    assert {config.backend for config in configurations} == expected
    assert _tuning.TUNING.default_config(q, None) in configurations


def test_broadcast_lagged_pre_keeps_native():
    q = replace(query(tokens=8), operation="pre", expanded_residual=False)
    assert {config.backend for _, config in _tuning.TUNING.choices(q, None)} == {
        "native"
    }


def test_nonlagged_decode_races_both_backends():
    # The native/TF32 crossover is measured. Pruning TF32 below a token count
    # was a 188-SM guess and is no longer an efficiency predicate.
    q = replace(query(tokens=8), lagged_mix=False)
    assert {config.backend for _, config in _tuning.TUNING.choices(q, None)} == {
        "native",
        "tf32_tma",
    }


@pytest.mark.parametrize("effort", ["off", "default", "audit"])
@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize(
    "tokens", [1, 6, 8, 12, 16, 32, 48, 64, 128, 256, 384, 512, 1024, 2048]
)
@pytest.mark.parametrize("lagged_mix", [False, True])
@pytest.mark.parametrize("operation", ["post_pre", "pre"])
@pytest.mark.parametrize("has_norm", [False, True])
def test_sm121_heuristic_naturally_survives_and_roundtrips(
    effort, hidden, tokens, lagged_mix, operation, has_norm
):
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    q = replace(
        query(tokens=tokens, hidden=hidden, effort=effort),
        operation=operation,
        expanded_residual=operation == "pre",
        lagged_mix=lagged_mix,
        has_norm_weight=has_norm,
    )
    config = _tuning.TUNING.default_config(q, sm121)
    _tuning.TUNING.validate_config(q, config, sm121)
    if effort == "off":
        configuration = _tuning.TUNING.configure(q, device=sm121)
        [(choice, yielded)] = list(_tuning.TUNING.iterate(configuration))
        assert yielded == config
        assert _tuning.TUNING.lower(q, sm121, choice) == config
    else:
        _tuning.TUNING.parameter_space(q, sm121).validate(assignment(config))


@pytest.mark.parametrize("tokens,tile", [(64, 16), (128, 32), (1024, 32)])
def test_sm89_fused_mhc_keeps_its_lagged_full_split_contract(tokens, tile):
    ada = DeviceIdentity("nvidia", (8, 9), 114, "AD102")
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    q = query(tokens=tokens, hidden=5120, effort="audit")
    contract = _tuning.TUNING
    cfg = contract.configure(q, device=ada)
    assert cfg.default == _tuning._fused_config(q, tile, 160)
    assert contract.lower(q, ada, assignment(cfg.default)) == cfg.default
    knobs = {k.name: k.values for k in cfg.space.knobs}
    assert knobs["fused_k_splits"] == (160,)
    assert knobs["fused_tile_m"] == ((16,) if tokens < 128 else (16, 32))
    assert "tf32_gram_proj" not in knobs["backend"]
    with pytest.raises(ValueError, match="SM89 fused mHC"):
        contract.configure(q, device=ada, override=contract.default_config(q, gb10))
    with pytest.raises(ValueError, match="Blackwell"):
        contract.configure(q, device=ada, override=_tuning._gram_proj_config(16, 1))
    plain = replace(q, lagged_mix=False)
    assert contract.default_config(plain, ada).backend == "tf32_tma"
    with pytest.raises(ValueError, match="SM89 fused mHC"):
        contract.configure(plain, device=ada, override=cfg.default)


def test_sm121_wave_limit_uses_the_detected_identity():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    detected = DetectedDevice(ordinal=0, identity=gb10)
    q = query(tokens=1024)
    contract = _tuning.TUNING
    assert contract.default_config(q, detected) == contract.default_config(q, gb10)
    assert (
        contract.parameter_space(q, detected).knobs
        == contract.parameter_space(q, gb10).knobs
    )


@pytest.mark.parametrize("sms", [114, 128])
def test_sm89_prefill_opt_out_keeps_the_unfused_default_lowerable(sms):
    ada = DeviceIdentity("nvidia", (8, 9), sms, "AD102")
    q = replace(
        query(tokens=1024),
        controls=FrozenMapping(
            {"B12X_MHC_SM89_FUSED_PREFILL": "0", "B12X_AUTOTUNE_EFFORT": "off"}
        ),
    )
    contract = _tuning.TUNING
    cfg = contract.configure(q, device=ada)
    assert cfg.default.backend == "tf32_tma"
    assert contract.lower(q, ada, assignment(cfg.default)) == cfg.default
    assert [c for _, c in contract.iterate(cfg)] == [cfg.default]


def test_sm121_fused_defaults_and_reachability_preserve_non_sm121():
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "synthetic SM103")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")

    expected_by_hidden = {
        4096: (
            (1, "native", None, None),
            (7, "native", None, None),
            (8, "tf32_fused", 64, 32),
            (32, "tf32_fused", 64, 32),
            (64, "tf32_fused", 64, 32),
            (128, "tf32_fused", 64, 16),
            (256, "tf32_fused", 64, 8),
            (512, "tf32_fused", 64, 4),
            (768, "tf32_fused", 64, 4),
            (1024, "tf32_fused", 64, 8),
            (2048, "tf32_fused", 64, 8),
        ),
        5120: (
            (1, "native", None, None),
            (7, "native", None, None),
            (8, "tf32_fused", 64, 40),
            (32, "tf32_fused", 64, 40),
            (64, "tf32_fused", 64, 40),
            (128, "tf32_fused", 64, 20),
            (256, "tf32_fused", 64, 10),
            (512, "tf32_fused", 64, 5),
            (768, "tf32_fused", 64, 4),
            (1024, "tf32_fused", 64, 8),
            (2048, "tf32_fused", 64, 8),
        ),
        7168: (
            (1, "native", None, None),
            (7, "native", None, None),
            (8, "tf32_fused", 64, 28),
            (32, "tf32_fused", 64, 28),
            (64, "tf32_fused", 64, 28),
            (128, "tf32_fused", 64, 14),
            (256, "tf32_fused", 64, 8),
            (512, "tf32_fused", 64, 4),
            (768, "tf32_fused", 64, 4),
            (1024, "tf32_fused", 64, 8),
            (2048, "tf32_fused", 64, 8),
        ),
    }

    # Small non-lagged decode stays native below M=8 and uses wave-packed tile_m=64 g_steps=4 for M >= 8.
    for hidden, table in expected_by_hidden.items():
        for tokens, exp_backend, exp_tm, exp_ks in table:
            q = replace(query(tokens=tokens, hidden=hidden), lagged_mix=False)
            cfg = _tuning.TUNING.default_config(q, sm121)
            assert cfg.backend == exp_backend
            if exp_backend == "tf32_fused":
                assert cfg.projection_tile_m == exp_tm
                assert cfg.projection_k_splits == exp_ks

        # Lagged mHC on SM121 uses wave-packed tile_m=64 g_steps=4 from M=1 through M=768 and k_splits=8 at M >= 769.
        for tokens, _, exp_tm, exp_ks in table:
            if exp_tm is None:
                exp_tm, exp_ks = table[2][2], table[2][3]
            q_lag = query(tokens=tokens, hidden=hidden)
            cfg_lag = _tuning.TUNING.default_config(q_lag, sm121)
            assert cfg_lag.backend == "tf32_fused"
            assert cfg_lag.projection_tile_m == exp_tm
            assert cfg_lag.projection_k_splits == exp_ks

    # Autotuner reachability on SM121: M=4 exposes tf32_fused alongside native/tf32_tma,
    # and fused choices expose tile_m in (16, 32, 64) and g_steps=4 k_splits alongside total_steps.
    q4 = replace(query(tokens=4, hidden=5120), lagged_mix=False)
    backends_4_sm121 = {cfg.backend for _, cfg in _tuning.TUNING.choices(q4, sm121)}
    assert {"native", "tf32_tma", "tf32_fused"} <= backends_4_sm121
    for other in (None, sm103, sm120):
        backends_4_other = {cfg.backend for _, cfg in _tuning.TUNING.choices(q4, other)}
        assert "tf32_fused" not in backends_4_other

    q64 = replace(query(tokens=64, hidden=5120), lagged_mix=False)
    fused_64_sm121 = [
        cfg
        for _, cfg in _tuning.TUNING.choices(q64, sm121)
        if cfg.backend == "tf32_fused"
    ]
    assert {cfg.projection_tile_m for cfg in fused_64_sm121} == {16, 32, 64}
    assert {4, 5, 8, 10, 16, 20, 40, 160} <= {
        cfg.projection_k_splits for cfg in fused_64_sm121
    }

    # Non-SM121 targets keep unchanged defaults and parameter spaces at M=32, 64, 256, 512.
    for other in (None, sm103, sm120):
        assert (
            _tuning.TUNING.default_config(
                replace(query(tokens=32, hidden=5120), lagged_mix=False), other
            ).backend
            == "native"
        )
        cfg_64_other = _tuning.TUNING.default_config(
            replace(query(tokens=64, hidden=5120), lagged_mix=False), other
        )
        assert cfg_64_other.backend == "tf32_fused"
        assert cfg_64_other.projection_tile_m == 16
        assert cfg_64_other.projection_k_splits == 160
        assert (
            _tuning.TUNING.default_config(query(tokens=512, hidden=5120), other).backend
            == "tf32_tma"
        )

    # Explicit pins still override SM121 fused defaults.
    assert (
        _tuning.TUNING.default_config(
            query(tokens=512, hidden=5120, pin=False), sm121
        ).backend
        == "native"
    )
    assert (
        _tuning.TUNING.default_config(
            query(tokens=512, hidden=5120, pin=True), sm121
        ).backend
        == "tf32_tma"
    )
