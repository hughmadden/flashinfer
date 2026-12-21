"""Precision and materialization choices retain their numerical prerequisites."""

from dataclasses import replace

import pytest

from b12x.preparation import DeviceIdentity, FrozenMapping


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "SM120")


@pytest.mark.parametrize("mode", ("auto", "quantized", "a16"))
@pytest.mark.parametrize("cutoff", (0, 32, 128, 256))
def test_dense_a16_cutoff_constrains_candidates_and_covers_unlisted_counts(
    mode, cutoff
):
    from types import SimpleNamespace
    import torch
    from b12x.gemm.blockscaled import BlockscaledQuery, plan_regimes

    query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=128,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        activation_mode=mode,
        activation_scale_available=True,
    )
    plan = plan_regimes(query, exact_m=(4, 64), a16_max_tokens=cutoff)
    states = {}
    for rows, child in plan.variants.items():
        expected = "a16" if rows <= cutoff else mode
        assert child.query.activation_mode == expected
        candidates = child.contract.eligible_plan(child.query, DEVICE).candidates
        assert candidates
        if expected != "auto":
            assert all(config.mode == expected for _, config in candidates)
        states[rows] = SimpleNamespace(query=child.query, required_workspace=rows)
    state = plan._assemble(states, None)
    for rows in (1, 4, 17, 31, 32, 33, 64, 127, 128):
        selected = state.resolve(torch.empty(rows, 256, device="meta"))
        assert selected.query.activation_mode == ("a16" if rows <= cutoff else mode)
        assert selected.query.num_tokens >= rows
    assert state.required_workspace == 128


@pytest.mark.parametrize("cutoff", (-1, 1.5, True))
def test_a16_cutoff_rejects_invalid_values(cutoff):
    import torch
    from b12x.gemm.blockscaled import BlockscaledQuery, plan_regimes
    from b12x.moe.fused_moe import ActivationMode, ActivationSpec

    query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=128,
        in_features=256,
        padded_in_features=256,
        out_features=128,
    )
    with pytest.raises(ValueError, match="nonnegative integer"):
        plan_regimes(query, a16_max_tokens=cutoff)
    with pytest.raises(ValueError, match="nonnegative integer"):
        ActivationSpec(
            mode=ActivationMode.A4,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            a16_max_tokens=cutoff,
        )


@pytest.mark.parametrize("rows", (1, 8, 128))
def test_dense_nvfp4_auto_races_a4_and_a16(rows):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=rows,
        in_features=2560,
        padded_in_features=2560,
        out_features=512,
        activation_mode="auto",
        activation_scale_available=True,
    )
    configs = [config for _, config in TUNING.eligible_plan(query, DEVICE).candidates]
    expected_modes = {"a16", "quantized"} if rows <= 32 else {"quantized"}
    assert {config.mode for config in configs} == expected_modes
    audit_configs = [
        config
        for _, config in TUNING.eligible_plan(
            replace(query, autotune_effort="audit"), DEVICE
        ).candidates
    ]
    assert {config.mode for config in audit_configs} == {"a16", "quantized"}
    assert TUNING.configure(query, device=DEVICE).default.mode == (
        "a16" if rows <= 8 else "quantized"
    )
    for mode in ("a16", "quantized"):
        forced = replace(query, activation_mode=mode)
        assert {
            config.mode for _, config in TUNING.eligible_plan(forced, DEVICE).candidates
        } == {mode}
        selected = next(config for config in audit_configs if config.mode == mode)
        assert (
            TUNING.configure(query, device=DEVICE, override=selected).default
            == selected
        )


def test_dense_nvfp4_without_activation_scale_excludes_a4():
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=1,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        activation_mode="auto",
        activation_scale_available=False,
    )
    assert {
        config.mode for _, config in TUNING.eligible_plan(query, DEVICE).candidates
    } == {"a16"}


@pytest.mark.parametrize("recipe", ("nvfp4", "iq2_xs", "iq2_xxs", "q8_0"))
@pytest.mark.parametrize("sm_count", (48, 188))
@pytest.mark.parametrize(
    "rows,k,n", ((1, 512, 768), (2, 2048, 640), (16, 3072, 1536), (256, 2048, 768))
)
def test_dense_heuristic_respects_zero_split_workspace(recipe, sm_count, rows, k, n):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe=recipe,
        num_tokens=rows,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode="a16",
        workspace_form="provided",
        workspace_nbytes=0,
    )
    device = DeviceIdentity("nvidia", (12, 0), sm_count, "test device")
    selected = TUNING.configure(query, device=device, search=False).default
    assert selected.split_k == 1


def _check_a16_choices(query, device, *, packed, gemv, quantized=False):
    """Check declared configs and their effective identities before compilation."""
    from b12x.gemm.blockscaled import plan
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig, TUNING
    from b12x.preparation import DetectedDevice

    configs = [c for _, c in TUNING.eligible_plan(query, device).candidates]
    expected_modes = {"a16", "quantized"} if quantized else {"a16"}
    assert {c.mode for c in configs} == expected_modes
    assert all(
        c.mma_warps is None and c.a16_backend == "auto"
        for c in configs
        if c.mode == "quantized"
    )
    a16 = [c for c in configs if c.mode == "a16"]
    assert set(a16) == {
        BlockscaledConfig(
            mode="a16", tile_m=m, tile_n=n, tile_k=k, split_k=s, mma_warps=w
        )
        for m, n, k, s, w in packed
    } | {
        BlockscaledConfig(
            mode="a16",
            a16_backend="tc_gemv",
            tile_m=16,
            tile_n=n,
            tile_k=64,
            split_k=s,
            mma_warps=w,
        )
        for n, s, w in gemv
    }
    declaration = plan(query)
    keys = set()
    for config in a16:
        assert BlockscaledConfig.from_config(FrozenMapping(config.to_dict())) == config
        (job,) = declaration._compile_jobs(config, DetectedDevice(0, device))
        assert job.args[0]["recipe"] == query.recipe
        assert job.args[0]["activation_mode"] == query.activation_mode
        assert job.args[1] == config.to_dict()
        assert job.args[2:4] == (None, None)
        key = TUNING.equivalence_key(query, device, config)
        assert key["mode"] == "a16"
        assert key["tile_n"] == config.tile_n
        if config.a16_backend == "tc_gemv":
            # Requested warps can collapse to a divisor of the K chunks per split.
            assert key["backend"] == "tc_gemv"
            assert key["split_k"] == config.split_k
            assert (key["warps"], key.get("chunk_k")) == gemv[
                config.tile_n, config.split_k, config.mma_warps
            ]
        else:
            assert key["mma_warps"] == config.mma_warps
            assert (key["tile_m"], key["tile_k"]) == (config.tile_m, config.tile_k)
            # At K2560 a packed K256 launch can use only ten splits.
            tiles = query.in_features // config.tile_k
            assert key["split_k"] == min(config.split_k, tiles)
        keys.add(FrozenMapping(key))
    assert len(keys) == len(a16)


def _nvfp4_packed_choices():
    from itertools import product

    # M128 requires N128. All five split requests fit the supplied workspaces.
    return {
        (m, width, depth, split, None)
        for m, width, depth, split in product(
            (16, 32, 64, 128), (64, 128), (64, 128, 256), (1, 2, 4, 8, 16)
        )
        if m != 128 or width == 128
    }


@pytest.mark.parametrize("k,n", ((4096, 18560), (8192, 4096)))
@pytest.mark.parametrize("rows", (1, 2, 4, 8, 16, 256))
def test_super3_mamba_tuning_can_select_wide_k_without_changing_precision(k, n, rows):
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )

    query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=rows,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode="a16",
        activation_scale_available=False,
        output_mode="functional",
        workspace_form="provided",
        workspace_nbytes=2_000_000_000,
        expected_m=rows if rows <= 16 else None,
    )
    device = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    packed = _nvfp4_packed_choices()
    gemv = {}
    if rows <= 16:
        # TC-GEMV uses a K64 descriptor but processes K256 chunks here.
        splits = {
            18560: {16: (1,), 32: (1,), 64: (1, 2)},
            4096: {16: (1, 2), 32: (1, 2, 4), 64: (1, 2, 4, 8)},
        }[n]
        gemv = {
            (width, split, warps): (warps, 256)
            for width, counts in splits.items()
            for split in counts
            for warps in (
                (4,)
                if width == 64
                else (4, 8, 16)
                if (width == 16 and split == 1)
                else (4, 8)
            )
        }
    # Decode prefers TC-GEMV; audit also retains every packed wide-K choice.
    _check_a16_choices(
        replace(query, autotune_effort="default"),
        device,
        packed=() if rows <= 16 else packed,
        gemv=gemv,
    )
    _check_a16_choices(
        replace(query, autotune_effort="audit"), device, packed=packed, gemv=gemv
    )
    with pytest.raises(ValueError, match="M128 tile requires N128"):
        TUNING.validate_config(
            query,
            BlockscaledConfig(mode="a16", tile_m=128, tile_n=64, tile_k=64, split_k=1),
            device,
        )


def _nvfp4_query():
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery

    return MoeDecodeQuery(
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=32,
        hidden_size=512,
        intermediate_size=512,
        top_k=4,
        num_tokens=1024,
        routed_rows=4096,
        route_num_experts=32,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("mma_view",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(),
        shared_input_scales=True,
    )


def _nvfp4_a16_query(rows=1):
    return replace(
        _nvfp4_query(),
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        num_experts=256,
        hidden_size=6144,
        intermediate_size=256,
        top_k=8,
        num_tokens=rows,
        routed_rows=rows * 8,
        route_num_experts=256,
        weight_layouts=("source_native",),
        w4a16_weight_layout="modelopt",
        w4a16_scale_format="e4m3_k16",
    )


@pytest.mark.parametrize("rows", (4, 32, 4096))
@pytest.mark.parametrize("capability", (False, True))
def test_csf_inline_candidates_follow_declared_precision(rows, capability):
    from b12x.moe.fused_moe._tuning import TUNING
    from b12x.moe.fused_moe._preparation import _decode_query

    query = replace(
        _nvfp4_a16_query(rows),
        w4a16_weight_layout="packed",
        csf_inline_scales=True,
        controls=FrozenMapping({"w4a16_a4_prefill_enabled": capability}),
    )
    keys = []
    for choice in (None, False, True):
        declared = replace(query, a4_prefill=choice)
        encoded = TUNING.encode_query(declared)
        assert _decode_query(encoded) == declared
        keys.append(encoded)
        candidates = [c for _, c in TUNING.eligible_plan(declared, DEVICE).candidates]
        assert candidates
        # H=6144 (% 256 == 0) with e4m3_k16 supports inline CSF on both A16 and A4 prefill.
        assert {c.csf_inline_scales for c in candidates} == {False, True}
        # Non-256-aligned H or e8m0_k32 disables inline CSF only when A4 prefill
        # is explicitly requested; optional A4 (choice is None) falls back to
        # standard W4A16 inline CSF on shapes A4 prefill does not compile.
        expected_restricted = {False} if choice is True else {False, True}
        bad_h = replace(declared, hidden_size=6016)
        assert {
            c.csf_inline_scales
            for _, c in TUNING.eligible_plan(bad_h, DEVICE).candidates
        } == expected_restricted
        bad_sf = replace(
            declared,
            source_format="fp4_e8m0_k32",
            w4a16_scale_format="e8m0_k32",
        )
        assert {
            c.csf_inline_scales
            for _, c in TUNING.eligible_plan(bad_sf, DEVICE).candidates
        } == expected_restricted
    assert keys[0] != keys[1] != keys[2]


def test_moe_a4_prefill_options_are_immutable_numerical_controls(monkeypatch):
    import torch
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe import _preparation
    from b12x.moe.fused_moe._tuning import TUNING

    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "1")
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_TERMS", "1")
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_WARPS", "8")
    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=32, hidden_size=512, intermediate_size=512
        ),
    )._impl
    query = replace(
        _nvfp4_query(),
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        weight_layouts=tuple(layout.value for layout in weight_plan.weight_layouts),
        w4a16_weight_layout=weight_plan.w4a16_weight_layout,
        w4a16_scale_format=weight_plan.w4a16_scale_format,
        controls=_preparation._control_snapshot(),
    )
    config = TUNING.configure(query, device=DEVICE, search=False).default
    for variable, value in (
        ("B12X_W4A16_A4_PREFILL", "0"),
        ("B12X_W4A16_A4_PREFILL_TERMS", "2"),
        ("B12X_W4A16_A4_PREFILL_WARPS", "16"),
    ):
        with monkeypatch.context() as changed:
            changed.setenv(variable, value)
            different = replace(query, controls=_preparation._control_snapshot())
            assert TUNING.encode_query(query) != TUNING.encode_query(different)
            caps = _preparation._lower_caps(
                query, config, weight_plan, torch.device("cuda", 0)
            )
            assert (
                caps.w4a16_a4_prefill_enabled,
                caps.w4a16_a4_prefill_terms,
                caps.w4a16_a4_prefill_warps,
            ) == (True, 1, 8)


@pytest.mark.parametrize("enabled", (None, "0"))
@pytest.mark.parametrize(
    "variable,value",
    (
        ("B12X_W4A16_A4_PREFILL_TERMS", "3"),
        ("B12X_W4A16_A4_PREFILL_WARPS", "4"),
    ),
)
def test_disabled_moe_a4_prefill_ignores_inactive_controls(
    monkeypatch, enabled, variable, value
):
    from b12x.moe.fused_moe import _preparation

    if enabled is None:
        monkeypatch.delenv("B12X_W4A16_A4_PREFILL", raising=False)
    else:
        monkeypatch.setenv("B12X_W4A16_A4_PREFILL", enabled)
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_TERMS", "1")
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_WARPS", "8")
    baseline = _preparation._control_snapshot()
    monkeypatch.setenv(variable, value)
    assert _preparation._control_snapshot() == baseline
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "1")
    with pytest.raises(ValueError, match=variable):
        _preparation._control_snapshot()


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_moe_a4_prefill_ignores_retired_token_threshold(enabled, monkeypatch):
    from b12x.moe.fused_moe import _preparation

    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", enabled)
    monkeypatch.delenv("B12X_W4A16_A4_PREFILL_MIN_TOKENS", raising=False)
    baseline = _preparation._control_snapshot()
    for value in ("1", "3072", "invalid"):
        monkeypatch.setenv("B12X_W4A16_A4_PREFILL_MIN_TOKENS", value)
        assert _preparation._control_snapshot() == baseline


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_moe_a4_preparation_ignores_environment_controls(enabled, monkeypatch):
    from b12x.moe.fused_moe import _preparation

    for name in (
        "B12X_W4A16_A4_PREFILL",
        "B12X_W4A16_A4_PREFILL_TERMS",
        "B12X_W4A16_A4_PREFILL_WARPS",
    ):
        monkeypatch.setenv(name, "invalid")
    controls = _preparation._control_snapshot(enabled)
    assert controls["w4a16_a4_prefill_enabled"] is enabled
    assert controls["w4a16_a4_prefill_terms"] == 1
    assert controls["w4a16_a4_prefill_warps"] == 8


@pytest.mark.parametrize("value", ["-1", "2", "true"])
def test_moe_a4_prefill_enable_rejects_non_boolean_controls(value, monkeypatch):
    from b12x.moe.fused_moe import _preparation

    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", value)
    with pytest.raises(ValueError, match="B12X_W4A16_A4_PREFILL"):
        _preparation._control_snapshot()


@pytest.mark.parametrize("capability,sms", (((12, 0), 188), ((12, 1), 48)))
@pytest.mark.parametrize("rows", (1, 2, 4, 8, 9, 16, 128, 1024))
def test_moe_candidates_preserve_declared_activation_precision(capability, sms, rows):
    from b12x.moe.fused_moe._tuning import TUNING

    query = _nvfp4_a16_query(rows)
    device = DeviceIdentity("nvidia", capability, sms, "synthetic Blackwell")
    default = TUNING.configure(query, device=device).default
    configs = [config for _, config in TUNING.eligible_plan(query, device).candidates]
    assert default.backend == "w4a16"
    assert {
        config.w4a16_route_mode for config in configs if config.backend == "w4a16"
    } == ({"direct", "packed"} if rows <= 8 else {"packed"})
    assert {config.backend for config in configs} == {"w4a16"}
    assert default in configs
    pinned_a4 = replace(query, quant_mode="nvfp4", quant_modes=("nvfp4",))
    assert all(
        config.backend != "w4a16"
        for _, config in TUNING.eligible_plan(pinned_a4, device).candidates
    )


@pytest.mark.parametrize(
    "changes",
    (
        {"hidden_size": 192},
        {"top_k": 33, "routed_rows": 33},
        {"apply_router_weight_on_input": True},
        {"collect_activation_amax": True},
        {"io_dtype": "float16"},
    ),
)
def test_moe_native_direct_rejects_unsupported_query_and_override(changes):
    from b12x.moe.fused_moe._tuning import TUNING

    query = _nvfp4_a16_query()
    direct = TUNING.configure(query, device=DEVICE).default
    query = replace(query, **changes)
    assert TUNING.configure(query, device=DEVICE).default.w4a16_route_mode == "packed"
    with pytest.raises(ValueError, match="direct routing"):
        TUNING.configure(query, device=DEVICE, override=direct)
    assert not any(
        config.backend == "w4a16" and config.w4a16_route_mode == "direct"
        for _, config in TUNING.eligible_plan(query, DEVICE).candidates
    )


def test_nvfp4_split_materialization_is_a_real_candidate_and_default():
    from b12x.moe.fused_moe._tuning import TUNING

    query = _nvfp4_query()
    configs = [config for _, config in TUNING.eligible_plan(query, DEVICE).candidates]
    assert {config.nvfp4_materialize_intermediate for config in configs} == {
        False,
        True,
    }
    for config in configs:
        if config.nvfp4_materialize_intermediate:
            assert config.nvfp4_share_input and config.dynamic_tile_m == 128
    default = TUNING.configure(query, device=DEVICE).default
    assert default.nvfp4_share_input and default.nvfp4_materialize_intermediate
    assert default in configs


@pytest.mark.parametrize(
    "changes",
    (
        {"shared_input_scales": False},
        {"deterministic_output": True},
        {"activation": "relu2"},
        {"intermediate_size": 320},
        {"controls": FrozenMapping({"dynamic_down_scale": True})},
        {"controls": FrozenMapping({"dynamic_swap_ab": "1"})},
        {"controls": FrozenMapping({"dynamic_work_source": "ready_queue"})},
    ),
)
def test_nvfp4_split_materialization_rejects_unsupported_contracts(changes):
    from b12x.moe.fused_moe._tuning import TUNING

    query = _nvfp4_query()
    split = next(
        config
        for _, config in TUNING.eligible_plan(query, DEVICE).candidates
        if config.nvfp4_materialize_intermediate
    )
    invalid = replace(query, **changes)
    with pytest.raises(ValueError):
        TUNING.configure(invalid, device=DEVICE, override=split)
    assert all(
        not config.nvfp4_materialize_intermediate
        for _, config in TUNING.eligible_plan(invalid, DEVICE).candidates
    )


def test_compact_w4a8_has_only_its_supported_dynamic_routes():
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig, TUNING

    query = replace(
        _nvfp4_query(),
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        intermediate_size=576,
    )
    configs = [config for _, config in TUNING.eligible_plan(query, DEVICE).candidates]
    # Upstream #597 prunes micro at M >= 512 under default effort while audit
    # retains full coverage.
    assert {config.backend for config in configs} == {"dynamic"}
    audit_configs = [
        config
        for _, config in TUNING.eligible_plan(
            replace(query, autotune_effort="audit"), DEVICE
        ).candidates
    ]
    assert {config.backend for config in audit_configs} == {"dynamic", "micro"}
    assert len({TUNING.config_payload(c) for c in configs}) == len(configs)
    # This non-prequantized call exceeds the 256-route compact Triton limit.
    # Check every tile at every eligible grid cap on the 188-SM device.
    base = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
    )
    assert {c for c in configs if c.backend == "dynamic"} == {
        replace(base, dynamic_tile_m=tile, max_active_clusters=cap)
        for tile in (16, 64, 128)
        for cap in (None, 47, 64, 94, 128, 141, 164, 188)
    }
    for invalid in (
        replace(base, dynamic_tile_m=32),
        replace(base, dynamic_route_mode="direct"),
        replace(base, route_planner="triton"),
    ):
        with pytest.raises(ValueError, match="compact N64|Triton route planner"):
            TUNING.validate_config(query, invalid, DEVICE)


@pytest.mark.parametrize("heads", (1, 12, 16, 20, 32))
@pytest.mark.parametrize("mode", ("decode", "extend"))
def test_v41_precision_candidates_match_native_head_group_contract(heads, mode):
    import torch
    from b12x.attention import compressed_sparse_mla as mla
    from b12x.attention.compressed_sparse_mla._tuning import TUNING

    q = torch.empty((3, heads, 512), dtype=torch.bfloat16)
    cache = torch.empty((2, 64 * 528), dtype=torch.uint8)
    plan = mla.plan(
        mla.Caps(
            device="cpu",
            num_q_heads=heads,
            max_q_rows=3,
            max_width=128,
            swa_width=128,
            indexed_width=0,
            cache_format="deepseek_v41",
            mode=mode,
        ),
        invocation=mla.invocation_from_tensors(
            q=q, swa_k_cache=cache, out=torch.empty_like(q)
        ),
    )
    configs = [
        config for _, config in TUNING.eligible_plan(plan.query, DEVICE).candidates
    ]
    expected = (
        {("bf16", 16), ("fp8", 16)}
        if mode == "extend"
        else {
            ("bf16", 16),
            ("fp8", 8),
        }
    )
    if mode == "decode" and heads % 16 == 0:
        expected.add(("fp8", 16))
    assert {
        (config.v41_compute_mode, config.v41_heads_per_block) for config in configs
    } == expected
    default = TUNING.configure(plan.query, device=DEVICE).default
    assert default in configs and default.v41_compute_mode == "bf16"
    assert default.v41_heads_per_block == 16
    for config in configs:
        assert (
            TUNING.configure(plan.query, device=DEVICE, override=config).default
            == config
        )
    invalid = replace(default, v41_compute_mode="bf16", v41_heads_per_block=8)
    with pytest.raises(ValueError, match="head grouping"):
        TUNING.configure(plan.query, device=DEVICE, override=invalid)
    if mode == "decode" and heads % 16:
        with pytest.raises(ValueError, match="complete 16-head groups"):
            TUNING.configure(
                plan.query,
                device=DEVICE,
                override=replace(
                    default, v41_compute_mode="fp8", v41_heads_per_block=16
                ),
            )


@pytest.mark.parametrize("mode", ("decode", "extend"))
def test_compressed_mla_rejects_unaligned_q_before_preparation(mode):
    import torch
    from b12x.attention import compressed_sparse_mla as mla

    storage = torch.empty(3 * 16 * 512 + 1, dtype=torch.bfloat16)
    q = storage[1:].view(3, 16, 512)
    cache = torch.empty((2, 64 * 528), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Q requires 16-byte alignment"):
        mla.plan(
            mla.Caps(
                device="cpu",
                num_q_heads=16,
                max_q_rows=3,
                max_width=128,
                swa_width=128,
                indexed_width=0,
                cache_format="deepseek_v41",
                mode=mode,
            ),
            invocation=mla.invocation_from_tensors(
                q=q, swa_k_cache=cache, out=torch.empty_like(q)
            ),
        )


def test_mxfp8_a16_races_compute_warps_without_merging_programs():
    from itertools import product

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )

    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=2560,
        padded_in_features=2560,
        out_features=512,
        activation_mode="auto",
    )
    # (CTA width, split, requested warps) -> (effective warps, NVFP4 chunk K).
    # The 40 K64 chunks admit distinct 4/8-warp programs at split 5 and
    # 2/4-warp programs at split 10. Other splits need not have a twin.
    gemv = {
        (16, 2, 4): (4, None),
        (16, 4, 4): (2, None),
        (16, 5, 4): (4, None),
        (16, 5, 8): (8, None),
        (16, 8, 4): (1, None),
        (16, 10, 2): (2, None),
        (16, 10, 4): (4, None),
    }
    _check_a16_choices(
        replace(query, autotune_effort="default"),
        DEVICE,
        packed=product((16,), (32, 64, 128), (256,), (1,), (4,)),
        gemv=gemv,
    )
    # Audit lifts the decode preference, retaining both warp counts at every
    # packed geometry and the separate quantized candidates.
    _check_a16_choices(
        replace(query, autotune_effort="audit"),
        DEVICE,
        packed=product((16,), (32, 64, 128), (64, 128, 256), (1, 2, 4, 8, 16), (2, 4)),
        gemv=gemv,
        quantized=True,
    )
    invalid = BlockscaledConfig(
        mode="a16", tile_m=16, tile_n=64, tile_k=256, split_k=1, mma_warps=8
    )
    with pytest.raises(ValueError, match="explicit compute warps"):
        TUNING.validate_config(query, invalid, DEVICE)

    # Only TC-GEMV can set explicit NVFP4 warps. At split 8 the two requests
    # both lower to one warp, so only the first survives deduplication.
    nvfp4 = replace(query, recipe="nvfp4", global_scale_kind="multiplier")
    nv_gemv = {
        (width, split, requested): (effective, 64)
        for width in (16, 32)
        for split, requested, effective in (
            (2, 4, 4), (2, 8, 5), (4, 4, 2), (4, 8, 5), (8, 2, 1)
        )
    }
    _check_a16_choices(
        replace(nvfp4, autotune_effort="default"), DEVICE, packed=(), gemv=nv_gemv
    )
    _check_a16_choices(
        replace(nvfp4, autotune_effort="audit"),
        DEVICE,
        packed=_nvfp4_packed_choices(),
        gemv=nv_gemv,
    )
    with pytest.raises(ValueError, match="explicit compute warps"):
        TUNING.validate_config(nvfp4, replace(invalid, mma_warps=4), DEVICE)
    mxfp4 = replace(
        query, recipe="mxfp4", global_scale_kind="none", autotune_effort="audit"
    )
    assert all(
        c.mma_warps is None
        for _, c in TUNING.eligible_plan(mxfp4, DEVICE).candidates
        if c.a16_backend != "tc_gemv"
    )


def test_nvfp4_m16_races_compute_warps_with_the_same_route_choices():
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig, TUNING

    query = replace(_nvfp4_query(), num_tokens=4, routed_rows=16)
    configs = [config for _, config in TUNING.eligible_plan(query, DEVICE).candidates]
    m16 = [
        config
        for config in configs
        if config.backend == "dynamic" and config.dynamic_tile_m == 16
    ]
    assert {config.dynamic_mma_warps for config in m16} == {None, 4}
    for config in m16:
        assert replace(config, dynamic_mma_warps=None) in m16
        assert replace(config, dynamic_mma_warps=4) in m16
        assert MoeDecodeConfig.from_config(FrozenMapping(config.to_dict())) == config
    assert all(
        config.dynamic_mma_warps is None for config in configs if config not in m16
    )


@pytest.mark.parametrize("tile", [16, 32, 64, 128])
@pytest.mark.parametrize("warps", [None, 4])
@pytest.mark.parametrize("clusters", [-1, 0, 1, 126, 188])
def test_dynamic_launch_policy_preserves_compute_warps(tile, warps, clusters):
    from b12x.moe.fused_moe._impl import (
        _encode_dynamic_launch_policy,
        _decode_dynamic_launch_policy,
    )

    for flags in range(32):
        volatile, external, direct, n64, materialize = (
            bool(flags & (1 << bit)) for bit in range(5)
        )
        policy = _encode_dynamic_launch_policy(
            volatile_launch_state=volatile,
            external_route_plan_requested=external,
            planned_tile_m=tile,
            planned_direct_routing=direct,
            w4a8_n64_repacked=n64,
            nvfp4_materialize_intermediate=materialize,
            mma_warps=warps,
            policy_max_active_clusters=clusters,
        )
        assert _decode_dynamic_launch_policy(policy) == (
            volatile,
            external,
            tile,
            direct,
            n64,
            materialize,
            warps,
            clusters,
        )
