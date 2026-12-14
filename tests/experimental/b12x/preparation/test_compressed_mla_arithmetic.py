"""Arithmetic constraints select legal MLA candidates without pinning kernel plans."""

from dataclasses import asdict, replace
from contextlib import nullcontext
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import compressed_sparse_mla as mla
from b12x.attention.compressed_sparse_mla._preparation import _caps
from b12x.attention.compressed_sparse_mla._tuning import (
    _FUSED_MXFP8_WO_QUERY_FIELDS,
    SparseMlaQuery,
    TUNING,
)
from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation.session import PreparationJob, _declaration_key


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "SM120")


def declaration(*, heads=16, mode="decode", indexed=False, arithmetic=None):
    q = torch.empty((3, heads, 512), dtype=torch.bfloat16)
    cache = torch.empty((2, 64 * 528), dtype=torch.uint8)
    options = {} if arithmetic is None else {"compute_mode": arithmetic}
    caps = mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=3,
        max_width=256 if indexed else 128,
        swa_width=128,
        indexed_width=128 if indexed else 0,
        cache_format="deepseek_v41",
        mode=mode,
        **options,
    )
    return mla.plan(
        caps,
        invocation=mla.invocation_from_tensors(
            q=q,
            swa_k_cache=cache,
            indexed_k_cache=cache if indexed else None,
            out=torch.empty_like(q),
        ),
    )


@pytest.mark.parametrize("heads", [1, 8, 16, 24, 32])
@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
@pytest.mark.parametrize("indexed", [False, True])
def test_bf16_restricts_arithmetic_and_retains_other_tuning_domains(
    heads, mode, indexed
):
    auto = declaration(heads=heads, mode=mode, indexed=indexed)
    constrained = declaration(
        heads=heads, mode=mode, indexed=indexed, arithmetic="bf16"
    )
    assert auto.override is None and constrained.override is None
    auto_configuration = auto.contract.configure(auto.query, device=DEVICE)
    configuration = constrained.contract.configure(constrained.query, device=DEVICE)
    auto_choices = auto.contract.eligible_plan(auto.query, DEVICE).candidates
    choices = constrained.contract.eligible_plan(constrained.query, DEVICE).candidates
    assert {config for _, config in choices} == {
        config for _, config in auto_choices if config.v41_compute_mode == "bf16"
    }
    assert choices and configuration.default in {config for _, config in choices}
    assert configuration.default.v41_compute_mode == "bf16"
    assert configuration.default.v41_heads_per_block == 16
    auto_domains = {knob.name: knob.values for knob in auto_configuration.space.knobs}
    domains = {knob.name: knob.values for knob in configuration.space.knobs}
    assert domains.pop("v41_compute_mode") == ("bf16",)
    assert auto_domains.pop("v41_compute_mode") == ("fp8", "bf16")
    assert domains == auto_domains
    encoded = constrained.contract.encode_query(constrained.query)
    assert constrained.contract.query_schema_version == 30
    assert "compute_mode" in constrained.contract.query_fields
    assert "v41_compute_mode" not in encoded
    assert encoded["compute_mode"] == "bf16"
    assert SparseMlaQuery(**encoded) == constrained.query
    assert _declaration_key(auto) != _declaration_key(constrained)
    restored = _caps(constrained.query, configuration.default, 0)
    assert restored.compute_mode == "bf16"
    assert restored.kv_dtype == torch.uint8
    for field in (
        "kv_dtype",
        "swa_page_size",
        "indexed_page_size",
        "swa_cache_shape",
        "indexed_cache_shape",
    ):
        assert getattr(constrained.query, field) == getattr(auto.query, field)


@pytest.mark.parametrize("heads", [1, 8, 16, 24, 32])
@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
def test_auto_retains_default_candidates_and_query_cache_identity(heads, mode):
    implicit = declaration(heads=heads, mode=mode)
    explicit = declaration(heads=heads, mode=mode, arithmetic="auto")
    assert implicit.contract is TUNING and explicit.contract is TUNING
    assert TUNING.query_schema_version == 29
    legacy_payload = asdict(implicit.query)
    for field_name in (
        "compute_mode",
        "q_angles_present",
        "swa_history_present",
        "mxfp8_inv_rope_heads_per_group",
        *_FUSED_MXFP8_WO_QUERY_FIELDS,
    ):
        del legacy_payload[field_name]
    assert implicit.contract.encode_query(implicit.query) == legacy_payload
    legacy = replace(implicit, query=SparseMlaQuery(**legacy_payload))
    assert _declaration_key(implicit) == _declaration_key(legacy)
    assert implicit.contract.encode_query(
        implicit.query
    ) == explicit.contract.encode_query(explicit.query)
    defaults = [
        plan.contract.configure(plan.query, device=DEVICE).default
        for plan in (implicit, explicit)
    ]
    assert defaults[0] == defaults[1]
    assert defaults[0].v41_compute_mode == "bf16"
    assert defaults[0].v41_heads_per_block == 16
    configs = [
        config for _, config in TUNING.eligible_plan(implicit.query, DEVICE).candidates
    ]
    expected = (
        {("bf16", 16), ("fp8", 16)} if mode != "decode" else {("bf16", 16), ("fp8", 8)}
    )
    if mode == "decode" and heads % 16 == 0:
        expected.add(("fp8", 16))
    assert {
        (config.v41_compute_mode, config.v41_heads_per_block) for config in configs
    } == expected


@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
def test_bf16_rejects_direct_or_cached_fp8_configuration(mode):
    constrained = declaration(mode=mode, arithmetic="bf16")
    contract = constrained.contract
    configuration = contract.configure(constrained.query, device=DEVICE)
    fp8 = replace(configuration.default, v41_compute_mode="fp8")
    assignment = FrozenMapping(asdict(fp8))
    with pytest.raises(ValueError, match="arithmetic constraint"):
        contract.configure(constrained.query, device=DEVICE, override=fp8)
    with pytest.raises(ValueError, match="arithmetic constraint"):
        contract.validate_config(constrained.query, fp8, DEVICE)
    with pytest.raises(ValueError):
        configuration.space.validate(assignment)
    with pytest.raises(ValueError):
        contract.lower(constrained.query, DEVICE, assignment)
    # Cached assignments also pass through lowering after parameter-space validation.
    with pytest.raises(ValueError, match="arithmetic constraint"):
        contract._lower(constrained.query, DEVICE, assignment)


def test_compile_payload_rejects_fp8_before_lowering(monkeypatch):
    from b12x.attention.compressed_sparse_mla import _preparation

    constrained = declaration(arithmetic="bf16")
    fp8 = replace(
        TUNING.default_config(constrained.query, DEVICE), v41_compute_mode="fp8"
    )
    monkeypatch.setattr(
        _preparation,
        "_lower_launch",
        lambda *_: pytest.fail("invalid config reached lowering"),
    )
    compile_payload = inspect.unwrap(_preparation.compile_compressed_sparse_mla)
    with pytest.raises(ValueError, match="arithmetic constraint"):
        compile_payload(constrained.query.to_dict(), asdict(fp8), 0)


@pytest.mark.parametrize("arithmetic", ["fp8", "float32", None, 1])
def test_caps_rejects_unsupported_arithmetic_constraints(arithmetic):
    with pytest.raises(ValueError, match="'auto' or 'bf16'"):
        mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=3,
            max_width=128,
            cache_format="deepseek_v41",
            compute_mode=arithmetic,
        )


def test_bf16_constraint_requires_mixed_v41_cache_format():
    with pytest.raises(ValueError, match="requires cache_format='deepseek_v41'"):
        mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=3,
            max_width=128,
            cache_format="deepseek_v4",
            compute_mode="bf16",
        )


def test_sm12x_v41_auto_defaults_to_bf16_and_preserves_other_targets_and_v4():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    b300 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
    b200 = DeviceIdentity("nvidia", (10, 0), 148, "NVIDIA B200")
    ada = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA RTX 4090")

    for mode in ("decode", "extend", "verify", "draft_extend"):
        for heads in (8, 16, 24, 32, 64, 128):
            plan = declaration(heads=heads, mode=mode, arithmetic="auto")
            q = plan.query
            for sm12x_dev in (DEVICE, gb10):
                cfg = TUNING.default_config(q, sm12x_dev)
                assert cfg.v41_compute_mode == "bf16"
                assert cfg.v41_heads_per_block == 16
                TUNING.validate_config(q, cfg, sm12x_dev)
                off_set, def_set, audit_set = (
                    {
                        c
                        for _, c in TUNING.choices(
                            replace(q, autotune_effort=e), sm12x_dev
                        )
                    }
                    for e in ("off", q.autotune_effort, "audit")
                )
                assert off_set == {cfg}
                assert cfg in def_set
                assert def_set <= audit_set

            for other in (b300, b200, ada, None):
                cfg_other = TUNING.default_config(q, other)
                assert cfg_other.v41_compute_mode == "fp8"
                assert cfg_other.v41_heads_per_block == (
                    8 if mode == "decode" and heads % 16 else 16
                )

    # deepseek_v4 must retain v41_compute_mode="fp8" on both SM120 and SM121.
    v4_query = replace(
        declaration(heads=64, mode="decode", arithmetic="auto").query,
        cache_format="deepseek_v4",
        kv_dtype="float8_e4m3fn",
    )
    for sm12x_dev in (DEVICE, gb10):
        cfg_v4 = TUNING.default_config(v4_query, sm12x_dev)
        assert cfg_v4.v41_compute_mode == "fp8"
        assert cfg_v4.v41_heads_per_block == 16
        TUNING.validate_config(v4_query, cfg_v4, sm12x_dev)


def test_decode_split_swa_and_q_angles_plumbing():
    from types import SimpleNamespace

    from b12x.attention.compressed_sparse_mla._preparation import (
        _PreparedCompressedSparseMla,
        invocation_from_descriptors,
    )

    caps = mla.Caps(
        device="cpu",
        num_q_heads=24,
        max_q_rows=8,
        max_width=640,
        swa_width=128,
        indexed_width=512,
        swa_page_size=64,
        indexed_page_size=64,
        cache_format="deepseek_v41",
        mode="decode",
        compute_mode="bf16",
    )
    inv = invocation_from_descriptors(
        q=FrozenMapping(
            {
                "shape": (8, 24, 512),
                "stride": (24 * 512, 512, 1),
                "alignment": 16,
                "dtype": "bfloat16",
            }
        ),
        swa_cache=FrozenMapping(
            {
                "shape": (16, 64 * 528),
                "stride": (64 * 528, 1),
                "alignment": 16,
                "dtype": "uint8",
            }
        ),
        indexed_cache=FrozenMapping(
            {
                "shape": (16, 64 * 288),
                "stride": (64 * 288, 1),
                "alignment": 16,
                "dtype": "uint8",
            }
        ),
        q_angles_present=True,
        swa_history_present=True,
    )
    assert inv["q_angles_present"] is True
    assert inv["swa_history_present"] is True

    p = mla.plan(caps, invocation=inv)
    assert p.query.q_angles_present is True
    assert p.query.swa_history_present is True
    encoded = p.contract.encode_query(p.query)
    assert encoded["swa_history_present"] is True
    assert encoded["q_angles_present"] is True
    assert SparseMlaQuery(**encoded) == p.query

    cfg = p.contract.configure(p.query, device=DEVICE).default
    assert cfg.v41_compute_mode == "bf16"
    assert not cfg.single_pass
    # Auto compute_mode with swa_history_present=True still locks BF16 H24 decode.
    caps_auto = replace(caps, compute_mode="auto")
    p_auto = mla.plan(caps_auto, invocation=inv)
    auto_modes = {
        c.v41_compute_mode for _, c in p_auto.contract.choices(p_auto.query, DEVICE)
    }
    assert auto_modes == {"bf16"}

    # Non-decode, non-24-head, or non-H24-eligible decode queries reject swa_history_present=True.
    with pytest.raises(ValueError, match="mode='decode'"):
        mla.plan(replace(caps, mode="extend"), invocation=inv)
    with pytest.raises(ValueError, match="24 local Q heads"):
        inv32 = invocation_from_descriptors(
            q=FrozenMapping(
                {
                    "shape": (8, 32, 512),
                    "stride": (32 * 512, 512, 1),
                    "alignment": 16,
                    "dtype": "bfloat16",
                }
            ),
            swa_cache=inv["swa_k_cache"],
            indexed_cache=inv["indexed_k_cache"],
            swa_history_present=True,
        )
        mla.plan(replace(caps, num_q_heads=32), invocation=inv32)
    with pytest.raises(ValueError, match="swa_width > 0"):
        mla.plan(replace(caps, swa_width=0, max_width=512), invocation=inv)
    with pytest.raises(ValueError, match="q_stride\\[-1\\] == 1"):
        inv_strided = invocation_from_descriptors(
            q=FrozenMapping(
                {
                    "shape": (8, 24, 512),
                    "stride": (24 * 512 * 2, 512 * 2, 2),
                    "alignment": 16,
                    "dtype": "bfloat16",
                }
            ),
            swa_cache=inv["swa_k_cache"],
            indexed_cache=inv["indexed_k_cache"],
            swa_history_present=True,
        )
        mla.plan(caps, invocation=inv_strided)
    with pytest.raises(ValueError, match="qk_head_dim == 512"):
        TUNING.validate_query(replace(p.query, qk_head_dim=256), None)

    # Direct config validation rejects single_pass or fp8 when swa_history_present=True.
    with pytest.raises(ValueError, match="multi-split BF16 H24 decode"):
        TUNING.validate_config(
            p_auto.query, replace(cfg, v41_compute_mode="fp8"), DEVICE
        )
    with pytest.raises(
        ValueError,
        match="config path does not match|multi-split BF16 H24 decode",
    ):
        TUNING.validate_config(p_auto.query, replace(cfg, single_pass=True), DEVICE)

    # _lower_launch fails closed if prepare_unified_decode_launch does not select h24_split_swa,
    # and compile_compressed_sparse_mla validates config even when compute_mode == "auto".
    import inspect

    from b12x.attention.compressed_sparse_mla import _preparation as mla_prep

    lower_src = inspect.getsource(mla_prep._lower_launch)
    assert "if query.swa_history_present and not launch.h24_split_swa:" in lower_src
    compile_src = inspect.getsource(mla_prep.compile_compressed_sparse_mla.__wrapped__)
    assert (
        'if query.compute_mode != "auto" or query.swa_history_present:' in compile_src
    )

    # _PreparedCompressedSparseMla.uses_swa_history & run() guard missing/unexpected history.
    import torch

    stub_binding = SimpleNamespace(
        q=torch.empty((8, 24, 512), dtype=torch.bfloat16),
        q_angles=None,
    )
    stub_q_angles = torch.empty((8, 64), dtype=torch.float32)

    prepared_on = _PreparedCompressedSparseMla(
        query=p.query,
        config=cfg,
        scratch_plan=None,
        launch=SimpleNamespace(h24_q_rope=True, h24_split_swa=True),
        mapper=None,
    )
    assert prepared_on.uses_q_angles is True
    assert prepared_on.uses_swa_history is True
    with pytest.raises(ValueError, match="requires swa_history and swa_history_rows"):
        prepared_on.run(
            stub_binding,
            swa_k_cache=None,
            indexed_k_cache=object(),
            q_angles=stub_q_angles,
        )

    p_no_hist = mla.plan(
        caps,
        invocation=invocation_from_descriptors(
            q=inv["q"],
            swa_cache=inv["swa_k_cache"],
            indexed_cache=inv["indexed_k_cache"],
            q_angles_present=True,
            swa_history_present=False,
        ),
    )
    prepared_off = _PreparedCompressedSparseMla(
        query=p_no_hist.query,
        config=cfg,
        scratch_plan=None,
        launch=SimpleNamespace(h24_q_rope=True, h24_split_swa=False),
        mapper=None,
    )
    assert prepared_off.uses_swa_history is False
    with pytest.raises(ValueError, match="swa_history_present=True"):
        prepared_off.run(
            stub_binding,
            swa_k_cache=None,
            indexed_k_cache=object(),
            q_angles=stub_q_angles,
            swa_history=object(),
            swa_history_rows=object(),
        )
