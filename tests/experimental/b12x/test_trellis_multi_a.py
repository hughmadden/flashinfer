"""P1-2 Unified Multi-A Dense Trellis + Fused Hadamard/SwiGLU tests (CPU + SM12x CUDA)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from b12x.gemm import trellis_linear
from b12x.gemm.trellis_linear._hadamard import (
    _PreparedHadamard128MultiPre,
    _PreparedHadamard128PostSplit,
    _PreparedHadamard128SwigluPre,
    hadamard_128,
    hadamard_128_multi_pre,
    hadamard_128_multi_pre_ref,
    hadamard_128_post_split,
    hadamard_128_post_split_ref,
    hadamard_128_ref,
    hadamard_128_swiglu_pre,
    hadamard_128_swiglu_pre_ref,
    make_prepared_hadamard_128,
    make_prepared_hadamard_128_multi_pre,
    make_prepared_hadamard_128_post_split,
    make_prepared_hadamard_128_swiglu_pre,
)
from b12x.gemm.trellis_linear._tuning import (
    TUNING,
    TrellisConfig,
    TrellisQuery,
    _sm120_streamk_schedule,
    validate_config,
    validate_query,
)
from b12x.preparation import DeviceIdentity


SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell Max-Q")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")
SM89_128 = DeviceIdentity("nvidia", (8, 9), 128, "SM89")


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _dummy_weight(
    *,
    in_features: int,
    out_features: int,
    params_dtype: torch.dtype = torch.float16,
    bits: int = 4,
    codebook: str = "mcg",
    num_suh_slices: int = 1,
    with_suh_down: bool = False,
):
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight

    empty = torch.empty(0)
    suh = (
        torch.empty((in_features,), dtype=torch.float16)
        if num_suh_slices == 1
        else torch.empty((num_suh_slices, in_features), dtype=torch.float16)
    )
    svh = torch.empty((out_features,), dtype=torch.float16)
    suh_down = (
        torch.empty((out_features // 2,), dtype=torch.float16)
        if with_suh_down
        else None
    )
    return PreparedTrellis256DenseWeight(
        trellis=empty,
        suh=suh,
        svh=svh,
        scale=empty,
        global_scale=empty,
        workspace=empty,
        in_features=in_features,
        out_features=out_features,
        params_dtype=params_dtype,
        trellis_bits=bits,
        trellis_codebook=codebook,
        suh_down=suh_down,
    )


def _query(**overrides) -> TrellisQuery:
    base = dict(
        max_rows=16,
        in_features=5120,
        out_features=16384,
        input_dtype="bfloat16",
        compute_dtype="float16",
        output_dtype="bfloat16",
        codebook="mcg",
        bits=4,
    )
    base.update(overrides)
    return TrellisQuery(**base)


# ---------------------------------------------------------------------------
# CPU tests: Schema, validation, default_config divisibility, memory, refs
# ---------------------------------------------------------------------------


def test_query_schema_version_and_defaults():
    assert TUNING.query_schema_version == 24
    assert {"multi_a_n_bounds", "skip_input_hadamard", "post_mode"} <= TUNING.query_fields
    q = _query()
    assert q.multi_a_n_bounds == ()
    assert q.skip_input_hadamard is False
    assert q.post_mode == "flat"
    validate_query(q)

    # List normalization -> tuple
    q_list = _query(multi_a_n_bounds=[10240])
    assert q_list.multi_a_n_bounds == (10240,)
    validate_query(q_list)

    with pytest.raises(TypeError, match="integers"):
        _query(multi_a_n_bounds=(True,))
    with pytest.raises(TypeError, match="tuple"):
        _query(multi_a_n_bounds=10240)


def test_query_from_weight_defaults_all_modes():
    pytest.importorskip("cutlass")
    w_flat = _dummy_weight(in_features=5120, out_features=16384, num_suh_slices=2)
    q_flat = trellis_linear.query_from_weight(
        w_flat,
        max_rows=8,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(10240,),
        post_mode="flat",
    )
    assert (q_flat.input_dtype, q_flat.compute_dtype, q_flat.output_dtype) == (
        "bfloat16",
        "float16",
        "bfloat16",
    )
    validate_query(q_flat)

    w_split = _dummy_weight(in_features=5120, out_features=14336, num_suh_slices=3)
    q_split = trellis_linear.query_from_weight(
        w_split,
        max_rows=16,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(12288, 13312),
        post_mode="split",
    )
    assert (q_split.input_dtype, q_split.compute_dtype, q_split.output_dtype) == (
        "bfloat16",
        "float16",
        "bfloat16",
    )
    validate_query(q_split)

    w_mlp = _dummy_weight(
        in_features=5120, out_features=34816, num_suh_slices=2, with_suh_down=True
    )
    q_swiglu = trellis_linear.query_from_weight(
        w_mlp,
        max_rows=16,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(17408,),
        post_mode="swiglu_pre",
    )
    # swiglu_pre defaults output_dtype to compute_dtype (rot_down feeds down_proj).
    assert (q_swiglu.input_dtype, q_swiglu.compute_dtype, q_swiglu.output_dtype) == (
        "bfloat16",
        "float16",
        "float16",
    )
    validate_query(q_swiglu)

    w_down = _dummy_weight(in_features=17408, out_features=5120, params_dtype=torch.float16)
    q_down = trellis_linear.query_from_weight(
        w_down,
        max_rows=16,
        input_dtype=torch.float16,
        output_dtype=torch.bfloat16,
        skip_input_hadamard=True,
    )
    assert (q_down.input_dtype, q_down.compute_dtype, q_down.output_dtype) == (
        "float16",
        "float16",
        "bfloat16",
    )
    validate_query(q_down)


def test_query_validation_rejects_invalid_combinations():
    # Invalid post_mode
    with pytest.raises(ValueError):
        validate_query(_query(post_mode="unknown"))
    # skip_input_hadamard dtype mismatch
    with pytest.raises(ValueError, match="input_dtype to match compute_dtype"):
        validate_query(
            _query(
                input_dtype="bfloat16",
                compute_dtype="float16",
                output_dtype="bfloat16",
                skip_input_hadamard=True,
            )
        )
    # skip_input_hadamard + multi_a_n_bounds
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_query(
            _query(
                input_dtype="float16",
                compute_dtype="float16",
                output_dtype="bfloat16",
                multi_a_n_bounds=(10240,),
                skip_input_hadamard=True,
            )
        )
    # skip_input_hadamard + post_mode != flat
    with pytest.raises(ValueError, match="post_mode='flat'"):
        validate_query(
            _query(
                input_dtype="float16",
                compute_dtype="float16",
                output_dtype="float16",
                post_mode="swiglu_pre",
                skip_input_hadamard=True,
            )
        )
    # Mismatched output_dtype in normal flat mode
    with pytest.raises(ValueError, match="output_dtype to match input_dtype"):
        validate_query(
            _query(input_dtype="bfloat16", compute_dtype="float16", output_dtype="float16")
        )
    # Invalid multi_a_n_bounds: non-increasing, out-of-range, unaligned, too many
    for bad_bounds in (
        (0,),
        (16384,),
        (8192, 8192),
        (10240, 8192),
        (64,),
        (128, 256, 512),
    ):
        with pytest.raises(ValueError):
            validate_query(_query(multi_a_n_bounds=bad_bounds))
    # post_mode="split" without bounds
    with pytest.raises(ValueError, match="non-empty multi_a_n_bounds"):
        validate_query(_query(post_mode="split", multi_a_n_bounds=()))
    # post_mode="swiglu_pre" with bad bounds or odd-128 N
    with pytest.raises(ValueError, match="divisible by 128"):
        validate_query(_query(out_features=384, post_mode="swiglu_pre"))
    with pytest.raises(ValueError, match="multi_a_n_bounds"):
        validate_query(
            _query(out_features=1024, multi_a_n_bounds=(256,), post_mode="swiglu_pre")
        )
    # Pair layout with multi_a_n_bounds
    with pytest.raises(ValueError, match="weight_layout='native'"):
        validate_query(
            _query(
                in_features=256,
                out_features=512,
                bits=3,
                weight_layout="p24_k",
                pair_kind="P24",
                rate_axis="k",
                multi_a_n_bounds=(256,),
            )
        )


def test_validate_config_enforces_tile_n_divides_multi_a_bounds():
    q = _query(in_features=512, out_features=1024, multi_a_n_bounds=(384,))
    validate_query(q)
    # tile_n=256 does NOT divide 384 -> must fail
    with pytest.raises(ValueError):
        validate_config(
            q,
            TrellisConfig(backend="cutedsl", block_rows=64, tile_k=64, tile_n=256),
            SM120_188,
        )
    # tile_n=128 and tile_n=64 divide 384 -> valid
    for tk, tn in ((64, 128), (128, 64)):
        validate_config(
            q,
            TrellisConfig(backend="cutedsl", block_rows=16, tile_k=tk, tile_n=tn),
            SM120_188,
        )


@pytest.mark.parametrize("device", (SM120_188, SM121_48, SM103_148, SM89_128))
@pytest.mark.parametrize("max_rows", (1, 8, 16, 64, 96, 128, 192, 256, 512))
@pytest.mark.parametrize(
    ("in_features", "out_features", "bounds", "post_mode", "skip_pre"),
    [
        # Quokka MLP TP1 / TP2 / TP4 (gate+up)
        (5120, 34816, (17408,), "swiglu_pre", False),
        (5120, 17408, (8704,), "swiglu_pre", False),
        (5120, 8704, (4352,), "swiglu_pre", False),
        # Quokka GDN TP1 / TP2 / TP4 (qkv+z)
        (5120, 16384, (10240,), "flat", False),
        (5120, 8192, (5120,), "flat", False),
        (5120, 4096, (2560,), "flat", False),
        # Quokka FullAttn TP1 / TP2 / TP4 (q+k+v)
        (5120, 14336, (12288, 13312), "split", False),
        (5120, 7168, (6144, 6656), "split", False),
        (5120, 3584, (3072, 3328), "split", False),
        # Quokka MLP down_proj (skip_input_hadamard=True)
        (17408, 5120, (), "flat", True),
        (8704, 5120, (), "flat", True),
        (4352, 5120, (), "flat", True),
        # General non-256-aligned bounds (must never select tile_n=256!)
        (512, 512, (128,), "split", False),
        (512, 1024, (384,), "flat", False),
        (512, 1024, (128, 384), "split", False),
        (5120, 1536, (640,), "flat", False),
        (4096, 4096, (1152,), "split", False),
        (4096, 12288, (6016,), "flat", False),
    ],
)
def test_default_config_tile_divisibility_and_membership(
    device, max_rows, in_features, out_features, bounds, post_mode, skip_pre
):
    q = _query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        input_dtype="float16" if skip_pre else "bfloat16",
        compute_dtype="float16",
        output_dtype="float16" if post_mode == "swiglu_pre" else "bfloat16",
        multi_a_n_bounds=bounds,
        post_mode=post_mode,
        skip_input_hadamard=skip_pre,
    )
    validate_query(q)
    cfg = TUNING.default_config(q, device)
    validate_config(q, cfg, device)
    for b in bounds:
        assert b % cfg.tile_n == 0
    for effort in ("off", "default"):
        active = replace(q, autotune_effort=effort)
        choices = {c for _, c in TUNING.choices(active, device)}
        assert cfg in choices
        for c in choices:
            for b in bounds:
                assert b % c.tile_n == 0


def test_memory_requirements_and_plan_validation():
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._preparation import plan as trellis_plan
    from b12x.preparation.types import _plan_scope

    detected = SimpleNamespace(ordinal=0, identity=SM120_188)
    cfg = TrellisConfig(backend="cutedsl", block_rows=16, tile_k=128, tile_n=64)
    m, k, n = 16, 5120, 14336

    def _mem(q, w):
        declaration = trellis_plan(q, weight=w)
        with _plan_scope(declaration):
            return declaration._memory_requirements(cfg, detected)

    # Single-A
    w1 = _dummy_weight(in_features=k, out_features=n, num_suh_slices=1)
    q1 = trellis_linear.query_from_weight(
        w1,
        max_rows=m,
        input_dtype=torch.bfloat16,
        gemm_output_provided=True,
        rotated_compute_provided=True,
    )
    req1 = _mem(q1, w1)
    by_name1 = {s.name: s.nbytes for s in req1.scratch}
    assert by_name1 == {
        "trellis_linear.gemm_output": m * n * 2,
        "trellis_linear.rotated_compute": 1 * m * k * 2,
    }

    # Multi-A S=2 (GDN qkv+z)
    w2 = _dummy_weight(in_features=k, out_features=16384, num_suh_slices=2)
    q2 = trellis_linear.query_from_weight(
        w2,
        max_rows=m,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(10240,),
        post_mode="flat",
        gemm_output_provided=True,
        rotated_compute_provided=True,
    )
    req2 = _mem(q2, w2)
    by_name2 = {s.name: s.nbytes for s in req2.scratch}
    assert by_name2 == {
        "trellis_linear.gemm_output": m * 16384 * 2,
        "trellis_linear.rotated_compute": 2 * m * k * 2,
    }

    # Multi-A S=3 (FullAttn q+k+v)
    w3 = _dummy_weight(in_features=k, out_features=n, num_suh_slices=3)
    q3 = trellis_linear.query_from_weight(
        w3,
        max_rows=m,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(12288, 13312),
        post_mode="split",
        gemm_output_provided=True,
        rotated_compute_provided=True,
    )
    req3 = _mem(q3, w3)
    by_name3 = {s.name: s.nbytes for s in req3.scratch}
    assert by_name3 == {
        "trellis_linear.gemm_output": m * n * 2,
        "trellis_linear.rotated_compute": 3 * m * k * 2,
    }

    # skip_input_hadamard=True -> rotated_compute omitted (0 bytes)
    w_down = _dummy_weight(in_features=17408, out_features=5120, num_suh_slices=1)
    q_skip = trellis_linear.query_from_weight(
        w_down,
        max_rows=m,
        input_dtype=torch.float16,
        output_dtype=torch.bfloat16,
        skip_input_hadamard=True,
        gemm_output_provided=True,
        rotated_compute_provided=False,
    )
    req_skip = _mem(q_skip, w_down)
    by_name_skip = {s.name: s.nbytes for s in req_skip.scratch}
    assert by_name_skip == {
        "trellis_linear.gemm_output": m * 5120 * 2,
    }
    assert "trellis_linear.rotated_compute" not in by_name_skip

    # skip_input_hadamard=True rejects rotated_compute_provided=True explicitly.
    with pytest.raises(ValueError, match="rotated_compute_provided"):
        trellis_plan(replace(q_skip, rotated_compute_provided=True), weight=w_down)

    # plan() rejects mismatched suh slice count and missing suh_down
    w1_16k = _dummy_weight(in_features=k, out_features=16384, num_suh_slices=1)
    with pytest.raises(ValueError, match="slice"):
        trellis_plan(q2, weight=w1_16k)
    with pytest.raises(ValueError, match="slice"):
        trellis_plan(q1, weight=w3)
    w_mlp_no_down = _dummy_weight(
        in_features=k, out_features=8704, num_suh_slices=2, with_suh_down=False
    )
    q_mlp = trellis_linear.query_from_weight(
        w_mlp_no_down,
        max_rows=m,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(4352,),
        post_mode="swiglu_pre",
    )
    with pytest.raises(ValueError, match="suh_down"):
        trellis_plan(q_mlp, weight=w_mlp_no_down)


def test_compile_jobs_isolate_multi_a_and_modes():
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._preparation import plan as trellis_plan

    detected = SimpleNamespace(ordinal=0, identity=SM120_188)
    cfg = TrellisConfig(backend="cutedsl", block_rows=16, tile_k=128, tile_n=64)
    w1 = _dummy_weight(in_features=5120, out_features=16384, num_suh_slices=1)
    w2 = _dummy_weight(
        in_features=5120, out_features=16384, num_suh_slices=2, with_suh_down=True
    )
    q_single = trellis_linear.query_from_weight(
        w1, max_rows=16, input_dtype=torch.bfloat16
    )
    q_multi_flat = trellis_linear.query_from_weight(
        w2,
        max_rows=16,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(10240,),
        post_mode="flat",
    )
    q_multi_split = trellis_linear.query_from_weight(
        w2,
        max_rows=16,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(10240,),
        post_mode="split",
    )
    q_swiglu = trellis_linear.query_from_weight(
        w2,
        max_rows=16,
        input_dtype=torch.bfloat16,
        multi_a_n_bounds=(8192,),
        post_mode="swiglu_pre",
    )
    q_skip = trellis_linear.query_from_weight(
        w1,
        max_rows=16,
        input_dtype=torch.float16,
        output_dtype=torch.bfloat16,
        skip_input_hadamard=True,
    )
    jobs = [
        trellis_plan(q, weight=w)._compile_jobs(cfg, detected)[0]
        for q, w in (
            (q_single, w1),
            (q_multi_flat, w2),
            (q_multi_split, w2),
            (q_swiglu, w2),
            (q_skip, w1),
        )
    ]
    for i in range(len(jobs)):
        for j in range(i + 1, len(jobs)):
            assert jobs[i] != jobs[j]


def test_public_exports_and_prepared_carrier_tracking():
    assert trellis_linear.hadamard_128_multi_pre is hadamard_128_multi_pre
    assert trellis_linear.hadamard_128_multi_pre_ref is hadamard_128_multi_pre_ref
    assert trellis_linear.hadamard_128_post_split is hadamard_128_post_split
    assert trellis_linear.hadamard_128_post_split_ref is hadamard_128_post_split_ref
    assert trellis_linear.hadamard_128_swiglu_pre is hadamard_128_swiglu_pre
    assert trellis_linear.hadamard_128_swiglu_pre_ref is hadamard_128_swiglu_pre_ref

    k_mp = object()
    k_ps = object()
    k_sw = object()
    k_bw = object()

    p_mp = make_prepared_hadamard_128_multi_pre(
        k_mp,
        input_dtype=torch.bfloat16,
        compute_dtype=torch.float16,
        scale_dtype=torch.float16,
        max_rows=8,
        in_features=256,
        num_slices=2,
    )
    assert isinstance(p_mp, _PreparedHadamard128MultiPre)
    assert p_mp.program_carriers == (k_mp,)
    assert p_mp.__b12x_dependencies__ == (k_mp,)

    p_ps = make_prepared_hadamard_128_post_split(
        k_ps,
        compute_dtype=torch.float16,
        output_dtype=torch.bfloat16,
        post_scale_dtype=torch.float16,
        max_rows=8,
        split_widths=(256, 128, 128),
    )
    assert isinstance(p_ps, _PreparedHadamard128PostSplit)
    assert p_ps.program_carriers == (k_ps,)
    assert p_ps.__b12x_dependencies__ == (k_ps,)

    p_sw = make_prepared_hadamard_128_swiglu_pre(
        k_sw,
        compute_dtype=torch.float16,
        act_dtype=torch.bfloat16,
        output_dtype=torch.float16,
        svh_gate_dtype=torch.float16,
        svh_up_dtype=torch.float16,
        suh_down_dtype=torch.float16,
        max_rows=8,
        intermediate_size=256,
    )
    assert isinstance(p_sw, _PreparedHadamard128SwigluPre)
    assert p_sw.program_carriers == (k_sw,)
    assert p_sw.__b12x_dependencies__ == (k_sw,)

    # Combined prepared callable aggregates every carrier without None/duplicates.
    combined_split = make_prepared_hadamard_128(
        None,
        None,
        input_dtype=torch.bfloat16,
        compute_dtype=torch.float16,
        output_dtype=torch.bfloat16,
        max_rows=8,
        in_features=256,
        out_features=512,
        pre_scale_dtype=torch.float16,
        post_scale_dtype=torch.float16,
        multi_pre_kernel=k_mp,
        post_split_kernel=k_ps,
        multi_a_n_bounds=(256, 384),
    )
    assert combined_split.program_carriers == (k_mp, k_ps)
    assert combined_split.__b12x_dependencies__ == (k_mp, k_ps)

    combined_skip = make_prepared_hadamard_128(
        None,
        k_bw,
        input_dtype=torch.float16,
        compute_dtype=torch.float16,
        output_dtype=torch.bfloat16,
        max_rows=8,
        in_features=256,
        out_features=256,
        pre_scale_dtype=torch.float16,
        post_scale_dtype=torch.float16,
    )
    assert combined_skip.program_carriers == (k_bw,)
    assert combined_skip.__b12x_dependencies__ == (k_bw,)

    combined_swiglu = make_prepared_hadamard_128(
        None,
        None,
        input_dtype=torch.bfloat16,
        compute_dtype=torch.float16,
        output_dtype=torch.float16,
        max_rows=8,
        in_features=256,
        out_features=512,
        pre_scale_dtype=torch.float16,
        post_scale_dtype=torch.float16,
        multi_pre_kernel=k_mp,
        swiglu_pre_kernel=k_sw,
        down_scale_dtype=torch.float16,
        multi_a_n_bounds=(256,),
    )
    assert combined_swiglu.program_carriers == (k_mp, k_sw)
    assert combined_swiglu.__b12x_dependencies__ == (k_mp, k_sw)


@pytest.mark.parametrize("num_slices", (2, 3))
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ),
)
def test_multi_pre_ref_bit_exact_and_validation(num_slices, in_dtype, out_dtype):
    gen = torch.Generator().manual_seed(101 + num_slices)
    m, k = 5, 384
    x = (torch.randn((m, k), generator=gen) * 0.25).to(in_dtype)
    suh_stack = (torch.randn((num_slices, k), generator=gen) * 0.5).to(torch.float16)

    out_flat = torch.empty((num_slices * m, k), dtype=out_dtype)
    hadamard_128_multi_pre_ref(x, out_flat, suh_stack, 1.0)

    out_3d = torch.empty((num_slices, m, k), dtype=out_dtype)
    hadamard_128_multi_pre_ref(x, out_3d, suh_stack, 1.0)
    assert torch.equal(out_flat.view(num_slices, m, k), out_3d)

    for s in range(num_slices):
        expected = torch.empty((m, k), dtype=out_dtype)
        hadamard_128_ref(x, expected, suh_stack[s], None, 1.0)
        assert torch.equal(out_flat[s * m : (s + 1) * m], expected)

    with pytest.raises(ValueError, match="S in"):
        hadamard_128_multi_pre_ref(
            x,
            torch.empty((4 * m, k), dtype=out_dtype),
            torch.ones((4, k), dtype=torch.float16),
        )
    with pytest.raises(ValueError, match="CUDA"):
        hadamard_128_multi_pre(x, out_flat, suh_stack)


@pytest.mark.parametrize("widths", ((256, 128), (384, 128, 256)))
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ),
)
@pytest.mark.parametrize("use_post", (False, True))
def test_post_split_ref_bit_exact_and_validation(widths, in_dtype, out_dtype, use_post):
    gen = torch.Generator().manual_seed(202 + sum(widths))
    m, total_n = 5, sum(widths)
    x = (torch.randn((m, total_n), generator=gen) * 0.25).to(in_dtype)
    svh = (
        (torch.randn((total_n,), generator=gen) * 0.5).to(torch.float16)
        if use_post
        else None
    )
    outs = tuple(torch.empty((m, w), dtype=out_dtype) for w in widths)
    hadamard_128_post_split_ref(x, outs, svh, 1.0)

    offset = 0
    for out, w in zip(outs, widths):
        expected = torch.empty((m, w), dtype=out_dtype)
        svh_s = None if svh is None else svh[offset : offset + w]
        hadamard_128_ref(x[:, offset : offset + w], expected, None, svh_s, 1.0)
        assert torch.equal(out, expected)
        offset += w

    with pytest.raises(ValueError, match="2 or 3"):
        hadamard_128_post_split_ref(x, (torch.empty((m, total_n), dtype=out_dtype),), svh)
    with pytest.raises(ValueError, match="CUDA"):
        hadamard_128_post_split(x, outs, svh)


@pytest.mark.parametrize(
    ("compute_dtype", "act_dtype", "out_dtype"),
    (
        (torch.float16, torch.bfloat16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16, torch.float16),
        (torch.float16, torch.bfloat16, torch.bfloat16),
    ),
)
def test_swiglu_pre_ref_bit_exact_and_validation(compute_dtype, act_dtype, out_dtype):
    gen = torch.Generator().manual_seed(303)
    m, inter = 5, 256
    gemm_gu = (torch.randn((m, 2 * inter), generator=gen) * 0.25).to(compute_dtype)
    svh_g = (torch.randn((inter,), generator=gen) * 0.5).to(torch.float16)
    svh_u = (torch.randn((inter,), generator=gen) * 0.5).to(torch.float16)
    suh_d = (torch.randn((inter,), generator=gen) * 0.5).to(torch.float16)

    actual = torch.empty((m, inter), dtype=out_dtype)
    hadamard_128_swiglu_pre_ref(
        gemm_gu, actual, svh_g, svh_u, suh_d, act_dtype=act_dtype, scale=1.0
    )

    g = torch.empty((m, inter), dtype=act_dtype)
    u = torch.empty((m, inter), dtype=act_dtype)
    hadamard_128_ref(gemm_gu[:, :inter], g, None, svh_g, 1.0)
    hadamard_128_ref(gemm_gu[:, inter:], u, None, svh_u, 1.0)
    act = torch.nn.functional.silu(g) * u
    expected = torch.empty((m, inter), dtype=out_dtype)
    hadamard_128_ref(act, expected, suh_d, None, 1.0)
    assert torch.equal(actual, expected)

    with pytest.raises(ValueError, match="CUDA"):
        hadamard_128_swiglu_pre(
            gemm_gu, actual, svh_g, svh_u, suh_d, act_dtype=act_dtype
        )


def test_w4a16_gemm_kernel_multi_a_validation_and_cache_key():
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel

    def make_kernel(**overrides):
        kwargs = dict(
            size_m=16,
            size_n=512,
            size_k=256,
            num_experts=1,
            top_k=1,
            mul_topk_weights=False,
            tile_n=128,
            tile_k=64,
            moe_block_size=16,
            max_m_blocks=1,
            element_dtype="fp16",
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="packed",
            trellis_bits=4,
            trellis_codebook="mcg",
            dense_route_fast_path=True,
            schedule_whole_tiles=True,
        )
        kwargs.update(overrides)
        return W4A16GemmKernel(**kwargs)

    k0 = make_kernel()
    k1 = make_kernel(multi_a_n_bounds=(256,))
    k2 = make_kernel(multi_a_n_bounds=(128, 256))
    k3 = make_kernel(multi_a_n_bounds=(128, 384))
    assert k0.multi_a_tile_bounds == ()
    assert k0.multi_a_count == 1
    assert k1.multi_a_tile_bounds == (2,)
    assert k1.multi_a_count == 2
    assert k2.multi_a_tile_bounds == (1, 2)
    assert k2.multi_a_count == 3
    keys = {k0.__cache_key__, k1.__cache_key__, k2.__cache_key__, k3.__cache_key__}
    assert len(keys) == 4

    # Bounds validation
    for bad in ((0,), (512,), (256, 256), (384, 256), (64,)):
        with pytest.raises(ValueError):
            make_kernel(multi_a_n_bounds=bad)
    # Must require dense_route_fast_path=True
    with pytest.raises(ValueError, match="dense_route_fast_path"):
        make_kernel(dense_route_fast_path=False, multi_a_n_bounds=(256,))
    # Must require trellis_t256
    with pytest.raises(ValueError, match="trellis_t256"):
        make_kernel(
            weight_layout="packed",
            scale_format="e4m3_k16",
            schedule_whole_tiles=False,
            multi_a_n_bounds=(256,),
        )
    # Must require w13_layout="packed" and not dual_a
    with pytest.raises(ValueError, match="w13_layout='packed'"):
        make_kernel(
            w13_layout="trellis_t256_proj",
            dual_a=True,
            multi_a_n_bounds=(256,),
        )


# ---------------------------------------------------------------------------
# CUDA parity tests: standalone Triton kernels
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_slices", (2, 3))
@pytest.mark.parametrize("m", (1, 3, 16, 128))
@pytest.mark.parametrize("k", (256, 5120))
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ),
)
def test_cuda_hadamard_128_multi_pre_zero_ulp_parity(
    num_slices, m, k, in_dtype, out_dtype
):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(1000 + num_slices * 31 + m)
    x = (torch.randn((m, k), generator=gen, device=device) * 0.2).to(in_dtype)
    suh_stack = (torch.randn((num_slices, k), generator=gen, device=device) * 0.5).to(
        torch.float16
    )
    actual = torch.empty((num_slices * m, k), dtype=out_dtype, device=device)
    hadamard_128_multi_pre(x, actual, suh_stack, 1.0)
    torch.cuda.synchronize(device)

    for s in range(num_slices):
        expected = torch.empty((m, k), dtype=out_dtype, device=device)
        hadamard_128(x, expected, suh_stack[s], None, 1.0)
        torch.cuda.synchronize(device)
        assert torch.equal(actual[s * m : (s + 1) * m], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "widths",
    (
        (256, 128),
        (2560, 1536),
        (3072, 256, 256),
        (12288, 1024, 1024),
    ),
)
@pytest.mark.parametrize("m", (1, 3, 16, 128))
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ),
)
def test_cuda_hadamard_128_post_split_zero_ulp_parity(widths, m, in_dtype, out_dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    total_n = sum(widths)
    gen = torch.Generator(device=device).manual_seed(2000 + total_n + m)
    x = (torch.randn((m, total_n), generator=gen, device=device) * 0.2).to(in_dtype)
    svh = (torch.randn((total_n,), generator=gen, device=device) * 0.5).to(
        torch.float16
    )
    outs = tuple(torch.empty((m, w), dtype=out_dtype, device=device) for w in widths)
    hadamard_128_post_split(x, outs, svh, 1.0)
    torch.cuda.synchronize(device)

    offset = 0
    for out, w in zip(outs, widths):
        expected = torch.empty((m, w), dtype=out_dtype, device=device)
        hadamard_128(
            x[:, offset : offset + w].contiguous(),
            expected,
            None,
            svh[offset : offset + w],
            1.0,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out, expected)
        offset += w


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("inter", (256, 4352, 8704))
@pytest.mark.parametrize("m", (1, 3, 16, 128))
@pytest.mark.parametrize(
    ("compute_dtype", "act_dtype", "out_dtype"),
    (
        (torch.float16, torch.bfloat16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16, torch.float16),
    ),
)
def test_cuda_hadamard_128_swiglu_pre_parity(
    inter, m, compute_dtype, act_dtype, out_dtype
):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(3000 + inter + m)
    gemm_gu = (torch.randn((m, 2 * inter), generator=gen, device=device) * 0.2).to(
        compute_dtype
    )
    svh_g = (torch.randn((inter,), generator=gen, device=device) * 0.5).to(
        torch.float16
    )
    svh_u = (torch.randn((inter,), generator=gen, device=device) * 0.5).to(
        torch.float16
    )
    suh_d = (torch.randn((inter,), generator=gen, device=device) * 0.5).to(
        torch.float16
    )

    actual = torch.empty((m, inter), dtype=out_dtype, device=device)
    hadamard_128_swiglu_pre(
        gemm_gu, actual, svh_g, svh_u, suh_d, act_dtype=act_dtype, scale=1.0
    )

    g = torch.empty((m, inter), dtype=act_dtype, device=device)
    u = torch.empty((m, inter), dtype=act_dtype, device=device)
    hadamard_128(gemm_gu[:, :inter].contiguous(), g, None, svh_g, 1.0)
    hadamard_128(gemm_gu[:, inter:].contiguous(), u, None, svh_u, 1.0)
    act = torch.nn.functional.silu(g) * u
    expected = torch.empty((m, inter), dtype=out_dtype, device=device)
    hadamard_128(act, expected, suh_d, None, 1.0)
    torch.cuda.synchronize(device)

    assert torch.isfinite(actual).all()
    if not torch.equal(actual, expected):
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
        assert float(rel_l2) <= 1e-4
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_fused_hadamard_kernels_graph_capture_and_replay():
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(4004)
    m, k, inter = 8, 512, 256
    widths = (256, 128, 128)
    total_n = sum(widths)

    x = (torch.randn((m, k), generator=gen, device=device) * 0.2).to(torch.bfloat16)
    suh3 = (torch.randn((3, k), generator=gen, device=device) * 0.5).to(torch.float16)
    rot3 = torch.empty((3 * m, k), dtype=torch.float16, device=device)

    gemm_split = (torch.randn((m, total_n), generator=gen, device=device) * 0.2).to(
        torch.float16
    )
    svh_split = (torch.randn((total_n,), generator=gen, device=device) * 0.5).to(
        torch.float16
    )
    outs = tuple(torch.empty((m, w), dtype=torch.bfloat16, device=device) for w in widths)

    gemm_gu = (torch.randn((m, 2 * inter), generator=gen, device=device) * 0.2).to(
        torch.float16
    )
    svh_g = (torch.randn((inter,), generator=gen, device=device) * 0.5).to(torch.float16)
    svh_u = (torch.randn((inter,), generator=gen, device=device) * 0.5).to(torch.float16)
    suh_d = (torch.randn((inter,), generator=gen, device=device) * 0.5).to(torch.float16)
    rot_down = torch.empty((m, inter), dtype=torch.float16, device=device)

    # Warmup before capture
    hadamard_128_multi_pre(x, rot3, suh3, 1.0)
    hadamard_128_post_split(gemm_split, outs, svh_split, 1.0)
    hadamard_128_swiglu_pre(
        gemm_gu, rot_down, svh_g, svh_u, suh_d, act_dtype=torch.bfloat16, scale=1.0
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            hadamard_128_multi_pre(x, rot3, suh3, 1.0)
            hadamard_128_post_split(gemm_split, outs, svh_split, 1.0)
            hadamard_128_swiglu_pre(
                gemm_gu,
                rot_down,
                svh_g,
                svh_u,
                suh_d,
                act_dtype=torch.bfloat16,
                scale=1.0,
            )
        # Mutate inputs, poison outputs, replay
        x.copy_((torch.randn((m, k), generator=gen, device=device) * 0.2).to(torch.bfloat16))
        gemm_split.copy_(
            (torch.randn((m, total_n), generator=gen, device=device) * 0.2).to(torch.float16)
        )
        gemm_gu.copy_(
            (torch.randn((m, 2 * inter), generator=gen, device=device) * 0.2).to(torch.float16)
        )
        rot3.fill_(float("nan"))
        for o in outs:
            o.fill_(float("nan"))
        rot_down.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize(device)

        ref_rot3 = torch.empty_like(rot3)
        hadamard_128_multi_pre_ref(x, ref_rot3, suh3, 1.0)
        assert torch.equal(rot3, ref_rot3)

        ref_outs = tuple(torch.empty_like(o) for o in outs)
        hadamard_128_post_split_ref(gemm_split, ref_outs, svh_split, 1.0)
        for o, ro in zip(outs, ref_outs):
            assert torch.equal(o, ro)

        ref_rot_down = torch.empty_like(rot_down)
        hadamard_128_swiglu_pre_ref(
            gemm_gu, ref_rot_down, svh_g, svh_u, suh_d, act_dtype=torch.bfloat16, scale=1.0
        )
        rel_l2 = (rot_down.float() - ref_rot_down.float()).norm() / ref_rot_down.float().norm().clamp_min(1e-12)
        assert float(rel_l2) <= 1e-4
    finally:
        graph.reset()


# ---------------------------------------------------------------------------
# SM12x CUDA end-to-end GEMM + Hadamard + Stream-K + CUDA Graph tests
# ---------------------------------------------------------------------------


def _make_raw_trellis_slice(device, *, k: int, n: int, bits: int, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        -32768,
        32767,
        (k // 16, n // 16, 16 * bits),
        generator=gen,
        dtype=torch.int16,
        device=device,
    )
    suh = (torch.rand(k, generator=gen, device=device) + 0.5).to(torch.float16)
    suh[::2] = -suh[::2]
    svh = (torch.rand(n, generator=gen, device=device) + 0.5).to(torch.float16)
    svh[1::2] = -svh[1::2]
    return trellis, suh, svh


def _concat_multi_a_weights(
    device,
    slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    codebook: str = "mul1",
    params_dtype: torch.dtype = torch.float16,
    suh_down: torch.Tensor | None = None,
):
    trellis_cat = torch.cat([t for t, _, _ in slices], dim=1).contiguous()
    suh_stack = torch.stack([suh for _, suh, _ in slices], dim=0).contiguous()
    svh_cat = torch.cat([svh for _, _, svh in slices], dim=0).contiguous()
    fused = trellis_linear.prepare_weight(
        trellis_cat,
        suh_stack,
        svh_cat,
        codebook=codebook,
        params_dtype=params_dtype,
        suh_down=suh_down,
    )
    singles = [
        trellis_linear.prepare_weight(
            t, suh, svh, codebook=codebook, params_dtype=params_dtype
        )
        for t, suh, svh in slices
    ]
    return fused, singles


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("m", (1, 8, 16, 64, 512))
@pytest.mark.parametrize(
    ("k", "widths", "post_mode"),
    [
        # GDN qkv+z: TP4, TP2, TP1
        (5120, (2560, 1536), "flat"),
        (5120, (5120, 3072), "flat"),
        (5120, (10240, 6144), "flat"),
        # FullAttn q+k+v: TP4, TP2, TP1
        (5120, (3072, 256, 256), "split"),
        (5120, (6144, 512, 512), "split"),
        (5120, (12288, 1024, 1024), "split"),
    ],
)
def test_sm12x_multi_a_quokka_gdn_and_fullattn_parity_and_graph(m, k, widths, post_mode):
    pytest.importorskip("cutlass")
    from b12x.preparation import PreparedCall, PreparationSession

    device = torch.device("cuda", torch.cuda.current_device())
    bits = 4
    params_dtype = torch.float16
    input_dtype = torch.bfloat16
    slices = [
        _make_raw_trellis_slice(device, k=k, n=w, bits=bits, seed=5000 + idx * 17 + w)
        for idx, w in enumerate(widths)
    ]
    fused_weight, single_weights = _concat_multi_a_weights(
        device, slices, codebook="mul1", params_dtype=params_dtype
    )
    bounds = tuple(sum(widths[: i + 1]) for i in range(len(widths) - 1))
    total_n = sum(widths)
    s_count = len(widths)

    gen = torch.Generator(device=device).manual_seed(6000 + m + total_n)
    x = (torch.randn((m, k), generator=gen, device=device) * 0.05).to(input_dtype)

    fused_rot = torch.empty((s_count * m, k), dtype=params_dtype, device=device)
    fused_gemm = torch.empty((m, total_n), dtype=params_dtype, device=device)
    if post_mode == "split":
        fused_out = tuple(
            torch.empty((m, w), dtype=input_dtype, device=device) for w in widths
        )
    else:
        fused_out = torch.empty((m, total_n), dtype=input_dtype, device=device)

    fused_kwargs = dict(
        output=fused_out,
        gemm_output=fused_gemm,
        rotated_compute=fused_rot,
    )
    fused_query = trellis_linear.query_from_weight(
        fused_weight,
        max_rows=m,
        input_dtype=input_dtype,
        output_mode="provided",
        c_tmp_mode="internal",
        gemm_output_provided=True,
        rotated_compute_provided=True,
        multi_a_n_bounds=bounds,
        post_mode=post_mode,
    )
    fused_plan = trellis_linear.plan(fused_query, weight=fused_weight)
    requests = [
        fused_plan.request(
            name=f"fused_{post_mode}_m{m}_n{total_n}",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(x, **fused_kwargs)
            ),
        )
    ]

    single_plans = []
    single_kwargs_list = []
    for idx, (sw, w) in enumerate(zip(single_weights, widths)):
        s_out = torch.empty((m, w), dtype=input_dtype, device=device)
        s_gemm = torch.empty((m, w), dtype=params_dtype, device=device)
        s_rot = torch.empty((m, k), dtype=params_dtype, device=device)
        skw = dict(output=s_out, gemm_output=s_gemm, rotated_compute=s_rot)
        sq = trellis_linear.query_from_weight(
            sw,
            max_rows=m,
            input_dtype=input_dtype,
            output_mode="provided",
            c_tmp_mode="internal",
            gemm_output_provided=True,
            rotated_compute_provided=True,
        )
        sp = trellis_linear.plan(sq, weight=sw)
        requests.append(
            sp.request(
                name=f"single_{idx}_m{m}_w{w}",
                prepare_call=lambda state, _kw=skw: PreparedCall(
                    run=lambda: state.run(x, **_kw)
                ),
            )
        )
        single_plans.append(sp)
        single_kwargs_list.append(skw)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(tuple(requests))
        session.freeze()

        ref_parts = [
            trellis_linear.run(x, plan=sp, **skw).clone()
            for sp, skw in zip(single_plans, single_kwargs_list)
        ]
        actual = trellis_linear.run(x, plan=fused_plan, **fused_kwargs)
        torch.cuda.synchronize(device)

        if post_mode == "split":
            assert isinstance(actual, tuple) and len(actual) == len(widths)
            for part_actual, part_ref in zip(actual, ref_parts):
                assert torch.isfinite(part_actual).all()
                rel_l2 = (part_actual.float() - part_ref.float()).norm() / part_ref.float().norm().clamp_min(1e-12)
                assert float(rel_l2) <= 2e-2
        else:
            ref_cat = torch.cat(ref_parts, dim=-1)
            assert torch.isfinite(actual).all()
            rel_l2 = (actual.float() - ref_cat.float()).norm() / ref_cat.float().norm().clamp_min(1e-12)
            assert float(rel_l2) <= 2e-2

        # CUDA graph capture & replay with NaN poison (test on decode & mid-batch)
        if m in (1, 16):
            expected_snapshot = (
                tuple(t.clone() for t in actual)
                if post_mode == "split"
                else actual.clone()
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    trellis_linear.run(x, plan=fused_plan, **fused_kwargs)
                if post_mode == "split":
                    for t in fused_out:
                        t.fill_(float("nan"))
                else:
                    fused_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                if post_mode == "split":
                    for t, snap in zip(fused_out, expected_snapshot):
                        assert torch.equal(t, snap)
                else:
                    assert torch.equal(fused_out, expected_snapshot)
            finally:
                graph.reset()


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("m", (1, 8, 16, 64))
@pytest.mark.parametrize("inter", (4352, 8704, 17408))
@pytest.mark.parametrize("params_dtype", (torch.float16, torch.bfloat16))
def test_sm12x_quokka_mlp_swiglu_pre_and_skip_input_hadamard_down(
    m, inter, params_dtype
):
    pytest.importorskip("cutlass")
    from b12x.preparation import PreparedCall, PreparationSession

    device = torch.device("cuda", torch.cuda.current_device())
    k, bits = 5120, 4
    input_dtype = torch.bfloat16

    gate_slice = _make_raw_trellis_slice(device, k=k, n=inter, bits=bits, seed=7001 + inter)
    up_slice = _make_raw_trellis_slice(device, k=k, n=inter, bits=bits, seed=7002 + inter)
    down_t, down_suh, down_svh = _make_raw_trellis_slice(
        device, k=inter, n=k, bits=bits, seed=7003 + inter
    )

    fused_gu_w, (gate_w, up_w) = _concat_multi_a_weights(
        device,
        [gate_slice, up_slice],
        codebook="mul1",
        params_dtype=params_dtype,
        suh_down=down_suh,
    )
    down_w = trellis_linear.prepare_weight(
        down_t, down_suh, down_svh, codebook="mul1", params_dtype=params_dtype
    )

    gen = torch.Generator(device=device).manual_seed(7100 + m + inter)
    x = (torch.randn((m, k), generator=gen, device=device) * 0.05).to(input_dtype)

    # Fused gate+up (swiglu_pre) -> rot_down -> down_proj (skip_input_hadamard=True)
    gu_rot = torch.empty((2 * m, k), dtype=params_dtype, device=device)
    gu_gemm = torch.empty((m, 2 * inter), dtype=params_dtype, device=device)
    rot_down = torch.empty((m, inter), dtype=params_dtype, device=device)
    gu_kwargs = dict(output=rot_down, gemm_output=gu_gemm, rotated_compute=gu_rot)
    gu_query = trellis_linear.query_from_weight(
        fused_gu_w,
        max_rows=m,
        input_dtype=input_dtype,
        output_mode="provided",
        c_tmp_mode="internal",
        gemm_output_provided=True,
        rotated_compute_provided=True,
        multi_a_n_bounds=(inter,),
        post_mode="swiglu_pre",
    )
    gu_plan = trellis_linear.plan(gu_query, weight=fused_gu_w)

    down_out = torch.empty((m, k), dtype=input_dtype, device=device)
    down_gemm = torch.empty((m, k), dtype=params_dtype, device=device)
    down_skip_kwargs = dict(output=down_out, gemm_output=down_gemm)
    down_skip_query = trellis_linear.query_from_weight(
        down_w,
        max_rows=m,
        input_dtype=params_dtype,
        output_dtype=input_dtype,
        output_mode="provided",
        c_tmp_mode="internal",
        gemm_output_provided=True,
        rotated_compute_provided=False,
        skip_input_hadamard=True,
    )
    down_skip_plan = trellis_linear.plan(down_skip_query, weight=down_w)

    # Unfused baseline: gate -> up -> F.silu(g)*u -> down
    g_out = torch.empty((m, inter), dtype=input_dtype, device=device)
    g_gemm = torch.empty((m, inter), dtype=params_dtype, device=device)
    g_rot = torch.empty((m, k), dtype=params_dtype, device=device)
    u_out = torch.empty((m, inter), dtype=input_dtype, device=device)
    u_gemm = torch.empty((m, inter), dtype=params_dtype, device=device)
    u_rot = torch.empty((m, k), dtype=params_dtype, device=device)
    act_buf = torch.empty((m, inter), dtype=input_dtype, device=device)
    d_ref_out = torch.empty((m, k), dtype=input_dtype, device=device)
    d_ref_gemm = torch.empty((m, k), dtype=params_dtype, device=device)
    d_ref_rot = torch.empty((m, inter), dtype=params_dtype, device=device)

    g_kw = dict(output=g_out, gemm_output=g_gemm, rotated_compute=g_rot)
    u_kw = dict(output=u_out, gemm_output=u_gemm, rotated_compute=u_rot)
    d_ref_kw = dict(output=d_ref_out, gemm_output=d_ref_gemm, rotated_compute=d_ref_rot)

    gate_plan = trellis_linear.plan(
        trellis_linear.query_from_weight(
            gate_w,
            max_rows=m,
            input_dtype=input_dtype,
            output_mode="provided",
            gemm_output_provided=True,
            rotated_compute_provided=True,
        ),
        weight=gate_w,
    )
    up_plan = trellis_linear.plan(
        trellis_linear.query_from_weight(
            up_w,
            max_rows=m,
            input_dtype=input_dtype,
            output_mode="provided",
            gemm_output_provided=True,
            rotated_compute_provided=True,
        ),
        weight=up_w,
    )
    down_ref_plan = trellis_linear.plan(
        trellis_linear.query_from_weight(
            down_w,
            max_rows=m,
            input_dtype=input_dtype,
            output_mode="provided",
            gemm_output_provided=True,
            rotated_compute_provided=True,
        ),
        weight=down_w,
    )

    requests = (
        gu_plan.request(
            name=f"mlp_gu_m{m}_i{inter}",
            prepare_call=lambda s: PreparedCall(run=lambda: s.run(x, **gu_kwargs)),
        ),
        down_skip_plan.request(
            name=f"mlp_down_skip_m{m}_i{inter}",
            prepare_call=lambda s: PreparedCall(
                run=lambda: s.run(rot_down, **down_skip_kwargs)
            ),
        ),
        gate_plan.request(
            name=f"mlp_gate_ref_m{m}_i{inter}",
            prepare_call=lambda s: PreparedCall(run=lambda: s.run(x, **g_kw)),
        ),
        up_plan.request(
            name=f"mlp_up_ref_m{m}_i{inter}",
            prepare_call=lambda s: PreparedCall(run=lambda: s.run(x, **u_kw)),
        ),
        down_ref_plan.request(
            name=f"mlp_down_ref_m{m}_i{inter}",
            prepare_call=lambda s: PreparedCall(run=lambda: s.run(act_buf, **d_ref_kw)),
        ),
    )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(requests)
        session.freeze()

        # Run unfused reference
        trellis_linear.run(x, plan=gate_plan, **g_kw)
        trellis_linear.run(x, plan=up_plan, **u_kw)
        act_buf.copy_(torch.nn.functional.silu(g_out) * u_out)
        ref_out = trellis_linear.run(act_buf, plan=down_ref_plan, **d_ref_kw).clone()

        # Run fused 2-plan MLP
        trellis_linear.run(x, plan=gu_plan, **gu_kwargs)
        fused_out = trellis_linear.run(rot_down, plan=down_skip_plan, **down_skip_kwargs).clone()
        torch.cuda.synchronize(device)

        assert torch.isfinite(fused_out).all()
        rel_l2 = (fused_out.float() - ref_out.float()).norm() / ref_out.float().norm().clamp_min(1e-12)
        assert float(rel_l2) <= 2e-2

        # Graph capture & replay of the fused 2-plan MLP chain
        if m == 16 and inter == 4352:
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    trellis_linear.run(x, plan=gu_plan, **gu_kwargs)
                    trellis_linear.run(rot_down, plan=down_skip_plan, **down_skip_kwargs)
                rot_down.fill_(float("nan"))
                down_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.equal(down_out, fused_out)
            finally:
                graph.reset()


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize(
    ("m", "block_rows", "tile_k", "tile_n"),
    [
        # Explicit uses_m_block_8=True path (M<=8)
        (1, 8, 128, 64),
        (8, 8, 128, 64),
        # Explicit M>=16 path (triggers SM120 Stream-K when on SM120, whole-tile on SM121)
        (1, 16, 128, 64),
        (16, 16, 128, 64),
        (64, 64, 128, 64),
    ],
)
def test_sm12x_multi_a_explicit_m8_and_streamk_paths(m, block_rows, tile_k, tile_n):
    """Explicitly exercise both uses_m_block_8 and M>=16 / Stream-K multi-A GEMM paths."""
    pytest.importorskip("cutlass")
    from b12x.preparation import PreparedCall, PreparationSession

    device = torch.device("cuda", torch.cuda.current_device())
    k, widths = 512, (256, 128, 128)
    bounds = (256, 384)
    total_n = sum(widths)
    bits = 4
    params_dtype = torch.float16
    input_dtype = torch.bfloat16

    slices = [
        _make_raw_trellis_slice(device, k=k, n=w, bits=bits, seed=8000 + idx * 29 + m)
        for idx, w in enumerate(widths)
    ]
    fused_weight, single_weights = _concat_multi_a_weights(
        device, slices, codebook="mul1", params_dtype=params_dtype
    )
    gen = torch.Generator(device=device).manual_seed(8100 + m + block_rows)
    x = (torch.randn((m, k), generator=gen, device=device) * 0.05).to(input_dtype)

    override = TrellisConfig(
        backend="cutedsl", block_rows=block_rows, tile_k=tile_k, tile_n=tile_n
    )
    fused_rot = torch.empty((3 * m, k), dtype=params_dtype, device=device)
    fused_gemm = torch.empty((m, total_n), dtype=params_dtype, device=device)
    fused_outs = tuple(
        torch.empty((m, w), dtype=input_dtype, device=device) for w in widths
    )
    fused_kw = dict(output=fused_outs, gemm_output=fused_gemm, rotated_compute=fused_rot)
    fused_q = trellis_linear.query_from_weight(
        fused_weight,
        max_rows=m,
        input_dtype=input_dtype,
        output_mode="provided",
        gemm_output_provided=True,
        rotated_compute_provided=True,
        multi_a_n_bounds=bounds,
        post_mode="split",
    )
    fused_plan = trellis_linear.plan(fused_q, weight=fused_weight, override=override)

    requests = [
        fused_plan.request(
            name=f"explicit_multi_a_m{m}_br{block_rows}",
            prepare_call=lambda s: PreparedCall(run=lambda: s.run(x, **fused_kw)),
        )
    ]
    single_plans = []
    single_kws = []
    for idx, (sw, w) in enumerate(zip(single_weights, widths)):
        so = torch.empty((m, w), dtype=input_dtype, device=device)
        sg = torch.empty((m, w), dtype=params_dtype, device=device)
        sr = torch.empty((m, k), dtype=params_dtype, device=device)
        skw = dict(output=so, gemm_output=sg, rotated_compute=sr)
        sq = trellis_linear.query_from_weight(
            sw,
            max_rows=m,
            input_dtype=input_dtype,
            output_mode="provided",
            gemm_output_provided=True,
            rotated_compute_provided=True,
        )
        sp = trellis_linear.plan(sq, weight=sw, override=override)
        requests.append(
            sp.request(
                name=f"explicit_single_{idx}_m{m}_br{block_rows}",
                prepare_call=lambda s, _kw=skw: PreparedCall(
                    run=lambda: s.run(x, **_kw)
                ),
            )
        )
        single_plans.append(sp)
        single_kws.append(skw)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(tuple(requests))
        session.freeze()

        cap = torch.cuda.get_device_capability(device)
        if cap == (12, 0) and block_rows >= 16:
            assert _sm120_streamk_schedule(fused_q, override, cap)
            assert fused_plan.prepared.state.launch.kernel.schedule_whole_tiles is False

        ref_parts = [
            trellis_linear.run(x, plan=sp, **skw).clone()
            for sp, skw in zip(single_plans, single_kws)
        ]
        actual = trellis_linear.run(x, plan=fused_plan, **fused_kw)
        torch.cuda.synchronize(device)

        for part_a, part_r in zip(actual, ref_parts):
            assert torch.isfinite(part_a).all()
            rel_l2 = (part_a.float() - part_r.float()).norm() / part_r.float().norm().clamp_min(1e-12)
            assert float(rel_l2) <= 2e-2
