"""CPU contract and SM121 GPU parity tests for SM121 mid-batch packed_m32 defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe.fused_moe._impl import SITU
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.quantization import mxfp8
from tests.experimental.b12x.conftest import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=110,
    product_name="NVIDIA RTX PRO 5000 Blackwell",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA L40S",
)


def _make_query(
    *,
    num_experts: int = 128,
    hidden_size: int = 3072,
    intermediate_size: int = 768,
    top_k: int = 4,
    num_tokens: int = 64,
    activation: str = CLAMPED_RELU2,
    quant_mode: str = "w4a8_mx",
    source_format: str = "fp4_e8m0_k32",
    io_dtype: str = "bfloat16",
    output_layout: str = "token",
    prequantized_input: bool = False,
    csf_inline_scales: bool = False,
    apply_router_weight_on_input: bool = False,
    split_fc1_scales: bool = False,
    collect_activation_amax: bool = False,
    deterministic_output: bool = False,
    relu2_clamp_scale: float | None = 16.0,
    controls: dict[str, object] | None = None,
    autotune_effort: str = "default",
) -> MoeDecodeQuery:
    if activation != CLAMPED_RELU2:
        relu2_clamp_scale = None
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format=source_format,
        activation=activation,
        io_dtype=io_dtype,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=collect_activation_amax,
        deterministic_output=deterministic_output,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(controls or {}),
        output_layout=output_layout,
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
        split_fc1_scales=split_fc1_scales,
        relu2_clamp_scale=relu2_clamp_scale,
        autotune_effort=autotune_effort,
    )


def _assert_valid_and_reachable(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
) -> MoeDecodeConfig:
    cfg = TUNING.default_config(query, device)
    validate_moe_decode_config(query, cfg, device)
    if device is not None:
        for effort in ("default", "audit"):
            q_eff = replace(query, autotune_effort=effort)
            choices = [c for _, c in TUNING.choices(q_eff, device)]
            assert cfg in choices
    return cfg


@pytest.mark.parametrize(
    (
        "activation",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
        "num_tokens",
    ),
    [
        # Input-dominated clamped_relu2 (H >= 2 * I) across M=5..512 (rr <= 16 * E).
        (CLAMPED_RELU2, 128, 4, 3072, 768, 5),
        (CLAMPED_RELU2, 128, 4, 3072, 768, 24),
        (CLAMPED_RELU2, 128, 4, 3072, 768, 64),
        (CLAMPED_RELU2, 128, 4, 3072, 768, 256),
        (CLAMPED_RELU2, 128, 4, 3072, 768, 512),
        (CLAMPED_RELU2, 128, 4, 3072, 1536, 24),
        (CLAMPED_RELU2, 128, 4, 3072, 1536, 512),
        (CLAMPED_RELU2, 64, 6, 4096, 2048, 24),
        (CLAMPED_RELU2, 64, 6, 4096, 2048, 128),
        (CLAMPED_RELU2, 128, 8, 1024, 256, 24),
        (CLAMPED_RELU2, 128, 8, 1024, 512, 256),
        # Input-dominated gated silu and situ (H >= 2 * I) in mid-batch band.
        ("silu", 128, 4, 3072, 1536, 24),
        ("silu", 128, 4, 3072, 1536, 256),
        ("silu", 128, 8, 2048, 512, 5),
        ("silu", 128, 8, 2048, 512, 128),
        ("silu", 256, 8, 4096, 1024, 24),
        ("silu", 256, 8, 4096, 1024, 256),
        ("silu", 256, 8, 7168, 1024, 64),
        ("silu", 256, 8, 7168, 512, 128),
        (SITU, 128, 8, 4096, 1024, 24),
        (SITU, 128, 8, 4096, 1024, 128),
    ],
)
def test_sm121_input_dominated_midbatch_promotes_to_packed_m32(
    activation: str,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    num_tokens: int,
) -> None:
    q = _make_query(
        activation=activation,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_tokens=num_tokens,
    )
    cfg = _assert_valid_and_reachable(q, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_route_mode == "grouped"
    assert cfg.dynamic_tile_m == 32
    assert cfg.packed_m32 is True
    assert cfg.split_phase_pdl is False


@pytest.mark.parametrize(
    (
        "activation",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
        "below_m",
        "at_m",
    ),
    [
        # H >= I (H < 2 * I): stays M16 below rr = 8 * E, promotes to packed_m32 at rr >= 8 * E.
        (CLAMPED_RELU2, 128, 4, 3072, 3072, 255, 256),
        (CLAMPED_RELU2, 128, 4, 3072, 3072, 128, 512),
        (CLAMPED_RELU2, 256, 8, 2048, 2048, 255, 256),
        (CLAMPED_RELU2, 256, 8, 2048, 2048, 128, 512),
        (CLAMPED_RELU2, 128, 8, 5120, 4096, 127, 128),
        (CLAMPED_RELU2, 128, 8, 5120, 4096, 96, 256),
        ("silu", 128, 8, 2048, 1536, 127, 128),
        (SITU, 128, 8, 2048, 2048, 127, 128),
    ],
)
def test_sm121_dense_midbatch_threshold_at_8_rows_per_expert(
    activation: str,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    below_m: int,
    at_m: int,
) -> None:
    q_below = _make_query(
        activation=activation,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_tokens=below_m,
    )
    cfg_below = _assert_valid_and_reachable(q_below, _SM121)
    assert cfg_below.backend == "dynamic"
    assert cfg_below.dynamic_tile_m == 16
    assert cfg_below.packed_m32 is False

    q_at = replace(q_below, num_tokens=at_m, routed_rows=at_m * top_k)
    cfg_at = _assert_valid_and_reachable(q_at, _SM121)
    assert cfg_at.backend == "dynamic"
    assert cfg_at.dynamic_tile_m == 32
    assert cfg_at.packed_m32 is True
    assert cfg_at.split_phase_pdl is False


@pytest.mark.parametrize(
    (
        "activation",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
        "num_tokens",
    ),
    [
        # Prequantized MXFP8 mid-batch (rr <= 16 * E) promotes monolithic M32 -> packed_m32,
        # including latent H < I geometries (NemoChonk).
        (CLAMPED_RELU2, 512, 10, 768, 4096, 64),
        (CLAMPED_RELU2, 512, 10, 768, 4096, 512),
        (CLAMPED_RELU2, 512, 10, 768, 2048, 256),
        (CLAMPED_RELU2, 128, 4, 3072, 1536, 24),
        (CLAMPED_RELU2, 128, 4, 3072, 768, 512),
        ("silu", 256, 8, 4096, 1024, 24),
        ("silu", 256, 8, 4096, 1024, 256),
        ("silu", 256, 8, 7168, 1024, 256),
    ],
)
def test_sm121_prequantized_midbatch_promotes_m32_to_packed_m32(
    activation: str,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    num_tokens: int,
) -> None:
    q = _make_query(
        activation=activation,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_tokens=num_tokens,
        prequantized_input=True,
    )
    cfg = _assert_valid_and_reachable(q, _SM121)
    assert cfg.backend == "dynamic"
    assert cfg.route_planner == "triton"
    assert cfg.dynamic_tile_m == 32
    assert cfg.packed_m32 is True
    assert cfg.split_phase_pdl is False


@pytest.mark.parametrize(
    ("kwargs", "want_backend", "want_tile_m", "want_packed"),
    [
        # Narrow-hidden latent BF16 (H < I, NemoChonk-Nano 95B) stays M16 through M=512.
        (
            dict(
                num_experts=512,
                top_k=10,
                hidden_size=768,
                intermediate_size=4096,
                num_tokens=24,
            ),
            "dynamic",
            16,
            False,
        ),
        (
            dict(
                num_experts=512,
                top_k=10,
                hidden_size=768,
                intermediate_size=4096,
                num_tokens=512,
            ),
            "dynamic",
            16,
            False,
        ),
        (
            dict(
                num_experts=512,
                top_k=10,
                hidden_size=768,
                intermediate_size=2048,
                num_tokens=512,
            ),
            "dynamic",
            16,
            False,
        ),
        (
            dict(
                num_experts=512,
                top_k=10,
                hidden_size=768,
                intermediate_size=1024,
                num_tokens=512,
            ),
            "dynamic",
            16,
            False,
        ),
        # Above 16 * E promotes to M128 (or preserves large-batch monolithic M32 for DSV4 M=4096).
        (
            dict(
                num_experts=128,
                top_k=4,
                hidden_size=3072,
                intermediate_size=768,
                num_tokens=1024,
            ),
            "dynamic",
            128,
            False,
        ),
        (
            dict(
                activation="silu",
                num_experts=256,
                top_k=8,
                hidden_size=7168,
                intermediate_size=1024,
                num_tokens=4096,
            ),
            "dynamic",
            32,
            False,
        ),
        (
            dict(
                activation="silu",
                num_experts=256,
                top_k=8,
                hidden_size=7168,
                intermediate_size=1024,
                num_tokens=4096,
                prequantized_input=True,
            ),
            "dynamic",
            32,
            False,
        ),
        # Micro decode (M <= 4 on narrow clamped_relu2) is untouched.
        (
            dict(
                num_experts=128,
                top_k=4,
                hidden_size=3072,
                intermediate_size=768,
                num_tokens=4,
            ),
            "micro",
            None,
            False,
        ),
        # CSF inline scales remain untouched.
        (
            dict(
                num_experts=128,
                top_k=4,
                hidden_size=3072,
                intermediate_size=768,
                num_tokens=64,
                csf_inline_scales=True,
            ),
            "dynamic",
            16,
            False,
        ),
        (
            dict(
                activation="silu",
                num_experts=256,
                top_k=8,
                hidden_size=4096,
                intermediate_size=1024,
                num_tokens=64,
                csf_inline_scales=True,
            ),
            "dynamic",
            32,
            False,
        ),
        # Compact-N64 (I % 128 == 64) stays untouched.
        (
            dict(
                activation="silu",
                num_experts=128,
                top_k=8,
                hidden_size=4096,
                intermediate_size=320,
                num_tokens=128,
            ),
            "dynamic",
            16,
            False,
        ),
        (
            dict(
                num_experts=128,
                top_k=4,
                hidden_size=3072,
                intermediate_size=832,
                num_tokens=64,
            ),
            "dynamic",
            16,
            False,
        ),
        # Auxiliary / excluded modes and explicit controls stay untouched.
        (dict(io_dtype="float16"), "dynamic", 16, False),
        (dict(output_layout="routes"), "dynamic", 16, False),
        (dict(apply_router_weight_on_input=True), "dynamic", 16, False),
        (dict(split_fc1_scales=True), "dynamic", 16, False),
        (dict(collect_activation_amax=True), "dynamic", 16, False),
        (dict(controls={"dynamic_tile_mn": (16, 128)}), "dynamic", 16, False),
        (dict(controls={"dynamic_work_source": "ready_queue"}), "dynamic", 16, False),
        (dict(controls={"dynamic_w4a8_materialized": False}), "dynamic", 16, False),
        (dict(controls={"dynamic_w4a8_repacked": False}), "dynamic", 16, False),
        (dict(controls={"dynamic_w4a8_share_input": False}), "dynamic", 16, False),
    ],
)
def test_sm121_midbatch_packed_m32_exclusions(
    kwargs: dict[str, object],
    want_backend: str,
    want_tile_m: int | None,
    want_packed: bool,
) -> None:
    q = _make_query(**kwargs)
    cfg = _assert_valid_and_reachable(q, _SM121)
    assert cfg.backend == want_backend
    assert cfg.dynamic_tile_m == want_tile_m
    assert cfg.packed_m32 is want_packed


@pytest.mark.parametrize("device", [_SM120, _SM103, _SM89, None])
@pytest.mark.parametrize(
    ("kwargs", "want_tile_m", "want_packed"),
    [
        # M=64 BF16 H=3072 I=768 stays M16 on non-SM121 / deviceless.
        (
            dict(
                num_experts=128,
                top_k=4,
                hidden_size=3072,
                intermediate_size=768,
                num_tokens=64,
            ),
            16,
            False,
        ),
        # M=512 BF16 H=3072 I=3072 stays M16 on non-SM121 / deviceless.
        (
            dict(
                num_experts=128,
                top_k=4,
                hidden_size=3072,
                intermediate_size=3072,
                num_tokens=512,
            ),
            16,
            False,
        ),
        # M=24 prequantized MXFP8 stays monolithic M32 on SM103/SM89/deviceless and SM120 (< 256).
        (
            dict(
                num_experts=512,
                top_k=10,
                hidden_size=768,
                intermediate_size=2048,
                num_tokens=24,
                prequantized_input=True,
            ),
            32,
            False,
        ),
    ],
)
def test_non_sm121_and_deviceless_defaults_invariant(
    device: DeviceIdentity | None,
    kwargs: dict[str, object],
    want_tile_m: int,
    want_packed: bool,
) -> None:
    q = _make_query(**kwargs)
    if device is _SM89:
        # SM89 W4A8-MX supports only silu/situ/relu2; clamped_relu2 fails closed.
        with pytest.raises(ValueError, match="SM89 MX MoE requires"):
            list(TUNING.choices(q, device))
        return
    cfg = _assert_valid_and_reachable(q, device)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == want_tile_m
    assert cfg.packed_m32 is want_packed


def test_sm121_candidate_space_and_contract_version_unchanged() -> None:
    assert TUNING.candidate_contract_version >= 91
    for kwargs in (
        dict(
            num_experts=128,
            top_k=4,
            hidden_size=3072,
            intermediate_size=768,
            num_tokens=64,
        ),
        dict(
            num_experts=128,
            top_k=4,
            hidden_size=3072,
            intermediate_size=3072,
            num_tokens=512,
        ),
        dict(
            num_experts=512,
            top_k=10,
            hidden_size=768,
            intermediate_size=2048,
            num_tokens=256,
            prequantized_input=True,
        ),
    ):
        q = _make_query(**kwargs)
        cfg = TUNING.default_config(q, _SM121)
        assert cfg.packed_m32 is True
        for effort in ("default", "audit"):
            choices = [
                c for _, c in TUNING.choices(replace(q, autotune_effort=effort), _SM121)
            ]
            assert cfg in choices
            assert any(
                c.backend == "dynamic"
                and c.dynamic_tile_m == 32
                and c.packed_m32 is False
                for c in choices
            )
            if not q.prequantized_input:
                assert any(
                    c.backend == "dynamic"
                    and c.dynamic_tile_m == 16
                    and c.packed_m32 is False
                    for c in choices
                )


def _make_routes(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    dist: str,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dist == "uniform":
        ids = (
            torch.rand((num_tokens, num_experts), generator=gen)
            .topk(top_k, dim=-1)
            .indices
        )
    else:
        ranks = torch.arange(1, num_experts + 1, dtype=torch.float32)
        probs = ranks.pow(-0.8)
        probs = probs / probs.sum()
        u = torch.rand((num_tokens, num_experts), generator=gen).clamp(
            min=1e-7, max=1.0 - 1e-7
        )
        logits = torch.log(probs).unsqueeze(0) - torch.log(-torch.log(u))
        ids = logits.topk(top_k, dim=-1).indices
    weights = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32)
    return ids.to(device=device, dtype=torch.int32), weights.to(device=device)


@pytest.mark.parametrize(
    (
        "activation",
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
        "num_tokens",
        "prequant",
        "deterministic",
    ),
    [
        (CLAMPED_RELU2, 128, 4, 3072, 768, 64, False, False),
        (CLAMPED_RELU2, 64, 8, 1024, 1024, 64, False, False),
        ("silu", 128, 8, 2048, 512, 64, False, False),
        (SITU, 128, 8, 2048, 512, 32, False, False),
        (CLAMPED_RELU2, 128, 4, 768, 2048, 64, True, False),
        (CLAMPED_RELU2, 64, 4, 1024, 512, 32, False, True),
    ],
)
def test_sm121_midbatch_packed_m32_gpu_cudagraph_parity(
    activation: str,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    num_tokens: int,
    prequant: bool,
    deterministic: bool,
) -> None:
    require_b12x()
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121-only default parity test")

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(42)
    w1_rows = (
        intermediate_size if activation == CLAMPED_RELU2 else 2 * intermediate_size
    )
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, w1_rows, hidden_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w1_sf = torch.randint(
        115,
        123,
        (num_experts, w1_rows, hidden_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2_sf = torch.randint(
        115,
        123,
        (num_experts, hidden_size, intermediate_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    gs = torch.ones((num_experts,), dtype=torch.float32, device=device)

    wp = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32
        ),
        activation=fused_moe.ActivationSpec(
            mode=fused_moe.ActivationMode.A8,
            nonlinearity=activation,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=16.0 if activation == CLAMPED_RELU2 else None,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wp,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4,
            w13_block_scales=w1_sf,
            w13_global_scales=gs,
            w2=w2_fp4,
            w2_block_scales=w2_sf,
            w2_global_scales=gs,
        ),
    )

    x_buf = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    if prequant:
        shapes = mxfp8.dense_rows_storage_shapes(num_tokens, hidden_size)
        a_vals = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
        a_scales = torch.empty(shapes[1], dtype=torch.uint8, device=device)
        smma = torch.empty(shapes[2], dtype=torch.uint8, device=device)
        enc = mxfp8.dense_rows_from_bases(a_vals, a_scales, smma)
        q_plan = mxfp8.plan(
            mxfp8.query_from_call(
                x_buf, enc.values, enc.scale_rows, enc.scale_mma, min_amax=0.0
            )
        )
        bind_in = {"a": a_vals, "a_scales": a_scales}
    else:
        q_plan = enc = a_vals = a_scales = smma = None
        bind_in = {"a": x_buf}

    ids_buf, w_buf = _make_routes(num_tokens, num_experts, top_k, "uniform", device, 17)
    cap = fused_moe.ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8" if prequant else "bf16",
    )
    routing = (
        fused_moe.RoutingSpec(deterministic_output=deterministic)
        if deterministic
        else None
    )
    ep_def = fused_moe.plan_execution(experts=experts, capacity=cap, routing=routing)
    base_override = MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton" if (prequant and not deterministic) else "internal",
        max_active_clusters=None,
        dynamic_tile_m=32 if prequant else 16,
        dynamic_route_mode="grouped",
        packed_m32=False,
    )
    ep_base = fused_moe.plan_execution(
        experts=experts, capacity=cap, routing=routing, override=base_override
    )

    out_def = torch.full_like(x_buf, float("nan"))
    out_base = torch.full_like(x_buf, float("nan"))
    box: dict[str, tuple] = {}

    def _make_prep(tag: str, out: torch.Tensor):
        def _prep(st):
            sc = tuple(
                torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=device)
                .view(sp.dtype)
                .view(sp.shape)
                if sp.dtype == torch.uint8
                else torch.empty(sp.shape, dtype=sp.dtype, device=device)
                for sp in st.scratch.scratch_specs()
            )
            bd = st.bind(
                **bind_in,
                topk_ids=ids_buf,
                topk_weights=w_buf,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            box[tag] = (st, bd, sc)
            return PreparedCall(run=lambda: st.run(bd), output=out, owners=(sc, bd))

        return _prep

    from b12x._lib.runtime_control import kernel_resolution_guard

    requests = [
        ep_def.request(name="def", prepare_call=_make_prep("def", out_def)),
        ep_base.request(name="base", prepare_call=_make_prep("base", out_base)),
    ]
    if prequant:
        requests.insert(
            0,
            q_plan.request(
                name="quant",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(x_buf, enc.values, enc.scale_rows, enc.scale_mma)
                ),
            ),
        )

    with PreparationSession(device=device, autotune=False, compile_workers=4) as sess:
        sess.prepare(tuple(requests))
        st_def, bd_def, _ = box["def"]
        st_base, bd_base, _ = box["base"]
        assert st_def.config.backend == "dynamic"
        assert st_def.config.dynamic_tile_m == 32
        assert st_def.config.packed_m32 is True
        assert st_def.config.split_phase_pdl is False
        assert st_base.config.packed_m32 is False
        sess.freeze()

        g_def = torch.cuda.CUDAGraph()
        g_base = torch.cuda.CUDAGraph()
        try:
            with kernel_resolution_guard("SM121 W4A8-MX midbatch packed_m32 parity"):
                if prequant:
                    mxfp8.quantize_dense_rows(
                        x_buf, a_vals, a_scales, smma, plan=q_plan
                    )
                # Warmup and capture CUDA graphs inside the frozen session.
                st_def.run(bd_def)
                st_base.run(bd_base)
                torch.cuda.synchronize()
                with torch.cuda.graph(g_def):
                    st_def.run(bd_def)
                with torch.cuda.graph(g_base):
                    st_base.run(bd_base)
                torch.cuda.synchronize()

                # Live input + routing mutation across uniform and skewed Zipf distributions.
                for step, dist in enumerate(("uniform", "zipf")):
                    new_x = (
                        torch.randn((num_tokens, hidden_size), generator=gen) * 0.25
                    ).to(device=device, dtype=torch.bfloat16)
                    x_buf.copy_(new_x)
                    if prequant:
                        mxfp8.quantize_dense_rows(
                            x_buf, a_vals, a_scales, smma, plan=q_plan
                        )
                    new_ids, new_w = _make_routes(
                        num_tokens, num_experts, top_k, dist, device, 100 + step
                    )
                    ids_buf.copy_(new_ids)
                    w_buf.copy_(new_w)
                    out_def.fill_(float("nan"))
                    out_base.fill_(float("nan"))
                    g_def.replay()
                    g_base.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out_def).all()
                    assert torch.isfinite(out_base).all()
                    cos = torch.nn.functional.cosine_similarity(
                        out_def.float().reshape(-1),
                        out_base.float().reshape(-1),
                        dim=0,
                    ).item()
                    max_abs = (out_def.float() - out_base.float()).abs().max().item()
                    scale = out_base.float().abs().max().item()
                    assert cos > 0.9999, (
                        f"cosine mismatch ({dist}): cos={cos:.6f} max_abs={max_abs:.6f}"
                    )
                    assert max_abs <= max(2e-2, 5e-2 * scale), (
                        f"abs mismatch ({dist}): max_abs={max_abs:.6f} scale={scale:.6f}"
                    )
        finally:
            g_def.reset()
            g_base.reset()
