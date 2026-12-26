"""SM89 preparation must follow policy changes without losing earlier hits."""

from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache, partial
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache, program_cache
from b12x._lib.utils import pdl
from b12x.moe import fused_moe as moe
from b12x.moe._shared import routing
from b12x.moe._shared.kernels import route_topk_sm89 as route
from b12x.moe._shared.kernels import w4a8_sm89 as w4, w8a8_sm89 as w8
from b12x.moe.fused_moe import _impl, _preparation as prep
from b12x.preparation import DeviceIdentity


@pytest.fixture(autouse=True)
def _host_sm89(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA init"))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(_impl, "_device_compute_capability", lambda _: (8, 9))
    for mod in (prep, pdl):
        monkeypatch.setattr(mod, "get_sm_version", lambda _: 89)
    monkeypatch.setattr(_impl, "get_num_sm", lambda _: 114)
    for mod in (w4, w8):
        monkeypatch.setattr(mod, "get_active_sm_count", lambda _: 114)
    # Keep real nested memoization and compiler specs, but don't let fake
    # executables or synthetic device sizing escape into process caches.
    scratch = prep._scratch_memory_cached
    monkeypatch.setattr(
        prep,
        "_scratch_memory_cached",
        lru_cache(**scratch.cache_parameters())(scratch.__wrapped__),
    )
    for mod in (route, w4, w8):
        for name, value in vars(mod).items():
            if isinstance(value, program_cache):
                monkeypatch.setattr(mod, name, program_cache(value.__wrapped__))
            elif name.startswith("SM89_") and name.endswith("_ENV"):
                monkeypatch.delenv(value, raising=False)
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(
            mod, "b12x_compile", lambda *args, compile_spec: compile_spec.hash_key
        )
    monkeypatch.setenv("B12X_MOE_SM89_W12C", "1")


def _check_switch(monkeypatch, prepare, name, changed, invalid="invalid"):
    with PreparationProgramCache().activate():
        a = prepare()
        assert prepare() is a
        with monkeypatch.context() as switch:
            switch.setenv(name, changed)
            b = prepare()
            assert prepare() is b
            with PreparationProgramCache().activate():
                assert b == prepare()
            assert b != a
            switch.setenv(name, invalid)
            with pytest.raises(ValueError) as cached:
                prepare()
            with PreparationProgramCache().activate(), pytest.raises(ValueError) as fresh:
                prepare()
            assert cached.value.args == fresh.value.args
        assert prepare() is a
    return a, b


@pytest.mark.parametrize(
    "name,changed",
    [
        ("B12X_SM89_W13C_ROUTE_TOPK_MIN_M", "1"),
        ("B12X_SM89_W13C_ROUTE_TOPK", "0"),
        ("B12X_ROUTE_TOPK_NUM_WARPS", "3"),
        ("B12X_MOE_SM89_W12C", "0"),
    ],
)
def test_prepared_router(monkeypatch, name, changed):
    threshold = "B12X_SM89_W13C_ROUTE_TOPK_MIN_M"
    monkeypatch.setenv(threshold, "1024" if name == threshold else "1")
    monkeypatch.setenv("B12X_SM89_W13C_ROUTE_TOPK", "1")
    monkeypatch.setenv("B12X_ROUTE_TOPK_NUM_WARPS", "auto")
    monkeypatch.setattr(
        routing._route_topk_kernel,
        "warmup",
        lambda *args, num_warps, **kw: ("triton", num_warps),
    )
    query = prep.RouteTopKInvocation(
        num_tokens=256,
        num_experts=384,
        top_k=6,
        logits_dtype="float32",
        score_func="sqrtsoftplus",
    ).query()
    prepare = partial(prep.compile_route_topk, prep.ROUTE_TUNING.encode_query(query), 0)
    a, b = _check_switch(monkeypatch, prepare, name, changed)
    if name == threshold:
        assert a == ("triton", 4)
        assert isinstance(b, route.Sm89RouteTopkLauncher)


def _fused_inputs(tokens, w8a8=False, *, nullable=False):
    shape = dict(num_experts=384, hidden_size=5120, intermediate_size=288)
    plan = moe.plan_weights(
        source=moe.PackedSource(format="mxfp8_e8m0_k32" if w8a8 else "fp4_e8m0_k32"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(**shape),
    )
    experts = SimpleNamespace(
        plan=plan, _impl=SimpleNamespace(w1_alphas=torch.ones(1)), **shape
    )
    query = prep._query(
        experts,
        moe.ExecutionCapacity(max_tokens=tokens, top_k=6, input_format="mxfp8"),
        tokens,
        moe.RoutingSpec(deterministic_output=False),
        prep._control_snapshot(),
        {},
    )
    device = DeviceIdentity("nvidia", (8, 9), 114, "SM89")
    config = prep.TUNING.default_config(query, device)
    if nullable:  # Direct callers can leave this unresolved; _query normally pins it.
        query = replace(query, deterministic_output=None)
    caps = prep._lower_caps(query, config, plan._impl, torch.device("cuda", 0))
    return caps, partial(
        prep.compile_fused_moe,
        prep._program_query_payload(query),
        prep.TUNING.encode_config(config),
        prep._weight_payload(experts),
        (1, 1),
        0,
        _impl._m1_fp32_atomic_source(plan._impl.source_format),
    )


@pytest.mark.parametrize(
    "name,changed,tokens",
    [
        (w4.SM89_W13C_MOE_ENV, "0", 64),
        (w4.SM89_W13C_ONE_TILE_MAX_M_ENV, "8", 64),
        (w4.SM89_W13C_FC2_COALESCED_STORE_ENV, "0", 64),
        (w4.SM89_W13C_FC2_BN256_MIN_M_ENV, "0", 64),
        (w4.SM89_W13C_FUSED_REDUCE_MAX_M_ENV, "8", 64),
        (w4.SM89_W13C_FC1_COALESCED_EPILOGUE_ENV, "0", 64),
        (w4.SM89_W13C_FC1_WARPS_LARGE_M_ENV, "2", 64),
        (w4.SM89_W13C_PREFILL_PIPE_ENV, "0", 2048),
        (w4.SM89_DECODE_MMA_ENV, "f16", 64),
        (w4.SM89_PREFILL_MMA_ENV, "f16", 2048),
        (w8.SM89_W8A8_MMA_ENV, "f16", 64),
        (w8.SM89_W8A8_PREFILL_MMA_ENV, "f16", 2048),
    ],
)
def test_fused_programs(monkeypatch, name, changed, tokens):
    _, prepare = _fused_inputs(tokens, w8a8="W8A8" in name)
    invalid = "" if name.endswith("MMA") else "invalid"
    a, b = _check_switch(monkeypatch, prepare, name, changed, invalid)
    assert (a.sm89.fc1, a.sm89.fc2) != (b.sm89.fc1, b.sm89.fc2)
    if name == w4.SM89_W13C_ONE_TILE_MAX_M_ENV:
        assert (a.sm89.group_m, b.sm89.group_m) == (8, 16)


@pytest.mark.parametrize(
    "name,initial,changed",
    [(w4.SM89_W13C_MOE_ENV, "1", "0"), (w4.SM89_W13C_ONE_TILE_MAX_M_ENV, "128", "8")],
)
def test_scratch_requirements(monkeypatch, name, initial, changed):
    monkeypatch.setenv(name, initial)
    caps, _ = _fused_inputs(64)
    a = prep._scratch_memory(caps)
    assert prep._scratch_memory(caps) is a
    assert a.scratch[0].nbytes == _impl.tp_moe_required_nbytes(caps)
    with monkeypatch.context() as switch:
        switch.setenv(name, changed)
        b = prep._scratch_memory(caps)
        assert b.scratch[0].nbytes == _impl.tp_moe_required_nbytes(caps)
        assert b.scratch[0].nbytes > a.scratch[0].nbytes
        assert prep._scratch_memory(caps) is b
        switch.setenv(name, "invalid")
        with pytest.raises(ValueError) as cached:
            prep._scratch_memory(caps)
        with pytest.raises(ValueError) as fresh:
            _impl.tp_moe_required_nbytes(caps)
        assert cached.value.args == fresh.value.args
    assert prep._scratch_memory(caps) is a


@pytest.mark.parametrize("nullable", [False, True])
def test_deterministic_output_fallback(monkeypatch, nullable):
    name = "B12X_DYNAMIC_DETERMINISTIC_OUTPUT"
    monkeypatch.setenv(name, "0")
    caps, prepare = _fused_inputs(2048, nullable=nullable)
    with PreparationProgramCache().activate():
        a = prepare()
        memory = prep._scratch_memory(caps)
        monkeypatch.setenv(name, "1")
        b = prepare()
        assert b.sm89.scatter_mode == ("route_bf16" if nullable else "atomic_f32")
        assert (b is not a) == nullable
        current = prep._scratch_memory(caps)
        assert current.scratch[0].nbytes == _impl.tp_moe_required_nbytes(caps)
        assert (current is not memory) == nullable
        monkeypatch.setenv(name, "0")
        assert prepare() is a
        assert prep._scratch_memory(caps) is memory


def test_inactive_overrides_keep_branch_local_validation(monkeypatch):
    monkeypatch.setenv(w4.SM89_W13C_FC2_BN256_MIN_M_ENV, "invalid")
    monkeypatch.setenv(w4.SM89_DECODE_FC2_BN_ENV, "128")
    monkeypatch.setenv(w4.SM89_PREFILL_MMA_ENV, "")
    monkeypatch.setenv(w8.SM89_W8A8_MMA_ENV, "")
    caps, prepare = _fused_inputs(64)
    with PreparationProgramCache().activate():
        a = prepare()
        memory = prep._scratch_memory(caps)
        monkeypatch.setenv(route.SM89_W13C_ROUTE_TOPK_ENV, "0")
        assert prepare() is a
        assert prep._scratch_memory(caps) is memory
        monkeypatch.delenv(w4.SM89_DECODE_FC2_BN_ENV)
        with pytest.raises(ValueError):
            prepare()
