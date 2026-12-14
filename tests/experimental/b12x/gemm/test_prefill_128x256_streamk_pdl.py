"""CPU contract and GPU parity tests for Prefill128x256 Stream-K lock-zeroing PDL wiring and workspace bounds."""

from __future__ import annotations

import inspect

import pytest
import torch


def test_prefill_128x256_streamk_lock_pdl_contract() -> None:
    """Verify PDL ordering, rem_tiles workspace capping, and 1-wave Stream-K eligibility."""
    from b12x._lib.dense_gemm._prefill_128x256 import (
        STREAMK_LOCKS_BYTES,
        STREAMK_SLOT_BYTES,
        Prefill128x256Mxfp8Kernel,
        Prefill128x256SwiGLUQuantKernel,
        _zero_streamk_locks_kernel,
        split_streamk_workspace,
        streamk_rem_tiles,
        streamk_should_auto_enable,
    )

    zero_src = inspect.getsource(_zero_streamk_locks_kernel)
    assert "griddepcontrol_launch_dependents()" in zero_src

    for cls, kname in (
        (Prefill128x256Mxfp8Kernel, "kernel_v15"),
        (Prefill128x256SwiGLUQuantKernel, "kernel_swiglu"),
    ):
        k_src = inspect.getsource(getattr(cls, kname))
        wait_idx = k_src.index("griddepcontrol_wait()")
        alpha_idx = k_src.index("alpha[0]")
        assert wait_idx < alpha_idx

    # split_streamk_workspace must cap max_sk_slots by rem_tiles so sk_partials
    # can never alias sk_locks inside an oversized ScratchArena.
    oversized_ws = torch.empty(
        64 * STREAMK_SLOT_BYTES + STREAMK_LOCKS_BYTES, dtype=torch.uint8
    )
    sk_partials, sk_locks, max_sk_slots = split_streamk_workspace(oversized_ws, 16)
    assert sk_partials is not None and sk_locks is not None
    assert max_sk_slots == 16
    assert sk_partials.numel() * sk_partials.element_size() == 16 * STREAMK_SLOT_BYTES
    assert (
        sk_locks.data_ptr()
        == sk_partials.data_ptr() + max_sk_slots * STREAMK_SLOT_BYTES
    )

    # 168-tile 1-wave shape (M=3072, N=1792, K=5120) stays eligible for 1-wave SK.
    assert streamk_rem_tiles(3072, 1792, 1, 5120, 188) == 168
    assert streamk_should_auto_enable(3072, 1792, 1, 5120, 188) is True


def test_prefill_128x256_pdl_env_gating_and_compile_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify opt-in env-var gating, launcher compile_key() separation, and context_key positional alignment."""
    import cutlass

    from b12x._lib.dense_gemm import compile as dense_compile
    from b12x._lib.dense_gemm._prefill_128x256 import (
        PREFILL_128X256_PDL_ENV,
        Prefill128x256Mxfp8Kernel,
        Prefill128x256SwiGLUQuantKernel,
        prefill_128x256_pdl_enabled,
    )
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy

    for var in (PREFILL_128X256_PDL_ENV, "B12X_SM120_CONSUMER_PDL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)

    # Opt-in default=False preserves main behavior on SM120 and SM121 when unset.
    assert prefill_128x256_pdl_enabled(0) is False
    assert Prefill128x256Mxfp8Kernel(use_streamk=True).use_pdl is False
    assert Prefill128x256SwiGLUQuantKernel(use_streamk=True).use_pdl is False

    # Global B12X_SM120_CONSUMER_PDL=1 enables it when op-specific env is unset.
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    assert prefill_128x256_pdl_enabled(0) is True
    assert Prefill128x256Mxfp8Kernel(use_streamk=True).use_pdl is True
    assert Prefill128x256Mxfp8Kernel(use_streamk=False).use_pdl is False
    assert Prefill128x256SwiGLUQuantKernel(use_streamk=True).use_pdl is True
    assert Prefill128x256SwiGLUQuantKernel(use_streamk=False).use_pdl is False

    # Op-specific B12X_PREFILL_128X256_PDL takes precedence in both directions.
    monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "0")
    assert prefill_128x256_pdl_enabled(0) is False
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "1")
    assert prefill_128x256_pdl_enabled(0) is True

    # Non-SM120 devices stay disabled regardless of env var.
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 90)
    assert prefill_128x256_pdl_enabled(0) is False
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)

    # Verify compile_key() separation on all three Prefill128x256 launchers.
    policy = _DenseGemmPolicy(False, False, False, 1, False, False)
    base_kwargs = dict(
        n=2048,
        k=5120,
        l=1,
        c_l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=32,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        policy=policy,
        sm_count=188,
        sm_version="sm_120",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        prefill_v15=True,
        prefill_streamk=True,
    )
    for launch_cls in (
        dense_compile._Prefill128x256Launch,
        dense_compile._StridedAPrefill128x256Launch,
    ):
        monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "0")
        k_off = launch_cls(**base_kwargs).compile_key()
        monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "1")
        k_on = launch_cls(**base_kwargs).compile_key()
        assert k_off != k_on

    monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "0")
    swiglu_off = dense_compile._Prefill128x256SwiGLUQuantLaunch(
        n_half=1024, k=5120, sm_count=188, use_streamk=True
    ).compile_key()
    monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "1")
    swiglu_on = dense_compile._Prefill128x256SwiGLUQuantLaunch(
        n_half=1024, k=5120, sm_count=188, use_streamk=True
    ).compile_key()
    assert swiglu_off != swiglu_on

    # Non-(128, 256) tiles must not enable _prefill_128x256_streamk_pdl.
    other_launch = dense_compile._DenseGemmLaunch(
        **{**base_kwargs, "mma_tiler_mn": (128, 128)}
    )
    assert other_launch._prefill_128x256_streamk_pdl is False

    # Verify _dense_gemm_pdl_context_key positional indices match _get_compiled_dense_gemm signature.
    sig_params = list(
        inspect.signature(dense_compile._get_compiled_dense_gemm.__wrapped__).parameters
    )
    assert sig_params[14] == "mma_tiler_mn"
    assert sig_params[42] == "device_ordinal"

    pos_args = [None] * 43
    pos_args[14] = (128, 256)
    pos_args[42] = 0
    monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "0")
    assert dense_compile._dense_gemm_pdl_context_key(*pos_args) == (False,)
    assert dense_compile._dense_gemm_pdl_context_key(
        mma_tiler_mn=(128, 256), device_ordinal=0
    ) == (False,)
    monkeypatch.setenv(PREFILL_128X256_PDL_ENV, "1")
    assert dense_compile._dense_gemm_pdl_context_key(*pos_args) == (True,)
    assert dense_compile._dense_gemm_pdl_context_key(
        mma_tiler_mn=(128, 256), device_ordinal=0
    ) == (True,)
    assert (
        dense_compile._dense_gemm_pdl_context_key(
            mma_tiler_mn=(128, 128), device_ordinal=0
        )
        == ()
    )


def test_prefill_128x256_outer_preparation_program_cache_pdl_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggling Prefill128x256 PDL isolates all outer @program_cache(scope='preparation') factories."""
    from b12x._lib.dense_gemm._prefill_128x256 import PREFILL_128X256_PDL_ENV
    from b12x._lib.dense_gemm.preparation import _compile_dense_lowering
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.gemm.block_fp8_linear._preparation import compile_block_fp8
    from b12x.gemm.blockscaled._epilogues import compile_swiglu_down
    from b12x.gemm.blockscaled._preparation import compile_fixed, compile_packed

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    for var in (
        PREFILL_128X256_PDL_ENV,
        "B12X_SM120_CONSUMER_PDL",
        "B12X_MXFP8_TC_GEMV_PDL",
        "B12X_NVFP4_TC_GEMV_PDL",
    ):
        monkeypatch.delenv(var, raising=False)

    p128_payload = {"mma_tiler_mn": (128, 256), "tag": 1}
    cases = [
        ("_compile_dense_lowering", _compile_dense_lowering, (p128_payload, 0), False),
        (
            "compile_packed",
            compile_packed,
            ({"q": 1}, {"c": 1}, p128_payload, None, 0, 188, (12, 0)),
            True,
        ),
        (
            "compile_fixed",
            compile_fixed,
            ({"q": 1}, p128_payload, 0, 188),
            False,
        ),
        (
            "compile_swiglu_down",
            compile_swiglu_down,
            ({"rows": 640}, 0, 188, "cutedsl_128x256_k64"),
            False,
        ),
        (
            "compile_block_fp8",
            compile_block_fp8,
            ({"q": 1}, {"c": 1}, 0, 188),
            False,
        ),
    ]

    for label, factory, args, multi_key in cases:
        calls: list[object] = []

        def _stub(*_args, _calls=calls):
            tok = object()
            _calls.append(tok)
            return tok

        with monkeypatch.context() as mp:
            mp.setattr(factory, "_function", _stub)
            with PreparationProgramCache().activate():
                # Unset defaults to opt-in False and matches explicit "0".
                entry_unset = factory(*args)
                assert len(calls) == 1
                mp.setenv(PREFILL_128X256_PDL_ENV, "0")
                assert factory(*args) is entry_unset, (
                    f"{label}: unset must match explicit {PREFILL_128X256_PDL_ENV}=0"
                )
                assert len(calls) == 1

                # Enabling op-specific PDL produces a distinct entry.
                mp.setenv(PREFILL_128X256_PDL_ENV, "1")
                entry_on = factory(*args)
                assert entry_on is not entry_unset, (
                    f"{label}: toggling {PREFILL_128X256_PDL_ENV}=1 served stale entry"
                )
                assert factory(*args) is entry_on
                assert len(calls) == 2

                # Switching back reuses the original OFF entry.
                mp.setenv(PREFILL_128X256_PDL_ENV, "0")
                assert factory(*args) is entry_unset
                assert len(calls) == 2

                # Global B12X_SM120_CONSUMER_PDL=1 also isolates from OFF.
                mp.delenv(PREFILL_128X256_PDL_ENV, raising=False)
                mp.setenv("B12X_SM120_CONSUMER_PDL", "1")
                entry_global_on = factory(*args)
                assert entry_global_on is not entry_unset
                if multi_key:
                    assert entry_global_on is not entry_on
                    assert len(calls) == 3
                else:
                    assert entry_global_on is entry_on
                    assert len(calls) == 2

    # Non-(128, 256) payloads in _compile_dense_lowering and compile_fixed share entries across PDL toggles.
    other_payload = {"mma_tiler_mn": (128, 128), "tag": 2}
    for factory, args in (
        (_compile_dense_lowering, (other_payload, 0)),
        (compile_fixed, ({"q": 2}, other_payload, 0, 188)),
    ):
        calls = []
        with monkeypatch.context() as mp:
            mp.setattr(
                factory,
                "_function",
                lambda *_a, _c=calls: _c.append(object()) or _c[-1],
            )
            with PreparationProgramCache().activate():
                mp.setenv(PREFILL_128X256_PDL_ENV, "0")
                e0 = factory(*args)
                mp.setenv(PREFILL_128X256_PDL_ENV, "1")
                assert factory(*args) is e0
                assert len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_streamk_ws", [True, False])
def test_prefill_128x256_streamk_pdl_gpu_parity(
    monkeypatch: pytest.MonkeyPatch, use_streamk_ws: bool
) -> None:
    """Verify GPU numerical parity between B12X_PREFILL_128X256_PDL=0 and =1 for Stream-K and pure-DP."""
    from b12x._lib.dense_gemm._prefill_128x256 import (
        PREFILL_128X256_PDL_ENV,
        streamk_rem_tiles,
        streamk_required_bytes,
    )
    from b12x._lib.dense_gemm.compile import _get_compiled_prefill_128x256_swiglu_quant
    from b12x._lib.dense_gemm.execution import dense_gemm
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    torch.manual_seed(48001 + int(use_streamk_ws))
    sm_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
    m, n, k = 640, 2048, 5120
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 4
    qa = quantize_mxfp8_rows_torch(a_bf, retain_scale_rows=False)
    qb = quantize_mxfp8_rows_torch(b_bf, retain_scale_rows=False)
    a_vals = qa.values.unsqueeze(-1)
    b_vals = qb.values.unsqueeze(-1)

    sk_bytes = streamk_required_bytes(m, n, 1, k, sm_count)
    if use_streamk_ws:
        assert sk_bytes > 0, "expected Stream-K workspace bytes for (640, 2048, 5120)"
    ws = (
        torch.empty(sk_bytes, device="cuda", dtype=torch.uint8)
        if use_streamk_ws
        else None
    )

    # 1. Prefill128x256Mxfp8Kernel: PDL=0 vs PDL=1 (verify distinct compiled programs)
    from b12x._lib.dense_gemm import compile as dg_compile
    from b12x._lib.dense_gemm import execution as dg_exec

    orig_get_dense = dg_exec._get_compiled_dense_gemm
    seen_dense: dict[str, list[object]] = {"0": [], "1": []}
    active_flag = ["0"]

    def _spy_get_dense(*args, **kwargs):
        fn = orig_get_dense(*args, **kwargs)
        seen_dense[active_flag[0]].append(fn)
        return fn

    monkeypatch.setattr(dg_exec, "_get_compiled_dense_gemm", _spy_get_dense)
    outs = {}
    for flag in ("0", "1"):
        active_flag[0] = flag
        monkeypatch.setenv(PREFILL_128X256_PDL_ENV, flag)
        outs[flag] = dense_gemm(
            (a_vals, qa.scale_mma),
            (b_vals, qb.scale_mma),
            ab_dtype="float8_e4m3fn",
            sf_dtype="float8_e8m0fnu",
            c_dtype="bfloat16",
            sf_vec_size=32,
            mma_tiler_mn=(128, 256),
            load_path="tma",
            swap_ab=False,
            expected_m=m,
            _split_k_workspace=ws,
            _tile_k_override=64,
            _prefill_atom_241_override=True,
            _prefill_streamk_override=True,
        )[:, :, 0].clone()
    monkeypatch.setattr(dg_exec, "_get_compiled_dense_gemm", orig_get_dense)
    assert seen_dense["0"] and seen_dense["1"]
    assert seen_dense["0"][0] is not seen_dense["1"][0], (
        "PDL=0 and PDL=1 must compile/dispatch distinct dense_gemm programs"
    )
    del dg_compile
    torch.cuda.synchronize()
    torch.testing.assert_close(outs["1"], outs["0"], rtol=0, atol=0)

    # 2. Prefill128x256SwiGLUQuantKernel: PDL=0 vs PDL=1
    n_half = n // 2
    rem_swiglu = streamk_rem_tiles(m, n_half, 1, k, sm_count, tile_n=128)
    sk_swiglu_bytes = streamk_required_bytes(m, n_half, 1, k, sm_count, tile_n=128)
    if use_streamk_ws:
        assert rem_swiglu > 0 and sk_swiglu_bytes > 0
    ws_swiglu = (
        torch.empty(sk_swiglu_bytes, device="cuda", dtype=torch.uint8)
        if use_streamk_ws
        else None
    )
    m_tiles = (m + 127) // 128
    k_tiles = (n_half + 127) // 128
    swiglu_outs = {}
    swiglu_runners = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(PREFILL_128X256_PDL_ENV, flag)
        runner = _get_compiled_prefill_128x256_swiglu_quant(
            n_half=n_half,
            k=k,
            sm_count=sm_count,
            alpha_is_one=True,
            write_scale_rows=True,
            atom_shape_241=True,
            use_streamk=True,
            device_ordinal=0,
        )
        swiglu_runners[flag] = runner
        qv = torch.empty((m, n_half), device="cuda", dtype=torch.float8_e4m3fn)
        qsr = torch.empty((m, n_half // 32), device="cuda", dtype=torch.float8_e8m0fnu)
        qsm_phys = torch.empty(
            (m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8
        )
        runner(
            qa.values,
            qb.values,
            qa.scale_mma,
            qb.scale_mma,
            qv,
            qsm_phys,
            quant_c_scale_rows_gpu=qsr,
            streamk_workspace_gpu=ws_swiglu,
        )
        swiglu_outs[flag] = (
            qv.view(torch.uint8).clone(),
            qsr.view(torch.uint8).clone(),
        )
    assert swiglu_runners["0"] is not swiglu_runners["1"], (
        "PDL=0 and PDL=1 must compile/dispatch distinct SwiGLU programs"
    )
    torch.cuda.synchronize()
    assert torch.equal(swiglu_outs["1"][0], swiglu_outs["0"][0])
    assert torch.equal(swiglu_outs["1"][1], swiglu_outs["0"][1])
