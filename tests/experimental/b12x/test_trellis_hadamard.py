"""Native b12x Hadamard transform parity and Trellis linear integration tests."""

from __future__ import annotations

import builtins
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from b12x.gemm.trellis_linear._hadamard import (
    hadamard_128,
    hadamard_128_ref,
    resolve_hadamard_128,
)

_EXL3_INV_SQRT_128 = 0.088388347648


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _sylvester_hadamard_128(device, dtype=torch.float32) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / math.sqrt(128)).to(device=device, dtype=dtype)


def _exl3_stage_reference(
    x: torch.Tensor,
    pre_scale: torch.Tensor | None = None,
    post_scale: torch.Tensor | None = None,
    scale: float = 1.0,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Emulate exllamav3_ext/quant/hadamard.cu had_hf_r_128_inner op order."""
    in_dtype = x.dtype
    out_dtype = in_dtype if out_dtype is None else out_dtype
    work = x
    if pre_scale is not None:
        work = (work.to(torch.float32) * pre_scale.to(torch.float32)).to(in_dtype)
    # 4-element in-thread transform, indexed [chunk, lane, component].
    v = work.to(torch.float32).reshape(-1, 32, 4)
    v0, v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h = torch.stack((s0 + s1, d0 + d1, s0 - s1, d0 - d1), dim=-1)
    # 32-lane XOR butterfly stages i=1,2,4,8,16 (strides 4..64).
    lanes = torch.arange(32)
    for i in (1, 2, 4, 8, 16):
        partner = h[:, lanes ^ i, :]
        sign = torch.where(
            (lanes & i) != 0, -1.0, 1.0
        ).to(h.dtype)[None, :, None]
        h = h * sign + partner
    r_scale = torch.tensor(scale, dtype=torch.float32) * torch.tensor(
        _EXL3_INV_SQRT_128, dtype=torch.float32
    )
    h = (h * r_scale).to(out_dtype).reshape(x.shape)
    if post_scale is not None:
        h = (h.to(torch.float32) * post_scale.to(torch.float32)).to(out_dtype)
    return h


def test_reference_matches_exl3_op_order_bit_exact_fp16():
    generator = torch.Generator().manual_seed(20261220)
    for shape in ((1, 128), (3, 256), (4, 384), (2, 3, 256)):
        for scale in (1.0, 0.5, -1.25):
            width = shape[-1]
            x = (torch.randn(shape, generator=generator) * 0.25).to(torch.float16)
            pre = (torch.randn(width, generator=generator) * 0.5).to(torch.float16)
            post = (torch.randn(width, generator=generator) * 0.5).to(torch.float16)
            scale_sets = (
                (None, None),
                (pre, None),
                (None, post),
                (pre, post),
            )
            for pre_scale, post_scale in scale_sets:
                expected = _exl3_stage_reference(
                    x, pre_scale, post_scale, scale
                )
                actual = torch.empty_like(x)
                hadamard_128_ref(
                    x, actual, pre_scale, post_scale, scale
                )
                assert torch.equal(actual, expected)


def test_reference_matches_sylvester_matrix_definition():
    generator = torch.Generator().manual_seed(7)
    h = _sylvester_hadamard_128("cpu")
    for in_dtype, out_dtype in (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ):
        x = (torch.randn((3, 256), generator=generator) * 0.2).to(in_dtype)
        pre = (torch.randn(256, generator=generator) * 0.5).to(torch.float16)
        post = (torch.randn(256, generator=generator) * 0.5).to(torch.float16)
        actual = torch.empty_like(x, dtype=out_dtype)
        hadamard_128_ref(x, actual, pre, post, 1.5)

        work = x.to(torch.float32)
        work = (work * pre.to(torch.float32)).to(in_dtype).to(torch.float32)
        expected = (work.reshape(-1, 128) @ h).reshape(x.shape)
        expected = (expected * 1.5).to(out_dtype).to(torch.float32)
        expected = (expected * post.to(torch.float32)).to(out_dtype)
        if in_dtype == torch.float16 and out_dtype == torch.float16:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        else:
            rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
            assert rel_l2 <= 5e-3


def test_reference_mixed_dtype_and_scale_dtypes_exact():
    generator = torch.Generator().manual_seed(99)
    for in_dtype, out_dtype in (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ):
        x = (torch.randn((5, 384), generator=generator) * 0.2).to(in_dtype)
        for pre_dtype in (torch.float16, torch.bfloat16, torch.float32):
            pre = (torch.randn(384, generator=generator) * 0.5).to(pre_dtype)
            actual = torch.empty_like(x, dtype=out_dtype)
            hadamard_128_ref(x, actual, pre, None, 0.75)
            expected = _exl3_stage_reference(x, pre, None, 0.75, out_dtype=out_dtype)
            assert torch.equal(actual, expected)


def test_reference_in_place_and_empty_shapes():
    x = torch.randn(2, 256, dtype=torch.float32).to(torch.float16)
    original = x.clone()
    hadamard_128_ref(x, x)
    expected = torch.empty_like(original)
    hadamard_128_ref(original, expected)
    assert torch.equal(x, expected)

    empty = torch.empty((0, 128), dtype=torch.float16)
    hadamard_128_ref(empty, empty)
    assert empty.numel() == 0


def test_reference_validation_errors():
    x = torch.randn(2, 128, dtype=torch.float16)
    y = torch.empty_like(x)
    with pytest.raises(ValueError, match="multiple of 128"):
        hadamard_128_ref(
            torch.randn(2, 96, dtype=torch.float16),
            torch.empty(2, 96, dtype=torch.float16),
        )
    with pytest.raises(ValueError, match="shape"):
        hadamard_128_ref(
            x,
            torch.empty(2, 128, dtype=torch.float16),
            torch.ones(64, dtype=torch.float16),
        )
    with pytest.raises(TypeError, match="pre_scale"):
        hadamard_128_ref(x, y, torch.ones(128, dtype=torch.int32))
    with pytest.raises(ValueError, match="CUDA"):
        hadamard_128(x, y)


def test_trellis_linear_exports_and_default_resolution(monkeypatch):
    from b12x.gemm import trellis_linear
    from b12x.gemm.trellis_linear import api

    assert trellis_linear.hadamard_128 is hadamard_128
    assert trellis_linear.hadamard_128_ref is hadamard_128_ref
    assert trellis_linear.hadamard_128 is api.hadamard_128
    assert getattr(trellis_linear.hadamard_128, "supports_mixed_dtype", False)
    assert getattr(trellis_linear.hadamard_128_ref, "supports_mixed_dtype", False)

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "exllamav3_ext":
            raise AssertionError("native resolution must not import exllamav3_ext")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert resolve_hadamard_128(None) is hadamard_128

    class _ExllamaLike:
        @staticmethod
        def had_r_128(*_args, **_kwargs):
            return None

    resolved = resolve_hadamard_128(_ExllamaLike())
    assert resolved is _ExllamaLike.had_r_128
    with pytest.raises(TypeError, match="callable or expose had_r_128"):
        resolve_hadamard_128(object())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("use_pre", [False, True])
@pytest.mark.parametrize("use_post", [False, True])
def test_hadamard_128_cuda_parity(in_dtype, out_dtype, use_pre, use_post):
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(1234)
    x = (torch.randn((3, 512), generator=generator, device=device) * 0.2).to(in_dtype)
    pre = (
        (torch.randn(512, generator=generator, device=device) * 0.5).to(torch.float16)
        if use_pre
        else None
    )
    post = (
        (torch.randn(512, generator=generator, device=device) * 0.5).to(torch.float16)
        if use_post
        else None
    )
    actual = torch.empty_like(x, dtype=out_dtype)
    hadamard_128(x, actual, pre, post, 1.0)
    expected = torch.empty_like(x, dtype=out_dtype)
    hadamard_128_ref(x, expected, pre, post, 1.0)
    torch.cuda.synchronize(device)
    if in_dtype == torch.float16 and out_dtype == torch.float16:
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert rel_l2 <= 1e-4
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    else:
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert rel_l2 <= 5e-3
    assert torch.isfinite(actual).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_hadamard_128_cuda_inplace_and_graph_capture():
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(5678)
    x = (torch.randn((4, 384), generator=generator, device=device) * 0.2).to(
        torch.bfloat16
    )
    pre = (torch.randn(384, generator=generator, device=device) * 0.5).to(torch.float16)
    post = (torch.randn(384, generator=generator, device=device) * 0.5).to(torch.float16)
    y = torch.empty_like(x, dtype=torch.float16)
    hadamard_128(x, y, pre, None, 1.0)
    expected = torch.empty_like(y)
    hadamard_128_ref(x, expected, pre, None, 1.0)
    torch.cuda.synchronize(device)
    assert torch.equal(y, expected)

    inplace = x.clone()
    expected_inplace = torch.empty_like(inplace)
    hadamard_128_ref(x, expected_inplace, pre, post, 1.0)
    hadamard_128(inplace, inplace, pre, post, 1.0)
    torch.cuda.synchronize(device)
    assert torch.equal(inplace, expected_inplace)

    x2 = x.clone()
    y2 = torch.empty_like(x2, dtype=torch.float16)
    hadamard_128(x2, y2, pre, post, 1.0)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hadamard_128(x2, y2, pre, post, 1.0)
    fresh = (torch.randn((4, 384), generator=generator, device=device) * 0.2).to(
        torch.bfloat16
    )
    x2.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize(device)
    expected_fresh = torch.empty_like(y2)
    hadamard_128_ref(fresh, expected_fresh, pre, post, 1.0)
    assert torch.equal(y2, expected_fresh)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA and exllamav3_ext for direct extension parity",
)
def test_hadamard_128_cuda_matches_exllamav3_ext_if_installed():
    try:
        import exllamav3_ext
    except ImportError:
        pytest.skip("exllamav3_ext is not installed")
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(2222)
    x = (torch.randn((3, 256), generator=generator, device=device) * 0.2).to(
        torch.float16
    )
    pre = (torch.randn(256, generator=generator, device=device) * 0.5).to(torch.float16)
    post = (torch.randn(256, generator=generator, device=device) * 0.5).to(torch.float16)
    for pre_scale, post_scale in ((pre, None), (None, post)):
        expected = torch.empty_like(x)
        actual = torch.empty_like(x)
        exllamav3_ext.had_r_128(x, expected, pre_scale, post_scale, 1.0)
        hadamard_128(x, actual, pre_scale, post_scale, 1.0)
        torch.cuda.synchronize(device)
        assert torch.equal(actual, expected)


def _require_trellis_stack():
    if not _sm12x_available():
        pytest.skip("requires an SM120/SM121 GPU")
    pytest.importorskip("cutlass")
    from b12x.gemm import trellis_linear

    return torch.device("cuda", torch.cuda.current_device()), trellis_linear


def _make_weight(
    device, trellis_linear, *, in_features, out_features, bits, params_dtype
):
    generator = torch.Generator(device=device).manual_seed(314159 + bits)
    trellis = torch.randint(
        -32768,
        32767,
        (in_features // 16, out_features // 16, 16 * bits),
        generator=generator,
        dtype=torch.int16,
        device=device,
    )
    suh = (torch.rand(in_features, generator=generator, device=device) + 0.5).to(
        torch.float16
    )
    suh[::2] = -suh[::2]
    svh = (torch.rand(out_features, generator=generator, device=device) + 0.5).to(
        torch.float16
    )
    svh[1::2] = -svh[1::2]
    return trellis_linear.prepare_weight(
        trellis,
        suh,
        svh,
        codebook="mcg",
        params_dtype=params_dtype,
    )


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
@pytest.mark.parametrize("params_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
def test_trellis_linear_default_native_hadamard_zero_copy_parity_and_graph(
    params_dtype, input_dtype
):
    from b12x.preparation import PreparedCall, PreparationSession

    device, trellis_linear = _require_trellis_stack()
    torch.manual_seed(4242)
    m, in_features, out_features, bits = 3, 256, 512, 2
    weight = _make_weight(
        device,
        trellis_linear,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        params_dtype=params_dtype,
    )
    x = (torch.randn((m, in_features), device=device) * 0.1).to(input_dtype)
    output = torch.empty((m, out_features), dtype=input_dtype, device=device)
    gemm_output = torch.empty((m, out_features), dtype=params_dtype, device=device)
    rotated_compute = torch.empty((m, in_features), dtype=params_dtype, device=device)
    c_tmp = torch.empty((1 << 20,), dtype=torch.float32, device=device)
    kwargs = {
        "output": output,
        "gemm_output": gemm_output,
        "rotated_compute": rotated_compute,
    }

    def _prepare(hadamard):
        query = trellis_linear.query_from_weight(
            weight,
            max_rows=m,
            input_dtype=input_dtype,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=hadamard,
            gemm_output_provided=True,
            rotated_compute_provided=True,
        )
        declaration = trellis_linear.plan(
            query,
            weight=weight,
            c_tmp=c_tmp,
            hadamard_128=hadamard,
        )
        request = declaration.request(
            name="trellis_hadamard_default" if hadamard is None else "trellis_hadamard_ref",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(x, **kwargs)
            ),
        )
        return query, declaration, request

    default_query, default_plan, default_request = _prepare(None)
    ref_query, ref_plan, ref_request = _prepare(hadamard_128_ref)
    assert default_query.transform_mode == "extension"
    assert ref_query.transform_mode == "supplied"

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((default_request, ref_request))
        output.fill_(float("nan"))
        eager = trellis_linear.run(x, plan=default_plan, **kwargs).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(eager).all()

        ref_out = torch.empty_like(output)
        ref_kwargs = {
            "output": ref_out,
            "gemm_output": gemm_output,
            "rotated_compute": rotated_compute,
        }
        trellis_linear.run(x, plan=ref_plan, **ref_kwargs)
        torch.cuda.synchronize(device)
        rel_l2 = (eager.float() - ref_out.float()).norm() / ref_out.float().norm()
        assert rel_l2 <= 1e-3

        output.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                trellis_linear.run(x, plan=default_plan, **kwargs)
            output.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.isfinite(output).all()
            assert torch.equal(output, eager)
        finally:
            graph.reset()


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_trellis_linear_mixed_scratch_plan_requests_only_two_buffers():
    from b12x.gemm.trellis_linear._tuning import TUNING, TrellisConfig
    from b12x.preparation import DeviceIdentity

    device, trellis_linear = _require_trellis_stack()
    from b12x.gemm.trellis_linear._preparation import plan as trellis_plan

    weight = _make_weight(
        device,
        trellis_linear,
        in_features=256,
        out_features=256,
        bits=2,
        params_dtype=torch.bfloat16,
    )
    props = torch.cuda.get_device_properties(device)
    identity = DeviceIdentity(
        "nvidia",
        (12, 1 if props.major == 12 and props.minor == 1 else 0),
        props.multi_processor_count,
        f"SM{props.major}{props.minor}",
    )
    detected = SimpleNamespace(ordinal=0, identity=identity)
    config = TrellisConfig(backend="cutedsl", block_rows=8, tile_k=64, tile_n=256)
    TUNING.validate_config(
        trellis_linear.query_from_weight(
            weight,
            max_rows=3,
            input_dtype=torch.bfloat16,
            output_mode="provided",
        ),
        config,
        detected,
    )

    def _specs(hadamard):
        query = trellis_linear.query_from_weight(
            weight,
            max_rows=3,
            input_dtype=torch.bfloat16,
            output_mode="provided",
            c_tmp_mode="provided",
            hadamard_128=hadamard,
            gemm_output_provided=True,
            input_f16_provided=True,
            rotated_f16_provided=True,
            rotated_compute_provided=True,
            gemm_output_f16_provided=True,
            output_f16_provided=True,
        )
        declaration = trellis_plan(
            query,
            weight=weight,
            c_tmp=torch.empty((1 << 20,), dtype=torch.float32, device=device),
            hadamard_128=hadamard,
        )
        requirements = declaration._memory_requirements(config, detected)
        return {spec.name for spec in requirements.scratch}

    # Default native transform (and mixed callables like the reference) only
    # need the two compute-dtype transform scratch buffers plus the provided
    # GEMM split-K workspace.
    assert _specs(None) == {
        "trellis_linear.c_tmp",
        "trellis_linear.gemm_output",
        "trellis_linear.rotated_compute",
    }
    assert _specs(hadamard_128_ref) == {
        "trellis_linear.c_tmp",
        "trellis_linear.gemm_output",
        "trellis_linear.rotated_compute",
    }

    # Legacy custom callables retain the full compatibility buffer set.
    def legacy_identity(source, destination, _pre, _post, _scale):
        destination.copy_(source)

    assert _specs(legacy_identity) == {
        "trellis_linear.c_tmp",
        "trellis_linear.gemm_output",
        "trellis_linear.input_f16",
        "trellis_linear.rotated_f16",
        "trellis_linear.rotated_compute",
        "trellis_linear.gemm_output_f16",
        "trellis_linear.output_f16",
    }


@pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
def test_resolve_exl3_hadamard_default_avoids_exllamav3_ext(monkeypatch):
    _require_trellis_stack()
    from b12x.gemm.trellis_linear import api
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        _resolve_exl3_hadamard_128,
    )

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "exllamav3_ext":
            raise AssertionError("default resolution imported exllamav3_ext")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    resolved = _resolve_exl3_hadamard_128(None)
    assert resolved is api.hadamard_128
    assert getattr(resolved, "supports_mixed_dtype", False)
