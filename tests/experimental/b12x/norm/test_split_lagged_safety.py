"""Exercise the production split-lagged dispatch with host-backed test buffers."""

import contextlib
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.norm.mhc import _split_lagged as mhc


@pytest.fixture
def launches(monkeypatch):
    calls = []
    monkeypatch.setattr(mhc, "_is_sm89_device", lambda _: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=114),
    )
    monkeypatch.setattr(mhc, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(mhc, "cuda_stream_from_int_or_current", lambda stream: stream)
    monkeypatch.setattr(mhc, "b12x_compile", lambda kernel, *args, **kw: kernel)
    monkeypatch.setattr(mhc, "attach_programs", lambda run, *programs: run)
    monkeypatch.setattr(
        mhc, "run_compiled", lambda kernel, args: calls.append((kernel, args))
    )
    monkeypatch.delenv("B12X_MHC_FN_W11B_SPLIT", raising=False)
    monkeypatch.delenv("B12X_MHC_POSTY_NUM_CTAS", raising=False)
    monkeypatch.delenv("B12X_MHC_RO_M8_K_STEPS", raising=False)
    factories = (
        mhc.compile_readonly_fn_sinkhorn,
        mhc._build_sm89_readonly_fn_sinkhorn,
        mhc._build_sm89_post_y_norm,
        mhc.compile_cluster_allreduce_post_y_norm,
        mhc._compile_cluster_post_y_norm,
    )
    for factory in factories:
        factory.cache_clear()
    yield calls
    for factory in factories:
        factory.cache_clear()


def _sinkhorn_args(rows, hidden, partials):
    return (
        torch.empty((rows, 4, hidden), dtype=torch.bfloat16),
        torch.empty((24, hidden * 4)),
        torch.empty(3),
        torch.empty(24),
        partials,
        torch.empty((rows, 4)),
        torch.empty((rows, 4)),
        torch.empty((rows, 4, 4)),
    )


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 17, 32, 33, 64, 65, 128, 256])
@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("adaptive", [False, True])
def test_sm89_prepared_capacity_matches_both_launches(
    launches, monkeypatch, rows, hidden, adaptive
):
    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", str(int(adaptive)))
    shape = mhc.split_lagged_partials_shape(rows, hidden, device=torch.device("cuda:0"))
    divisor = 32
    if adaptive and rows > 16:
        divisor = 64 if rows <= 32 else 128 if rows <= 64 else 256
    splits = hidden // divisor
    assert shape == (rows, splits, 32)
    runner = mhc.compile_readonly_fn_sinkhorn(
        0, hidden, 1e-20, 1e-6, 20, max_tokens=8 if rows <= 8 else 256
    )
    with pytest.raises(ValueError, match="partials"):
        runner(*_sinkhorn_args(rows, hidden, torch.empty(rows, splits - 1, 32)))
    assert not launches
    for stream in (1, 2):
        runner(*_sinkhorn_args(rows, hidden, torch.empty(shape)), stream=stream)
        (producer, p_args), (finalizer, f_args) = launches[-2:]
        assert p_args[-1] == f_args[-1] == stream
        if adaptive and rows > 16:
            assert isinstance(producer, mhc.Sm89ReadOnlyFnPartial)
            assert isinstance(finalizer, mhc.Sm89SplitFinalize)
            assert int(p_args[-2]) == int(f_args[-2]) == splits
        else:
            assert isinstance(
                producer,
                mhc.ReadOnlyFnPartialM8 if rows <= 8 else mhc.ReadOnlyFnPartial,
            )
            assert isinstance(finalizer, mhc._SplitFinalize)
            assert producer.num_partials == finalizer.splits == splits
            assert not producer.use_pdl and not finalizer.use_pdl
    assert len(launches) == 4


@pytest.mark.parametrize("bad", ["dtype", "alignment", "stride", "alias"])
def test_sm89_rejects_unsafe_partials_before_producer(launches, bad):
    runner = mhc.compile_readonly_fn_sinkhorn(0, 5120, 1e-20, 1e-6, 20)
    shape = (8, 160, 32)
    partials = torch.empty(shape)
    args = list(_sinkhorn_args(8, 5120, partials))
    if bad == "dtype":
        args[4] = partials.half()
    elif bad == "alignment":
        args[4] = torch.empty(partials.numel() + 1)[1:].view(shape)
    elif bad == "stride":
        args[4] = torch.empty(8, 32, 160).transpose(1, 2)
    else:
        args[5] = partials.flatten()[:32].view(8, 4)
    with pytest.raises(ValueError, match="partials"):
        runner(*args)
    assert not launches


@pytest.mark.parametrize(
    "option", ["m8_grid_ctas", "wide_grid_ctas", "m8_k_steps", "ro_k_steps"]
)
def test_sm89_rejects_unsupported_geometry_override(launches, option):
    with pytest.raises(ValueError, match="SM89"):
        mhc.compile_readonly_fn_sinkhorn(0, 5120, 1e-20, 1e-6, 20, **{option: 2})
    assert not launches


def test_no_sm89_spinning_override_or_fused_transport(launches, monkeypatch):
    monkeypatch.setenv("B12X_MHC_FN_W11B_SPLIT", "3x32")
    monkeypatch.setenv("B12X_MHC_POSTY_NUM_CTAS", "4")
    monkeypatch.setenv("B12X_SM89_FUSED_MHC_AR", "1")
    with pytest.raises(ValueError, match="B12X_MHC_FN_W11B_SPLIT"):
        mhc.compile_readonly_fn_sinkhorn(0, 5120, 1e-20, 1e-6, 20)
    with pytest.raises(ValueError, match="B12X_MHC_POSTY_NUM_CTAS"):
        mhc.compile_cluster_post_y_norm(0, 5120, True, 1e-20, torch.bfloat16)
    dev = torch.device("cuda:0")
    assert mhc.max_fused_allreduce_mhc_tokens(dev, 8) == 0
    assert not mhc.supports_cluster_allreduce_post_y_norm(
        dev, 1, 5120, torch.bfloat16, 8
    )
    with pytest.raises(ValueError, match="SM89"):
        mhc.compile_cluster_allreduce_post_y_norm(0, 5120, 8, 0, 1e-20, torch.bfloat16)
    assert not launches


@pytest.mark.parametrize(
    "bad",
    ["both", "values", "scales", "short", "unaligned", "dtype", "stride", "y", "alias"],
)
def test_mxfp8_validation_precedes_stores(launches, bad):
    rows, hidden = 2, 5120
    run = mhc.compile_cluster_post_y_norm(
        0, hidden, True, 1e-20, torch.bfloat16, emit_mxfp8=True, cluster_size=8
    )
    residual = torch.empty((rows, 4, hidden), dtype=torch.bfloat16)
    y = torch.full((rows, hidden), 3, dtype=torch.bfloat16)
    args = (
        None,
        residual,
        None,
        None,
        torch.empty(rows, 4),
        torch.empty_like(y[0]),
        torch.empty_like(residual),
        y,
    )
    values = torch.empty((rows, hidden), dtype=torch.uint8)
    scales = torch.empty((rows, hidden // 32), dtype=torch.uint8)
    invalid = {
        "both": (None, None),
        "values": (None, scales),
        "scales": (values, None),
        "short": (values, scales[:-1]),
        "unaligned": (
            torch.empty(values.numel() + 1, dtype=torch.uint8)[1:].view_as(values),
            scales,
        ),
        "dtype": (values.float(), scales),
        "stride": (values, scales[:, :1].expand_as(scales)),
        "y": (y.view(torch.uint8).flatten()[: values.numel()].view_as(values), scales),
        "alias": (values, values.flatten()[: scales.numel()].view_as(scales)),
    }[bad]
    with pytest.raises(ValueError):
        run(*args, a_values=invalid[0], a_scales=invalid[1])
    assert not launches
    assert torch.all(y == 3)
    run(*args, a_values=values, a_scales=scales)
    assert len(launches) == 1
    assert isinstance(
        launches[0][0], (mhc.SingleCtaMhcPostYNorm, mhc.Sm89SingleCtaMhcPostYNorm)
    )


@pytest.mark.parametrize("emit_rows", [True, False])
def test_blackwell_live_dense_scale_output_must_fit_and_be_disjoint(
    launches, monkeypatch, emit_rows
):
    monkeypatch.setattr(mhc, "_is_sm89_device", lambda _: False)
    rows, hidden = 3, 5120
    run = mhc.compile_cluster_post_y_norm(
        0,
        hidden,
        True,
        1e-20,
        torch.bfloat16,
        cluster_size=8,
        emit_mxfp8_dense=True,
        emit_scale_rows=emit_rows,
        use_pdl=False,
        early_pdl=False,
    )
    residual = torch.empty((rows, 4, hidden), dtype=torch.bfloat16)
    y = torch.empty((rows, hidden), dtype=torch.bfloat16)
    args = (
        None,
        residual,
        None,
        None,
        torch.empty(rows, 4),
        torch.empty_like(y[0]),
        torch.empty_like(residual),
        y,
    )
    values = torch.empty((rows, hidden), dtype=torch.uint8)
    scales = torch.empty((rows, hidden // 32), dtype=torch.uint8) if emit_rows else None
    dense = torch.empty((hidden // 128) * 512, dtype=torch.uint8)
    for bad in (
        None,
        dense[1:],
        dense[:-1],
        y.view(torch.uint8).flatten()[: dense.numel()],
    ):
        with pytest.raises(ValueError, match="a_scales_mma"):
            run(*args, a_values=values, a_scales=scales, a_scales_mma=bad)
    assert not launches
    run(*args, a_values=values, a_scales=scales, a_scales_mma=dense)
    assert len(launches) == 1


@pytest.mark.parametrize("sm_count", [48, 96, 120, 188])
@pytest.mark.parametrize("rows", [1, 8, 9, 17])
def test_blackwell_scratch_matches_partition_and_optional_fused_launch(
    launches, monkeypatch, rows, sm_count
):
    monkeypatch.setattr(mhc, "_is_sm89_device", lambda _: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(mhc, "_available_sm_count", lambda _: sm_count)
    hidden = 5120
    shape = mhc.split_lagged_partials_shape(rows, hidden, device=torch.device("cuda:0"))
    runner = mhc.compile_readonly_fn_sinkhorn(0, hidden, 1e-20, 1e-6, 20)
    args = _sinkhorn_args(rows, hidden, torch.empty(shape))
    runner(*args)
    producer, finalizer = launches[0][0], launches[1][0]
    assert producer.num_partials == finalizer.splits <= shape[1]
    if rows <= 8:
        runner(*args, arrive_counter=torch.zeros(1, dtype=torch.int32))
        assert launches[2][0].num_ctas <= shape[1]
        with pytest.raises(ValueError, match="arrive_counter"):
            runner(*args, arrive_counter=torch.empty(0, dtype=torch.int32))
        assert len(launches) == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"m8_grid_ctas": 0},
        {"wide_grid_ctas": 161},
        {"ro_k_steps": 3},
        {"m8_grid_ctas": 40, "m8_k_steps": 2},
        {"wide_grid_ctas": 40, "ro_k_steps": 2},
    ],
)
def test_blackwell_invalid_or_conflicting_overrides(launches, monkeypatch, overrides):
    monkeypatch.setattr(mhc, "_is_sm89_device", lambda _: False)
    monkeypatch.setattr(mhc, "_available_sm_count", lambda _: 188)
    with pytest.raises(ValueError):
        mhc.compile_readonly_fn_sinkhorn(0, 5120, 1e-20, 1e-6, 20, **overrides)
    assert not launches


def test_sm89_rejects_cached_runner_override_and_wrong_bucket(launches, monkeypatch):
    runner = mhc.compile_readonly_fn_sinkhorn(0, 5120, 1e-20, 1e-6, 20, max_tokens=8)
    with pytest.raises(ValueError, match="at most 8"):
        runner(*_sinkhorn_args(9, 5120, torch.empty(9, 160, 32)))
    monkeypatch.setenv("B12X_MHC_RO_M8_K_STEPS", "2")
    with pytest.raises(ValueError, match="B12X_MHC_RO_M8_K_STEPS"):
        mhc.compile_readonly_fn_sinkhorn(0, 5120, 1e-20, 1e-6, 20, max_tokens=8)
    assert not launches


def test_sm89_small_producer_compiles_without_pdl(tmp_path):
    # A disabled launch attribute alone does not suppress griddepcontrol PTX.
    space = mhc.cute.AddressSpace.gmem
    mhc.cute.compile(
        mhc.ReadOnlyFnPartialM8(5120, use_pdl=False),
        mhc.make_ptr(mhc.BFloat16, 16, space, assumed_align=16),
        mhc.make_ptr(mhc.Float32, 16, space, assumed_align=4),
        mhc.make_ptr(mhc.Float32, 16, space, assumed_align=16),
        mhc.Int32(1),
        mhc.cuda.CUstream(0),
        options=f"--gpu-arch sm_89 --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = "\n".join(path.read_text() for path in tmp_path.glob("*.ptx"))
    assert ".target sm_89" in ptx
    assert "griddepcontrol" not in ptx


def test_fused_payload_ready_uses_ordinary_lamport_epoch_and_arrival():
    from b12x.comm.pcie import _oneshot_cute as transport

    assert mhc._LAMPORT_GRAPH_EPOCH_OFFSET == transport._LAMPORT_GRAPH_EPOCH_OFFSET
    assert mhc._LAMPORT_GRAPH_ARRIVED_OFFSET == transport._LAMPORT_GRAPH_ARRIVED_OFFSET
    source = inspect.getsource(mhc.ClusterMhcAllReducePostYNorm.kernel)
    assert source.count("_LAMPORT_GRAPH_EPOCH_OFFSET") == 2
    assert source.count("_LAMPORT_GRAPH_ARRIVED_OFFSET") == 1
    assert "_PLAIN_GRAPH_" not in source


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 17, 41, 42, 64, 65])
@pytest.mark.parametrize("adaptive", [True, False])
def test_sm89_disjoint_replay_keeps_partial_canaries(monkeypatch, rows, adaptive):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires SM89")
    from b12x.preparation import load_programs

    monkeypatch.setenv("B12X_MHC_SPLIT_W11B", str(int(adaptive)))
    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    hidden = 5120
    shape = mhc.split_lagged_partials_shape(rows, hidden, device=device)
    runner = mhc.compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        1e-20,
        1e-6,
        20,
        max_tokens=8 if rows <= 8 else 256,
    )
    load_programs(runner)
    executions = []
    for _ in range(2):
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.device(device):
            guard = torch.full((rows * shape[1] + 2, 32), -97.0)
            args = _sinkhorn_args(rows, hidden, guard[1:-1].view(shape))
            for tensor in args[:4]:
                tensor.normal_(0, 0.1)
            runner(*args)
            expected = tuple(t.clone() for t in args[5:])
            with torch.cuda.graph(graph, stream=stream):
                runner(*args)
            executions.append((graph, stream, args, expected, guard))
    for _ in range(3):
        for graph, stream, args, _, _guard in executions:
            with torch.cuda.stream(stream):
                for t in args[4:]:
                    t.fill_(float("nan"))
                graph.replay()
    for _, stream, args, expected, guard in executions:
        stream.synchronize()
        for actual, reference in zip(args[5:], expected, strict=True):
            assert torch.equal(actual, reference)
        assert (guard[[0, -1]] == -97.0).all()
