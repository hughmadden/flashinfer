"""CPU contracts for the DSV4.1 Ada TP8 and Blackwell TP4 lowerings."""

from types import SimpleNamespace

import pytest
import torch

from b12x._lib import gating


@pytest.mark.parametrize(
    "cap", [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0), (12, 1), None]
)
def test_ada_support_requires_an_explicit_kernel_opt_in(monkeypatch, cap):
    monkeypatch.setattr(gating, "get_compute_capability", lambda device: cap)
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: True)
    blackwell = cap in ((12, 0), (12, 1))
    assert gating.default_is_supported() is blackwell
    assert gating.default_is_supported(allow_sm89=True) is (blackwell or cap == (8, 9))
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: False)
    assert not gating.default_is_supported(allow_sm89=True)


@pytest.mark.parametrize(
    "cap,expected", [((8, 9), "bf16"), ((12, 0), "bf16"), ((12, 1), "bf16")]
)
@pytest.mark.parametrize("mode", ["extend", "decode"])
def test_v41_auto_precision_and_bf16_override(cap, expected, mode):
    from b12x.attention.compressed_sparse_mla import _tuning

    device = SimpleNamespace(compute_capability=cap)
    query = SimpleNamespace(
        mode=mode,
        cache_format="deepseek_v41",
        compute_mode="auto",
        query_rows=8,
        num_q_heads=16 if cap == (8, 9) else 32,
        swa_width=128,
        swa_page_size=64,
        indexed_width=512,
        indexed_page_size=16,
        indexed_cache_present=True,
        decode_row_capacity=32,
        q_angles_present=False,
        swa_history_present=False,
    )
    assert _tuning._default_config(query, device).v41_compute_mode == expected
    query.compute_mode = "bf16"
    assert _tuning._default_config(query, device).v41_compute_mode == "bf16"


@pytest.mark.parametrize("cap,sm_count", [((8, 9), 114), ((12, 0), 188)])
@pytest.mark.parametrize("rows", [1, 32, 128, 4096])
def test_mhc_default_has_legal_geometry(cap, sm_count, rows):
    from b12x.norm.mhc import _tuning

    device = SimpleNamespace(compute_capability=cap, sm_count=sm_count)
    query = _tuning.MhcQuery(
        dtype="bfloat16",
        max_tokens=rows,
        hidden_size=5120,
        split_k=160,
        operation="post_pre",
        has_norm_weight=True,
        lagged_mix=True,
    )
    config = _tuning._default_config(query, device)
    _tuning._validate(query, config, device)
    if cap == (8, 9):
        assert config.backend != "tf32_gram_proj"
        if config.backend == "tf32_fused":
            assert config.projection_tile_m in (16, 32)
            assert config.projection_k_splits == 160
    elif rows == 4096:
        assert config.projection_tile_m == 64


@pytest.mark.parametrize("sms,expected", [(114, 48), (80, 39), (2, 1)])
def test_waiting_dma_grid_leaves_room_for_progress(monkeypatch, sms, expected):
    from b12x.comm.pcie import _dma_kernels as dma

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dma, "_device_ordinal_sm_count", lambda ordinal: sms)
    assert dma._wait_max_grid_cap(pre_hopper=True) == expected
    assert dma._wait_max_grid_cap(pre_hopper=False) == dma._MAX_GRID


def test_hierarchical_grid_barrier_does_not_alias_graph_epochs():
    from b12x.comm.pcie import _oneshot_cute as transport

    offsets = {
        transport._GRAPH_EPOCH_OFFSET,
        transport._GRAPH_ARRIVED_OFFSET,
        transport._PLAIN_GRAPH_EPOCH_OFFSET,
        transport._PLAIN_GRAPH_ARRIVED_OFFSET,
        transport._LAMPORT_GRAPH_EPOCH_OFFSET,
        transport._LAMPORT_GRAPH_ARRIVED_OFFSET,
        transport._HIER4X2_BAR_ARRIVED_OFFSET,
        transport._HIER4X2_BAR_GEN_OFFSET,
    }
    assert len(offsets) == 8
    for offset in offsets:
        assert 0 < offset - transport._SELF_COUNTER_BYTES < 4 * transport._FLAG_STRIDE


def test_tp8_mxfp8_k288_tail_is_zero_with_unit_scale(monkeypatch):
    from b12x.gemm.blockscaled import _linear, should_pack_unpadded_k64
    from b12x.gemm._shared import wo_mxfp8

    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    assert should_pack_unpadded_k64(288, dev)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert not should_pack_unpadded_k64(288, dev)
    assert should_pack_unpadded_k64(576, dev)
    for module in (_linear, wo_mxfp8):
        monkeypatch.setattr(module, "_check_gpu_tensor", lambda *args: None)
    values = torch.full((8, 288), 56, dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.full((8, 9), 124, dtype=torch.uint8)
    packed = _linear.pack_mxfp8_linear_weight(values, scales, k_alignment=64)
    assert packed.in_features == 288 and packed.padded_in_features == 320
    data = packed.weight.values.view(torch.uint8).reshape(8, 320)
    assert (data[:, :288] == 56).all() and (data[:, 288:] == 0).all()
    sf = packed.weight.scale_rows.view(torch.uint8).reshape(8, 10)
    assert (sf[:, :9] == 124).all() and (sf[:, 9:] == 127).all()


def test_mxfp8_tc_gemv_passes_sm89_guard_to_weight_loads():
    import ast
    import inspect
    import textwrap

    from b12x.gemm.blockscaled import _mxfp8_tc_gemv

    load_src = inspect.getsource(_mxfp8_tc_gemv._load_weight_v8_u32)
    assert "is_sm89 or target_is_pre_hopper()" in load_src
    kernel_tree = ast.parse(
        textwrap.dedent(inspect.getsource(_mxfp8_tc_gemv.MXFP8MultiRowTCGemvKernel.kernel))
    )
    calls = [
        node
        for node in ast.walk(kernel_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_load_weight_v8_u32"
    ]
    assert calls
    for call in calls:
        assert len(call.args) >= 2
        assert ast.unparse(call.args[1]) == "self.use_pdl"


def test_sm89_pcie_and_quant_kernels_guard_cluster_launch():
    import inspect

    from b12x._lib.quant import mxfp8_rows
    from b12x.comm.pcie import (
        _dcp_a2a_cute,
        _dcp_topk_cute,
        _dma_kernels,
        _hierarchical_cute,
        _island_rs_cute,
        _oneshot_cute,
        _tp8_ro_fused_cute,
        _wire_mxfp8_cute,
    )

    for module in (
        mxfp8_rows,
        _dcp_a2a_cute,
        _dcp_topk_cute,
        _dma_kernels,
        _hierarchical_cute,
        _island_rs_cute,
        _oneshot_cute,
        _tp8_ro_fused_cute,
        _wire_mxfp8_cute,
    ):
        src = inspect.getsource(module)
        assert "cluster=(1, 1, 1)" not in src, f"unguarded cluster=(1, 1, 1) in {module.__name__}"


def test_mla_reduce_norm_disables_pdl_on_sm89(monkeypatch):
    from b12x.quantization.mla_norm_mxfp8 import _reduce_norm

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 9))
    assert _reduce_norm._has_pdl_hw(0) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    assert _reduce_norm._has_pdl_hw(0) is True
