"""CPU contract tests for RoCE fused addend all-reduce and barrier-free gated all-gather."""

from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.roce._allgather_cute import _RoceAllGatherLaunch
from b12x.comm.roce._oneshot_cute import _RoceOneshotLaunch
from b12x.comm.roce._preparation import _PreparedRoce
from b12x.comm.roce._scatter_gather_cute import _RoceScatterGatherLaunch
from b12x.comm.roce._twoshot_cute import _RoceTwoshotLaunch
from b12x.comm.roce.roce_oneshot import RoceOneshotAllReduce


class _FakeCudaTensor:
    """Minimal tensor double simulating CUDA placement and pointer alignment on CPU."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        ptr: int,
        *,
        device: torch.device | None = None,
        is_cuda: bool = True,
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.device = torch.device("cuda", 0) if device is None else device
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._elem_size = torch.empty((), dtype=dtype).element_size()

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        total = 1
        for size in self.shape:
            total *= size
        return total

    def element_size(self) -> int:
        return self._elem_size

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def is_complex(self) -> bool:
        return self.dtype.is_complex

    @property
    def is_sparse(self) -> bool:
        return False

    def __getitem__(self, idx):
        return _FakeCudaTensor(
            self.shape[1:],
            self.dtype,
            self._ptr,
            device=self.device,
            is_cuda=self.is_cuda,
            contiguous=self._contiguous,
        )


def _make_runtime(
    *, pipe_bytes: int = 1 << 20, pipe_threshold: int = 1 << 16
) -> RoceOneshotAllReduce:
    rt = object.__new__(RoceOneshotAllReduce)
    rt.device = torch.device("cuda", 0)
    rt.rank = 1
    rt.world_size = 4
    rt._closed = False
    rt._lock = threading.Lock()
    rt._proxy = object()
    rt._align_buffers = None
    rt._gather_buffers = None
    rt.max_size = 1 << 16
    rt.max_gather_bytes = 1 << 20
    rt.pipe_bytes = pipe_bytes
    rt.pipe_threshold = pipe_threshold
    rt._pipe_blocks = 4
    rt._pipe_chunk_packs = 8192
    rt._threads = 512
    rt._blocks = 8
    rt._counter_classes = 4
    rt.rail_count = 2
    rt.ring = False
    rt.ring_open = False
    rt.spin_limit = 1000
    rt._region = _FakeCudaTensor((1024,), torch.uint8, 0x10000000)
    rt._layout = SimpleNamespace(
        slots=2,
        flag_stride=16,
        max_chunks=32,
        pipe_send_off=0x1000,
        pipe_recv_off=0x2000,
        pipe_flag_off=0x3000,
        shard_cap=0x4000,
    )
    rt._recv_base = 0x20000000
    rt._flag_base = 0x30000000
    rt._send_base = 0x40000000
    rt._ctrl_base = 0x50000000
    rt._slot_bytes = 4096
    rt._epoch_address = 0x60000000
    rt._pipe_counter_address = 0x70000000
    rt._poison_address = 0x80000000
    rt.check_health = lambda: None
    rt._order_stream = lambda capturing: None
    rt._mark_stream = lambda capturing: None
    return rt


@pytest.fixture
def fake_cuda_ctx(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_roce_launcher_classes_and_scatter_gather_inheritance():
    oneshot = _RoceOneshotLaunch("bfloat16", 4, 1, 512, 2, 16, 2)
    twoshot = _RoceTwoshotLaunch("bfloat16", 4, 1, 512, 16, 2, 32)
    sg_rs = _RoceScatterGatherLaunch("reduce_scatter", "bfloat16", 4, 1, 512, 16, 2, 32)
    sg_gs = _RoceScatterGatherLaunch("gather_shards", "bfloat16", 4, 1, 512, 16, 2, 32)
    ag = _RoceAllGatherLaunch(4, 1, 512, 2, 16, 2)
    assert hasattr(oneshot, "_load_effective_words")
    assert hasattr(twoshot, "_load_effective_words")
    assert hasattr(sg_rs, "_shard_start")
    assert hasattr(sg_gs, "_gather_dst_offset")
    assert ag._world_size == 4


def test_roce_runtime_capabilities():
    from b12x.comm.roce.roce_oneshot import (
        DEFAULT_RING_CHUNK_BYTES,
        default_pipe_threshold,
    )

    rt = _make_runtime()
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={},
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={},
    )
    assert rt.supports_all_peer_auxiliary is True
    assert rt.supports_gated_all_gather is True
    assert rt.supports_ring_rs_addend is False
    assert prepared.supports_gated_all_gather is True
    assert prepared.supports_ring_rs_addend is False

    rt.ring = True
    rt.ring_rs_ag = True
    assert rt.supports_ring_rs_addend is True
    assert prepared.supports_ring_rs_addend is True

    assert DEFAULT_RING_CHUNK_BYTES == 128 << 10
    assert default_pipe_threshold(2) == 2 << 20
    assert default_pipe_threshold(3) == 1 << 20
    assert default_pipe_threshold(4) == 256 << 10
    assert default_pipe_threshold(4, ring=True) == 768 << 10
    assert default_pipe_threshold(4, ring_open=True) == 256 << 10
    assert default_pipe_threshold(8) == 1 << 20


def test_roce_all_reduce_fused_addend_aligned_and_twoshot(fake_cuda_ctx):
    rt = _make_runtime()
    oneshot_calls = []
    twoshot_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={
            torch.bfloat16: lambda *args, **kwargs: oneshot_calls.append((args, kwargs))
        },
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={
            torch.bfloat16: lambda *args, **kwargs: twoshot_calls.append((args, kwargs))
        },
    )

    # Oneshot aligned addend passes addend_address directly with zero extra kernels.
    inp = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10000100)
    addend = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002100)
    out = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10004100)
    res = prepared.all_reduce(inp, out=out, addend=addend)
    assert res is out
    assert len(oneshot_calls) == 1
    assert oneshot_calls[0][1] == {"addend_address": 0x10002100}

    # Twoshot aligned addend forwards addend_address to twoshot launcher.
    big_inp = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10010000)
    big_add = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030000)
    big_out = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10050000)
    res_big = prepared.all_reduce(big_inp, out=big_out, addend=big_add)
    assert res_big is big_out
    assert len(twoshot_calls) == 1
    assert twoshot_calls[0][1] == {"addend_address": 0x10030000}


def test_roce_all_reduce_addend_alignment_and_validation(fake_cuda_ctx, monkeypatch):
    rt = _make_runtime()
    oneshot_calls = []
    scratch_adds = []
    scratch = torch.zeros(512, dtype=torch.bfloat16)

    class _ScratchTensor(_FakeCudaTensor):
        pass

    scratch_stub = _ScratchTensor((8, 64), torch.bfloat16, 0x10008000)
    rt._aligned_scratch = lambda which, like: scratch_stub
    monkeypatch.setattr(
        torch, "add", lambda a, b, *, out: scratch_adds.append((a, b, out)) or out
    )

    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={
            torch.bfloat16: lambda *args, **kwargs: oneshot_calls.append((args, kwargs))
        },
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={torch.bfloat16: lambda *args, **kwargs: None},
    )

    # Unaligned addend on oneshot falls back cleanly to scratch add + addend_address=0.
    inp = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10000100)
    bad_addend = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002102)
    out = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10004100)
    prepared.all_reduce(inp, out=out, addend=bad_addend)
    assert len(scratch_adds) == 1
    assert scratch_adds[0][2] is scratch_stub
    assert oneshot_calls[-1][0][0] == scratch_stub.data_ptr()
    assert oneshot_calls[-1][1] == {"addend_address": 0}

    # Mismatched addend shape/dtype/device/contiguity raises ValueError.
    for bad in (
        _FakeCudaTensor((8, 32), torch.bfloat16, 0x10002100),
        _FakeCudaTensor((8, 64), torch.float16, 0x10002100),
        _FakeCudaTensor(
            (8, 64), torch.bfloat16, 0x10002100, device=torch.device("cuda", 1)
        ),
        _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002100, contiguous=False),
    ):
        with pytest.raises(ValueError, match="addend must be"):
            prepared.all_reduce(inp, out=out, addend=bad)

    # Unaligned addend on two-shot rejects explicitly.
    big_inp = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10010000)
    big_bad_add = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030002)
    big_out = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10050000)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepared.all_reduce(big_inp, out=big_out, addend=big_bad_add)
    del scratch


def test_roce_all_gather_gated_validation_and_forwarding(fake_cuda_ctx):
    rt = _make_runtime()
    gather_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={},
        gather_launcher=lambda *args, **kwargs: gather_calls.append((args, kwargs)),
        twoshot_launchers={},
    )

    inp = _FakeCudaTensor((1, 2048), torch.bfloat16, 0x10000100)
    out = _FakeCudaTensor((1, 8192), torch.bfloat16, 0x10004100)
    gate = _FakeCudaTensor((1,), torch.int32, 0x10009004)

    res = rt._run_prepared_all_gather(
        inp, prepared=prepared, dim=-1, out=out, gate=gate
    )
    assert res is out
    assert len(gather_calls) == 1
    assert gather_calls[0][0][-1] == 0x10009004

    res_pub = rt.run_prepared_all_gather(
        inp, prepared=prepared, dim=-1, out=out, gate=gate
    )
    assert res_pub is out
    assert len(gather_calls) == 2
    assert gather_calls[1][0][-1] == 0x10009004

    rt._run_prepared_all_gather(inp, prepared=prepared, dim=-1, out=out, gate=None)
    assert gather_calls[2][0][-1] == 0

    # Invalid gates raise ValueError.
    for bad_gate in (
        _FakeCudaTensor((1,), torch.int32, 0x10009004, is_cuda=False),
        _FakeCudaTensor((1,), torch.int32, 0x10009004, device=torch.device("cuda", 1)),
        _FakeCudaTensor((1,), torch.int64, 0x10009004),
        _FakeCudaTensor((2,), torch.int32, 0x10009004),
        _FakeCudaTensor((1,), torch.int32, 0x10009004, contiguous=False),
        _FakeCudaTensor((1,), torch.int32, 0x10009002),
    ):
        with pytest.raises(ValueError, match="gated RoCE all-gather"):
            rt._run_prepared_all_gather(
                inp, prepared=prepared, dim=-1, out=out, gate=bad_gate
            )

    # Non-direct layout with gate (e.g. unaligned out or non-16B-aligned last dim) raises ValueError.
    bad_out = _FakeCudaTensor((1, 8192), torch.bfloat16, 0x10004102)
    with pytest.raises(ValueError, match="direct layout"):
        rt._run_prepared_all_gather(
            inp, prepared=prepared, dim=-1, out=bad_out, gate=gate
        )

    odd_inp = _FakeCudaTensor((2, 4), torch.bfloat16, 0x10000100)
    odd_out = _FakeCudaTensor((2, 16), torch.bfloat16, 0x10004100)
    with pytest.raises(ValueError, match="direct layout"):
        rt._run_prepared_all_gather(
            odd_inp, prepared=prepared, dim=-1, out=odd_out, gate=gate
        )


def test_roce_ring2_fused_addend_forwarding(fake_cuda_ctx):
    rt = _make_runtime()
    rt.ring = True
    rt.ring_open = False
    rt._ring2_step1_ready_address = 0x90000000
    rt._ring2_step2_ready_address = 0x90001000
    rt._ring2_stage2_counter_address = lambda _blocks: 0x90002000

    ring2_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={torch.bfloat16: lambda *args, **kwargs: None},
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={torch.bfloat16: lambda *args, **kwargs: None},
        ring2_launchers={
            torch.bfloat16: lambda *args, **kwargs: ring2_calls.append((args, kwargs))
        },
    )

    inp = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10000100)
    addend = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002100)
    out = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10004100)
    res = prepared.all_reduce(inp, out=out, addend=addend)
    assert res is out
    assert len(ring2_calls) == 1
    assert ring2_calls[0][0][0] == 0x10000100
    assert ring2_calls[0][0][1] == 0x10002100
    assert ring2_calls[0][0][2] == 0x10004100
    assert ring2_calls[0][0][3] == 1


def test_roce_reduce_scatter_fused_addend_and_validation(fake_cuda_ctx):
    rt = _make_runtime()
    sg_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={},
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={},
        scatter_gather_launchers={
            ("reduce_scatter", torch.bfloat16): lambda *args, **kwargs: sg_calls.append(
                (args, kwargs)
            ),
            ("gather_shards", torch.bfloat16): lambda *args, **kwargs: sg_calls.append(
                (args, kwargs)
            ),
        },
    )

    inp = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10010000)
    addend = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030000)
    out = _FakeCudaTensor((16, 1024), torch.bfloat16, 0x10050000)

    # Without addend, scatter-gather launcher receives no addend_address kwarg.
    res_plain = prepared.reduce_scatter(inp, out=out)
    assert res_plain is out
    assert len(sg_calls) == 1
    assert sg_calls[-1][0][-1] == 0
    assert sg_calls[-1][1] == {}

    # Aligned addend forwards addend_address directly to scatter-gather launcher.
    res_fused = prepared.reduce_scatter(inp, out=out, addend=addend)
    assert res_fused is out
    assert len(sg_calls) == 2
    assert sg_calls[-1][0][-1] == 0
    assert sg_calls[-1][1] == {"addend_address": 0x10030000}

    # Unaligned addend rejects explicitly.
    bad_align = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030002)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepared.reduce_scatter(inp, out=out, addend=bad_align)

    # Mismatched shape/dtype/device/contiguity raises ValueError.
    for bad in (
        _FakeCudaTensor((64, 512), torch.bfloat16, 0x10030000),
        _FakeCudaTensor((64, 1024), torch.float16, 0x10030000),
        _FakeCudaTensor(
            (64, 1024), torch.bfloat16, 0x10030000, device=torch.device("cuda", 1)
        ),
        _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030000, contiguous=False),
    ):
        with pytest.raises(ValueError, match="addend must be"):
            prepared.reduce_scatter(inp, out=out, addend=bad)

    # Addend is rejected on gather_shards.
    with pytest.raises(ValueError, match="only for reduce_scatter"):
        rt._run_prepared_sharded(
            "gather_shards",
            out,
            (64, 1024),
            inp.numel() * inp.element_size(),
            prepared=prepared,
            out=inp,
            addend=out,
            stream=None,
        )


def _make_closed_ring_runtime(
    *,
    pipe_bytes: int = 16 << 20,
    pipe_threshold: int | None = None,
    ring_rsag_allreduce: bool = True,
) -> RoceOneshotAllReduce:
    from b12x.comm.roce.roce_oneshot import (
        DEFAULT_RING_AG_MIN_BYTES,
        DEFAULT_RING_CHUNK_BYTES,
        DEFAULT_RING_RS_MIN_BYTES,
        PACK_BYTES,
        default_pipe_threshold,
    )

    rt = _make_runtime(
        pipe_bytes=pipe_bytes,
        pipe_threshold=(
            default_pipe_threshold(4, ring=True)
            if pipe_threshold is None
            else pipe_threshold
        ),
    )
    rt._pipe_threshold_explicit = pipe_threshold is not None
    rt.max_size = 2 << 20
    rt._slot_bytes = 2 << 20
    rt.ring = True
    rt.ring_open = False
    rt.ring_rs_ag = True
    rt.ring_rsag_allreduce = ring_rsag_allreduce
    rt.lanes = 4
    rt._ring_rs_min_bytes = DEFAULT_RING_RS_MIN_BYTES
    rt._ring_ag_min_bytes = DEFAULT_RING_AG_MIN_BYTES
    rt._ring_chunk_packs = DEFAULT_RING_CHUNK_BYTES // PACK_BYTES
    rt._layout.max_chunks = 64
    rt._counter_addresses = lambda grid_blocks: (0x71000000, 0x72000000)
    rt._ring2_stage2_counter_address = lambda grid_blocks: 0x73000000
    rt._ring2_step1_ready_address = 0x74000000
    rt._ring2_step2_ready_address = 0x75000000
    return rt


def test_roce_closed_ring_dispatch_through_launch_pipelined(fake_cuda_ctx):
    rt = _make_closed_ring_runtime()
    ring_ag_calls = []
    ring_rs_calls = []
    ring_rsag_calls = []
    sg_calls = []
    twoshot_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={torch.bfloat16: lambda *a, **kw: None},
        gather_launcher=lambda *a, **kw: None,
        twoshot_launchers={
            torch.bfloat16: lambda *a, **kw: twoshot_calls.append((a, kw))
        },
        scatter_gather_launchers={
            ("gather_shards", torch.bfloat16): lambda *a, **kw: sg_calls.append(
                ("ag", a, kw)
            ),
            ("reduce_scatter", torch.bfloat16): lambda *a, **kw: sg_calls.append(
                ("rs", a, kw)
            ),
        },
        ring_sg_launchers={
            ("ring_ag", torch.bfloat16): lambda *a, **kw: ring_ag_calls.append((a, kw)),
            ("ring_rs", torch.bfloat16): lambda *a, **kw: ring_rs_calls.append((a, kw)),
            ("ring_rsag", torch.bfloat16): lambda *a, **kw: ring_rsag_calls.append(
                (a, kw)
            ),
        },
    )

    # 1. 2D column-sharded gather_shards executes _launch_pipelined -> ring_ag with col_row_packs.
    shard_2d = _FakeCudaTensor(
        (64, 512), torch.bfloat16, 0x10010000
    )  # 64 KiB -> 256 KiB
    out_2d = _FakeCudaTensor((64, 2048), torch.bfloat16, 0x10050000)
    res_ag = rt._run_prepared_gather_shards(
        shard_2d, prepared=prepared, out=out_2d, col_row_bytes=512
    )
    assert res_ag is out_2d
    assert len(ring_ag_calls) == 1
    assert len(sg_calls) == 0
    ag_args, ag_kwargs = ring_ag_calls[-1]
    assert len(ag_args) == 17  # 16 base args + positional col_row_packs
    assert ag_args[0] == 0x10010000
    assert ag_args[1] == 0x10050000
    assert ag_args[16] == 32  # 512 // 16
    assert ag_kwargs == {}

    # 2. Closed-ring reduce_scatter >= 4 MiB forwards addend_address through _launch_pipelined.
    rs_in = _FakeCudaTensor((512, 4096), torch.bfloat16, 0x10100000)  # 4 MiB
    rs_add = _FakeCudaTensor((512, 4096), torch.bfloat16, 0x10500000)
    rs_out = _FakeCudaTensor((128, 4096), torch.bfloat16, 0x10900000)
    res_rs = prepared.reduce_scatter(rs_in, out=rs_out, addend=rs_add)
    assert res_rs is rs_out
    assert len(ring_rs_calls) == 1
    rs_args, rs_kwargs = ring_rs_calls[-1]
    assert len(rs_args) == 17
    assert rs_args[0] == 0x10100000
    assert rs_args[1] == 0x10900000
    assert rs_args[16] == 0  # col_row_packs == 0
    assert rs_kwargs == {"addend_address": 0x10500000}

    # Unaligned addend is rejected by _launch_pipelined on closed-ring reduce_scatter.
    rs_bad_add = _FakeCudaTensor((512, 4096), torch.bfloat16, 0x10500002)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepared.reduce_scatter(rs_in, out=rs_out, addend=rs_bad_add)

    # 3. Closed-ring ring_rsag all-reduce >= 4 MiB forwards addend_address with default col_row_packs=0.
    ar_in = _FakeCudaTensor((1024, 4096), torch.bfloat16, 0x11000000)  # 8 MiB
    ar_add = _FakeCudaTensor((1024, 4096), torch.bfloat16, 0x11800000)
    ar_out = _FakeCudaTensor((1024, 4096), torch.bfloat16, 0x12000000)
    res_ar = prepared.all_reduce(ar_in, out=ar_out, addend=ar_add)
    assert res_ar is ar_out
    assert len(ring_rsag_calls) == 1
    assert len(twoshot_calls) == 0
    ar_args, ar_kwargs = ring_rsag_calls[-1]
    assert len(ar_args) == 16  # 16 base args -> wrapper defaults col_row_packs=0
    assert ar_args[0] == 0x11000000
    assert ar_args[1] == 0x12000000
    assert ar_kwargs == {"addend_address": 0x11800000}

    # Unaligned addend is rejected by _launch_pipelined on closed-ring ring_rsag.
    ar_bad_add = _FakeCudaTensor((1024, 4096), torch.bfloat16, 0x11800002)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepared.all_reduce(ar_in, out=ar_out, addend=ar_bad_add)


def test_roce_closed_ring_pipe_threshold_dtype_and_override(fake_cuda_ctx):
    rt = _make_closed_ring_runtime(ring_rsag_allreduce=False)
    events = []

    def make_prepared(*, with_ring2: bool = True):
        return _PreparedRoce(
            runtime=rt,
            reduce_launchers={
                dt: (lambda *a, _dt=dt, **kw: events.append(("oneshot", _dt)))
                for dt in (torch.bfloat16, torch.float16, torch.float32)
            },
            gather_launcher=lambda *a, **kw: None,
            twoshot_launchers={
                dt: (lambda *a, _dt=dt, **kw: events.append(("twoshot", _dt)))
                for dt in (torch.bfloat16, torch.float16, torch.float32)
            },
            ring2_launchers=(
                {
                    torch.bfloat16: lambda *a, **kw: events.append(
                        ("ring2", torch.bfloat16)
                    )
                }
                if with_ring2
                else {}
            ),
        )

    prepared = make_prepared(with_ring2=True)

    # Aligned bfloat16 in [256 KiB, 768 KiB) takes 1-hop ring2; >= 768 KiB takes twoshot.
    bf16_512k = _FakeCudaTensor((64, 4096), torch.bfloat16, 0x10010000)  # 512 KiB
    bf16_512k_out = _FakeCudaTensor((64, 4096), torch.bfloat16, 0x10090000)
    prepared.all_reduce(bf16_512k, out=bf16_512k_out)
    assert events[-1] == ("ring2", torch.bfloat16)

    bf16_640k = _FakeCudaTensor((64, 5120), torch.bfloat16, 0x10110000)  # 640 KiB
    bf16_640k_out = _FakeCudaTensor((64, 5120), torch.bfloat16, 0x101B0000)
    prepared.all_reduce(bf16_640k, out=bf16_640k_out)
    assert events[-1] == ("ring2", torch.bfloat16)

    bf16_768k = _FakeCudaTensor((96, 4096), torch.bfloat16, 0x10250000)  # 768 KiB
    bf16_768k_out = _FakeCudaTensor((96, 4096), torch.bfloat16, 0x10310000)
    prepared.all_reduce(bf16_768k, out=bf16_768k_out)
    assert events[-1] == ("twoshot", torch.bfloat16)

    # Non-ring2 dtypes (float16, float32) in [256 KiB, 768 KiB) still take twoshot (not 2-hop oneshot).
    fp16_256k = _FakeCudaTensor((32, 4096), torch.float16, 0x10300000)  # 256 KiB
    fp16_256k_out = _FakeCudaTensor((32, 4096), torch.float16, 0x10340000)
    prepared.all_reduce(fp16_256k, out=fp16_256k_out)
    assert events[-1] == ("twoshot", torch.float16)

    fp16_512k = _FakeCudaTensor((64, 4096), torch.float16, 0x10380000)  # 512 KiB
    fp16_512k_out = _FakeCudaTensor((64, 4096), torch.float16, 0x10400000)
    prepared.all_reduce(fp16_512k, out=fp16_512k_out)
    assert events[-1] == ("twoshot", torch.float16)

    fp32_512k = _FakeCudaTensor((32, 4096), torch.float32, 0x10480000)  # 512 KiB
    fp32_512k_out = _FakeCudaTensor((32, 4096), torch.float32, 0x10500000)
    prepared.all_reduce(fp32_512k, out=fp32_512k_out)
    assert events[-1] == ("twoshot", torch.float32)

    # Odd-pack bfloat16 (nbytes % 32 == 16) in [256 KiB, 768 KiB) cannot use ring2 -> twoshot.
    bf16_odd = _FakeCudaTensor(((256 << 10) // 2 + 8,), torch.bfloat16, 0x10580000)
    bf16_odd_out = _FakeCudaTensor(((256 << 10) // 2 + 8,), torch.bfloat16, 0x105D0000)
    prepared.all_reduce(bf16_odd, out=bf16_odd_out)
    assert events[-1] == ("twoshot", torch.bfloat16)

    # Plan lacking a ring2 launcher in [256 KiB, 768 KiB) also switches to twoshot at 256 KiB.
    prepared_no_ring2 = make_prepared(with_ring2=False)
    prepared_no_ring2.all_reduce(bf16_512k, out=bf16_512k_out)
    assert events[-1] == ("twoshot", torch.bfloat16)

    # Test mutation overrides (rt.pipe_threshold = 1 / 1 << 62) take effect for all dtypes.
    rt.pipe_threshold = 1
    prepared.all_reduce(bf16_512k, out=bf16_512k_out)
    assert events[-1] == ("twoshot", torch.bfloat16)

    rt.pipe_threshold = 1 << 62
    prepared.all_reduce(bf16_512k, out=bf16_512k_out)
    assert events[-1] == ("ring2", torch.bfloat16)
    prepared.all_reduce(fp16_512k, out=fp16_512k_out)
    assert events[-1] == ("oneshot", torch.float16)

    # Explicit user pipe_threshold=768 KiB honors 768 KiB across all dtypes.
    rt_explicit = _make_closed_ring_runtime(
        pipe_threshold=768 << 10, ring_rsag_allreduce=False
    )
    prepared_explicit = _PreparedRoce(
        runtime=rt_explicit,
        reduce_launchers={
            torch.float16: lambda *a, **kw: events.append(("oneshot", torch.float16))
        },
        gather_launcher=lambda *a, **kw: None,
        twoshot_launchers={
            torch.float16: lambda *a, **kw: events.append(("twoshot", torch.float16))
        },
    )
    prepared_explicit.all_reduce(fp16_512k, out=fp16_512k_out)
    assert events[-1] == ("oneshot", torch.float16)


def test_roce_setup_config_rejects_mismatched_ring_chunk_packs_and_asymmetric_keys():
    from b12x.comm.roce.roce_oneshot import _diff_setup_configs

    # On a 4-rank closed ring, explicit pipe_threshold=768 KiB yields a different
    # pipe_threshold_non_ring2 (768 KiB) than implicit default (256 KiB).
    rt_default = _make_closed_ring_runtime(pipe_threshold=None)
    rt_explicit = _make_closed_ring_runtime(pipe_threshold=768 << 10)
    assert rt_default._pipe_threshold_for(ring2_eligible=False) == 256 << 10
    assert rt_explicit._pipe_threshold_for(ring2_eligible=False) == 768 << 10

    # On non-ring topologies, explicit default and implicit default agree on pipe_threshold_non_ring2.
    rt_nonring_default = _make_runtime(pipe_threshold=256 << 10)
    rt_nonring_default._pipe_threshold_explicit = False
    rt_nonring_explicit = _make_runtime(pipe_threshold=256 << 10)
    rt_nonring_explicit._pipe_threshold_explicit = True
    assert (
        rt_nonring_default._pipe_threshold_for(ring2_eligible=False)
        == rt_nonring_explicit._pipe_threshold_for(ring2_eligible=False)
        == 256 << 10
    )

    base = {
        "pipe_threshold": 768 << 10,
        "pipe_threshold_non_ring2": 256 << 10,
        "ring_chunk_packs": 8192,
    }
    assert _diff_setup_configs(base, dict(base)) == {}

    # Differing ring_chunk_packs or pipe_threshold_non_ring2 is detected.
    diff_chunk = _diff_setup_configs(base, {**base, "ring_chunk_packs": 16384})
    assert diff_chunk == {"ring_chunk_packs": (8192, 16384)}
    diff_non_ring2 = _diff_setup_configs(
        base, {**base, "pipe_threshold_non_ring2": 768 << 10}
    )
    assert diff_non_ring2 == {"pipe_threshold_non_ring2": (256 << 10, 768 << 10)}

    # Missing key on rank 0 (legacy rank 0 vs newer peer) is detected symmetrically.
    legacy = {"pipe_threshold": 768 << 10}
    diff_r0_legacy = _diff_setup_configs(legacy, base)
    assert diff_r0_legacy == {
        "pipe_threshold_non_ring2": (None, 256 << 10),
        "ring_chunk_packs": (None, 8192),
    }
    # Missing key on peer (newer rank 0 vs legacy peer) is also detected.
    diff_peer_legacy = _diff_setup_configs(base, legacy)
    assert diff_peer_legacy == {
        "pipe_threshold_non_ring2": (256 << 10, None),
        "ring_chunk_packs": (8192, None),
    }
