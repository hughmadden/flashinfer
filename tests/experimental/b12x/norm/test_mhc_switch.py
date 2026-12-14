"""DS4.1 TP4: change admitted graphs on one Lamport channel, not the channel.

Synthetic fused operations, not a model, MoE selection or a latency test. Live
opt-in and terminal failure handling are shared with the serial SM120 probes.
"""

import hashlib
from types import SimpleNamespace
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Int64, Uint32

from b12x._lib.intrinsics.memory import st_global_v4_u32
from b12x.comm.pcie._cute_intrinsics import _globaltimer, ld_relaxed_sys_global_v4_u32
from b12x.norm.mhc import _split_lagged as mhc
from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import (
    _checked_epochs,
    _lamport_epochs,
    _snapshot_epochs,
)
from . import test_mhc_allreduce_post_y_norm as probe


class _Shape(NamedTuple):
    tokens: int
    addend: bool
    quant: bool


# K7 uses B*7 draft rows even for a narrow packed target. B32 then B1,
# followed by width-one decode. FFN here is the dynamic M>128 BF16 path;
# carried attention uses paired QKV (A16 through M28, MXFP8 above it).
_SHAPES = (
    _Shape(224, False, False),
    _Shape(128, True, True),
    _Shape(7, True, False),
    _Shape(2, True, False),
    _Shape(1, True, False),
)
_TRACE = _SHAPES * 3  # odd period: each graph visits both banks and reuses one


@cute.kernel
def _observe(dst: Int64, bank0: Int64, bank1: Int64, stride: Int64):
    # Rank 0 owns row 0, warp 0 for RSAG and receives all packs for oneshot.
    # Hold its consumer back until each unconsumed *real* peer store arrives.
    # Read BOTH banks without assuming a bias. Never write a channel byte.
    tid, _, _ = cute.arch.thread_idx()
    if tid < 3:
        offset = (Int64(tid) + Int64(1)) * stride
        end = _globaltimer() + Int64(2_000_000_000)
        waiting = cutlass.Boolean(True)
        while waiting:
            a = ld_relaxed_sys_global_v4_u32(bank0 + offset)
            b = ld_relaxed_sys_global_v4_u32(bank1 + offset)
            incomplete = cutlass.Boolean(False)
            for i in cutlass.range_constexpr(4):
                word = a[i] | b[i]
                incomplete = (
                    incomplete
                    | ((word & Uint32(65535)) == Uint32(0))
                    | ((word >> Uint32(16)) == Uint32(0))
                )
            waiting = incomplete & (_globaltimer() < end)
            if not waiting:
                record = dst + Int64(tid) * Int64(16)
                st_global_v4_u32(record, a[0], a[1], a[2], a[3])
                st_global_v4_u32(record + Int64(48), b[0], b[1], b[2], b[3])


@cute.jit
def _sample(
    dst: Int64, bank0: Int64, bank1: Int64, stride: Int64, stream: cuda.CUstream
):
    _observe(dst, bank0, bank1, stride).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )


def _sampler(channel, snapshots):
    state = channel._ext._state(channel._ptr)
    region = 16 * state.plain_payload_ready_region_packs
    # _check_cleared_slots has checked both local ranges before this point.
    assert channel.rank == 0 and state.eager_ptrs == channel._eager_ptrs
    assert snapshots.shape == (len(_TRACE), 2, 3, 8) and snapshots.is_contiguous()
    assert snapshots.dtype == torch.int16 and snapshots.device == channel.device
    args = (
        *(Int64(table[0] + region) for table in channel._eager_ptrs),
        Int64(state.eager_buffer_bytes),
        probe.current_cuda_stream(),
    )
    destinations = [Int64(row.data_ptr()) for row in snapshots]
    observe = cute.compile(_sample, destinations[0], *args)
    return lambda step: observe(destinations[step], *args)


def _peer_packs(xs, adds):
    # Physical wire format, independent of the kernel's sentinel encoder.
    rows = torch.stack([x[0, :8] for x in xs[1:]])
    if adds is not None:
        rows.add_(torch.stack([a[0, :8] for a in adds[1:]]))
    bits = rows.view(torch.int16)
    return bits.masked_fill_(bits == 0, -32768)


def _check_bank(step, bias, observed, packs):
    slot = (bias + step) % 2
    assert torch.equal(observed[slot], packs), f"missing or stale bank {slot} at {step}"
    assert not observed[1 - slot].any(), f"both banks active at {step}"


class _Record(NamedTuple):
    inputs: tuple
    saved: tuple
    expected: tuple
    packs: torch.Tensor


def _record(step, shape, channel, post_y):
    rank = channel.rank
    (_, xs, adds, _), local = probe._interleaved_payloads(
        step, shape.tokens, 5120, channel.device
    )
    data = xs, adds if shape.addend else None, *local
    inputs, saved = probe._positive_buffers(rank, data, shape.quant)
    expected = probe._stage_positive(rank, data, inputs, saved, post_y)
    return _Record(inputs, saved, expected, _peer_packs(*data[:2]))


def _allocations(device):
    return torch.cuda.memory_stats(device)["allocation.all.allocated"]


def _burst(channel, stream, graphs, live, records, sample, epochs, checkpoint):
    # Calibrate the cumulative count, not net bytes in use. No reference work,
    # allocations, host reads of GPU data or rank rendezvous between replays.
    device = channel.device
    before = _allocations(device)
    calibration = torch.empty_like(records[0].inputs[0])
    assert _allocations(device) > before, "inactive allocation counter"
    del calibration
    stream.synchronize()
    checkpoint(("switch captured", len(records)))
    start = _allocations(device)
    assert start > 0, "missing CUDA allocation accounting"
    counts = []
    for step, (shape, record) in enumerate(zip(_TRACE, records, strict=True)):
        inputs, outputs = live[shape]
        for dst, src in zip(inputs, record.inputs, strict=True):
            if dst is not None:
                dst.copy_(src)
        probe._poison(outputs)
        if channel.rank == 0:
            torch.cuda._sleep(1_000_000)
            sample(step)
        graphs[shape].replay()
        _snapshot_epochs(channel, stream, epochs[step].data_ptr())
        for dst, src in zip(record.saved, outputs, strict=True):
            dst.copy_(src)
        counts.append(_allocations(device))
    stream.synchronize()
    counts.append(_allocations(device))
    assert counts == [start] * (len(_TRACE) + 1), (start, counts)
    checkpoint("switch drained")


def _check_trace(bias, records, epochs, banks):
    digest = hashlib.sha256()
    previous = (0, 0, 0)
    trace = zip(_TRACE, records, epochs.tolist(), strict=True)
    for step, (shape, record, words) in enumerate(trace):
        previous = _checked_epochs(words, previous)
        if banks is not None:
            _check_bank(step, bias, banks[step], record.packs)
        probe._check_positive_outputs(step, record.saved, record.expected, shape.quant)
        # post[0] = 1 and zero residual in four marked lanes of every pack.
        tag = (2 * step + 66 if shape.addend else step + 1) / 64
        lanes = record.saved[0][:, 0].unflatten(-1, (-1, 8))[..., :4]
        assert torch.all(lanes == tag), step
        for t in record.saved:
            digest.update(t.view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _load(channel, warm, capture):
    rank, world = probe._probe_members(channel, channel.device)
    assert world == 4 and warm.cuda_stream != capture.cuda_stream
    runners, references = {}, {}
    for shape in _SHAPES:
        tokens, addend, quant = shape
        cs = mhc.cluster_allreduce_cluster_size(tokens)
        mode = mhc.cluster_allreduce_transport(tokens, world)
        for stream in (warm, capture):
            assert mhc.supports_cluster_allreduce_post_y_norm(
                channel.device, tokens, 5120, torch.bfloat16, world, cs, stream=stream
            )
        runners[shape] = probe._probe_runners(
            rank, 5120, world, cs, has_addend=addend, emit_mxfp8=quant, transport=mode
        )
        post_y = mhc.compile_cluster_post_y_norm(
            rank, 5120, False, 1e-20, torch.bfloat16, cluster_size=cs, emit_mxfp8=quant
        )
        probe.load_programs(post_y)
        references[shape] = post_y
    return runners, references


def _admit(channel, runners, stream):
    with torch.cuda.stream(stream):
        assert torch.cuda.current_stream(channel.device) == stream
        return {
            shape: mhc.prepare_cluster_allreduce_post_y_norm(
                channel, variants, tokens=shape.tokens
            )
            for shape, variants in runners.items()
        }


class _Switch(NamedTuple):
    bias: int
    kind = "switch"
    world_size = 4

    def run(self, pool, channel, stream, checkpoint):
        device, bias = channel.device, self.bias
        with probe._agree_probe("switch", "load") as sequence:
            assert bias in (0, 1) and pool.single_channel
            warm = torch.cuda.Stream(device=device)
            assert pool.for_stream(warm) is pool.for_stream(stream) is channel
            state = channel._ext._state(channel._ptr)
            assert not state.device_slot_selection and state.eager_slot == 0
            runners, refs = _load(channel, warm, stream)
            sequence.extend((bias, _TRACE))
        # Nothing can launch until the complete catalog on BOTH streams passes.
        eager = _admit(channel, runners, warm)
        capture = _admit(channel, runners, stream)
        checkpoint("switch admitted")
        if bias:
            shape = _SHAPES[-1]
            with torch.cuda.stream(warm):
                priming = _record(len(_TRACE), shape, channel, refs[shape])
                warm.synchronize()
                checkpoint("switch prime")
                probe._launch_positive(eager[shape], (priming.inputs, priming.saved))
                warm.synchronize()
                probe._check_positive_outputs(
                    "prime", priming.saved, priming.expected, shape.quant
                )
            checkpoint("switch prime drained")
        assert not state.device_slot_selection and state.eager_slot == bias
        records = [
            _record(i, shape, channel, refs[shape]) for i, shape in enumerate(_TRACE)
        ]
        graphs, live = {}, {}
        for shape, record in zip(_SHAPES, records[: len(_SHAPES)], strict=True):
            live[shape] = (
                tuple(
                    torch.empty_like(t) if t is not None else None
                    for t in record.inputs
                ),
                tuple(torch.empty_like(t) for t in record.saved),
            )
            graphs[shape] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[shape], stream=stream):
                probe._launch_positive(capture[shape], live[shape])
            assert state.device_slot_selection and state.slot_bias == bias
        assert _lamport_epochs(channel, stream) == (0, 0, 0)
        probe._check_cleared_slots(channel, stream)
        epochs = torch.full((len(_TRACE), 6), -1, dtype=torch.int32, device=device)
        sample = banks = None
        if channel.rank == 0:
            banks = torch.full(
                (len(_TRACE), 2, 3, 8), -1, dtype=torch.int16, device=device
            )
            sample = _sampler(channel, banks)
            torch.cuda._sleep(1)
        _burst(channel, stream, graphs, live, records, sample, epochs, checkpoint)
        digest = _check_trace(bias, records, epochs, banks)
        assert _lamport_epochs(channel, stream) == (0, 0, len(_TRACE))
        probe._check_cleared_slots(channel, stream)
        checkpoint(("switch checked", bias, len(_TRACE), digest))
        for graph in graphs.values():
            graph.reset()


@pytest.mark.node_exclusive
@probe._live_positive
@pytest.mark.parametrize("bias", [0, 1])
def test_tp4_mhc_switch(bias):
    probe._run_required_probe(5120, max(s.tokens for s in _SHAPES), case=_Switch(bias))


@pytest.mark.parametrize("bias", [0, 1])
def test_switch_witnesses(bias):
    """CPU-only: perfect epochs and outputs must not hide a wrong bank."""
    records = []
    banks = torch.zeros((len(_TRACE), 2, 3, 8), dtype=torch.int16)
    epochs = torch.zeros((len(_TRACE), 6), dtype=torch.int32)
    for i, shape in enumerate(_TRACE):
        (_, xs, adds, _), _ = probe._interleaved_payloads(i, 1, 256, "cpu")
        adds = adds if shape.addend else None
        y = probe._canonical_bf16_sum(xs, adds)
        expected = (y[:, None], y)
        if shape.quant:
            expected += (y.byte(), probe._probe_scale_bytes(y))
        packs = _peer_packs(xs, adds)
        assert (packs != 0).all()
        assert (packs[:, 4] == -32768).all()
        saved = tuple(t.clone() for t in expected)
        records.append(_Record((), saved, expected, packs))
        banks[i, (i + bias) % 2] = packs
        epochs[i, 4] = i + 1
    _check_trace(bias, records, epochs, banks)
    with pytest.raises(AssertionError, match="missing or stale"):
        _check_trace(bias, records, epochs, banks.flip(1))
    with pytest.raises(AssertionError, match="both banks"):
        _check_trace(bias, records, epochs, banks | banks.flip(1))
    banks[2, bias, 1] = banks[0, bias, 1]
    with pytest.raises(AssertionError, match="missing or stale"):
        _check_trace(bias, records, epochs, banks)
    epochs[0, 4] = 0
    with pytest.raises(AssertionError):
        _check_trace(bias, records, epochs, None)
    epochs[0, 4] = 1
    records[1].saved[-1][0, 0] ^= 1
    with pytest.raises(AssertionError, match="scales mismatch"):
        _check_trace(bias, records, epochs, None)
    records[1].saved[-1][0, 0] ^= 1
    records[0].saved[0].zero_()
    with pytest.raises(AssertionError, match="0"):
        _check_trace(bias, records, epochs, None)


@pytest.mark.parametrize("fault", [None, "dead", "first", "last"])
def test_switch_counts_first_replay(monkeypatch, fault):
    """Host sequencing only. Simulate a transient allocation, not a launch."""
    count = 7
    calls, reads = [], []

    def counter(device):
        nonlocal count
        if len(reads) == 1 and fault != "dead":
            count += 1  # calibration
        reads.append(len(calls))
        return {"allocation.all.allocated": count}

    def replay(shape):
        nonlocal count
        calls.append(shape)
        if (fault, len(calls)) in (("first", 1), ("last", len(_TRACE))):
            count += 1

    monkeypatch.setattr(torch.cuda, "memory_stats", counter)
    monkeypatch.setattr(f"{__name__}._snapshot_epochs", lambda *args: None)
    graphs = {s: SimpleNamespace(replay=lambda s=s: replay(s)) for s in _SHAPES}
    inputs = (torch.zeros(1),)
    live = dict.fromkeys(_SHAPES, (inputs, ()))
    records = [SimpleNamespace(inputs=inputs, saved=())] * len(_TRACE)
    channel = SimpleNamespace(rank=1, device="cpu")
    stream = SimpleNamespace(synchronize=lambda: None)
    args = channel, stream, graphs, live, records, None, torch.zeros(len(_TRACE)), str
    if fault:
        with pytest.raises(AssertionError):
            _burst(*args)
    else:
        _burst(*args)
    assert tuple(calls) == (() if fault == "dead" else _TRACE)
    if fault != "dead":
        assert reads == [0, 0, *range(len(_TRACE) + 1), len(_TRACE)]
