"""T087 / DSF-B087: PCIe DMA completion waits must be replay-safe.

K2 review rejected the host-side deferred-done-flag port: Python booleans in
``pcie_dma.py`` decided whether a device wait was emitted, so CUDA graph capture
froze a call-order-dependent branch and sequential eager-replay captures left
one graph without its wait while another waited for a signal that never came.
The unsafe host-state variant is removed; this CPU contract test locks in
immediate, unconditional ring/4x4 completion barriers (the pre-deferral
protocol), verifies no deferred-wait plumbing or host pending state remains,
and checks the eager-replay capture path is not coupled to host state.

GPU multi-rank graph-replay stress (0 mismatches, no deadlock, scratch reuse)
is still required before claiming a replay-safe deferred-wait optimisation.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace


def _function_source(text: str, name: str) -> str | None:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.unparse(node)
    return None


def _class_source(text: str, name: str) -> str | None:
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return ast.unparse(node)
    return None


class _RecordingStream:
    def __init__(self, name: str, calls: list[tuple[str, tuple]]) -> None:
        self._name = name
        self._calls = calls

    def wait_stream(self, other) -> None:
        self._calls.append(("wait_stream", (self._name, other._name)))

    def wait_event(self, event) -> None:
        self._calls.append(("wait_event", (self._name, event)))


class _RecordingKernels:
    def __init__(self, calls: list[tuple[str, tuple]]) -> None:
        self._calls = calls

    def __getattr__(self, name: str):
        if not name.startswith("dma_"):
            raise AttributeError(name)

        def _record(*args):
            self._calls.append((name, args))

        return _record


def _recording_channel(calls: list[tuple[str, tuple]], *, rank: int = 3, world_size: int = 8):
    from b12x.comm.pcie.pcie_dma import PCIeDmaAllReduce

    channel = object.__new__(PCIeDmaAllReduce)
    channel.rank = rank
    channel.world_size = world_size
    channel._kernels = _RecordingKernels(calls)
    channel._copy_stream = _RecordingStream("copy", calls)
    channel._flag_stream = _RecordingStream("flag", calls)
    channel._flags_base = [0x100000 * (i + 1) for i in range(world_size)]
    channel._send_counters_base = 0x800000
    channel._wait_counters_base = 0x900000
    channel._wait_done_base = 0xA00000
    channel._ring_prev = (rank - 1) % world_size
    channel._intra_prv = 0
    channel._cross_prv = 4
    channel._const_one = SimpleNamespace(data_ptr=lambda: 0xBEEF)
    return channel


def test_t087_immediate_ring_completion_barrier_is_replay_safe():
    from b12x.comm.pcie import pcie_dma
    from b12x.comm.pcie.pcie_dma import FLAG_SLOTS

    calls: list[tuple[str, tuple]] = []
    channel = _recording_channel(calls)
    main = _RecordingStream("main", calls)

    # Repeated replay parity: each invocation emits set+wait unconditionally,
    # with no host-side pending flag toggling or frozen capture decision.
    sequences = []
    for _ in range(2):
        calls.clear()
        channel._finish_done_barrier(main, use_memop=False)
        sequences.append(list(calls))

    assert sequences[0] == sequences[1], (
        "ring completion barrier changed across repeated replays: "
        f"{sequences[0]} != {sequences[1]}"
    )
    ops = [name for name, _ in sequences[0]]
    assert ops == [
        "wait_stream",
        "wait_stream",
        "dma_set_flag",
        "dma_wait_flag",
    ], f"ring end barrier must emit immediate set+wait, got {ops}"
    done = FLAG_SLOTS - 2
    set_args = sequences[0][2][1]
    wait_args = sequences[0][3][1]
    assert set_args == (
        channel._flag_ptr(channel._ring_prev, done),
        channel._send_counter_ptr(done),
    )
    assert wait_args == (
        channel._flag_ptr(channel.rank, done),
        channel._wait_counter_ptr(done),
    )
    assert not hasattr(channel, "_ring_done_pending")
    assert not hasattr(pcie_dma.PCIeDmaAllReduce, "_begin_done_barrier")


def test_t087_immediate_4x4_completion_barrier_is_replay_safe():
    from b12x.comm.pcie import pcie_dma

    calls: list[tuple[str, tuple]] = []
    channel = _recording_channel(calls, rank=5, world_size=16)
    main = _RecordingStream("main", calls)

    sequences = []
    for _ in range(2):
        calls.clear()
        channel._finish_4x4_handshake(main)
        sequences.append(list(calls))

    assert sequences[0] == sequences[1], (
        "4x4 completion barrier changed across repeated replays: "
        f"{sequences[0]} != {sequences[1]}"
    )
    ops = [name for name, _ in sequences[0]]
    assert ops == [
        "wait_stream",
        "wait_stream",
        "dma_set_flag",
        "dma_set_flag",
        "dma_wait_flag",
        "dma_wait_flag",
    ], f"4x4 end handshake must emit immediate set+wait pairs, got {ops}"
    assert not hasattr(channel, "_four_by_four_done_pending")
    assert not hasattr(pcie_dma.PCIeDmaAllReduce, "_begin_4x4_handshake")


def test_t087_no_host_pending_state_or_deferred_wait_plumbing():
    from b12x.comm.pcie import _dma_kernels, pcie_dma

    failures: list[str] = []
    dk_src = Path(_dma_kernels.__file__).read_text(encoding="utf-8")
    dma_src = Path(pcie_dma.__file__).read_text(encoding="utf-8")

    for needle in (
        "_ring_done_pending",
        "_four_by_four_done_pending",
        "_begin_done_barrier",
        "_begin_4x4_handshake",
        "dma_wait_prev_flag",
        "wait_prev_flag",
    ):
        if needle in dma_src:
            failures.append(f"pcie_dma.py still contains unsafe deferred-wait state {needle!r}")

    for needle in (
        "_wait_prev_flag_sys",
        "dma_wait_prev_flag",
        "wait_prev_flag",
        "wait_prev",
    ):
        if needle in dk_src:
            failures.append(f"_dma_kernels.py still exports deferred-wait plumbing {needle!r}")

    # DmaLaunchers must not retain a wait_prev_flag launch slot.
    params = list(inspect.signature(_dma_kernels.DmaLaunchers).parameters)
    if "wait_prev_flag" in params:
        failures.append(
            f"DmaLaunchers still carries wait_prev_flag: {params}"
        )
    spec_versions = None
    tree = ast.parse(dk_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_KERNEL_SPEC_VERSIONS":
                    if isinstance(node.value, ast.Dict):
                        spec_versions = {
                            k.value: v.value
                            for k, v in zip(node.value.keys, node.value.values)
                            if isinstance(k, ast.Constant)
                            and isinstance(v, ast.Constant)
                        }
    if not spec_versions or spec_versions.get("comm.pcie_dma.flag") != 4:
        failures.append(
            "comm.pcie_dma.flag spec version should be back at 4 after removing "
            f"wait_prev kernel launch mode, got {spec_versions}"
        )

    # Immediate barriers: set and wait live unconditionally in the same method.
    ring_src = _function_source(dma_src, "_ring_done_handshake") or ""
    if "dma_set_flag" not in ring_src or "dma_wait_flag" not in ring_src:
        failures.append("_ring_done_handshake lacks immediate set+wait barrier")
    fin_src = _function_source(dma_src, "_finish_done_barrier") or ""
    if "_ring_done_handshake" not in fin_src:
        failures.append("_finish_done_barrier does not call _ring_done_handshake")
    four_src = _function_source(dma_src, "_finish_4x4_handshake") or ""
    for call in ("dma_set_flag", "dma_wait_flag"):
        if call not in four_src:
            failures.append(f"_finish_4x4_handshake lacks immediate {call}")

    # Graph capture path: sequential eager-replay captures must not touch host
    # pending state; the replay-safe contract is that the captured collective
    # itself has no call-order branch.
    capture_src = _function_source(dma_src, "prepare_eager_replay") or ""
    if "CUDAGraph" not in capture_src or "_all_reduce_on_device" not in capture_src:
        failures.append("prepare_eager_replay capture path not found")
    for needle in ("pending", "_begin_done_barrier", "_begin_4x4_handshake"):
        if needle in capture_src:
            failures.append(
                f"prepare_eager_replay references host call-order state {needle!r}"
            )

    # fused_wait remains default-off while its ReduceScatter hang is unresolved.
    import os

    saved = os.environ.pop("B12X_PCIE_DMA_FUSED_WAIT", None)
    try:
        if pcie_dma._pcie_dma_fused_wait_enabled() is not False:
            failures.append("B12X_PCIE_DMA_FUSED_WAIT must remain default-off")
    finally:
        if saved is not None:
            os.environ["B12X_PCIE_DMA_FUSED_WAIT"] = saved

    assert not failures, "\n".join(failures)
