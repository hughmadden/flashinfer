"""CUDA tests for fused Lamport-sentinel ClusterMhcAllReducePostYNorm.

Live positive tests require B12X_RUN_PCIE_ONESHOT_TEST=1, serial pytest and
an exclusive SM120 cohort (TP4 for DS4.1). Only the ordinary AR reference
and the unadmitted negative use simulated peers. Every positive fused launch
uses the collectively installed runner on a real, supervised IPC channel.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import socket
from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
import torch.distributed as dist
from cutlass import BFloat16, Int32, Int64, Uint32

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    ProgramKey,
    load_programs,
    observe_programs,
    plan_compilations,
    planning,
    program_keys,
    record_program,
    tag_compiled,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.memory import ld_global_v4_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    add_bf16x2,
    st_relaxed_sys_global_v4_u32,
)
from b12x.comm.pcie._oneshot_cute import (
    _LAMPORT_GRAPH_ARRIVED_OFFSET,
    _LAMPORT_GRAPH_EPOCH_OFFSET,
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
    get_oneshot_launcher,
)
from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReducePool, _CuTeOneshotBackend
import b12x.norm.mhc._split_lagged as _split_lagged_mod
from b12x.norm.mhc._split_lagged import (
    CLUSTER_AR_MHC_MAX_TOKENS,
    CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS,
    _encode_bf16_sentinel_word,
    _safe_cluster_allreduce_size,
    cluster_allreduce_cluster_size,
    cluster_allreduce_transport,
    compile_cluster_allreduce_post_y_norm,
    compile_cluster_post_y_norm,
    split_lagged_cluster_size,
    supports_cluster_allreduce_post_y_norm,
)


pytestmark = pytest.mark.node_exclusive


def _sm120_required():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip("SM120+ required for ClusterMhcAllReducePostYNorm")


class _PeerSentinelPushKernel:
    """Publish one simulated peer shard to a target slot for the AR oracle."""

    def __init__(self, has_addend: bool):
        self.has_addend = bool(has_addend)

    @cute.jit
    def __call__(
        self,
        dst_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        size_packs: Int32,
        stream: cuda.CUstream,
    ):
        threads = 256
        blocks = (size_packs + Int32(threads - 1)) // Int32(threads)
        self.kernel(dst_ptr, x_ptr, addend_ptr, size_packs).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        addend_ptr: cute.Pointer,
        size_packs: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(256) + Int32(tidx)
        if idx < size_packs:
            off = Int64(idx) * Int64(16)
            words = ld_global_v4_u32(Int64(x_ptr.toint()) + off)
            if cutlass.const_expr(self.has_addend):
                extra = ld_global_v4_u32(Int64(addend_ptr.toint()) + off)
                e0 = _encode_bf16_sentinel_word(add_bf16x2(words[0], extra[0]))
                e1 = _encode_bf16_sentinel_word(add_bf16x2(words[1], extra[1]))
                e2 = _encode_bf16_sentinel_word(add_bf16x2(words[2], extra[2]))
                e3 = _encode_bf16_sentinel_word(add_bf16x2(words[3], extra[3]))
            else:
                e0 = _encode_bf16_sentinel_word(words[0])
                e1 = _encode_bf16_sentinel_word(words[1])
                e2 = _encode_bf16_sentinel_word(words[2])
                e3 = _encode_bf16_sentinel_word(words[3])
            st_relaxed_sys_global_v4_u32(Int64(dst_ptr.toint()) + off, e0, e1, e2, e3)


@program_cache
def _compile_peer_sentinel_push(ordinal: int, has_addend: bool):
    fake = (
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            _PeerSentinelPushKernel(has_addend),
            *fake,
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "test.mhc.peer_sentinel_push", 1, (bool(has_addend),)
            ),
        )

    def run(
        dst_addr: int, x: torch.Tensor, addend: torch.Tensor | None = None, stream=None
    ):
        size_packs = (x.numel() * x.element_size()) // 16
        add_t = addend if (has_addend and addend is not None) else x
        stream_int = stream.cuda_stream if hasattr(stream, "cuda_stream") else stream
        run_compiled(
            raw,
            (
                make_ptr(
                    Uint32, int(dst_addr), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, add_t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                Int32(size_packs),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    return run


class _SimulatedLamportRing:
    """Single-GPU multi-rank Lamport buffer harness matching PCIeOneshotAllReduce layout."""

    def __init__(
        self,
        *,
        world_size: int,
        shard_packs: int,
        region_packs: int,
        device: torch.device,
    ):
        self.world_size = int(world_size)
        self.shard_packs = int(shard_packs)
        self.region_packs = int(region_packs)
        self.device = device
        # Two ping-pong slots; each rank has [region_packs + world_size * shard_packs] x 16B.
        slot_packs_per_rank = self.region_packs + self.world_size * self.shard_packs
        self.slots = [
            [
                torch.zeros(slot_packs_per_rank * 4, dtype=torch.int32, device=device)
                for _ in range(self.world_size)
            ]
            for _ in range(2)
        ]
        # Pointer table: 2 * _MAX_RANKS uint64 entries (slot 0 then slot 1).
        peer_ptrs = [0] * (2 * _MAX_RANKS)
        for s in range(2):
            for r in range(self.world_size):
                peer_ptrs[s * _MAX_RANKS + r] = self.slots[s][r].data_ptr()
        self.peer_table = torch.tensor(peer_ptrs, dtype=torch.int64, device=device)

        # Signal buffers (256 KiB each, matching _CuTeOneshotBackend.meta_size()).
        signal_bytes = _CuTeOneshotBackend.meta_size()
        self.signals = [
            torch.zeros(signal_bytes, dtype=torch.uint8, device=device)
            for _ in range(self.world_size)
        ]
        sig_ptrs = [0] * _MAX_RANKS
        for r in range(self.world_size):
            sig_ptrs[r] = self.signals[r].data_ptr()
        self.signal_table = torch.tensor(sig_ptrs, dtype=torch.int64, device=device)

    @property
    def peer_table_address(self) -> int:
        return int(self.peer_table.data_ptr())

    @property
    def signal_table_address(self) -> int:
        return int(self.signal_table.data_ptr())

    def slot_table_address(self, slot: int) -> int:
        return int(self.peer_table.data_ptr()) + (slot & 1) * _MAX_RANKS * 8

    def shard_address(self, slot: int, dst_rank: int, src_rank: int) -> int:
        base = self.slots[slot & 1][dst_rank].data_ptr()
        return base + (self.region_packs + src_rank * self.shard_packs) * 16

    def reset_signals(self) -> None:
        for s in self.signals:
            s.zero_()

    def reset_slots(self) -> None:
        for slot_bufs in self.slots:
            for buf in slot_bufs:
                buf.zero_()

    def epoch_and_arrived(self, rank: int) -> tuple[int, int]:
        assert self.plain_epoch_and_arrived(rank) == (0, 0)
        words = self.signals[rank].view(torch.uint32)
        return (
            words[_LAMPORT_GRAPH_EPOCH_OFFSET // 4].item(),
            words[_LAMPORT_GRAPH_ARRIVED_OFFSET // 4].item(),
        )

    def plain_epoch_and_arrived(self, rank: int) -> tuple[int, int]:
        words = self.signals[rank].view(torch.uint32)
        return (
            words[_PLAIN_GRAPH_EPOCH_OFFSET // 4].item(),
            words[_PLAIN_GRAPH_ARRIVED_OFFSET // 4].item(),
        )

    def populate_remote_peers(
        self,
        *,
        slot: int,
        target_rank: int,
        peer_xs: list[torch.Tensor],
        peer_addends: list[torch.Tensor] | None = None,
        stream=None,
    ) -> None:
        push = _compile_peer_sentinel_push(
            int(self.device.index or 0), peer_addends is not None
        )
        for src in range(self.world_size):
            if src == target_rank:
                continue
            dst_addr = self.shard_address(slot, target_rank, src)
            add = None if peer_addends is None else peer_addends[src]
            push(dst_addr, peer_xs[src], add, stream=stream)


def _canonical_bf16_sum(
    peer_xs: list[torch.Tensor],
    peer_addends: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """BF16 local add, rank-order FP32 fold, BF16 round and final zero decode."""
    acc = None
    for r, x in enumerate(peer_xs):
        term = x if peer_addends is None else (x + peer_addends[r])
        acc = term.float() if acc is None else (acc + term.float())
    reduced = acc.to(torch.bfloat16)
    bits = reduced.view(torch.int16)
    bits.masked_fill_(bits == -32768, 0)  # Only 0x8000, never a tiny nonzero.
    return reduced


def _make_mhc_tensors(
    tokens: int,
    hidden: int,
    world_size: int,
    norm_dtype: torch.dtype,
    device: torch.device,
    seed: int,
):
    torch.manual_seed(seed)
    peer_xs = [
        (
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        for _ in range(world_size)
    ]
    peer_addends = [
        (
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        for _ in range(world_size)
    ]
    residual = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device).contiguous()
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    incoming = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    norm_weight = (
        torch.randn(hidden, dtype=norm_dtype, device=device) * 0.2 + 1.0
    ).contiguous()
    return peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight


_live_positive = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on an exclusive SM120 cohort",
)


class _Positive(NamedTuple):
    kind: str
    world_size: int = 4
    has_addend: bool = True
    transport: str = "auto"
    emit_mxfp8: bool = True


@_live_positive
@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize(
    "tokens", [1, 2, 4, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128, 192, 224, 256]
)
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("has_addend", [False, True])
def test_cluster_allreduce_post_y_norm_bit_exact_simulation(
    hidden: int, tokens: int, world_size: int, has_addend: bool
):
    # Full DS4.1 matrix with representative H4096 / TP2 / TP8 rows.
    if hidden == 4096 and (
        tokens not in (1, 4, 8, 16, 32, 64, 128, 256) or world_size == 8
    ):
        pytest.skip("reduced matrix for H=4096")
    if world_size == 8 and (
        hidden != 5120 or tokens not in (1, 8, 16, 32, 64, 128, 256)
    ):
        pytest.skip("reduced matrix for TP8")
    if world_size == 2 and tokens not in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        pytest.skip("reduced matrix for TP2")

    # Never silently substitute another world size for a requested TP4 probe.
    if world_size != 4 and not _live_blocked:
        if torch.cuda.device_count() in ({2, 4, 8} - {world_size}):
            pytest.skip(f"requires a separate TP{world_size} SM120 cohort")
    _run_required_probe(
        hidden, tokens, case=_Positive("parity", world_size, has_addend)
    )


@_live_positive
@pytest.mark.parametrize("tokens", [1, 8, 128, 224])
@pytest.mark.parametrize("has_addend", [False, True])
def test_cluster_allreduce_post_y_norm_bf16_only(tokens, has_addend):
    _run_required_probe(
        5120, tokens, case=_Positive("parity", 4, has_addend, emit_mxfp8=False)
    )


def test_simulated_ring_reads_unsigned_lamport_words_not_tagged_words():
    ring = _SimulatedLamportRing(
        world_size=4, shard_packs=1, region_packs=1, device=torch.device("cpu")
    )
    words = ring.signals[2].view(torch.uint32)
    words[_LAMPORT_GRAPH_EPOCH_OFFSET // 4] = 0xFFFFFFFD
    words[_LAMPORT_GRAPH_ARRIVED_OFFSET // 4] = 7
    assert ring.epoch_and_arrived(2) == (0xFFFFFFFD, 7)
    words[_PLAIN_GRAPH_EPOCH_OFFSET // 4] = 1
    with pytest.raises(AssertionError):
        ring.epoch_and_arrived(2)
    ring.reset_signals()
    assert ring.epoch_and_arrived(2) == (0, 0)


def test_m2_lamport_arrivals_require_both_grid_dimensions():
    import inspect

    from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import _checked_epochs

    # Unlike M=1 and M=8, both grid dimensions exceed one at M=2.
    kernel = inspect.getsource(_split_lagged_mod.ClusterMhcAllReducePostYNorm.kernel)
    assert "Uint32(gdim_x) * Uint32(gdim_y)" in kernel
    x, y = cluster_allreduce_cluster_size(2), 2
    assert (x, y) == (4, 2)
    previous = (41, 97, 0xFFFFFFFD)
    for limit in (x * y, max(x, y)):
        # Each complete group retires one generation; the first wraps to zero.
        retired, arrived = divmod(8, limit)
        words = [41, 0, 97, 0, retired - 1, arrived]
        if limit == 8:
            assert _checked_epochs(words, previous) == (41, 97, 0)
        else:
            with pytest.raises(AssertionError):
                _checked_epochs(words, previous)


def test_cluster_allreduce_sizing_and_transport_policy():
    """Verify AllReduce cluster sizing (4/1) and RSAG cutoff (M>=2) leave non-AR sizing at 8/4/1."""
    assert CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS == 1
    for m in (1, 2, 3, 4):
        assert cluster_allreduce_cluster_size(m) == 4
        assert split_lagged_cluster_size(m) == 8
    for m in (5, 8, 16):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 8
    for m in (17, 32, 41):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 4
    for m in (42, 48, 64):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 2
    for m in (65, 128):
        assert cluster_allreduce_cluster_size(m) == 1
        assert split_lagged_cluster_size(m) == 1

    for ws in (2, 3, 4, 6, 8):
        assert cluster_allreduce_transport(1, ws) == "oneshot"
    for m in (2, 4, 8, 16, 32, 64, 128):
        assert cluster_allreduce_transport(m, 2) == "oneshot"
        for ws in (3, 4, 6, 8):
            assert cluster_allreduce_transport(m, ws) == "rsag"


def test_supports_cluster_allreduce_post_y_norm_lamport_coresidency(monkeypatch):
    """Verify full-grid CTA co-residency check rejects oversubscribed cluster grids."""
    sm_holder = {"count": 188}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(multi_processor_count=sm_holder["count"]),
    )
    monkeypatch.setattr(
        _split_lagged_mod, "_stream_green_ctx_sm_count", lambda *_args, **_kwargs: None
    )
    dev = torch.device("cuda", 0)

    # On 188-SM RTX PRO 6000: M=48 with cluster_size=4 launches 192 > 188 CTAs -> rejected.
    assert not supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, cluster_size=4
    )
    # M=48 with cluster_size=1 (and default 5-arg call) launches 48 <= 188 CTAs -> accepted.
    assert supports_cluster_allreduce_post_y_norm(
        dev, 48, 5120, torch.bfloat16, 4, cluster_size=1
    )
    assert supports_cluster_allreduce_post_y_norm(dev, 48, 5120, torch.bfloat16, 4)
    assert not supports_cluster_allreduce_post_y_norm(
        dev, 16, 5120, torch.bfloat16, 4, cluster_size=3
    )
    # Non-portable hardware cluster sizes (>8 or non-power-of-two) must be rejected.
    for bad_cs in (5, 10, 16):
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 1, 5120, torch.bfloat16, 4, cluster_size=bad_cs
        )
    # TP2 and TP8 obey the same co-residency bound.
    for ws in (2, 8):
        assert supports_cluster_allreduce_post_y_norm(dev, 48, 5120, torch.bfloat16, ws)
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 48, 5120, torch.bfloat16, ws, cluster_size=4
        )

    # Default 5-arg call fails closed at PCIeOneshotAllReduce's default 8 MiB eager buffer
    # (585 at H=7168, 819 at H=5120, 1024 at H=4096); explicit eager_buffer_bytes / shard_packs
    # unlocks up to 4096 tokens across both 188-SM RTX PRO 6000 and 170-SM RTX 5090.
    for sms in (188, 170):
        sm_holder["count"] = sms
        for m in (1, 2, 3, 4, 5, 16, 32, 48, 64, 128, 192, 256, 512, 819):
            assert supports_cluster_allreduce_post_y_norm(
                dev, m, 5120, torch.bfloat16, 4
            )
        for m in (820, 2048, 4096):
            assert not supports_cluster_allreduce_post_y_norm(
                dev, m, 5120, torch.bfloat16, 4
            )
        assert supports_cluster_allreduce_post_y_norm(dev, 585, 7168, torch.bfloat16, 4)
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 586, 7168, torch.bfloat16, 4
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 1024, 4096, torch.bfloat16, 4
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 1025, 4096, torch.bfloat16, 4
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev,
            4097,
            5120,
            torch.bfloat16,
            4,
            eager_buffer_bytes=4097 * 5120 * 2,
        )
        # Explicit eager_buffer_bytes / shard_packs checks fail closed past declared capacity.
        default_8mib = 8 * 1024 * 1024
        assert supports_cluster_allreduce_post_y_norm(
            dev, 512, 5120, torch.bfloat16, 4, eager_buffer_bytes=default_8mib
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 4096, 5120, torch.bfloat16, 4, eager_buffer_bytes=default_8mib
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev,
            4096,
            5120,
            torch.bfloat16,
            4,
            eager_buffer_bytes=4096 * 5120 * 2,
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 4096, 5120, torch.bfloat16, 4, shard_packs=4096 * (5120 // 8) - 1
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 4096, 5120, torch.bfloat16, 4, shard_packs=4096 * (5120 // 8)
        )

    # Under a 120-SM partition: M=32 cs=4 (128 > 120) and M>=128 cs=1 (128 > 120) are rejected.
    sm_holder["count"] = 120
    assert not supports_cluster_allreduce_post_y_norm(
        dev, 32, 5120, torch.bfloat16, 4, cluster_size=4
    )
    assert supports_cluster_allreduce_post_y_norm(
        dev, 32, 5120, torch.bfloat16, 4, cluster_size=1
    )
    for m in (128, 192, 256):
        assert not supports_cluster_allreduce_post_y_norm(
            dev, m, 5120, torch.bfloat16, 4
        )
    assert supports_cluster_allreduce_post_y_norm(dev, 120, 5120, torch.bfloat16, 4)


def test_safe_cluster_allreduce_size_clamp():
    """Verify rank-uniform cluster-size capping is SM-independent and validates co-residency."""
    # M >= 5 deterministically caps to cs=1 regardless of local SM count (188, 176, 170, 120, or None).
    for sms in (256, 188, 176, 170, 120, None):
        assert _safe_cluster_allreduce_size(48, 4, sms) == 1
        assert _safe_cluster_allreduce_size(32, 4, sms) == 1
        assert _safe_cluster_allreduce_size(16, 8, sms) == 1
        assert _safe_cluster_allreduce_size(32, 8, sms) == 1
    # M <= 4 deterministically caps cs=8 -> cs=4 and preserves legal cs <= 4 across all SM counts >= 16.
    for sms in (188, 120, 48, None):
        assert _safe_cluster_allreduce_size(4, 8, sms) == 4
        assert _safe_cluster_allreduce_size(4, 4, sms) == 4
        assert _safe_cluster_allreduce_size(4, 2, sms) == 2
        assert _safe_cluster_allreduce_size(5, 2, sms) == 1
        assert _safe_cluster_allreduce_size(1, 8, sms) == 4
        assert _safe_cluster_allreduce_size(1, 1, sms) == 1

    assert _safe_cluster_allreduce_size(192, 4, 188) == 1
    assert _safe_cluster_allreduce_size(256, 4, 128) == 1
    with pytest.raises(ValueError, match="<= available SM count"):
        _safe_cluster_allreduce_size(128, 1, 120)
    with pytest.raises(ValueError, match="<= available SM count"):
        _safe_cluster_allreduce_size(192, 4, 120)
    with pytest.raises(ValueError, match="<= available SM count"):
        _safe_cluster_allreduce_size(4, 4, 12)
    with pytest.raises(ValueError, match="cluster_size must be >= 1"):
        _safe_cluster_allreduce_size(4, 0, 188)
    for bad_cs in (3, 5, 10, 16):
        with pytest.raises(ValueError, match="is not legal"):
            _safe_cluster_allreduce_size(4, bad_cs, 188)


class _StubCompiled:
    def __init__(self, cs: int, transport: str):
        self.cluster_size = cs
        self.transport = transport
        self.__b12x_programs__ = (ProgramKey("cute", f"stub:{cs}:{transport}"),)


def _make_cpu_call_args(tokens: int, hidden: int = 5120):
    x = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    residual = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16)
    prev_post = torch.empty((tokens, 4), dtype=torch.float32)
    prev_comb = torch.empty((tokens, 4, 4), dtype=torch.float32)
    incoming = torch.empty((tokens, 4), dtype=torch.float32)
    norm_weight = torch.empty((hidden,), dtype=torch.bfloat16)
    out = torch.empty_like(residual)
    y = torch.empty_like(x)
    return (x, residual, prev_post, prev_comb, incoming, norm_weight, out, y)


def test_cold_fused_discovery_then_residency(monkeypatch):
    """A loaded program alone cannot authorize a live, peer-waiting grid."""
    from b12x._lib import compiler

    mod = _split_lagged_mod
    program = ProgramKey("cute", "cold-fused-test", "mhc")
    queries, launches = [], []

    class Executable:
        library = 123

        @property
        def kernel_info(self):
            assert not planning() and compiler._OFFLINE_COMPILE_DEVICE_ORDINAL is None
            return {"mhc": None}

    def compile_kernel(*args, **kwargs):
        if planning():
            record_program(program)
            return DeferredCuTeKernel(program, ("cold-fused-test",))
        return tag_compiled(Executable(), program)

    def occupancy(function, threads, shared):
        queries.append((function, threads, shared))
        return cuda.CUresult.CUDA_SUCCESS, 1

    def factory():
        return compile_cluster_allreduce_post_y_norm(
            0, 5120, 4, 0, 1e-20, torch.bfloat16, cluster_size=1, transport="rsag"
        )

    def supported(runner):
        return supports_cluster_allreduce_post_y_norm(
            torch.device("cuda:0"),
            8,
            5120,
            torch.bfloat16,
            4,
            cluster_size=1,
            compiled_kernel=runner,
        )

    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(mod, "_device_sm_count", lambda _: 188)
    monkeypatch.setattr(mod, "_stream_green_ctx_sm_count", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", lambda _: None)
    monkeypatch.setattr(mod, "b12x_compile", compile_kernel)
    monkeypatch.setattr(mod, "run_compiled", lambda raw, args: launches.append(raw))
    monkeypatch.setattr(cuda, "CUlibrary", int)
    success = cuda.CUresult.CUDA_SUCCESS
    monkeypatch.setattr(cuda, "cuLibraryGetKernel", lambda lib, name: (success, name))
    monkeypatch.setattr(cuda, "cuKernelGetFunction", lambda kernel: (success, kernel))
    monkeypatch.setattr(cuda, "cuOccupancyMaxActiveBlocksPerMultiprocessor", occupancy)
    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        with plan_compilations() as observed:
            planned = factory()
            assert observed == set(program_keys(planned)) == {program}
        assert not supported(planned)
        with monkeypatch.context() as offline:
            offline.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
            artifact = factory()
            assert artifact is not planned
            assert not supported(artifact)
        assert not queries
        # No cache clear between phases. Loading a program isn't a capacity proof.
        live = load_programs(factory())
        assert live is not planned and live is not artifact
        assert not supported(live)
        args = _make_cpu_call_args(8)
        for runner in (planned, artifact, live):
            with pytest.raises(RuntimeError, match="admission"):
                runner(16, 32, *args, shard_packs=8 * 640)
        assert not queries and not launches
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


@pytest.fixture
def stub_cluster_residency():
    # These dispatch-only tests stub run_compiled, not installed CUDA programs.
    from b12x._lib.compile_plan import compile_only_launches

    with compile_only_launches():
        yield


def test_compile_cluster_allreduce_post_y_norm_clamps_oversubscribed_caller(
    monkeypatch, stub_cluster_residency
):
    """Verify unmodified callers passing cluster_size=4 compile and dispatch cs=1 at M=48."""
    compiled_specs: list[tuple[int, str]] = []
    dispatched: list[tuple[int, str, int]] = []
    clamp_calls: list[tuple[int, int, int | None]] = []
    sm_holder = {"count": 188}
    real_clamp = _safe_cluster_allreduce_size

    def tracking_clamp(tokens, requested_cs, sm_count, *, hidden=5120):
        clamp_calls.append((int(tokens), int(requested_cs), sm_count))
        return real_clamp(tokens, requested_cs, sm_count, hidden=hidden)

    def fake_compile(kernel, *_args, **_kwargs):
        spec = (kernel.cluster_size, kernel.transport)
        compiled_specs.append(spec)
        return _StubCompiled(kernel.cluster_size, kernel.transport)

    def fake_run_compiled(raw, args):
        tokens_arg = int(args[-2])
        dispatched.append((raw.cluster_size, raw.transport, tokens_arg))

    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=sm_holder["count"]),
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "_stream_green_ctx_sm_count",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(_split_lagged_mod, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(
            _split_lagged_mod, "cuda_stream_from_int_or_current", lambda _s: None
        )
        monkeypatch.setattr(_split_lagged_mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(_split_lagged_mod, "run_compiled", fake_run_compiled)
        monkeypatch.setattr(
            _split_lagged_mod, "_safe_cluster_allreduce_size", tracking_clamp
        )

        # Callers reusing split_lagged_cluster_size pass cluster_size=4, transport="rsag"
        # identically for M=32 and M=48 on a 188-SM RTX PRO 6000.
        runner = compile_cluster_allreduce_post_y_norm(
            0,
            5120,
            4,
            0,
            1e-20,
            torch.bfloat16,
            cluster_size=4,
            transport="rsag",
        )
        assert compiled_specs == [(4, "rsag"), (1, "rsag")]
        assert {pk.key for pk in program_keys(runner)} == {
            "stub:4:rsag",
            "stub:1:rsag",
        }

        # Same cached runner keeps cs=4 for M<=4 and deterministically caps M>=5 to cs=1
        # identically across all ranks regardless of local SM count.
        runner(16, 32, *_make_cpu_call_args(4), shard_packs=4 * 640)
        runner(16, 32, *_make_cpu_call_args(32), shard_packs=32 * 640)
        runner(16, 32, *_make_cpu_call_args(48), shard_packs=48 * 640)
        assert dispatched == [(4, "rsag", 4), (1, "rsag", 32), (1, "rsag", 48)]
        assert (48, 4, 188) in clamp_calls

        # Also verify cluster_size=8 with transport="auto" on a 120-SM green context:
        # M=1 caps 8 -> 4, M=16 and M=32 cap 8 -> 1 (identical to a 188-SM peer).
        compiled_specs.clear()
        dispatched.clear()
        sm_holder["count"] = 120
        compile_cluster_allreduce_post_y_norm.cache_clear()
        runner_c8 = compile_cluster_allreduce_post_y_norm(
            0,
            5120,
            4,
            0,
            1e-20,
            torch.bfloat16,
            cluster_size=8,
            transport="auto",
        )
        assert compiled_specs == [(4, "oneshot"), (4, "rsag"), (1, "rsag")]
        runner_c8(16, 32, *_make_cpu_call_args(1), shard_packs=640)
        runner_c8(16, 32, *_make_cpu_call_args(16), shard_packs=16 * 640)
        runner_c8(16, 32, *_make_cpu_call_args(32), shard_packs=32 * 640)
        assert dispatched == [(4, "oneshot", 1), (1, "rsag", 16), (1, "rsag", 32)]
        with pytest.raises(ValueError, match="<= available SM count"):
            runner_c8(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)

        # Verify explicit cluster_size=2 compiles only reachable (2, oneshot), (2, rsag), (1, rsag).
        compiled_specs.clear()
        dispatched.clear()
        compile_cluster_allreduce_post_y_norm.cache_clear()
        runner_c2 = compile_cluster_allreduce_post_y_norm(
            0,
            5120,
            4,
            0,
            1e-20,
            torch.bfloat16,
            cluster_size=2,
            transport="auto",
        )
        assert compiled_specs == [(2, "oneshot"), (2, "rsag"), (1, "rsag")]
        runner_c2(16, 32, *_make_cpu_call_args(1), shard_packs=640)
        runner_c2(16, 32, *_make_cpu_call_args(4), shard_packs=4 * 640)
        runner_c2(16, 32, *_make_cpu_call_args(5), shard_packs=5 * 640)
        assert dispatched == [(2, "oneshot", 1), (2, "rsag", 4), (1, "rsag", 5)]

        # Illegal non-portable cluster_size=16 fails closed at compile time.
        with pytest.raises(ValueError, match="is not legal"):
            compile_cluster_allreduce_post_y_norm(
                0,
                5120,
                4,
                0,
                1e-20,
                torch.bfloat16,
                cluster_size=16,
                transport="auto",
            )
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


def test_compile_cluster_allreduce_post_y_norm_no_unreachable_cs8(
    monkeypatch, stub_cluster_residency
):
    """Verify legacy cluster_size=8 callers never compile unreachable cs=8 cubins or plans."""
    compiled_specs: list[tuple[int, str]] = []
    dispatched: list[tuple[int, str, int]] = []

    def fake_compile(kernel, *_args, **_kwargs):
        spec = (kernel.cluster_size, kernel.transport)
        compiled_specs.append(spec)
        return _StubCompiled(kernel.cluster_size, kernel.transport)

    def fake_run_compiled(raw, args):
        dispatched.append((raw.cluster_size, raw.transport, int(args[-2])))

    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=188),
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "_stream_green_ctx_sm_count",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(_split_lagged_mod, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(
            _split_lagged_mod, "cuda_stream_from_int_or_current", lambda _s: None
        )
        monkeypatch.setattr(_split_lagged_mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(_split_lagged_mod, "run_compiled", fake_run_compiled)

        expected_by_mode = {
            (4, "auto"): [(4, "oneshot"), (4, "rsag"), (1, "rsag")],
            (4, "oneshot"): [(4, "oneshot"), (1, "oneshot")],
            (4, "rsag"): [(4, "rsag"), (1, "rsag")],
            (2, "auto"): [(4, "oneshot"), (1, "oneshot")],
        }
        for hidden in (4096, 5120, 7168):
            for (ws, transport), expected in expected_by_mode.items():
                compiled_specs.clear()
                compile_cluster_allreduce_post_y_norm.cache_clear()
                runner = compile_cluster_allreduce_post_y_norm(
                    0,
                    hidden,
                    ws,
                    0,
                    1e-20,
                    torch.bfloat16,
                    cluster_size=8,
                    transport=transport,
                )
                assert compiled_specs == expected
                assert all(cs != 8 for cs, _ in compiled_specs)
                assert {pk.key for pk in program_keys(runner)} == {
                    f"stub:{cs}:{t}" for cs, t in expected
                }

        # Verify runtime dispatch across all regimes (including 129..256 multi-row)
        # and verify capture SM floor is capped at _CLUSTER_AR_MHC_MAX_ROW_BLOCKS (128).
        from b12x._lib.utils.device import track_capture_min_compute_sms

        compile_cluster_allreduce_post_y_norm.cache_clear()
        runner = compile_cluster_allreduce_post_y_norm(
            0, 5120, 4, 0, 1e-20, torch.bfloat16, cluster_size=8, transport="auto"
        )
        with track_capture_min_compute_sms() as min_sms:
            for m in (1, 2, 4, 5, 48, 128, 192, 256):
                runner(16, 32, *_make_cpu_call_args(m), shard_packs=m * 640)
        assert dispatched == [
            (4, "oneshot", 1),
            (4, "rsag", 2),
            (4, "rsag", 4),
            (1, "rsag", 5),
            (1, "rsag", 48),
            (1, "rsag", 128),
            (1, "rsag", 192),
            (1, "rsag", 256),
        ]
        assert min_sms["min_compute_sms"] == 128
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(256),
                shard_packs=256 * 640,
                available_sms=120,
            )
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


def test_green_context_and_available_sms_sm_guard(monkeypatch, stub_cluster_residency):
    """Verify runtime green-context SM queries and available_sms are never frozen in @program_cache."""
    from b12x._lib import compiler as _b12x_compiler

    normal_stream = SimpleNamespace(cuda_stream=0x1001)
    green_120_stream = SimpleNamespace(cuda_stream=0x2002)
    error_stream = SimpleNamespace(cuda_stream=0x3003)
    null_stream = SimpleNamespace(cuda_stream=0)
    active_stream = {"cur": normal_stream}
    dispatched: list[tuple[int, str, int]] = []
    driver_queries: list[int] = []

    def fake_cu_stream_get_green_ctx(cu_stream):
        raw = int(cu_stream)
        driver_queries.append(raw)
        if raw == 0x2002:
            return (cuda.CUresult.CUDA_SUCCESS, 0xBEEF)
        if raw == 0x3003:
            return (cuda.CUresult.CUDA_ERROR_INVALID_VALUE, None)
        # Non-green stream returns CUDA_SUCCESS with null CUgreenCtx handle (0x0).
        return (cuda.CUresult.CUDA_SUCCESS, 0)

    def fake_cu_green_ctx_get_dev_resource(green_ctx, res_type):
        assert int(green_ctx) == 0xBEEF
        assert res_type == cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        return (
            cuda.CUresult.CUDA_SUCCESS,
            SimpleNamespace(sm=SimpleNamespace(smCount=120)),
        )

    def fake_compile(kernel, *_args, **_kwargs):
        return _StubCompiled(kernel.cluster_size, kernel.transport)

    def fake_run_compiled(raw, args):
        dispatched.append((raw.cluster_size, raw.transport, int(args[-2])))

    dev = torch.device("cuda", 0)
    compile_cluster_allreduce_post_y_norm.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "device", lambda _ord: contextlib.nullcontext())
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _dev=None: (12, 0)
        )
        # Physical device always reports 188 SMs even when running under a 120-SM green context.
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=188),
        )
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda _dev=None: active_stream["cur"]
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "current_cuda_stream",
            lambda: cuda.CUstream(active_stream["cur"].cuda_stream),
        )
        monkeypatch.setattr(
            _split_lagged_mod,
            "cuda_stream_from_int_or_current",
            lambda s: cuda.CUstream(
                active_stream["cur"].cuda_stream if s is None else int(s)
            ),
        )
        monkeypatch.setattr(
            _split_lagged_mod.cuda,
            "cuStreamGetGreenCtx",
            fake_cu_stream_get_green_ctx,
            raising=False,
        )
        monkeypatch.setattr(
            _split_lagged_mod.cuda,
            "cuGreenCtxGetDevResource",
            fake_cu_green_ctx_get_dev_resource,
            raising=False,
        )
        monkeypatch.setattr(
            _split_lagged_mod.cuda,
            "cuCtxGetCurrent",
            lambda: (cuda.CUresult.CUDA_SUCCESS, 0),
            raising=False,
        )
        monkeypatch.setattr(_split_lagged_mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(_split_lagged_mod, "run_compiled", fake_run_compiled)

        # 1. supports_cluster_allreduce_post_y_norm respects available_sms=120 override.
        assert supports_cluster_allreduce_post_y_norm(dev, 128, 5120, torch.bfloat16, 4)
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, available_sms=120
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 120, 5120, torch.bfloat16, 4, available_sms=120
        )
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 48, 5120, torch.bfloat16, 4, cluster_size=4, available_sms=120
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 48, 5120, torch.bfloat16, 4, available_sms=120
        )

        # 2. supports_cluster_allreduce_post_y_norm queries green-context SMs from stream / current_stream.
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=green_120_stream
        )
        assert supports_cluster_allreduce_post_y_norm(
            dev, 120, 5120, torch.bfloat16, 4, stream=green_120_stream
        )
        # Driver error gracefully falls back to physical 188 SMs.
        assert supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=error_stream
        )
        active_stream["cur"] = green_120_stream
        assert not supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4
        )
        assert supports_cluster_allreduce_post_y_norm(dev, 120, 5120, torch.bfloat16, 4)

        # 2b. Null stream (0) and offline compile workers never invoke CUDA driver green-ctx queries.
        driver_queries.clear()
        assert supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=null_stream
        )
        assert driver_queries == []
        monkeypatch.setattr(_b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
        assert supports_cluster_allreduce_post_y_norm(
            dev, 128, 5120, torch.bfloat16, 4, stream=green_120_stream
        )
        assert driver_queries == []
        monkeypatch.setattr(_b12x_compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)

        # 3. Compile ONE cached runner while on the 188-SM normal stream (must NOT freeze 188 SMs!).
        active_stream["cur"] = normal_stream
        runner = compile_cluster_allreduce_post_y_norm(
            0, 5120, 4, 0, 1e-20, torch.bfloat16, cluster_size=4, transport="rsag"
        )
        # Same cached runner allows M=128 and M=256 on 188-SM normal stream.
        runner(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)
        assert dispatched[-1] == (1, "rsag", 128)
        runner(16, 32, *_make_cpu_call_args(256), shard_packs=256 * 640)
        assert dispatched[-1] == (1, "rsag", 256)

        # Same cached runner (NO cache_clear!) rejects M=128/256 on 120-SM green stream and clamps M=48 -> cs=1.
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(128),
                shard_packs=128 * 640,
                stream=green_120_stream,
            )
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(256),
                shard_packs=256 * 640,
                stream=green_120_stream,
            )
        runner(
            16,
            32,
            *_make_cpu_call_args(48),
            shard_packs=48 * 640,
            stream=green_120_stream,
        )
        assert dispatched[-1] == (1, "rsag", 48)
        runner(
            16,
            32,
            *_make_cpu_call_args(120),
            shard_packs=120 * 640,
            stream=green_120_stream,
        )
        assert dispatched[-1] == (1, "rsag", 120)

        # Also works via current stream switch without passing stream explicitly.
        active_stream["cur"] = green_120_stream
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)
        runner(16, 32, *_make_cpu_call_args(48), shard_packs=48 * 640)
        assert dispatched[-1] == (1, "rsag", 48)

        # Explicit available_sms override on normal stream also enforces co-residency and clamps M=48 -> cs=1.
        active_stream["cur"] = normal_stream
        with pytest.raises(ValueError, match="<= available SM count"):
            runner(
                16,
                32,
                *_make_cpu_call_args(128),
                shard_packs=128 * 640,
                available_sms=120,
            )
        runner(
            16,
            32,
            *_make_cpu_call_args(48),
            shard_packs=48 * 640,
            available_sms=120,
        )
        assert dispatched[-1] == (1, "rsag", 48)

        # Back on 188-SM normal stream, M=128 succeeds again on the same cached runner.
        runner(16, 32, *_make_cpu_call_args(128), shard_packs=128 * 640)
        assert dispatched[-1] == (1, "rsag", 128)
    finally:
        compile_cluster_allreduce_post_y_norm.cache_clear()


def _green_partition(device):
    """Check explicit and current-stream queries against a real SM partition."""
    if not hasattr(cuda, "cuStreamGetGreenCtx") or not hasattr(
        cuda, "cuGreenCtxGetDevResource"
    ):
        raise RuntimeError("CUDA Green Context driver API unavailable")
    phys_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    if phys_sms < 136:
        raise RuntimeError(
            f"need >= 136 physical SMs to split a 120-SM green context, got {phys_sms}"
        )

    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    streams, resources = split_device_green_ctx_by_sm_count(device, [120])
    green_stream = streams[0]
    green_sms = int(resources[0].sm.smCount)
    assert 48 <= green_sms < 128

    # Default stream sees full physical SMs (M=128 supported); green stream sees green_sms (< 128).
    assert supports_cluster_allreduce_post_y_norm(device, 128, 5120, torch.bfloat16, 4)
    assert not supports_cluster_allreduce_post_y_norm(
        device, 128, 5120, torch.bfloat16, 4, stream=green_stream
    )
    assert supports_cluster_allreduce_post_y_norm(
        device, green_sms, 5120, torch.bfloat16, 4, stream=green_stream
    )
    with torch.cuda.stream(green_stream):
        assert not supports_cluster_allreduce_post_y_norm(
            device, 128, 5120, torch.bfloat16, 4
        )
        assert supports_cluster_allreduce_post_y_norm(
            device, green_sms, 5120, torch.bfloat16, 4
        )

    return green_stream


@_live_positive
def test_cluster_allreduce_post_y_norm_live_green_context_sm_guard():
    _run_required_probe(
        5120, 48, cluster_size=4, case=_Positive("green", transport="rsag")
    )


@_live_positive
def test_cluster_allreduce_post_y_norm_explicit_c4_m48_gpu_clamp():
    _run_required_probe(
        5120, 48, cluster_size=4, case=_Positive("clamp", transport="rsag")
    )


@_live_positive
@pytest.mark.parametrize(
    ("tokens", "transport_mode"),
    [(4, "oneshot"), (4, "auto"), (8, "auto")],
)
@pytest.mark.parametrize("has_addend", [False, True])
def test_cluster_allreduce_post_y_norm_adversarial_zero_and_exponents(
    tokens: int, transport_mode: str, has_addend: bool
):
    """Test +0.0, -0.0, subnormals, extreme finite exponents, and mixed cancellation across oneshot & rsag."""
    _run_required_probe(
        5120, tokens, case=_Positive("adversarial", 4, has_addend, transport_mode)
    )


def _adversarial_inputs(tokens, hidden, world_size, has_addend, device):
    # Construct adversarial BF16 bit patterns covering +0.0 (0x0000), -0.0 (0x8000),
    # smallest subnormal (0x0001 / 0x8001), tiny normal (0x0080), cancellation pairs,
    # and large exponents (e.g. ~1e18 so squares don't overflow FP32).
    special_bits = torch.tensor(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # +subnormal
            0x8001,  # -subnormal
            0x0080,  # +min normal
            0x3F80,  # +1.0
            0xBF80,  # -1.0
            0x5500,  # large positive (~2^43, sum-of-squares stays finite in FP32)
            0xD500,  # large negative (~-2^43)
            0x3C00,  # +0.0078125
            0xBC00,  # -0.0078125
            0x42C8,  # +100.0
        ],
        dtype=torch.int32,
        device=device,
    )
    total = tokens * hidden
    idx = torch.arange(total, device=device)
    peer_xs = []
    for r in range(world_size):
        # Row 0: ALL +0.0 across all ranks (exercises pure sentinel encoding on every lane!).
        # Row 1: ALL -0.0 across all ranks.
        # Row 2: mix of +0.0 on some ranks and -0.0 on others.
        # Row 3: exact cancellation (+1.0, -1.0, +0.0, -0.0).
        # Rows 4..7: rotating special bit patterns across ranks.
        bits = (
            special_bits[(idx + r * 3) % special_bits.numel()]
            .reshape(tokens, hidden)
            .to(torch.uint16)
            .clone()
        )
        bits[0].fill_(0x0000)
        bits[1].fill_(0x8000)
        bits[2].fill_(0x0000 if (r % 2 == 0) else 0x8000)
        bits[3].fill_([0x3F80, 0xBF80, 0x0000, 0x8000][r])
        peer_xs.append(bits.view(torch.bfloat16).contiguous())

    peer_addends = None
    if has_addend:
        peer_addends = []
        for r in range(world_size):
            abits = (
                special_bits[(idx + r * 5 + 1) % special_bits.numel()]
                .reshape(tokens, hidden)
                .to(torch.uint16)
                .clone()
            )
            abits[0].fill_(0x0000)
            abits[1].fill_(0x8000)
            abits[2].fill_(0x0000)
            abits[3].fill_(0x8000 if r % 2 == 0 else 0x0000)
            peer_addends.append(abits.view(torch.bfloat16).contiguous())

    _, _, residual, prev_post, prev_comb, incoming, norm_weight = _make_mhc_tensors(
        tokens, hidden, world_size, torch.bfloat16, device, seed=999
    )
    # Also zero out row 0 of residual to verify +0.0 / -0.0 through RMSNorm + MXFP8 zero-block scale=127.
    residual[0].zero_()

    return peer_xs, peer_addends, residual, prev_post, prev_comb, incoming, norm_weight


def _check_adversarial_quantization(outputs):
    _, y_fused, av_fused, as_fused = outputs
    tokens, hidden = y_fused.shape
    device = y_fused.device
    # Also cross-check MXFP8 output directly against quantize_mxfp8_rows_cute.
    # The all-zero row has a dedicated scale (127 vs the quantizer’s 0).
    av_q = torch.empty_like(av_fused)
    as_q = torch.empty_like(as_fused)
    am_q = torch.empty(
        ((tokens + 127) // 128 * ((hidden + 127) // 128) * 512,),
        dtype=torch.uint8,
        device=device,
    )
    quantize_mxfp8_rows_cute(y_fused, av_q, as_q, am_q, expected_m=tokens)
    torch.cuda.synchronize()
    assert not y_fused[0].any()
    assert torch.equal(av_fused, av_q)
    assert torch.equal(as_fused[1:], as_q[1:])
    assert torch.all(as_fused[0] == 127)


@_live_positive
@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 224, 256])
def test_cluster_allreduce_post_y_norm_50_iter_zero_alloc_cuda_graph(tokens: int):
    """Verify 50-iteration zero-allocation CUDA-graph replay alternating ping-pong slots."""
    _run_required_probe(5120, tokens, case=_Positive("zero-alloc"))


def test_cluster_allreduce_post_y_norm_zero_register_spills():
    """Verify 0 register spills (LMEM == 0) and launchable max_threads for reachable cs in {4, 2, 1}."""
    _sm120_required()
    import glob
    import re
    import cuda.bindings.driver as cu
    from b12x._lib import compiler as _b12x_compiler
    from b12x._lib.compile_plan import program_keys

    ordinal = int(torch.cuda.current_device())
    cache_dir = (
        str(_b12x_compiler._disk_cache_root())
        if hasattr(_b12x_compiler, "_disk_cache_root")
        else os.path.expanduser("~/.cache/b12x")
    )
    for hidden in (4096, 5120, 7168):
        for cs, transport in (
            (4, "oneshot"),
            (4, "rsag"),
            (2, "oneshot"),
            (2, "rsag"),
            (1, "rsag"),
            (1, "oneshot"),
        ):
            threads = (((hidden // 8) // cs) + 31) // 32 * 32
            runner = compile_cluster_allreduce_post_y_norm(
                ordinal,
                hidden,
                4,
                0,
                1e-20,
                torch.bfloat16,
                cluster_size=cs,
                emit_mxfp8=True,
                has_addend=True,
                device_slot_selection=True,
                slot_bias=0,
                release_dependents=True,
                transport=transport,
            )
            load_programs(runner)
            inspected = 0
            for pk in program_keys(runner):
                for obj_path in glob.glob(
                    os.path.join(cache_dir, "**", f"*{pk.key}*.o"), recursive=True
                ):
                    data = open(obj_path, "rb").read()
                    pos = data.find(b"\x50\xed\x55\xba")
                    if pos < 0:
                        continue
                    err, mod = cu.cuModuleLoadData(data[pos:])
                    assert err == cu.CUresult.CUDA_SUCCESS
                    try:
                        for nm in sorted(
                            set(re.findall(rb"[A-Za-z_][A-Za-z0-9_$]{6,200}", data))
                        ):
                            e2, fn = cu.cuModuleGetFunction(mod, nm)
                            if e2 == cu.CUresult.CUDA_SUCCESS:
                                _, lmem = cu.cuFuncGetAttribute(
                                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                                    fn,
                                )
                                _, maxt = cu.cuFuncGetAttribute(
                                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                    fn,
                                )
                                assert lmem == 0, (
                                    f"H={hidden} cs={cs} {transport} spilled {lmem}B"
                                )
                                assert maxt >= threads, (
                                    f"H={hidden} cs={cs} {transport} maxt={maxt} < {threads}"
                                )
                                inspected += 1
                                break
                    finally:
                        cu.cuModuleUnload(mod)
            assert inspected > 0, (
                f"no compiled cubin inspected for H={hidden} cs={cs} {transport}"
            )


def test_mhc_probe_canonical_zero_after_bf16_add_and_reduction():
    # All-negative zero must decode, signed subnormals must survive, and
    # lane 2 detects deferring the local BF16 rounding to the FP32 fold.
    xs = torch.tensor(
        [[-0.0, 1, 256, 3], [-0.0, -1, -256, -2], [-0.0, 0, 0, 0], [-0.0, 0, 0, 0]],
        dtype=torch.bfloat16,
    )
    tiny = torch.zeros((4, 2), dtype=torch.int16)
    tiny[0, 0], tiny[0, 1] = -32767, 1
    xs = torch.cat((xs, tiny.view(torch.bfloat16)), dim=1)
    adds = torch.full_like(xs, -0.0)
    adds[0, 2] = 1
    actual = _canonical_bf16_sum(list(xs), list(adds))
    assert actual.view(torch.int16).tolist() == [0, 0, 0, 0x3F80, -32767, 1]


@pytest.mark.parametrize("failure", [False, True])
def test_mhc_probe_loads_all_phases_before_admission(monkeypatch, failure):
    from b12x.comm.pcie import pcie_oneshot

    loaded, reports = [], []

    def factory(*args, **kwargs):
        assert args[:4] == (0, 5120, 4, 0)
        assert kwargs["emit_mxfp8"] and kwargs["has_addend"]
        return kwargs["device_slot_selection"], kwargs["slot_bias"]

    def load(phase):
        loaded.append(phase)
        if failure and phase == (True, 1):
            raise ValueError("missing executable")

    def gather(value, group):
        reports.append(value)
        return [(i, value[1]) for i in range(4)]

    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", gather)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setitem(globals(), "compile_cluster_allreduce_post_y_norm", factory)
    monkeypatch.setitem(globals(), "load_programs", load)
    expected = (
        pytest.raises(RuntimeError, match="mHC probe")
        if failure
        else contextlib.nullcontext()
    )
    with expected:
        with _agree_probe("channel", "load") as sequence:
            runners = _probe_runners(0, 5120, 4, None)
            sequence.append(tuple(runners))
        assert not failure
        assert list(runners) == list(runners.values()) == loaded
    assert loaded == [(False, 0), (True, 0), (True, 1)]
    assert len(reports) == 1 and (reports[0][1] is None) == failure


@pytest.mark.parametrize("skew", ["failure", "channel", "order", "geometry", "rank"])
def test_mhc_probe_rejects_rank_skew_before_launch(monkeypatch, skew):
    from b12x.comm.pcie import pcie_oneshot

    ops = (("plain", 8), ("staged", 3), ("mhc", 1))
    expected = ("channel", "capture", ops)
    replies = [(i, expected) for i in range(4)]
    replies[2] = {
        "failure": (2, None),
        "channel": (2, ("other", "capture", ops)),
        "order": (2, ("channel", "capture", (ops[1], ops[0], ops[2]))),
        "geometry": (2, ("channel", "capture", (*ops[:2], ("mhc", 2)))),
        "rank": (1, expected),
    }[skew]
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", lambda *a: replies)
    for rank, (reported_rank, contract) in enumerate(replies):
        monkeypatch.setattr(dist, "get_rank", lambda rank=rank: rank)
        name, stage, sequence = contract or expected
        with pytest.raises(RuntimeError, match="mHC probe"):
            with _agree_probe(name, stage) as local:
                if contract is None or reported_rank != rank:
                    raise ValueError("bad local preparation")
                local.extend(sequence)
            pytest.fail("divergent rank reached launch")


# ---------------------------------------------------------------------------
# Live Multi-GPU PCIeOneshotAllReducePool Verification
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _agree_probe(channel_id, phase):
    """Exchange ordered local work or failure, never process-local handles."""
    from b12x.comm.pcie.pcie_oneshot import _broadcast_gather_object

    sequence = []
    error = None
    try:
        yield sequence
        contract = (channel_id, phase, tuple(sequence))
    except Exception as exc:
        error = exc
        contract = None
    reports = _broadcast_gather_object((dist.get_rank(), contract), dist.group.WORLD)
    expected = [(i, contract) for i in range(dist.get_world_size())]
    if error is not None or not reports or reports != expected:
        raise RuntimeError(f"mHC probe {phase} disagreement: {reports}") from error


def _probe_runners(
    rank,
    hidden,
    world_size,
    cluster_size,
    *,
    norm_dtype=torch.bfloat16,
    has_addend=True,
    emit_mxfp8=True,
    release_dependents=True,
    transport="auto",
):
    runners = {}
    for device_slots, bias in ((False, 0), (True, 0), (True, 1)):
        runner = compile_cluster_allreduce_post_y_norm(
            rank,
            hidden,
            world_size,
            rank,
            1e-20,
            norm_dtype,
            cluster_size=cluster_size,
            emit_mxfp8=emit_mxfp8,
            has_addend=has_addend,
            device_slot_selection=device_slots,
            slot_bias=bias,
            release_dependents=release_dependents,
            transport=transport,
        )
        load_programs(runner)
        runners[device_slots, bias] = runner
    return runners


def _probe_operation(plan):
    query = plan.query
    call, setup = dict(query.call), dict(query.setup)
    for metadata in (call, setup):
        metadata.pop("device_index", None)
    return query.surface, call, setup


@contextlib.contextmanager
def _on_probe_success():
    # No finally: after an uncertain launch, resetting graphs or closing a
    # session/channel can race outstanding peer work. The supervisor owns abort.
    resources = contextlib.ExitStack()
    yield resources
    resources.close()


def _probe_scale_bytes(y):
    # Independent of both kernels' shared quantizer. 448 == 0.875 * 2**9.
    maximum = y.float().abs().unflatten(-1, (-1, 32)).amax(-1)
    mantissa, exponent = torch.frexp(maximum)
    encoded = exponent + (127 - 9) + (mantissa > 0.875)
    return torch.where(maximum == 0, 127, encoded).byte()


def _check_probe_outputs(step, actual, expected):
    names = ("out", "y", "values", "scales")
    for name, result, ref in zip(names, actual, expected, strict=True):
        assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8)), (
            f"mHC {name} mismatch at step {step}"
        )
    assert torch.equal(actual[3], _probe_scale_bytes(actual[1]))


def _rank_signature(rank, step):
    # Four powers of two sum to 0b1111 only with one of each TP4 rank.
    # Shift and space them four apart: all 14 quarter-steps fit between
    # ranks. A second disjoint bank keeps TP8 standalone markers exact too.
    bank, lane = divmod(rank, 4)
    return 32 * bank + 4 * ((1 << lane) - 1) + (step + 1) / 4


def _check_tp4_sum(actual, step, *, staged=False):
    # Bases 0 + 4 + 12 + 28, plus four quarter-steps. Even one wrong
    # quarter is visible in BF16: correct sums are strictly below 64.
    total = 45 + step
    assert torch.all(actual == (0.5 - total if staged else total))


def _probe_input(x, rank, step):
    # Vary every 16-byte pack without overwriting the signed-zero lanes.
    x[:, 2::8].fill_(_rank_signature(rank, step))


def _poison(outputs):
    # NaN for BF16 and E4M3FN, invalid scale for E8M0.
    for output in outputs:
        output.view(torch.uint8).fill_(0xFF)


def _queue_probe(
    graph, steps, x, rank, outputs, *, checkpoint, prepare=None, skew=False
):
    def populate(step):
        _probe_input(x, rank, step)
        if prepare is not None:
            prepare(step)

    return _queue_burst(
        steps,
        rank,
        outputs,
        prepare=populate,
        replay=lambda step: graph.replay(),
        vote=lambda: checkpoint(("replay", tuple(steps))),
        skew=skew,
    )


def _queue_burst(steps, rank, outputs, *, prepare, replay, vote, skew):
    """Retain every result, with no allocation, host reads or waits in the burst."""
    records = [tuple(torch.empty_like(t) for t in outputs) for _ in steps]
    for saved in records:
        _poison(saved)
    for index, (step, saved) in enumerate(zip(steps, records, strict=True)):
        _poison(outputs)
        prepare(step)
        if index == 0:
            # No rank starts before all allocations and the first inputs are ready.
            vote()
        # A late peer can absorb a delay queued before the host vote.
        if skew and rank == step % 4:
            torch.cuda._sleep(1_000_000)
        replay(step)
        for dst, src in zip(saved, outputs, strict=True):
            dst.copy_(src)
    return records


def _mixed_tp4_replay(
    channel_id, channel, run_mhc, check_mhc, x, outputs, bias, wrap, checkpoint
):
    """Run three real, differently shaped producers against one pair of slots."""
    with _on_probe_success() as resources:
        with _agree_probe(channel_id, "mixed setup") as sequence:
            from b12x.comm.pcie import _oneshot_preparation as oneshot
            from b12x.preparation import CollectiveRequirement, PreparationSession
            from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import (
                _checked_epochs,
                _lamport_epochs,
                _seed_lamport_wrap,
                _snapshot_epochs,
            )

            device, rank = x.device, channel.rank
            stream = torch.cuda.current_stream(device)
            # Warm the delay kernel on every rank before capture or replay.
            torch.cuda._sleep(1)
            # Eager stage is positive too; reserve code 10 between replay
            # plain 0..9 and eager plain 11..13 so it cannot pass as either.
            staged = torch.full(
                (3, 5120), _rank_signature(rank, 10), device=device, dtype=x.dtype
            )
            residual = torch.zeros_like(staged)
            weight = torch.ones_like(staged[0])
            normalized = torch.empty_like(staged)
            fused = dict(inp=staged, residual=residual, weight=weight, out=normalized)
            stage_query = oneshot.query_from_runtime(
                channel,
                surface="OneshotAllReducePool.all_reduce_fused_add_rms_norm",
                call=fused,
            )
            assert stage_query.call["mode"] == "stage_bf16_sentinel"
            stage_plan = oneshot.plan(stage_query, runtime=channel)
            # Exercise both directions of the ordinary/mHC one-hop to RSAG switch.
            rows = 8 if x.shape[0] == 1 else 1
            inp = torch.ones((rows, 5120), device=device, dtype=x.dtype)
            reduced = torch.empty_like(inp)
            query = oneshot.query_from_runtime(
                channel,
                surface="OneshotAllReduce.all_reduce",
                call={"inp": inp, "out": reduced},
            )
            assert query.call["transport"] == (
                "remote_push_full" if rows == 1 else "remote_push_rsag"
            )
            ordinary = oneshot.plan(query, runtime=channel)
            # Default preparation primes the collectives. Bind only until every
            # rank has loaded both plans and agreed on their exact order/shape.
            session = PreparationSession(
                device=device,
                autotune=False,
                prime=False,
                compile_workers=0,
                reclaim_programs=False,
            )
            resources.callback(session.close)
            ranks = tuple(range(channel.world_size))
            result = session.prepare(
                (
                    ordinary.request(
                        name="plain",
                        collective=CollectiveRequirement(key="plain", ranks=ranks),
                        prepare_call=lambda state: oneshot._prepare_plain_call(
                            state, inp=inp, out=reduced
                        ),
                    ),
                    stage_plan.request(
                        name="staged",
                        collective=CollectiveRequirement(key="staged", ranks=ranks),
                        prepare_call=lambda state: oneshot._prepare_fused_call(
                            state, **fused, residual_out=residual, epsilon=1e-6
                        ),
                    ),
                ),
                coordinator=lambda progress: progress.ready_collectives[0].key
                if progress.ready_collectives
                else None,
            )
            resources.callback(result.close)
            graph = torch.cuda.CUDAGraph()
            resources.callback(graph.reset)
            probe = torch.cuda.CUDAGraph()
            resources.callback(probe.reset)
            snapshots = torch.empty((2, 6), device=device, dtype=torch.uint32)
            state = channel._ext._state(channel._ptr)
            assert not state.device_slot_selection and state.eager_slot == 0
            epochs = _lamport_epochs(channel, stream)
            assert epochs == (0, 0, 0)

            def run_plain():
                channel.all_reduce(inp, plan=ordinary, out=reduced)

            def run_stage():
                channel.all_reduce_fused_add_rms_norm(
                    staged,
                    residual,
                    weight,
                    1e-6,
                    plan=stage_plan,
                    out=normalized,
                    residual_out=residual,
                )

            # End 4+bias eager calls with the admitted mHC variant. The natural
            # first graph call must inherit the next host slot at epoch zero.
            plain = (_probe_operation(ordinary), run_plain)
            stage = (_probe_operation(stage_plan), run_stage)
            mhc = (("mhc", tuple(x.shape), bias), run_mhc)
            warmup = (stage,) + (plain,) * (2 + bias) + (mhc,)
            chain = (plain, stage, mhc)
            ops = tuple(op for op, _ in chain)
            sequence.extend((tuple(op for op, _ in warmup), ops))

        def capture_chain(trace):
            for index, (_, run) in enumerate(chain):
                if index == 1 and rank == 1:
                    torch.cuda._sleep(500_000)
                run()
                if trace and index < 2:
                    _snapshot_epochs(channel, stream, snapshots[index].data_ptr())

        for index, (_, run) in enumerate(warmup):
            if run is run_stage:
                _poison((normalized,))
                run()
                _check_tp4_sum(residual, 10)
                assert torch.all(normalized == 1)
            elif run is run_plain:
                # Keep eager signatures distinct from replay steps 0..9.
                inp.fill_(_rank_signature(rank, 10 + index))
                _poison((reduced,))
                run()
                _check_tp4_sum(reduced, 10 + index)
            else:
                _poison(outputs)
                run()
                check_mhc(None, outputs)
            checkpoint(("warm", index))
        assert not state.device_slot_selection and state.eager_slot == 4 + bias
        assert _lamport_epochs(channel, stream) == epochs
        checkpoint("warm complete")
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            capture_chain(False)
        with session.capture(), torch.cuda.graph(probe, stream=stream):
            capture_chain(True)
        assert state.device_slot_selection and state.slot_bias == bias
        assert _lamport_epochs(channel, stream) == epochs
        checkpoint(("mixed captured", wrap, 4, 6))

        def prepare(step):
            inp.fill_(_rank_signature(rank, step))
            staged.fill_(-_rank_signature(rank, step + 1))
            residual.fill_(0.5)

        for steps in ((0,), (1,), (2,), (3,), range(4, 10)):
            trace = len(steps) == 1
            if wrap:
                # Seed only between fully checked batches, never inside a burst.
                epochs = _seed_lamport_wrap(
                    channel, stream, epochs, steps[0] if trace else 0
                )
            records = _queue_probe(
                probe if trace else graph,
                steps,
                x,
                rank,
                (*outputs, reduced, residual, normalized),
                checkpoint=checkpoint,
                prepare=prepare,
                skew=True,
            )
            if trace:
                for words in snapshots.tolist():
                    epochs = _checked_epochs(words, epochs)
            epochs = _lamport_epochs(
                channel, stream, epochs, 1 if trace else 3 * len(steps)
            )
            for step, saved in zip(steps, records, strict=True):
                _check_tp4_sum(saved[4], step)
                _check_tp4_sum(saved[5], step + 1, staged=True)
                assert torch.all(saved[6] == -1)
                check_mhc(step, saved[:4])
            checkpoint(("checked", steps[-1]))


def _ordinary_reference(rank, xs, adds, reduced):
    """Independent one-hop reference; simulated buffers never enter fused mHC."""
    world_size = len(xs)
    device = reduced.device
    packs = reduced.numel() // 8
    ring = _SimulatedLamportRing(
        world_size=world_size, shard_packs=packs + 64, region_packs=128, device=device
    )
    ring.populate_remote_peers(slot=0, target_rank=rank, peer_xs=xs, peer_addends=adds)

    def encoded(src):
        sent = xs[src] if adds is None else xs[src] + adds[src]
        wire = sent.view(torch.int16).clone()
        wire.masked_fill_(wire == 0, -32768)
        return wire.view(torch.int32).flatten()

    # Validate the fused kernel's shared sentinel encoder, even though
    # its *live* stores cannot safely be sampled while a receiver consumes.
    expected = torch.zeros_like(ring.slots[0][rank])
    for peer in range(world_size):
        if peer != rank:
            start = (ring.region_packs + peer * ring.shard_packs) * 4
            expected[start : start + packs * 4].copy_(encoded(peer))
    assert torch.equal(ring.slots[0][rank], expected)
    launcher = get_oneshot_launcher(
        "bfloat16", world_size, rank, True, True, 0, "remote_push_full", 256,
        device.index, has_addend=adds is not None,
    )
    load_programs(launcher)
    actual = torch.empty_like(reduced)
    _poison((actual,))
    launcher(
        ring.peer_table_address, ring.signal_table_address,
        xs[rank].data_ptr(), actual.data_ptr(), packs,
        ring.region_packs, ring.shard_packs, 0, 0, 0, 0, 16,
        addend_address=0 if adds is None else adds[rank].data_ptr(),
    )
    assert torch.equal(actual.view(torch.int16), reduced.view(torch.int16))
    assert ring.epoch_and_arrived(rank) == (1, 0)
    assert not ring.slots[0][rank].any()
    # Check every byte including unused shards and padding against the exact
    # wire encoding, rather than only checking that a peer received something.
    expected.zero_()
    start = (ring.region_packs + rank * ring.shard_packs) * 4
    expected[start : start + packs * 4].copy_(encoded(rank))
    for peer, slot in enumerate(ring.slots[0]):
        if peer != rank:
            assert torch.equal(slot, expected)


def _check_cleared_slots(channel, stream):
    """Read both *local* slots only between collective drain and next vote."""
    state = channel._ext._state(channel._ptr)
    size = 16 * state.plain_payload_ready_region_packs + (
        channel.world_size * state.eager_buffer_bytes
    )
    assert size > 0 and len(state.eager_ptrs) == 2
    addresses = [table[channel.rank] for table in state.eager_ptrs]
    assert abs(addresses[1] - addresses[0]) >= size, "overlapping mHC slots"
    snapshot = torch.empty(size, dtype=torch.uint8, device=channel.device)
    for slot, src in enumerate(addresses):
        assert any(
            buf.local_ptr <= src and src + size <= buf.local_ptr + buf.nbytes
            for buf in channel._owned_buffers
        )
        snapshot.fill_(0xFF)
        channel._ipc.cudaMemcpyAsync(
            snapshot.data_ptr(), src, size, int(stream.cuda_stream)
        )
        stream.synchronize()
        assert not snapshot.any(), f"rank {channel.rank} slot {slot} not cleared"


def _replay_positive(graph, device, step, *, measured, checkpoint):
    # No CUDA allocations, copies, reference work or distributed collectives
    # in the measured interval. The host vote also prevents a peer from
    # entering the next graph while another is still inspecting its slots.
    torch.cuda.synchronize(device)
    if measured:
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert before > 0, "missing CUDA allocation accounting"
    checkpoint(("replay", step, measured))
    graph.replay()
    torch.cuda.synchronize(device)
    if measured:
        after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        assert after == before, (
            f"allocation count changed at replay {step}: {before} -> {after}"
        )
    checkpoint(("complete", step))


def _positive_data(case, tokens, hidden, dtype, device, step, slot):
    if case.kind == "adversarial":
        return _adversarial_inputs(
            tokens, hidden, case.world_size, case.has_addend, device
        )
    if case.kind == "zero-alloc":
        # Keep the old seed schedule in slot 0, but now change inputs on
        # *every* measured replay, and use a distinct payload for slot 1.
        seed = 555 + tokens if step < 0 else 7000 + tokens * 100 + step
        seed += 100000 * slot
    elif case.kind in ("green", "clamp"):
        seed = 12048 if case.kind == "green" else 48192
    else:
        seed = 2026 + hidden + tokens * 17 + case.world_size
    xs, adds, *local = _make_mhc_tensors(
        tokens, hidden, case.world_size, dtype, device, seed=seed
    )
    return xs, adds if case.has_addend else None, *local


def _positive_buffers(rank, data, emit_mxfp8):
    xs, adds, *local = data
    x = torch.empty_like(xs[rank])
    inputs = (
        x,
        torch.empty_like(adds[rank]) if adds is not None else None,
        *(torch.empty_like(t) for t in local),
    )
    outputs = (torch.empty_like(local[0]), torch.empty_like(x))
    if emit_mxfp8:
        outputs += (
            torch.empty_like(x, dtype=torch.uint8),
            x.new_empty((x.size(0), x.size(1) // 32), dtype=torch.uint8),
        )
    return inputs, outputs


def _stage_positive(rank, data, live, actual, post_y, *, oneshot=False, sender=None):
    xs, adds, *local = data
    x, add, *shared = live
    if sender is not None:
        # A real receiver consumes and clears the remote stores. Isolate each
        # source and use identity post coefficients so every receiver exposes
        # every reduced BF16 lane *before* RMSNorm instead of sampling live IPC.
        assert 0 <= sender < len(xs)
        zero = torch.zeros_like(x)
        xs = [v if i == sender else zero for i, v in enumerate(xs)]
        if adds is not None:
            adds = [v if i == sender else zero for i, v in enumerate(adds)]
        local[0] = torch.zeros_like(local[0])
        local[1] = torch.ones_like(local[1])
    x.copy_(xs[rank])
    if adds is not None:
        add.copy_(adds[rank])
    for dst, src in zip(shared, local, strict=True):
        dst.copy_(src)
    reduced = _canonical_bf16_sum(xs, adds)
    if oneshot and sender is None:
        _ordinary_reference(rank, xs, adds, reduced)
    expected = tuple(torch.empty_like(t) for t in actual)
    _poison(actual)
    for t in expected:
        t.view(torch.uint8).fill_(0x7F)
    post_y(reduced, *local, *expected)
    if sender is not None:
        assert torch.equal(
            expected[0].view(torch.int16),
            reduced[:, None].expand_as(expected[0]).view(torch.int16),
        )
    return expected


def _launch_positive(ready, buffers):
    (x, add, *local), (out, y, *quant) = buffers
    ready(
        x,
        *local,
        out,
        y,
        input_addend=add,
        a_values=quant[0] if quant else None,
        a_scales=quant[1] if quant else None,
    )


def _check_positive_outputs(step, actual, expected, emit_mxfp8):
    if emit_mxfp8:
        _check_probe_outputs(step, actual, expected)
    else:
        assert len(actual) == 2
        for tensor, want in zip(actual, expected, strict=True):
            assert torch.equal(tensor.view(torch.int16), want.view(torch.int16)), step


def _run_positive_probe(
    channel_id, channel, device, tokens, hidden, cluster_size, case, checkpoint
):
    from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import _lamport_epochs

    with _agree_probe(channel_id, "positive load") as sequence:
        rank, world = _probe_members(channel, device)
        stream = torch.cuda.current_stream(device)
        alloc = case.kind == "zero-alloc"
        dtype = (
            torch.float32
            if case.kind == "parity"
            and (hidden, world) == (5120, 4)
            and tokens in (7, 16, 64)
            else torch.bfloat16
        )
        assert CLUSTER_AR_MHC_MAX_TOKENS == 256
        assert _split_lagged_mod._CLUSTER_AR_MHC_MAX_ROW_BLOCKS == 128
        assert CLUSTER_AR_MHC_ONESHOT_MAX_TOKENS == 1
        assert supports_cluster_allreduce_post_y_norm(
            device, tokens, hidden, dtype, world
        )
        assert not supports_cluster_allreduce_post_y_norm(
            device, 257, hidden, dtype, world
        )
        # In the green test compile on the full device, then admit exactly
        # those same objects on the partition. No explicit SM override.
        compile_stream = (
            torch.cuda.default_stream(device) if case.kind == "green" else stream
        )
        with torch.cuda.stream(compile_stream):
            runners = _probe_runners(
                rank,
                hidden,
                world,
                cluster_size,
                norm_dtype=dtype,
                has_addend=case.has_addend,
                emit_mxfp8=case.emit_mxfp8,
                release_dependents=alloc or (
                    case.kind == "parity"
                    and tokens in (1, 8, 16, 32, 64, 128, 192, 224, 256)
                ),
                transport=case.transport,
            )
            if cluster_size == 4:
                c1 = compile_cluster_allreduce_post_y_norm(
                    rank, hidden, world, rank, 1e-20, dtype, cluster_size=1,
                    emit_mxfp8=True, has_addend=True, transport="rsag",
                )
                load_programs(c1)
        post_y = compile_cluster_post_y_norm(
            rank, hidden, False, 1e-20, dtype,
            cluster_size=cluster_allreduce_cluster_size(tokens),
            emit_mxfp8=case.emit_mxfp8,
        )
        load_programs(post_y)
        count = 2 if alloc else 1
        initial = [
            _positive_data(case, tokens, hidden, dtype, device, -1, i)
            for i in range(count)
        ]
        buffers = [_positive_buffers(rank, data, case.emit_mxfp8) for data in initial]
        graph = torch.cuda.CUDAGraph()
        state = channel._ext._state(channel._ptr)
        assert not state.device_slot_selection and state.eager_slot == 0
        assert _lamport_epochs(channel, stream) == (0, 0, 0)
        sequence.append((case, tuple(runners), tokens, hidden, cluster_size, count))

    prepare = _split_lagged_mod.prepare_cluster_allreduce_post_y_norm
    if case.kind == "green":
        # The unbound entrypoint deliberately rejects before dispatch. Verify
        # the specific grid rejection through the real collective installer.
        with pytest.raises(RuntimeError, match="group admission failed") as rejection:
            prepare(channel, runners, tokens=128)
        cause = rejection.value.__cause__
        assert isinstance(cause, ValueError) and "<= available SM count" in str(cause)
        checkpoint("oversubscribed partition rejected")
    ready = prepare(channel, runners, tokens=tokens)
    checkpoint("admitted")
    with torch.cuda.graph(graph, stream=stream), observe_programs() as observed:
        for pair in buffers:
            _launch_positive(ready, pair)
    if cluster_size == 4:
        assert observed == set(program_keys(c1)) and len(observed) == 1
    assert state.device_slot_selection and state.slot_bias == 0
    _check_positive_replays(
        graph, channel, stream, case, initial, buffers, post_y, checkpoint
    )
    graph.reset()


def _check_positive_replays(
    graph, channel, stream, case, initial, buffers, post_y, checkpoint
):
    from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import _lamport_epochs

    device, rank, world = channel.device, channel.rank, channel.world_size
    tokens, hidden = initial[0][0][rank].shape
    dtype = initial[0][-1].dtype
    alloc = case.kind == "zero-alloc"
    count = 2 if alloc else 1
    assert len(buffers) == len(initial) == count
    epochs = _lamport_epochs(channel, stream)
    assert epochs == (0, 0, 0)
    checkpoint(("captured", count))
    mode = (
        cluster_allreduce_transport(tokens, world)
        if case.transport == "auto" else case.transport
    )
    if alloc:
        # Verify this allocator actually reports successful allocations before
        # treating a flat cumulative counter as evidence.
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        calibration = torch.empty_like(initial[0][0][rank])
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] > before
        del calibration
    witnesses = world if case.kind == "parity" else 0
    # -1 is the original parity case / unmeasured warm replay. A measured
    # replay always contains two calls, with independent output witnesses.
    for step in range(-1, 25 if alloc else witnesses):
        expected = []
        for i, (live, actual) in enumerate(buffers):
            data = initial[i]
            if alloc and step >= 0:
                fresh = _positive_data(case, tokens, hidden, dtype, device, step, i)
                data = (*fresh[:-1], initial[i][-1])  # preserve fixed norm weights
            expected.append(
                _stage_positive(
                    rank, data, live, actual, post_y,
                    oneshot=not alloc and mode == "oneshot",
                    sender=step if not alloc and step >= 0 else None,
                )
            )
        _replay_positive(
            graph, device, step, measured=alloc and step >= 0, checkpoint=checkpoint
        )
        epochs = _lamport_epochs(channel, stream, epochs, advances=count)
        if step == -1:
            assert epochs == (0, 0, count)
        digest = hashlib.sha256()
        for i, (_, actual) in enumerate(buffers):
            _check_positive_outputs((step, i), actual, expected[i], case.emit_mxfp8)
            if case.kind == "adversarial":
                _check_adversarial_quantization(actual)
            for tensor in actual:
                digest.update(tensor.view(torch.uint8).cpu().numpy())
        _check_cleared_slots(channel, stream)
        checkpoint(("all-rank output", step, epochs, digest.hexdigest()))
    assert epochs == (0, 0, 52 if alloc else 1 + witnesses)
    torch.cuda.synchronize(device)
    checkpoint(("positive drained", epochs))


def _requires_tp4(hidden, tokens, cluster_size, mixed_bias, interleaved):
    # The named clamp probe promises TP4, not standalone M=48 in general.
    return (
        interleaved
        or mixed_bias is not None
        or (hidden, tokens, cluster_size) == (5120, 48, 4)
    )


def _multi_gpu_worker(
    rank: int,
    world_size: int,
    port: int,
    hidden: int,
    tokens: int,
    cluster_size: int | None = None,
    mixed_bias: int | None = None,
    wrap: bool = False,
    interleaved: bool = False,
    case=None,
    *,
    checkpoint,
):
    from b12x.comm.pcie.pcie_oneshot import _transport_policy_contract

    if case is not None and (
        world_size != case.world_size
        or torch.cuda.device_count() != world_size
        or mixed_bias is not None or interleaved or wrap
        or (case.kind != "parity" and (world_size, hidden) != (4, 5120))
    ):
        raise RuntimeError(f"invalid mHC cohort for {case}")
    if _requires_tp4(hidden, tokens, cluster_size, mixed_bias, interleaved) and (
        world_size != 4 or torch.cuda.device_count() != 4
    ):
        raise RuntimeError("unsupported mHC probe: requires four visible ranks")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if (
        torch.cuda.current_device() != rank
        or torch.cuda.get_device_capability(device) != (12, 0)
    ):
        raise RuntimeError(f"mHC probe rank {rank} requires exact SM120")
    green = case is not None and case.kind == "green"
    stream = _green_partition(device) if green else torch.cuda.Stream(device=device)
    policy = _transport_policy_contract(world_size=world_size, device=device)
    if (
        not policy[3]  # no incoming Lamport payload bank
        or world_size not in (2, 4, 8)
        or not 0 <= rank < world_size
        or hidden not in (4096, 5120)
        or type(tokens) is not int
        or cluster_size not in (None, 4)
        or type(interleaved) is not bool
        or (
            interleaved
            and (
                tokens not in (1, 8)
                or (hidden, cluster_size) != (5120, None)
                or wrap
            )
        )
        or type(wrap) is not bool
        or (wrap and mixed_bias is None)
        or (
            mixed_bias is not None
            and (
                type(mixed_bias) is not int
                or mixed_bias not in (0, 1)
                or (world_size, hidden, cluster_size) != (4, 5120, None)
            )
        )
        or not supports_cluster_allreduce_post_y_norm(
            device,
            tokens,
            hidden,
            torch.bfloat16,
            world_size,
            # The predicate checks a literal grid; install the original request
            # below so the runner still has to perform its own clamp.
            cluster_size=(
                None
                if cluster_size is None
                else _safe_cluster_allreduce_size(
                    tokens, cluster_size, None, hidden=hidden
                )
            ),
            stream=stream,
        )
    ):
        raise RuntimeError(f"unsupported mHC probe configuration on rank {rank}")
    # No PG, channel, or operand allocation until *all* ranks are eligible.
    shape = (world_size, hidden, tokens, cluster_size)
    checkpoint(("SM120", shape, mixed_bias, wrap, interleaved, policy))
    if case is not None:
        checkpoint(("positive", case))
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    if (dist.get_rank(), dist.get_world_size()) != (rank, world_size):
        raise RuntimeError("mHC probe group mismatch")
    checkpoint("group")
    max_bytes = max(2 * 1024 * 1024, tokens * hidden * 2)
    switch = case is not None and case.kind == "switch"
    pool = PCIeOneshotAllReducePool.from_process_group(
        process_group=dist.group.WORLD,
        device=device,
        max_input_bytes=max_bytes,
        max_size=max_bytes,
        single_channel=switch,
    )
    channel_id = None if switch else f"fused-mhc:{hidden}:{tokens}:{cluster_size}"
    if not switch:  # A single-channel pool prepares its own shared id.
        pool.prepare_channels((channel_id,))
    with _on_probe_success() as resources:
        resources.enter_context(torch.cuda.stream(stream))
        checkpoint("stream")
        channel = resources.enter_context(
            pool.capture(stream=stream, channel_id=channel_id)
        )
        checkpoint("bound")
        if switch:
            case.run(pool, channel, stream, checkpoint)
        elif case is not None:
            _run_positive_probe(
                channel_id,
                channel,
                device,
                tokens,
                hidden,
                cluster_size,
                case,
                checkpoint,
            )
        else:
            _run_mhc_probe(
                channel_id,
                channel,
                device,
                tokens,
                hidden,
                cluster_size,
                mixed_bias,
                wrap=wrap,
                interleaved=interleaved,
                checkpoint=checkpoint,
            )
        torch.cuda.synchronize(device)
        checkpoint("drained")
    # close() synchronizes, enters distributed barriers and frees IPC exports.
    # Never enter it from a failure path or before every capture context exited.
    checkpoint("unbound")
    pool.close()
    dist.destroy_process_group()


def _probe_members(channel, device):
    rank, world_size = dist.get_rank(), dist.get_world_size()
    if (
        channel.exchange_group is not dist.group.WORLD
        or (channel.rank, channel.world_size) != (rank, world_size)
        or channel.device != device
        or channel._closed
    ):
        raise RuntimeError("mHC probe channel does not match its group")
    return rank, world_size


def _run_mhc_probe(
    channel_id,
    channel,
    device,
    tokens,
    hidden,
    cluster_size,
    mixed_bias,
    *,
    wrap,
    interleaved=False,
    checkpoint,
):
    with _agree_probe(channel_id, "load") as sequence:
        rank, world_size = _probe_members(channel, device)
        stream = torch.cuda.current_stream(device)
        all_xs, all_addends, residual, prev_post, prev_comb, pre_mix, norm_weight = (
            _make_mhc_tensors(
                tokens,
                hidden,
                world_size,
                torch.bfloat16,
                device,
                seed=9100 + tokens if interleaved else 4242 + hidden + tokens,
            )
        )
        if mixed_bias is not None:
            # Negative-zero residual terms expose a leaked wire sign in out.
            residual[:, :, :2] = -0.0
            residual[:, :, 3] = -0.0
            for peer, (source, extra) in enumerate(
                zip(all_xs, all_addends, strict=True)
            ):
                source[:, 0] = -0.0 if peer % 2 else 0.0
                source[:, 1] = -1.0 if peer % 2 else 1.0
                source[:, 3] = -0.0
                extra[:, :2] = -0.0
                extra[:, 3] = -0.0
        if not interleaved:
            # Force an all-zero MXFP8 group independent of the random input.
            norm_weight[:32].zero_()
        x = all_xs[rank].clone()
        addend = all_addends[rank].clone()
        out = torch.empty_like(residual)
        y = torch.empty_like(x)
        a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
        a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

        runners = _probe_runners(rank, hidden, world_size, cluster_size)
        post_y_runner = compile_cluster_post_y_norm(
            rank,
            hidden,
            False,
            1e-20,
            torch.bfloat16,
            cluster_size=cluster_allreduce_cluster_size(tokens),
            emit_mxfp8=True,
        )
        load_programs(post_y_runner)
        out_ref = torch.empty_like(residual)
        y_ref = torch.empty_like(x)
        av_ref = torch.empty_like(a_values)
        as_ref = torch.empty_like(a_scales)

        sequence.append(
            ("mhc", tuple(runners), tokens, hidden, cluster_size, mixed_bias, interleaved)
        )

    # The installed API also agrees on the actual selected cluster, transport,
    # storage and slot phase. One explicit stream owns admission through replay.
    ready = _split_lagged_mod.prepare_cluster_allreduce_post_y_norm(
        channel, runners, tokens=tokens
    )

    def run_mhc():
        ready(
            x,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            input_addend=addend,
            a_values=a_values,
            a_scales=a_scales,
        )

    outputs = (out, y, a_values, a_scales)

    def check_mhc(step, actual):
        if step is not None:
            # Reconstruct the marker independently of the producer's encoder.
            bases = (0, 4, 12, 28, 32, 36, 44, 60)
            for peer, source in enumerate(all_xs):
                source[:, 2::8].fill_(bases[peer] + 0.25 * (step + 1))
        post_y_runner(
            _canonical_bf16_sum(all_xs, all_addends),
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out_ref,
            y_ref,
            a_values=av_ref,
            a_scales=as_ref,
        )
        _check_probe_outputs(step, actual, (out_ref, y_ref, av_ref, as_ref))
        if not interleaved:
            assert torch.all(actual[3][:, 0] == 127)
            assert not torch.any(actual[2][:, :32] & 0x7F)

    if interleaved:
        inputs = (x, addend, residual, prev_post, prev_comb, pre_mix, norm_weight)
        _interleaved_oneshot_replay(
            channel_id,
            channel,
            run_mhc,
            check_mhc,
            post_y_runner,
            inputs,
            outputs,
            0 if mixed_bias is None else mixed_bias,
            checkpoint,
        )
        return

    if mixed_bias is not None:
        _mixed_tp4_replay(
            channel_id,
            channel,
            run_mhc,
            check_mhc,
            x,
            outputs,
            mixed_bias,
            wrap,
            checkpoint,
        )
        return

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run_mhc()
    state = channel._ext._state(channel._ptr)
    assert state.device_slot_selection and state.slot_bias == 0
    records = _queue_probe(graph, range(10), x, rank, outputs, checkpoint=checkpoint)
    stream.synchronize()
    for step, actual in enumerate(records):
        check_mhc(step, actual)
    checkpoint("checked")
    graph.reset()


def _live_rank(rank, *args, checkpoint):
    # Retain torch.spawn's Linux parent-death protection, even in a stuck kernel.
    import multiprocessing as mp
    import signal

    from torch.multiprocessing import _prctl_pr_set_pdeathsig

    _prctl_pr_set_pdeathsig(signal.SIGKILL)
    if not mp.parent_process().is_alive():
        raise RuntimeError("mHC probe lost its supervisor")
    _multi_gpu_worker(rank, *args, checkpoint=checkpoint)


# Reaping the children does not prove IPC quiescence. Even a caller catching
# pytest.exit must not start another cohort or touch the devices after failure.
_live_blocked = False
_LIVE_HOLD = "mHC probes blocked: verify IPC quiescence before device reuse"


def _run_required_probe(*args, **kwargs):
    """Opt-in is an execution request, not a best-effort discovery run."""
    try:
        _run_live_probe(*args, **kwargs)
    except pytest.skip.Exception as exc:
        pytest.fail(f"requested SM120 mHC cohort unavailable: {exc}")


def _run_live_probe(
    hidden,
    tokens,
    cluster_size=None,
    mixed_bias=None,
    wrap=False,
    *,
    interleaved=False,
    case=None,
):
    from tests.experimental.b12x.norm._mhc_probe_workers import supervise

    global _live_blocked
    if _live_blocked:
        pytest.exit(_LIVE_HOLD, returncode=1)
    if not __debug__ or os.getenv("PYTEST_XDIST_WORKER"):
        pytest.exit("mHC probes require serial, unoptimized pytest", returncode=1)
    try:
        _sm120_required()
        world_size = torch.cuda.device_count()
        tp4 = _requires_tp4(hidden, tokens, cluster_size, mixed_bias, interleaved)
        if case is not None and world_size != case.world_size:
            pytest.skip(f"requires TP{case.world_size}, got world size: {world_size}")
        if world_size not in (2, 4, 8) or (tp4 and world_size != 4):
            pytest.skip(f"unsupported mHC probe world size: {world_size}")
        if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(world_size)):
            pytest.skip("all visible GPUs must be SM120")
        _live_blocked = True
        args = (world_size, _free_port(), hidden, tokens, cluster_size, mixed_bias, wrap)
        if case is not None:
            args += (interleaved, case)
        elif interleaved:
            args += (True,)
        supervise(_live_rank, world_size, args)
    except BaseException as exc:
        # Only a deliberate eligibility skip before cohort startup is benign.
        if not _live_blocked and isinstance(exc, pytest.skip.Exception):
            raise
        _live_blocked = True
        pytest.exit(f"{_LIVE_HOLD}: {exc!r}", returncode=1)
    else:
        _live_blocked = False


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a multi-GPU SM120 host to run live multi-rank PCIe test",
)
@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16, 24, 48, 64, 128, 192, 256])
def test_cluster_allreduce_post_y_norm_live_multi_gpu(hidden: int, tokens: int):
    _run_required_probe(hidden, tokens)


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a multi-GPU SM120 host to run live multi-rank PCIe test",
)
def test_cluster_allreduce_post_y_norm_live_multi_gpu_c4_m48_clamp():
    """Verify unmodified cluster_size=4 caller at M=48 clamps to cs=1 live across 4 GPUs (B6_W8)."""
    _run_required_probe(5120, 48, cluster_size=4)


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a four-GPU SM120 host",
)
@pytest.mark.parametrize("tokens", [1, 2, 4, 5, 8, 128, 129, 256])
@pytest.mark.parametrize("bias", [0, 1])
@pytest.mark.parametrize("wrap", [False, True], ids=["natural", "wrap"])
def test_tp4_mixed_lamport_wrap_replay(tokens, bias, wrap):
    _run_required_probe(5120, tokens, mixed_bias=bias, wrap=wrap)


def test_cluster_allreduce_post_y_norm_orders_cluster_and_cta_sync_before_pdl_release():
    """Distinguish the opt-in early PDL release from the normal cluster drain."""
    src = inspect.getsource(_split_lagged_mod.ClusterMhcAllReducePostYNorm.kernel)
    early, work, _ = src.split("cute.arch.griddepcontrol_launch_dependents()")
    early_guard = (
        "self.use_pdl and self.release_dependents and self.early_release_dependents"
    )
    assert (
        early.rindex("plain_graph_epoch_arrive(")
        < early.rindex(early_guard)
        < early.rindex("cute.arch.sync_threads()")
    )
    assert (
        work.rindex("self._run_row(")
        < work.rindex("cute.arch.cluster_wait()")
        < work.rindex("not (self.use_pdl and self.early_release_dependents)")
        < work.rindex("cute.arch.sync_threads()")
    )


def test_cluster_allreduce_post_y_norm_uses_lamport_graph_epoch_offsets():
    """ClusterMhcAllReducePostYNorm must share _LAMPORT_GRAPH_* counters with OneshotLaunch."""
    src = inspect.getsource(_split_lagged_mod.ClusterMhcAllReducePostYNorm.kernel)
    assert "_LAMPORT_GRAPH_EPOCH_OFFSET" in src
    assert "_LAMPORT_GRAPH_ARRIVED_OFFSET" in src
    assert "_PLAIN_GRAPH_EPOCH_OFFSET" not in src
    assert "_PLAIN_GRAPH_ARRIVED_OFFSET" not in src
    assert _LAMPORT_GRAPH_EPOCH_OFFSET == _PLAIN_GRAPH_EPOCH_OFFSET + 8
    assert _LAMPORT_GRAPH_ARRIVED_OFFSET == _LAMPORT_GRAPH_EPOCH_OFFSET + 4


def test_cluster_allreduce_post_y_norm_rejects_unadmitted_capture_single_gpu():
    """Loading the fused runner does not authorize a single-rank graph launch."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    tokens, hidden, world_size = 1, 5120, 4
    shard_packs = tokens * (hidden // 8) + 64
    region_packs = 128

    ring = _SimulatedLamportRing(
        world_size=world_size,
        shard_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )
    fused_runner = compile_cluster_allreduce_post_y_norm(
        ordinal,
        hidden,
        world_size,
        0,
        1e-20,
        torch.bfloat16,
        emit_mxfp8=True,
        has_addend=True,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=True,
        transport="auto",
    )
    load_programs(fused_runner)
    mhc_xs, mhc_adds, residual, prev_post, prev_comb, incoming, norm_weight = (
        _make_mhc_tensors(tokens, hidden, world_size, torch.bfloat16, device, seed=8102)
    )
    out = torch.empty_like(residual)
    y = torch.empty_like(mhc_xs[0])
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _poison((out, y, a_values, a_scales))
        with pytest.raises(
            RuntimeError, match="fused mHC requires group residency admission"
        ):
            fused_runner(
                ring.peer_table_address,
                ring.signal_table_address,
                mhc_xs[0],
                residual,
                prev_post,
                prev_comb,
                incoming,
                norm_weight,
                out,
                y,
                shard_packs=shard_packs,
                payload_ready_region_packs=region_packs,
                input_addend=mhc_adds[0],
                a_values=a_values,
                a_scales=a_scales,
                stream=stream,
            )

    torch.cuda.synchronize(device)
    assert ring.epoch_and_arrived(0) == (0, 0)
    assert ring.plain_epoch_and_arrived(0) == (0, 0)

    # Never replay a graph containing an unadmitted operation.
    graph.reset()


def _prepare_lamport_oneshot_plan(prepared: ExitStack, channel, inp, out):
    from b12x.comm.pcie._oneshot_preparation import (
        _prepare_plain_call,
        plan as oneshot_plan,
        query_from_runtime,
    )
    from b12x.preparation import (
        CollectiveRequirement,
        PreparationSession,
    )

    surface = "OneshotAllReduce.all_reduce"
    query = query_from_runtime(channel, surface=surface, call={"inp": inp, "out": out})
    assert channel.world_size == 4 and channel._sentinel_supported
    assert query.call["stage_input"] and query.call["payload_ready_region_packs"] > 0
    assert query.call["transport"] == (
        "remote_push_full" if inp.shape[0] == 1 else "remote_push_rsag"
    )
    declaration = oneshot_plan(query, runtime=channel)
    collective = CollectiveRequirement(
        key=surface, ranks=tuple(range(channel.world_size))
    )
    session = prepared.enter_context(
        PreparationSession(
            device=inp.device,
            autotune=False,
            prime=False,
            compile_workers=0,
            reclaim_programs=False,
        )
    )
    request = declaration.request(
        name=surface,
        collective=collective,
        prepare_call=lambda state: _prepare_plain_call(state, inp=inp, out=out),
    )
    result = session.prepare(
        (request,),
        coordinator=lambda progress: (
            collective.key if progress.ready_collectives else None
        ),
    )
    prepared.enter_context(result)
    return session, declaration


_INTERLEAVED_REPLAYS = 64


def _interleaved_payloads(step, tokens, hidden, device):
    xs, adds, residual, post, comb, incoming, weight = _make_mhc_tensors(
        tokens, hidden, 4, torch.bfloat16, device, seed=12000 + tokens * 100 + step
    )
    first = [torch.randn_like(x) for x in xs]
    last = [torch.randn_like(x) for x in xs]
    # Each peer owns one lane of every pack. The two AR tags are disjoint
    # negative ranges; mHC adds two positive tags. Even a single stale term
    # changes a lane exactly (integer numerators <= 192, divided by 64).
    lo, hi = (step + 1) / 64, (step + 65) / 64
    for peer, sources in enumerate(zip(first, xs, adds, last, strict=True)):
        for source, tag in zip(sources, (-lo, lo, hi, -hi), strict=True):
            source.unflatten(-1, (-1, 8))[..., :4].zero_()
            source[:, peer::8].fill_(tag)
            source[:, 4].fill_(-0.0)
            source[:, 5].fill_(-1.0 if peer % 2 else 1.0)
        adds[peer][:, 5].fill_(-0.0)
    # Make the exact reduced tags visible in out[:, 0], even before RMSNorm.
    post[:, 0].fill_(1)
    residual.unflatten(-1, (-1, 8))[..., :4].zero_()
    residual[:, :, 4:6].fill_(-0.0)
    # Encode the six replay bits after normalization too. All seven groups
    # have the same positive marker as their sole nonzero weighted lane.
    # Relative to group 0, a set bit flips the sign of y and E4M3 and adds
    # four to the E8M0 exponent, independent of the random row RMS.
    weight[: 7 * 32].zero_()
    weight[0].fill_(1)
    for bit in range(6):
        weight[(bit + 1) * 32].fill_(-16 if step & (1 << bit) else 1)
    return (first, xs, adds, last), (residual, post, comb, incoming, weight)


def _interleaved_case(step, rank, post_y_runner, outputs):
    out, y, values, scales = (torch.empty_like(t) for t in outputs)
    sources, local = _interleaved_payloads(step, *y.shape, y.device)
    first, xs, adds, last = sources
    post_y_runner(
        _canonical_bf16_sum(xs, adds), *local, out, y, a_values=values, a_scales=scales
    )
    inputs = (first[rank], xs[rank], adds[rank], last[rank], *local)
    expected = (
        _canonical_bf16_sum(first),
        _canonical_bf16_sum(last),
        out,
        y,
        values,
        scales,
    )
    return inputs, expected


def _check_interleaved(step, actual, expected):
    for name, result, ref in zip(("AR1", "AR2"), actual[:2], expected[:2], strict=True):
        assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8)), (
            f"{name} mismatch at step {step}"
        )
    _check_probe_outputs(step, actual[2:], expected[2:])


def _interleaved_oneshot_replay(
    channel_id,
    channel,
    run_mhc,
    check_mhc,
    post_y_runner,
    inputs,
    outputs,
    bias,
    checkpoint,
):
    mhc_x, mhc_add, *local = inputs
    tokens, hidden = mhc_x.shape
    rank, device = channel.rank, channel.device
    stream = torch.cuda.current_stream(device)
    steps = range(_INTERLEAVED_REPLAYS)
    with _on_probe_success() as prepared:
        with _agree_probe(channel_id, "interleaved setup") as sequence:
            from tests.experimental.b12x.comm.test_pcie_twoshot_bf16 import (
                _checked_epochs,
                _lamport_epochs,
                _snapshot_epochs,
            )

            ar_x1, ar_x2, ar_out1, ar_out2 = (torch.empty_like(mhc_x) for _ in range(4))
            live_inputs = (ar_x1, mhc_x, mhc_add, ar_x2, *local)
            live_outputs = (ar_out1, ar_out2, *outputs)
            torch.cuda._sleep(1)
            session, ar_plan = _prepare_lamport_oneshot_plan(
                prepared, channel, ar_x1, ar_out1
            )
            graph = torch.cuda.CUDAGraph()
            prepared.callback(graph.reset)
            state = channel._ext._state(channel._ptr)
            assert not state.device_slot_selection and state.eager_slot == 0
            epochs = _lamport_epochs(channel, stream)
            assert epochs == (0, 0, 0)
            snapshots = torch.full(
                (len(steps), 6), 0xFFFFFFFF, dtype=torch.uint32, device=device
            )
            pointers = [row.data_ptr() for row in snapshots]
            # Keep only local inputs and independent references, not all TP4
            # sources. At M=8 the 64 cases plus saved results total <120 MiB.
            cases = [
                _interleaved_case(step, rank, post_y_runner, outputs) for step in steps
            ]
            ordinary = _probe_operation(ar_plan)
            mhc = ("mhc", tokens, hidden, bias)
            if bias:
                sequence.append(("eager", mhc))
            sequence.extend((("first", ordinary), mhc, ("last", ordinary)))

        # Inherit bias 1 naturally from one admitted eager operation; never
        # change the channel state by hand. Bias 0 captures without priming.
        if bias:
            _poison(outputs)
            run_mhc()
            # Eager inputs are independent of the 64 marked graph inputs.
            check_mhc(None, outputs)
        assert not state.device_slot_selection and state.eager_slot == bias
        _lamport_epochs(channel, stream, epochs, advances=0)
        checkpoint(("interleaved ready", bias))
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            channel.all_reduce(ar_x1, plan=ar_plan, out=ar_out1)
            run_mhc()
            channel.all_reduce(ar_x2, plan=ar_plan, out=ar_out2)
        assert state.device_slot_selection and state.slot_bias == bias
        _lamport_epochs(channel, stream, epochs, advances=0)

        def prepare(step):
            for dst, src in zip(live_inputs, cases[step][0], strict=True):
                dst.copy_(src)

        def vote():
            stream.synchronize()
            checkpoint(("interleaved captured", bias, len(steps), 3))

        def replay(step):
            graph.replay()
            # D2D only, after all three producers. No trace nodes or host
            # rendezvous between the operations of the graph under test.
            _snapshot_epochs(channel, stream, pointers[step])

        records = _queue_burst(
            steps,
            rank,
            live_outputs,
            prepare=prepare,
            replay=replay,
            vote=vote,
            skew=True,
        )
        stream.synchronize()
        for step, saved, words in zip(steps, records, snapshots.tolist(), strict=True):
            epochs = _checked_epochs(words, epochs, advances=3)
            _check_interleaved(step, saved, cases[step][1])
        assert epochs == (0, 0, 3 * len(steps))
        _lamport_epochs(channel, stream, epochs, advances=0)
        torch.cuda.synchronize(device)
        checkpoint("interleaved drained")


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="set B12X_RUN_PCIE_ONESHOT_TEST=1 on a four-GPU SM120 host",
)
@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("bias", [0, 1])
def test_cluster_allreduce_post_y_norm_interleaved_oneshot_live_multi_gpu(tokens, bias):
    """Check every AR → mHC → AR replay on one admitted TP4 channel."""
    _run_required_probe(5120, tokens, mixed_bias=bias, interleaved=True)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_interleaved_probe_requires_four_visible_ranks(monkeypatch, world):
    from tests.experimental.b12x.norm import _mhc_probe_workers as workers

    starts = []
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setitem(globals(), "_live_blocked", False)
    monkeypatch.setitem(globals(), "_sm120_required", lambda: None)
    monkeypatch.setitem(globals(), "_free_port", lambda: 0)
    monkeypatch.setitem(globals(), "_live_rank", None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: world)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: pytest.fail("set device"))
    monkeypatch.setattr(workers, "supervise", lambda *args: starts.append(args))
    if world != 4:
        with pytest.raises(pytest.skip.Exception, match="world size"):
            _run_live_probe(5120, 1, interleaved=True)
        for requested in (world, 4):
            with pytest.raises(RuntimeError, match="four visible ranks"):
                _multi_gpu_worker(
                    0, requested, 0, 5120, 1, interleaved=True, checkpoint=starts.append
                )
        assert not starts
    else:
        for bias in (0, 1):
            _run_live_probe(5120, 8, mixed_bias=bias, interleaved=True)
            assert starts.pop() == (None, 4, (4, 0, 5120, 8, None, bias, False, True))


def test_interleaved_pack_tags_survive_bf16_and_same_slot_substitution():
    # One lane per peer in *every* 16-byte pack. Check tags after the local
    # add and the rank fold, not just uniqueness of the generation seeds.
    assert _INTERLEAVED_REPLAYS == 64
    history = {}
    for step in range(_INTERLEAVED_REPLAYS):
        (first, xs, adds, last), local = _interleaved_payloads(step, 2, 256, "cpu")
        # Check replay identity survives BF16, FP8 and scale rounding for
        # nontrivial common normalized marker magnitudes (two different rows).
        y = (torch.tensor([[0.63], [1.39]]) * local[-1]).bfloat16()
        scales = _probe_scale_bytes(y)
        values = (y.float() * torch.exp2(127 - scales.float()).repeat_interleave(32, 1))
        values = values.to(torch.float8_e4m3fn).view(torch.uint8)
        bits = torch.tensor([(step >> bit) & 1 for bit in range(6)])
        assert torch.all(y[:, 32:224:32].signbit() == bits)
        assert torch.all((values[:, 32:224:32] >> 7) == bits)
        assert torch.all(scales[:, 1:7] - scales[:, :1] == 4 * bits)
        lanes = (
            torch.stack(first),
            torch.stack(xs) + torch.stack(adds),
            torch.stack(last),
        )
        tags = (-(step + 1), 2 * step + 66, -(step + 65))
        for terms, tag in zip(lanes, tags, strict=True):
            got = terms.unflatten(-1, (-1, 8))[..., :4]
            want = torch.eye(4, dtype=terms.dtype) * (tag / 64)
            assert torch.all(got == want[:, None, None, :])
            folded = _canonical_bf16_sum(list(terms))
            assert torch.all(folded.unflatten(-1, (-1, 8))[..., :4] == tag / 64)
            assert not folded.view(torch.int16)[:, 4:6].any()
        if step >= 2:
            for current, stale in zip(lanes, history[step % 2], strict=True):
                correct = _canonical_bf16_sum(list(current))
                for peer in range(4):
                    wrong = list(current)
                    wrong[peer] = stale[peer]
                    diff = _canonical_bf16_sum(wrong) != correct
                    assert diff.unflatten(-1, (-1, 8)).any(-1).all()
        history[step % 2] = lanes


def test_interleaved_burst_keeps_every_output_and_rejects_mutants(monkeypatch):
    events = []
    outputs = tuple(torch.empty(1, 32, dtype=torch.bfloat16) for _ in range(4)) + (
        torch.empty(1, 32, dtype=torch.uint8),
        torch.empty(1, 1, dtype=torch.uint8),
    )
    expected = []
    for step in range(64):
        first, last, out, y, values, scales = (torch.zeros_like(t) for t in outputs)
        for i, tensor in enumerate((first, last, out, values), start=1):
            tensor[:, 1:].fill_(step + i)
        y.fill_(2.0 ** (step - 32))
        scales.copy_(_probe_scale_bytes(y))
        expected.append((first, last, out, y, values, scales))

    def replay(step):
        events.append(("replay", step))
        for live, ref in zip(outputs, expected[step], strict=True):
            assert torch.all(live.view(torch.uint8) == 0xFF)
            live.copy_(ref)

    monkeypatch.setattr(torch.cuda, "_sleep", lambda _: events.append("delay"))
    records = _queue_burst(
        range(64), 2, outputs, prepare=events.append, replay=replay,
        vote=lambda: events.append("vote"), skew=True,
    )
    ordered = []
    for step in range(64):
        ordered.append(step)
        if step == 0:
            ordered.append("vote")
        if step % 4 == 2:
            ordered.append("delay")
        ordered.append(("replay", step))
        _check_interleaved(step, records[step], expected[step])
    assert events == ordered
    # Replay 4 used to go unchecked. Substitute replay 2 (same slot), leave
    # every other output and the epoch untouched, and also flip just ±0.
    for index, name in enumerate(("AR1", "AR2", "out", "y", "values", "scales")):
        saved = records[4][index]
        saved.copy_(records[2][index])
        with pytest.raises(AssertionError, match=f"{name} mismatch at step 4"):
            _check_interleaved(4, records[4], expected[4])
        saved.copy_(expected[4][index])
        if index < 2:
            saved[:, 0] = -0.0
            with pytest.raises(AssertionError, match=f"{name} mismatch at step 4"):
                _check_interleaved(4, records[4], expected[4])
            saved[:, 0] = 0.0
