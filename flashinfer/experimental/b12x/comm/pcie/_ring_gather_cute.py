"""Neighbor-only byte gather using the DCP channel's banks and paired flags."""

import os

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_v4_u32,
    st_global_v4_u32,
)
from ._cute_intrinsics import (
    graph_epoch_arrive_serialized,
    ld_relaxed_gpu_u32,
    sync_threads_after_u32,
)
from ._dcp_a2a_cute import (
    _GRAPH_ARRIVED_INDEX,
    _GRAPH_EPOCH_INDEX,
    _MAX_BLOCKS,
    _copy_16b,
)
from ._dcp_cute_common import (
    _FLAG_STRIDE,
    _MAX_RANKS,
    _load_acquire_sys_u32,
    _store_relaxed_sys_u32,
    _threadfence_sys,
)
from ._runtime_gather_cute import SelectedGather
from ._recursive_gather_cute import _lr4_flag, _run_lane_ring4_sw4_tp16

_SM89_TP8_RING_ORDER = (0, 1, 2, 3, 5, 7, 6, 4)


def _resolve_sm89_tp8_ring_order() -> tuple[int, ...]:
    """Resolve ``B12X_PCIE_DMA_RING_ORDER`` for SM89 TP8 1D rings.

    Falls back to ``_SM89_TP8_RING_ORDER`` ``(0, 1, 2, 3, 5, 7, 6, 4)`` when unset
    and validates that explicit overrides form a permutation of ``0..7``.
    """
    raw = os.getenv("B12X_PCIE_DMA_RING_ORDER", "").strip()
    if not raw:
        return _SM89_TP8_RING_ORDER
    try:
        parsed = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    except ValueError as exc:
        raise ValueError(
            f"B12X_PCIE_DMA_RING_ORDER must be comma-separated ints, got {raw!r}"
        ) from exc
    if len(parsed) != 8 or set(parsed) != set(range(8)):
        raise ValueError(
            f"B12X_PCIE_DMA_RING_ORDER must be a permutation of 0..7, got {parsed!r}"
        )
    return parsed
_SM89_TP8_SOCKETS = ((0, 1, 2, 3), (4, 6, 5, 7))
_SM89_TP8_DEFAULT_SOCKET_RINGS = ((0, 1, 2, 3), (4, 5, 6, 7))
_SM89_TP8_DEFAULT_TWIN_MAP = (4, 6, 5, 7, 0, 2, 1, 3)
# Measured on 8x RTX 4090 D dual-socket PCIe Gen4: 4-twin cross-socket Stage 0
# stays fast <= 1.5 MiB/shard (4 hops vs 7 hops), while larger per-rank shards
# (e.g. 512x16x192 = 3.0 MiB, 4096x16x192 = 24.0 MiB) saturate the shared
# ~24 GB/s/dir xGMI bridge across 4 parallel twins (~6 GB/s/twin). Above 1.5 MiB
# per shard, flat-contiguous 4x-unrolled 1D 8-GPU ring sends only 1 stream/dir
# across xGMI (3->5, 4->0) at full ~21+ GB/s overlapped with intra-socket hops.
_SM89_TP8_RING_GATHER_HIER_MAX_SHARD_BYTES = 1536 << 10
# Measured 8x RTX 4090 D dual-socket PCIe Gen4 crossover:
# - <= 128 KiB/shard (64 KiB: 59.4 vs 85.0 us, 1.43x): bidir_ring
# - 129..384 KiB/shard (256 KiB: 129.2 vs 131.1/204.8 us): W11C hier4x2
# - 385 KiB..2.0 MiB/shard (512 KiB: 208.1 vs 586.8 us 2.82x; 1.25 MiB kv_gather:
#   503.8 vs 603.1 us 1.20x): bidir_ring
# - > 2.0 MiB/shard (3 MiB: 1095.7 vs 1194.0 us; 24 MiB: 8714.8 vs 9641.0 us):
#   W11C ring_flat (20.2 GB/s).
_SM89_TP8_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES = -1
_SM89_TP8_RING_GATHER_W13B_SMALL_BIDIR_MAX_BYTES = 128 << 10
_SM89_TP8_RING_GATHER_W13B_MID_HIER_MAX_BYTES = 384 << 10
_SM89_TP8_RING_GATHER_W13B_BIDIR_MAX_BYTES = 2048 << 10


def _resolve_ring_gather_w11c_config() -> tuple[str, int]:
    """Resolve ``B12X_RING_GATHER_W11C`` mode and Hier4x2 shard-byte crossover.

    Modes:
    - ``"off"`` (``0``/``false``): Wave 10A behavior (Hier4x2 at all sizes).
    - ``"auto"`` (default / ``1``/``true``): Hier4x2 <= max_shard_bytes,
      flat-contiguous 4x-unrolled 1D 8-GPU ring > max_shard_bytes.
    - ``"ring_flat"`` (``flat``): force flat-contiguous 1D 8-GPU ring at all sizes.
    - ``"hier"`` (``hier4x2``): force Hier4x2 at all sizes.
    """
    raw = os.getenv("B12X_RING_GATHER_W11C", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on", "auto"):
        mode = "auto"
    elif raw in ("0", "false", "no", "off"):
        mode = "off"
    elif raw in ("ring_flat", "flat", "ring1d_flat"):
        mode = "ring_flat"
    elif raw in ("hier", "hier4x2"):
        mode = "hier"
    else:
        raise ValueError(
            "B12X_RING_GATHER_W11C must be 1/auto, 0/off, ring_flat, or hier; "
            f"got {raw!r}"
        )
    raw_cap = os.getenv("B12X_RING_GATHER_HIER4X2_MAX_SHARD_BYTES", "").strip()
    if not raw_cap:
        max_shard_bytes = _SM89_TP8_RING_GATHER_HIER_MAX_SHARD_BYTES
    else:
        max_shard_bytes = int(raw_cap)
        if max_shard_bytes < 0:
            raise ValueError(
                "B12X_RING_GATHER_HIER4X2_MAX_SHARD_BYTES must be non-negative, "
                f"got {max_shard_bytes}"
            )
    return mode, max_shard_bytes


def _resolve_ring_gather_w13b_config(*, w11c_mode: str) -> tuple[str, int]:
    """Resolve ``B12X_RING_GATHER_W13B`` bidirectional mode and shard-byte crossover.

    Modes:
    - ``"auto"`` (default / ``1``/``true``): ``_run_hier4x2_bidir_sm89`` <=
      ``w13b_hier_max_shard_bytes``, ``_run_ring_bidir_sm89`` > threshold.
    - ``"bidir_ring"`` (``ring``/``ring_bidir``): force 4-hop CW + 3-hop CCW
      bidirectional 1D 8-GPU ring at all sizes.
    - ``"bidir_hier"`` (``hier``/``hier_bidir``): force Stage 0 4-twin + 2-hop
      bidirectional 4-GPU intra-socket ring at all sizes.
    - ``"off"`` (``0``/``false``): disable Wave 13B and delegate to Wave 11C.

    When ``B12X_RING_GATHER_W13B`` is unset and ``B12X_RING_GATHER_W11C`` is
    explicitly overridden to a non-auto mode (``0``/``off``/``ring_flat``/``hier``),
    Wave 13B yields to the explicit Wave 11C override.
    """
    raw = os.getenv("B12X_RING_GATHER_W13B", "").strip().lower()
    if not raw:
        w11c_explicit = os.getenv("B12X_RING_GATHER_W11C", "").strip().lower()
        if w11c_explicit and w11c_mode != "auto":
            mode = "off"
        else:
            mode = "auto"
    elif raw in ("1", "true", "yes", "on", "auto"):
        mode = "auto"
    elif raw in ("0", "false", "no", "off"):
        mode = "off"
    elif raw in ("bidir_ring", "ring_bidir", "ring"):
        mode = "bidir_ring"
    elif raw in ("bidir_hier", "hier_bidir", "hier4x2_bidir", "hier"):
        mode = "bidir_hier"
    else:
        raise ValueError(
            "B12X_RING_GATHER_W13B must be auto/1, bidir_ring, bidir_hier, or off/0; "
            f"got {raw!r}"
        )
    raw_cap = os.getenv("B12X_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES", "").strip()
    if not raw_cap:
        max_shard_bytes = _SM89_TP8_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES
    else:
        max_shard_bytes = int(raw_cap)
        if max_shard_bytes < 0:
            raise ValueError(
                "B12X_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES must be non-negative, "
                f"got {max_shard_bytes}"
            )
    return mode, max_shard_bytes


def _resolve_hier4x2_ring_config() -> tuple[
    bool,
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    tuple[int, ...],
]:
    """Resolve Hier4x2 enablement, socket rings, and twin bijection for TP8 gathers.

    Matches ``pcie_dma.py`` and ``_oneshot_cute.py`` conventions:
    - ``B12X_PCIE_DMA_HIER4X2``: ``0``/``off``/``false`` disables Hier4x2 and
      falls back to the 1D 8-GPU ring; ``auto`` (default) or ``1`` enables it.
    - ``B12X_PCIE_DMA_TWIN_PAIRS``: default ``0:4,1:6,2:5,3:7``.
    - ``B12X_PCIE_DMA_SOCKET_RINGS``: default ``0,1,2,3;4,5,6,7``.
    """
    raw_mode = os.getenv("B12X_PCIE_DMA_HIER4X2", "").strip().lower()
    enabled = raw_mode not in ("0", "off", "false", "no", "ring1d", "flat")

    raw_twins = os.getenv("B12X_PCIE_DMA_TWIN_PAIRS", "").strip()
    if not raw_twins:
        pairs = ((0, 4), (1, 6), (2, 5), (3, 7))
    else:
        parsed_pairs: list[tuple[int, int]] = []
        for token in raw_twins.split(","):
            tok = token.strip()
            if not tok:
                continue
            sep = ":" if ":" in tok else "-" if "-" in tok else None
            if sep is None:
                raise ValueError(
                    f"B12X_PCIE_DMA_TWIN_PAIRS entry {tok!r} must use 'a:b' format"
                )
            parts = [p.strip() for p in tok.split(sep)]
            if len(parts) != 2:
                raise ValueError(
                    f"B12X_PCIE_DMA_TWIN_PAIRS entry {tok!r} must have two rank ints"
                )
            parsed_pairs.append((int(parts[0]), int(parts[1])))
        pairs = tuple(parsed_pairs)
    flat = [r for pair in pairs for r in pair]
    if len(pairs) != 4 or len(flat) != 8 or set(flat) != set(range(8)):
        raise ValueError(
            f"B12X_PCIE_DMA_TWIN_PAIRS must contain 4 disjoint pairs covering 0..7, got {pairs!r}"
        )
    twin_list = [-1] * 8
    for a, b in pairs:
        twin_list[a] = b
        twin_list[b] = a
    twin_map = tuple(twin_list)

    raw_rings = os.getenv("B12X_PCIE_DMA_SOCKET_RINGS", "").strip()
    if raw_rings:
        groups = [g.strip() for g in raw_rings.split(";") if g.strip()]
        if len(groups) != 2:
            raise ValueError(
                f"B12X_PCIE_DMA_SOCKET_RINGS must be 'r0,r1,r2,r3;r4,r5,r6,r7', got {raw_rings!r}"
            )
        s0_ring = tuple(int(x.strip()) for x in groups[0].split(",") if x.strip())
        s1_ring = tuple(int(x.strip()) for x in groups[1].split(",") if x.strip())
    else:
        s0_ring = tuple(a for a, _ in pairs)
        s1_set = {b for _, b in pairs}
        s1_ring = (
            _SM89_TP8_DEFAULT_SOCKET_RINGS[1]
            if s1_set == set(_SM89_TP8_DEFAULT_SOCKET_RINGS[1])
            else tuple(sorted(s1_set))
        )
    s0_set, s1_set = set(s0_ring), set(s1_ring)
    if (
        len(s0_ring) != 4
        or len(s1_ring) != 4
        or len(s0_set) != 4
        or len(s1_set) != 4
        or (s0_set | s1_set) != set(range(8))
    ):
        raise ValueError(
            f"socket rings must partition 0..7 into two 4-rank rings, got {s0_ring!r} and {s1_ring!r}"
        )
    for a, b in pairs:
        if not ((a in s0_set and b in s1_set) or (a in s1_set and b in s0_set)):
            raise ValueError(
                f"twin pair ({a}, {b}) must connect Socket 0 {s0_ring} and Socket 1 {s1_ring}"
            )
    return enabled, s0_ring, s1_ring, twin_map  # type: ignore[return-value]


def _ring_gather_compile_facts(world: int) -> tuple[object, ...]:
    """Return resolved compile-time arch/topology/mode facts baked into RingGather."""
    pre_hopper = bool(target_is_pre_hopper())
    if int(world) == 8:
        ring_order = _resolve_sm89_tp8_ring_order()
        hier4x2, s0_ring, s1_ring, twin_map = _resolve_hier4x2_ring_config()
        w11c_mode, hier_max_bytes = _resolve_ring_gather_w11c_config()
        w13b_mode, w13b_thresh = _resolve_ring_gather_w13b_config(w11c_mode=w11c_mode)
        return (
            pre_hopper,
            hier4x2,
            s0_ring,
            s1_ring,
            twin_map,
            w11c_mode,
            hier_max_bytes,
            w13b_mode,
            w13b_thresh,
            ring_order,
        )
    return (pre_hopper,)


@dsl_user_op
def _invalid_count(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class RingGather(SelectedGather):
    def __init__(self, world, rank, row_words, threads, blocks, chunks):
        super().__init__(world, rank, row_words, threads, blocks, chunks, "barrier")
        valid_blocks = (8, 16) if world == 16 else (8,)
        if world not in (2, 4, 8, 16) or threads not in (128, 512) or blocks not in valid_blocks:
            raise ValueError(
                "ring gather requires DCP2/4/8/16 with 8 (or 16 on DCP16) 128- or 512-thread CTAs"
            )
        if world == 8 and target_is_pre_hopper():
            self._ring_order = _resolve_sm89_tp8_ring_order()
            self._ring_pos = self._ring_order.index(rank)

            (
                self._hier4x2_enabled,
                self._hier4x2_s0_ring,
                self._hier4x2_s1_ring,
                self._hier4x2_twin_map,
            ) = _resolve_hier4x2_ring_config()
            (
                self._w11c_mode,
                self._w11c_hier_max_shard_bytes,
            ) = _resolve_ring_gather_w11c_config()
            (
                self._w13b_mode,
                self._w13b_hier_max_shard_bytes,
            ) = _resolve_ring_gather_w13b_config(w11c_mode=self._w11c_mode)
        else:
            self._ring_order = tuple(range(world))
            self._ring_pos = rank
            self._hier4x2_enabled = False
            self._hier4x2_s0_ring = _SM89_TP8_DEFAULT_SOCKET_RINGS[0]
            self._hier4x2_s1_ring = _SM89_TP8_DEFAULT_SOCKET_RINGS[1]
            self._hier4x2_twin_map = _SM89_TP8_DEFAULT_TWIN_MAP
            self._w11c_mode = "off"
            self._w11c_hier_max_shard_bytes = _SM89_TP8_RING_GATHER_HIER_MAX_SHARD_BYTES
            self._w13b_mode = "off"
            self._w13b_hier_max_shard_bytes = (
                _SM89_TP8_RING_GATHER_W13B_HIER_MAX_SHARD_BYTES
            )
        if world == 8:
            my_ring = (
                self._hier4x2_s0_ring
                if rank in self._hier4x2_s0_ring
                else self._hier4x2_s1_ring
            )
            lr = my_ring.index(rank)
            self._h4_my_ring = my_ring
            self._h4_twin_ring = tuple(self._hier4x2_twin_map[r] for r in my_ring)
            self._h4_lr = lr
            self._h4_partner = self._hier4x2_twin_map[rank]
            self._h4_nxt = my_ring[(lr + 1) & 3]
            self._h4_prv = my_ring[(lr - 1) & 3]
            self._h4_ring_ranks = tuple(my_ring[(lr - k) & 3] for k in range(4))
            self._h4_twin_ranks = tuple(
                self._hier4x2_twin_map[my_ring[(lr - k) & 3]] for k in range(4)
            )
        else:
            self._h4_my_ring = _SM89_TP8_DEFAULT_SOCKET_RINGS[0]
            self._h4_twin_ring = (4, 6, 5, 7)
            self._h4_lr = 0
            self._h4_partner = 0
            self._h4_nxt = 0
            self._h4_prv = 0
            self._h4_ring_ranks = (0, 0, 0, 0)
            self._h4_twin_ranks = (0, 0, 0, 0)
        self.next = self._ring_order[(self._ring_pos + 1) % world]
        self.previous = self._ring_order[(self._ring_pos - 1) % world]

    @cute.jit
    def _flag(self, signal, sender, block, value, ack: cutlass.Constexpr = False):
        slot = Int64(value % Uint32(2))
        index = (
            Int64(_MAX_BLOCKS * _MAX_RANKS)
            + (
                (slot * Int64(_MAX_BLOCKS) + Int64(block))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            + Int64(sender * _FLAG_STRIDE)
            + Int64(3 if self._world_size == 2 and ack else 0)
        )
        return signal + index

    @cute.jit
    def _run_ring(self, source, output, stages, signals, rows, stride, block, tid):
        generation = ld_relaxed_gpu_u32(
            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
        )
        generation = sync_threads_after_u32(generation)
        bank = Int64(generation % Uint32(2)) * stride
        local = self._staging_words(stages[self._rank] + bank)
        remote = self._staging_words(stages[self.next] + bank)
        first = Int32(block) * Int32(self._threads) + Int32(tid)
        step = Int32(self.blocks * self._threads)
        packs = Int32(self.row_words // 4)
        total = rows * packs
        destination = self._rank if self._rank < self.next else self._rank - 1
        index = first
        while index < total:
            row = index // packs
            pack = index - row * packs
            out_pack = (
                Int64(row) * Int64(self._world_size) + Int64(self._rank)
            ) * Int64(packs) + Int64(pack)
            destination_pack = (
                Int64(row) * Int64(self._world_size - 1) + Int64(destination)
            ) * Int64(packs) + Int64(pack)
            words = ld_global_v4_u32((source + Int64(index) * Int64(4)).toint())
            st_global_v4_u32((output + out_pack * Int64(4)).toint(), *words)
            st_global_v4_u32((remote + destination_pack * Int64(4)).toint(), *words)
            index += step
        incoming, outgoing = Uint32(0), Uint32(0)
        for phase in cutlass.range_constexpr(self._world_size - 1):
            receiving = self._ring_order[
                (self._ring_pos - phase - 1) % self._world_size
            ]
            origin = receiving if receiving < self._rank else receiving - 1
            if cutlass.const_expr(phase == 0):
                # Source stores have no preceding receive-side release.
                cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                if cutlass.const_expr(phase == 0):
                    _threadfence_sys()
                own = signals[self._rank] + Int64(block) * Int64(16)
                outgoing = Uint32(
                    cute.arch.load(own + Int64(self.next), Uint32)
                ) + Uint32(1)
                incoming = Uint32(
                    cute.arch.load(own + Int64(self.previous), Uint32)
                ) + Uint32(1)
                if cutlass.const_expr(phase >= 2):
                    # Reusing a parity slot requires its earlier notification
                    # to have been consumed by the downstream CTA.
                    retired = outgoing - Uint32(2)
                    acknowledged = self._flag(
                        signals[self._rank], self.next, block, retired
                    )
                    observed = _load_acquire_sys_u32(acknowledged)
                    while observed != retired:
                        observed = _load_acquire_sys_u32(acknowledged)
                cute.arch.store(own + Int64(self.next), outgoing)
                cute.arch.store(own + Int64(self.previous), incoming)
                _store_relaxed_sys_u32(
                    self._flag(signals[self.next], self._rank, block, outgoing),
                    outgoing,
                )
                ready = self._flag(
                    signals[self._rank], self.previous, block, incoming
                )
                observed = _load_acquire_sys_u32(ready)
                while observed != incoming:
                    observed = _load_acquire_sys_u32(ready)
            cute.arch.sync_threads()
            index = first
            while index < total:
                row = index // packs
                pack = index - row * packs
                received_pack = (
                    Int64(row) * Int64(self._world_size - 1) + Int64(origin)
                ) * Int64(packs) + Int64(pack)
                out_pack = (
                    Int64(row) * Int64(self._world_size) + Int64(receiving)
                ) * Int64(packs) + Int64(pack)
                words = ld_global_cg_v4_u32((local + received_pack * Int64(4)).toint())
                st_global_v4_u32((output + out_pack * Int64(4)).toint(), *words)
                if cutlass.const_expr(phase < self._world_size - 2):
                    destination = (
                        receiving if receiving < self.next else receiving - 1
                    )
                    destination_pack = (
                        Int64(row) * Int64(self._world_size - 1)
                        + Int64(destination)
                    ) * Int64(packs) + Int64(pack)
                    st_global_v4_u32(
                        (remote + destination_pack * Int64(4)).toint(), *words
                    )
                index += step
            # Distinct origin slots retain forwarding bytes while two ready
            # notifications overlap. ACK permits matching parity slot reuse.
            cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                _threadfence_sys()
                _store_relaxed_sys_u32(
                    self._flag(signals[self.previous], self._rank, block, incoming),
                    incoming,
                )
            cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            # Ordered receives make the final ACK drain every notification.
            acknowledged = self._flag(
                signals[self._rank], self.next, block, outgoing
            )
            observed = _load_acquire_sys_u32(acknowledged)
            while observed != outgoing:
                observed = _load_acquire_sys_u32(acknowledged)
            graph_epoch_arrive_serialized(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                Uint32(self.blocks),
            )

    @cute.jit
    def _push_contiguous_bar1(
        self,
        src_base,
        dst_base,
        b_start,
        b_end,
        tid,
        use_cg: cutlass.Constexpr = False,
    ):
        stride4 = Int32(self._threads * 4)
        span = b_end - b_start
        full4 = b_start + (span // stride4) * stride4
        index = b_start + Int32(tid)
        while index < full4:
            o0 = Int64(index) * Int64(4)
            o1 = Int64(index + Int32(self._threads)) * Int64(4)
            o2 = Int64(index + Int32(self._threads * 2)) * Int64(4)
            o3 = Int64(index + Int32(self._threads * 3)) * Int64(4)
            if cutlass.const_expr(use_cg):
                w0 = ld_global_cg_v4_u32((src_base + o0).toint())
                w1 = ld_global_cg_v4_u32((src_base + o1).toint())
                w2 = ld_global_cg_v4_u32((src_base + o2).toint())
                w3 = ld_global_cg_v4_u32((src_base + o3).toint())
            else:
                w0 = ld_global_v4_u32((src_base + o0).toint())
                w1 = ld_global_v4_u32((src_base + o1).toint())
                w2 = ld_global_v4_u32((src_base + o2).toint())
                w3 = ld_global_v4_u32((src_base + o3).toint())
            st_global_v4_u32((dst_base + o0).toint(), *w0)
            st_global_v4_u32((dst_base + o1).toint(), *w1)
            st_global_v4_u32((dst_base + o2).toint(), *w2)
            st_global_v4_u32((dst_base + o3).toint(), *w3)
            index += stride4
        while index < b_end:
            off = Int64(index) * Int64(4)
            if cutlass.const_expr(use_cg):
                words = ld_global_cg_v4_u32((src_base + off).toint())
            else:
                words = ld_global_v4_u32((src_base + off).toint())
            st_global_v4_u32((dst_base + off).toint(), *words)
            index += Int32(self._threads)

    @cute.jit
    def _run_hier4x2_sm89(
        self, source, output, stages, signals, rows, stride, block, tid
    ):
        """Flat-contiguous 2-Phase Dual-Socket Hier4x2 gather for SM89 TP8.

        Replaces the 7-hop 8-GPU ring (and Wave 6A's interleaved-BAR1 Butterfly)
        with:
        - Stage 0 (1-hop Parallel 4-Twin Cross-Socket Exchange 0<->4, 1<->6,
          2<->5, 3<->7): 1/8 tensor per xGMI link (7x fewer xGMI bytes/link).
        - Stage 1 (3-hop Unidirectional Intra-Socket 4-GPU Ring on s0_ring and
          s1_ring): 2/8 tensor per hop (6/8 total intra-socket, 0 xGMI bytes).

        Staging uses flat per-sender contiguous buffers (``slot * total * 16``)
        with 128B-aligned CTA chunks and 4x-unrolled DRAM->BAR1 bursts so every
        remote PCIe push saturates write-combining buffers with zero interleaved
        multi-slot scatter writes. Local ``output`` stores for 6 of 8 ranks
        overlap behind in-flight PCIe pushes.
        Uses isolated ``_FLAG_STRIDE`` word offsets ``+4..+7`` on the double-
        buffered graph-epoch bank with monotonic ``tag = generation + 1`` for
        exact 0-ULP parity and unbounded CUDA-Graph replay safety.
        """
        partner = self._h4_partner
        intra_nxt = self._h4_nxt
        intra_prv = self._h4_prv
        r0, r1, r2, r3 = self._h4_ring_ranks
        t0, t1, t2, t3 = self._h4_twin_ranks

        generation = ld_relaxed_gpu_u32(
            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
        )
        generation = sync_threads_after_u32(generation)
        slot = generation % Uint32(2)
        tag = generation + Uint32(1)
        bank = Int64(slot) * stride
        local = self._staging_words(stages[self._rank] + bank)
        rem_partner = self._staging_words(stages[partner] + bank)
        rem_nxt = self._staging_words(stages[intra_nxt] + bank)

        packs = Int32(self.row_words // 4)
        total = rows * packs
        total64 = Int64(total)
        slot_words = total64 * Int64(4)
        raw_chunk = (total + Int32(self.blocks) - Int32(1)) // Int32(self.blocks)
        # Round CTA chunk to 8 x 16B = 128B PCIe cache-line boundary so adjacent
        # CTAs never split a BAR1 write-combining line.
        blk_chunk = ((raw_chunk + Int32(7)) // Int32(8)) * Int32(8)
        b_start = cutlass.min(total, Int32(block) * blk_chunk)
        b_end = cutlass.min(total, b_start + blk_chunk)

        # Stage 0: 1-hop cross-socket twin push (1/8 tensor, single linear BAR1 stream).
        slot_p0_r0 = r0 if r0 < partner else r0 - 1
        p0_dst_base = rem_partner + Int64(slot_p0_r0) * slot_words
        self._push_contiguous_bar1(source, p0_dst_base, b_start, b_end, tid, False)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[partner], self._rank, block, slot, 4), tag
            )

        # Overlap own shard output write while twin push crosses xGMI.
        index = b_start + Int32(tid)
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            out_pack = (Int64(row) * Int64(8) + Int64(r0)) * Int64(packs) + Int64(pack)
            _copy_16b(source + Int64(index) * Int64(4), output + out_pack * Int64(4))
            index += Int32(self._threads)

        if Int32(tid) == Int32(0):
            f0 = _lr4_flag(signals[self._rank], partner, block, slot, 4)
            observed = _load_acquire_sys_u32(f0)
            while Int32(observed - tag) < Int32(0):
                observed = _load_acquire_sys_u32(f0)
        cute.arch.sync_threads()

        # Stage 1, Hop 0 (intra-socket unidirectional ring): push {r0, t0} -> intra_nxt.
        slot_nxt_r0 = r0 if r0 < intra_nxt else r0 - 1
        slot_nxt_t0 = t0 if t0 < intra_nxt else t0 - 1
        slot_loc_t0 = t0 if t0 < self._rank else t0 - 1
        nxt_r0 = rem_nxt + Int64(slot_nxt_r0) * slot_words
        nxt_t0 = rem_nxt + Int64(slot_nxt_t0) * slot_words
        loc_t0 = local + Int64(slot_loc_t0) * slot_words
        self._push_contiguous_bar1(source, nxt_r0, b_start, b_end, tid, False)
        self._push_contiguous_bar1(loc_t0, nxt_t0, b_start, b_end, tid, True)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_nxt], self._rank, block, slot, 5), tag
            )

        # Overlap partner output copy behind Hop 0 intra-socket push.
        index = b_start + Int32(tid)
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            out_pack = (Int64(row) * Int64(8) + Int64(t0)) * Int64(packs) + Int64(pack)
            words = ld_global_cg_v4_u32((loc_t0 + Int64(index) * Int64(4)).toint())
            st_global_v4_u32((output + out_pack * Int64(4)).toint(), *words)
            index += Int32(self._threads)

        if Int32(tid) == Int32(0):
            f1 = _lr4_flag(signals[self._rank], intra_prv, block, slot, 5)
            observed = _load_acquire_sys_u32(f1)
            while Int32(observed - tag) < Int32(0):
                observed = _load_acquire_sys_u32(f1)
        cute.arch.sync_threads()

        # Stage 1, Hop 1: push {r1, t1} -> intra_nxt, overlap output writes for {r1, t1}.
        slot_loc_r1 = r1 if r1 < self._rank else r1 - 1
        slot_loc_t1 = t1 if t1 < self._rank else t1 - 1
        slot_nxt_r1 = r1 if r1 < intra_nxt else r1 - 1
        slot_nxt_t1 = t1 if t1 < intra_nxt else t1 - 1
        loc_r1 = local + Int64(slot_loc_r1) * slot_words
        loc_t1 = local + Int64(slot_loc_t1) * slot_words
        nxt_r1 = rem_nxt + Int64(slot_nxt_r1) * slot_words
        nxt_t1 = rem_nxt + Int64(slot_nxt_t1) * slot_words
        self._push_contiguous_bar1(loc_r1, nxt_r1, b_start, b_end, tid, True)
        self._push_contiguous_bar1(loc_t1, nxt_t1, b_start, b_end, tid, True)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_nxt], self._rank, block, slot, 6), tag
            )

        index = b_start + Int32(tid)
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            row8 = Int64(row) * Int64(8)
            p64 = Int64(pack)
            packs64 = Int64(packs)
            off = Int64(index) * Int64(4)
            w_r1 = ld_global_cg_v4_u32((loc_r1 + off).toint())
            w_t1 = ld_global_cg_v4_u32((loc_t1 + off).toint())
            st_global_v4_u32(
                (output + ((row8 + Int64(r1)) * packs64 + p64) * Int64(4)).toint(),
                *w_r1,
            )
            st_global_v4_u32(
                (output + ((row8 + Int64(t1)) * packs64 + p64) * Int64(4)).toint(),
                *w_t1,
            )
            index += Int32(self._threads)

        if Int32(tid) == Int32(0):
            f2 = _lr4_flag(signals[self._rank], intra_prv, block, slot, 6)
            observed = _load_acquire_sys_u32(f2)
            while Int32(observed - tag) < Int32(0):
                observed = _load_acquire_sys_u32(f2)
        cute.arch.sync_threads()

        # Stage 1, Hop 2: push {r2, t2} -> intra_nxt, overlap output writes for {r2, t2}.
        slot_loc_r2 = r2 if r2 < self._rank else r2 - 1
        slot_loc_t2 = t2 if t2 < self._rank else t2 - 1
        slot_nxt_r2 = r2 if r2 < intra_nxt else r2 - 1
        slot_nxt_t2 = t2 if t2 < intra_nxt else t2 - 1
        loc_r2 = local + Int64(slot_loc_r2) * slot_words
        loc_t2 = local + Int64(slot_loc_t2) * slot_words
        nxt_r2 = rem_nxt + Int64(slot_nxt_r2) * slot_words
        nxt_t2 = rem_nxt + Int64(slot_nxt_t2) * slot_words
        self._push_contiguous_bar1(loc_r2, nxt_r2, b_start, b_end, tid, True)
        self._push_contiguous_bar1(loc_t2, nxt_t2, b_start, b_end, tid, True)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_nxt], self._rank, block, slot, 7), tag
            )

        index = b_start + Int32(tid)
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            row8 = Int64(row) * Int64(8)
            p64 = Int64(pack)
            packs64 = Int64(packs)
            off = Int64(index) * Int64(4)
            w_r2 = ld_global_cg_v4_u32((loc_r2 + off).toint())
            w_t2 = ld_global_cg_v4_u32((loc_t2 + off).toint())
            st_global_v4_u32(
                (output + ((row8 + Int64(r2)) * packs64 + p64) * Int64(4)).toint(),
                *w_r2,
            )
            st_global_v4_u32(
                (output + ((row8 + Int64(t2)) * packs64 + p64) * Int64(4)).toint(),
                *w_t2,
            )
            index += Int32(self._threads)

        if Int32(tid) == Int32(0):
            f3 = _lr4_flag(signals[self._rank], intra_prv, block, slot, 7)
            observed = _load_acquire_sys_u32(f3)
            while Int32(observed - tag) < Int32(0):
                observed = _load_acquire_sys_u32(f3)
        cute.arch.sync_threads()

        # Final local copy for {r3, t3} received in Hop 2 (2x unrolled on critical path).
        slot_loc_r3 = r3 if r3 < self._rank else r3 - 1
        slot_loc_t3 = t3 if t3 < self._rank else t3 - 1
        loc_r3 = local + Int64(slot_loc_r3) * slot_words
        loc_t3 = local + Int64(slot_loc_t3) * slot_words
        stride2 = Int32(self._threads * 2)
        full2 = b_start + ((b_end - b_start) // stride2) * stride2
        index = b_start + Int32(tid)
        packs64 = Int64(packs)
        while index < full2:
            idx1 = index + Int32(self._threads)
            off0 = Int64(index) * Int64(4)
            off1 = Int64(idx1) * Int64(4)
            w_r3_0 = ld_global_cg_v4_u32((loc_r3 + off0).toint())
            w_t3_0 = ld_global_cg_v4_u32((loc_t3 + off0).toint())
            w_r3_1 = ld_global_cg_v4_u32((loc_r3 + off1).toint())
            w_t3_1 = ld_global_cg_v4_u32((loc_t3 + off1).toint())
            row0 = index // packs
            pack0 = index - row0 * packs
            row0_8 = Int64(row0) * Int64(8)
            p0_64 = Int64(pack0)
            row1 = idx1 // packs
            pack1 = idx1 - row1 * packs
            row1_8 = Int64(row1) * Int64(8)
            p1_64 = Int64(pack1)
            st_global_v4_u32(
                (output + ((row0_8 + Int64(r3)) * packs64 + p0_64) * Int64(4)).toint(),
                *w_r3_0,
            )
            st_global_v4_u32(
                (output + ((row0_8 + Int64(t3)) * packs64 + p0_64) * Int64(4)).toint(),
                *w_t3_0,
            )
            st_global_v4_u32(
                (output + ((row1_8 + Int64(r3)) * packs64 + p1_64) * Int64(4)).toint(),
                *w_r3_1,
            )
            st_global_v4_u32(
                (output + ((row1_8 + Int64(t3)) * packs64 + p1_64) * Int64(4)).toint(),
                *w_t3_1,
            )
            index += stride2
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            row8 = Int64(row) * Int64(8)
            p64 = Int64(pack)
            off = Int64(index) * Int64(4)
            w_r3 = ld_global_cg_v4_u32((loc_r3 + off).toint())
            w_t3 = ld_global_cg_v4_u32((loc_t3 + off).toint())
            st_global_v4_u32(
                (output + ((row8 + Int64(r3)) * packs64 + p64) * Int64(4)).toint(),
                *w_r3,
            )
            st_global_v4_u32(
                (output + ((row8 + Int64(t3)) * packs64 + p64) * Int64(4)).toint(),
                *w_t3,
            )
            index += Int32(self._threads)

        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            graph_epoch_arrive_serialized(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                Uint32(self.blocks),
            )

    @cute.jit
    def _run_ring_flat_sm89(
        self, source, output, stages, signals, rows, stride, block, tid
    ):
        """Flat-contiguous 4x-unrolled 1D 8-GPU ring gather for large SM89 TP8 shards.

        On 8x RTX 4090 D dual-socket PCIe Gen4, pushing >1.5 MiB/shard across all 4
        parallel cross-socket twins simultaneously in Hier4x2 Stage 0 saturates
        the shared ~24 GB/s/dir xGMI bridge (~6 GB/s/twin). Routing large shards
        through the SM89 1D ring (0->1->2->3->5->7->6->4->0) puts only 1 stream
        per direction across xGMI (3->5, 4->0) at full ~21+ GB/s line rate,
        100% overlapped with the 6 intra-socket links.

        Improvements over legacy ``_run_ring``:
        - Flat per-sender contiguous staging slots (``slot * total * 16``) with
          128B-aligned CTA chunks and 4x-unrolled DRAM->BAR1 bursts (zero 7x
          strided BAR1 fragmentation).
        - Zero-ACK monotonic ``tag = generation + 1`` on isolated ``_FLAG_STRIDE``
          word offsets ``+8..+14`` (double-buffered graph-epoch bank guarantees
          unbounded CUDA-Graph replay safety with half the system fences).
        - Overlaps 7/8 of local ``output`` stores behind in-flight PCIe pushes;
          only 1/8 shard (half of Hier4x2's 2/8) sits on the final tail path.
        """
        generation = ld_relaxed_gpu_u32(
            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
        )
        generation = sync_threads_after_u32(generation)
        slot = generation % Uint32(2)
        tag = generation + Uint32(1)
        bank = Int64(slot) * stride
        local = self._staging_words(stages[self._rank] + bank)
        rem_nxt = self._staging_words(stages[self.next] + bank)

        packs = Int32(self.row_words // 4)
        packs64 = Int64(packs)
        total = rows * packs
        slot_words = Int64(total) * Int64(4)
        raw_chunk = (total + Int32(self.blocks) - Int32(1)) // Int32(self.blocks)
        blk_chunk = ((raw_chunk + Int32(7)) // Int32(8)) * Int32(8)
        b_start = cutlass.min(total, Int32(block) * blk_chunk)
        b_end = cutlass.min(total, b_start + blk_chunk)
        stride2 = Int32(self._threads * 2)
        full2 = b_start + ((b_end - b_start) // stride2) * stride2

        # Hop 0: push own shard -> next rank's flat staging slot.
        slot_nxt_self = self._rank if self._rank < self.next else self._rank - 1
        nxt_self = rem_nxt + Int64(slot_nxt_self) * slot_words
        self._push_contiguous_bar1(source, nxt_self, b_start, b_end, tid, False)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[self.next], self._rank, block, slot, 8), tag
            )

        # Overlap own shard local output copy while Hop 0 crosses PCIe.
        index = b_start + Int32(tid)
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            out_pack = (Int64(row) * Int64(8) + Int64(self._rank)) * packs64 + Int64(
                pack
            )
            _copy_16b(source + Int64(index) * Int64(4), output + out_pack * Int64(4))
            index += Int32(self._threads)

        if Int32(tid) == Int32(0):
            f0 = _lr4_flag(signals[self._rank], self.previous, block, slot, 8)
            observed = _load_acquire_sys_u32(f0)
            while Int32(observed - tag) < Int32(0):
                observed = _load_acquire_sys_u32(f0)
        cute.arch.sync_threads()

        # Hops 1..6: forward each received shard verbatim -> next, overlap local store.
        for hop in cutlass.range_constexpr(6):
            recv_r = self._ring_order[(self._ring_pos - hop - 1) % 8]
            slot_loc = recv_r if recv_r < self._rank else recv_r - 1
            slot_nxt = recv_r if recv_r < self.next else recv_r - 1
            loc_ptr = local + Int64(slot_loc) * slot_words
            nxt_ptr = rem_nxt + Int64(slot_nxt) * slot_words
            self._push_contiguous_bar1(loc_ptr, nxt_ptr, b_start, b_end, tid, True)
            cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                _threadfence_sys()
                _store_relaxed_sys_u32(
                    _lr4_flag(signals[self.next], self._rank, block, slot, 9 + hop),
                    tag,
                )

            index = b_start + Int32(tid)
            while index < full2:
                idx1 = index + Int32(self._threads)
                w0 = ld_global_cg_v4_u32((loc_ptr + Int64(index) * Int64(4)).toint())
                w1 = ld_global_cg_v4_u32((loc_ptr + Int64(idx1) * Int64(4)).toint())
                row0 = index // packs
                pack0 = index - row0 * packs
                row1 = idx1 // packs
                pack1 = idx1 - row1 * packs
                st_global_v4_u32(
                    (
                        output
                        + (
                            (Int64(row0) * Int64(8) + Int64(recv_r)) * packs64
                            + Int64(pack0)
                        )
                        * Int64(4)
                    ).toint(),
                    *w0,
                )
                st_global_v4_u32(
                    (
                        output
                        + (
                            (Int64(row1) * Int64(8) + Int64(recv_r)) * packs64
                            + Int64(pack1)
                        )
                        * Int64(4)
                    ).toint(),
                    *w1,
                )
                index += stride2
            while index < b_end:
                row = index // packs
                pack = index - row * packs
                w = ld_global_cg_v4_u32((loc_ptr + Int64(index) * Int64(4)).toint())
                st_global_v4_u32(
                    (
                        output
                        + (
                            (Int64(row) * Int64(8) + Int64(recv_r)) * packs64
                            + Int64(pack)
                        )
                        * Int64(4)
                    ).toint(),
                    *w,
                )
                index += Int32(self._threads)

            if Int32(tid) == Int32(0):
                fh = _lr4_flag(signals[self._rank], self.previous, block, slot, 9 + hop)
                observed = _load_acquire_sys_u32(fh)
                while Int32(observed - tag) < Int32(0):
                    observed = _load_acquire_sys_u32(fh)
            cute.arch.sync_threads()

        # Final local copy for the last shard (only 1/8 of output on tail path).
        last_r = self._ring_order[(self._ring_pos - 7) % 8]
        slot_loc_last = last_r if last_r < self._rank else last_r - 1
        loc_last = local + Int64(slot_loc_last) * slot_words
        index = b_start + Int32(tid)
        while index < full2:
            idx1 = index + Int32(self._threads)
            w0 = ld_global_cg_v4_u32((loc_last + Int64(index) * Int64(4)).toint())
            w1 = ld_global_cg_v4_u32((loc_last + Int64(idx1) * Int64(4)).toint())
            row0 = index // packs
            pack0 = index - row0 * packs
            row1 = idx1 // packs
            pack1 = idx1 - row1 * packs
            st_global_v4_u32(
                (
                    output
                    + (
                        (Int64(row0) * Int64(8) + Int64(last_r)) * packs64
                        + Int64(pack0)
                    )
                    * Int64(4)
                ).toint(),
                *w0,
            )
            st_global_v4_u32(
                (
                    output
                    + (
                        (Int64(row1) * Int64(8) + Int64(last_r)) * packs64
                        + Int64(pack1)
                    )
                    * Int64(4)
                ).toint(),
                *w1,
            )
            index += stride2
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            w = ld_global_cg_v4_u32((loc_last + Int64(index) * Int64(4)).toint())
            st_global_v4_u32(
                (
                    output
                    + ((Int64(row) * Int64(8) + Int64(last_r)) * packs64 + Int64(pack))
                    * Int64(4)
                ).toint(),
                *w,
            )
            index += Int32(self._threads)

        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            graph_epoch_arrive_serialized(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                Uint32(self.blocks),
            )

    @cute.jit
    def _push_contiguous_bar1_strided(
        self,
        src_base,
        dst_base,
        b_start,
        b_end,
        ltid,
        nthreads: cutlass.Constexpr,
        use_cg: cutlass.Constexpr = False,
    ):
        stride4 = Int32(nthreads * 4)
        span = b_end - b_start
        full4 = b_start + (span // stride4) * stride4
        index = b_start + Int32(ltid)
        while index < full4:
            o0 = Int64(index) * Int64(4)
            o1 = Int64(index + Int32(nthreads)) * Int64(4)
            o2 = Int64(index + Int32(nthreads * 2)) * Int64(4)
            o3 = Int64(index + Int32(nthreads * 3)) * Int64(4)
            if cutlass.const_expr(use_cg):
                w0 = ld_global_cg_v4_u32((src_base + o0).toint())
                w1 = ld_global_cg_v4_u32((src_base + o1).toint())
                w2 = ld_global_cg_v4_u32((src_base + o2).toint())
                w3 = ld_global_cg_v4_u32((src_base + o3).toint())
            else:
                w0 = ld_global_v4_u32((src_base + o0).toint())
                w1 = ld_global_v4_u32((src_base + o1).toint())
                w2 = ld_global_v4_u32((src_base + o2).toint())
                w3 = ld_global_v4_u32((src_base + o3).toint())
            st_global_v4_u32((dst_base + o0).toint(), *w0)
            st_global_v4_u32((dst_base + o1).toint(), *w1)
            st_global_v4_u32((dst_base + o2).toint(), *w2)
            st_global_v4_u32((dst_base + o3).toint(), *w3)
            index += stride4
        while index < b_end:
            off = Int64(index) * Int64(4)
            if cutlass.const_expr(use_cg):
                words = ld_global_cg_v4_u32((src_base + off).toint())
            else:
                words = ld_global_v4_u32((src_base + off).toint())
            st_global_v4_u32((dst_base + off).toint(), *words)
            index += Int32(nthreads)

    @cute.jit
    def _store_output_shard_1(
        self,
        src_base,
        output,
        dst_rank: cutlass.Constexpr,
        packs,
        packs64,
        b_start,
        b_end,
        full2,
        stride2,
        tid,
        use_cg: cutlass.Constexpr,
    ):
        index = b_start + Int32(tid)
        while index < full2:
            idx1 = index + Int32(self._threads)
            off0 = Int64(index) * Int64(4)
            off1 = Int64(idx1) * Int64(4)
            if cutlass.const_expr(use_cg):
                w0 = ld_global_cg_v4_u32((src_base + off0).toint())
                w1 = ld_global_cg_v4_u32((src_base + off1).toint())
            else:
                w0 = ld_global_v4_u32((src_base + off0).toint())
                w1 = ld_global_v4_u32((src_base + off1).toint())
            row0 = index // packs
            pack0 = index - row0 * packs
            row1 = idx1 // packs
            pack1 = idx1 - row1 * packs
            st_global_v4_u32(
                (
                    output
                    + (
                        (Int64(row0) * Int64(8) + Int64(dst_rank)) * packs64
                        + Int64(pack0)
                    )
                    * Int64(4)
                ).toint(),
                *w0,
            )
            st_global_v4_u32(
                (
                    output
                    + (
                        (Int64(row1) * Int64(8) + Int64(dst_rank)) * packs64
                        + Int64(pack1)
                    )
                    * Int64(4)
                ).toint(),
                *w1,
            )
            index += stride2
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            off = Int64(index) * Int64(4)
            if cutlass.const_expr(use_cg):
                w = ld_global_cg_v4_u32((src_base + off).toint())
            else:
                w = ld_global_v4_u32((src_base + off).toint())
            st_global_v4_u32(
                (
                    output
                    + (
                        (Int64(row) * Int64(8) + Int64(dst_rank)) * packs64
                        + Int64(pack)
                    )
                    * Int64(4)
                ).toint(),
                *w,
            )
            index += Int32(self._threads)

    @cute.jit
    def _store_output_shard_2(
        self,
        src0,
        src1,
        output,
        dst_r0: cutlass.Constexpr,
        dst_r1: cutlass.Constexpr,
        packs,
        packs64,
        b_start,
        b_end,
        tid,
    ):
        index = b_start + Int32(tid)
        while index < b_end:
            row = index // packs
            pack = index - row * packs
            row8 = Int64(row) * Int64(8)
            p64 = Int64(pack)
            off = Int64(index) * Int64(4)
            w0 = ld_global_cg_v4_u32((src0 + off).toint())
            w1 = ld_global_cg_v4_u32((src1 + off).toint())
            st_global_v4_u32(
                (output + ((row8 + Int64(dst_r0)) * packs64 + p64) * Int64(4)).toint(),
                *w0,
            )
            st_global_v4_u32(
                (output + ((row8 + Int64(dst_r1)) * packs64 + p64) * Int64(4)).toint(),
                *w1,
            )
            index += Int32(self._threads)

    @cute.jit
    def _run_ring_bidir_sm89(
        self, source, output, stages, signals, rows, stride, block, tid
    ):
        """Bidirectional 4-hop Meet-in-the-Middle 1D 8-GPU ring gather for SM89 TP8.

        Simultaneously drives full-duplex CW (``-> next``, 4 hops covering
        ``ring_pos - 1..-4``) and CCW (``-> previous``, 3 hops covering
        ``ring_pos + 1..+3``) inside every CTA by splitting warps cleanly in
        half (warps ``0..W/2-1`` push CW, warps ``W/2..W-1`` push CCW):
        - 4 system barriers instead of 7 (43% fewer fences than unidirectional
          1D ring).
        - 100% disjoint origin slots in the existing 7-slot per-bank staging
          buffer (zero VRAM increase).
        - Isolated monotonic ``tag = generation + 1`` flags at ``_FLAG_STRIDE``
          offsets ``+16..+19`` (CW) and ``+20..+22`` (CCW).
        - Overlaps 7/8 of local ``output`` writes behind in-flight PCIe pushes;
          only 1/8 shard (``ring_pos - 4``) runs on the final tail path.
        """
        generation = ld_relaxed_gpu_u32(
            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
        )
        generation = sync_threads_after_u32(generation)
        slot = generation % Uint32(2)
        tag = generation + Uint32(1)
        bank = Int64(slot) * stride
        local = self._staging_words(stages[self._rank] + bank)
        rem_nxt = self._staging_words(stages[self.next] + bank)
        rem_prv = self._staging_words(stages[self.previous] + bank)

        packs = Int32(self.row_words // 4)
        packs64 = Int64(packs)
        total = rows * packs
        slot_words = Int64(total) * Int64(4)
        raw_chunk = (total + Int32(self.blocks) - Int32(1)) // Int32(self.blocks)
        blk_chunk = ((raw_chunk + Int32(7)) // Int32(8)) * Int32(8)
        b_start = cutlass.min(total, Int32(block) * blk_chunk)
        b_end = cutlass.min(total, b_start + blk_chunk)
        stride2 = Int32(self._threads * 2)
        full2 = b_start + ((b_end - b_start) // stride2) * stride2
        half_threads = self._threads // 2

        # Hop 0: push own shard CW -> next AND CCW -> previous concurrently.
        slot_nxt_self = self._rank if self._rank < self.next else self._rank - 1
        slot_prv_self = (
            self._rank if self._rank < self.previous else self._rank - 1
        )
        nxt_self = rem_nxt + Int64(slot_nxt_self) * slot_words
        prv_self = rem_prv + Int64(slot_prv_self) * slot_words
        if Int32(tid) < Int32(half_threads):
            self._push_contiguous_bar1_strided(
                source, nxt_self, b_start, b_end, tid, half_threads, False
            )
        else:
            self._push_contiguous_bar1_strided(
                source,
                prv_self,
                b_start,
                b_end,
                Int32(tid) - Int32(half_threads),
                half_threads,
                False,
            )
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[self.next], self._rank, block, slot, 16), tag
            )
            _store_relaxed_sys_u32(
                _lr4_flag(signals[self.previous], self._rank, block, slot, 20), tag
            )

        # Overlap own shard output write behind Hop 0 CW+CCW transit.
        self._store_output_shard_1(
            source,
            output,
            self._rank,
            packs,
            packs64,
            b_start,
            b_end,
            full2,
            stride2,
            tid,
            False,
        )

        if Int32(tid) == Int32(0):
            f_cw0 = _lr4_flag(signals[self._rank], self.previous, block, slot, 16)
            obs = _load_acquire_sys_u32(f_cw0)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_cw0)
            f_ccw0 = _lr4_flag(signals[self._rank], self.next, block, slot, 20)
            obs = _load_acquire_sys_u32(f_ccw0)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_ccw0)
        cute.arch.sync_threads()

        # Hops 1..2: forward CW (p-1, p-2 -> next) and CCW (p+1, p+2 -> previous).
        for hop in cutlass.range_constexpr(2):
            cw_r = self._ring_order[(self._ring_pos - hop - 1) % 8]
            ccw_r = self._ring_order[(self._ring_pos + hop + 1) % 8]
            cw_loc_slot = cw_r if cw_r < self._rank else cw_r - 1
            cw_nxt_slot = cw_r if cw_r < self.next else cw_r - 1
            ccw_loc_slot = ccw_r if ccw_r < self._rank else ccw_r - 1
            ccw_prv_slot = ccw_r if ccw_r < self.previous else ccw_r - 1
            loc_cw = local + Int64(cw_loc_slot) * slot_words
            nxt_cw = rem_nxt + Int64(cw_nxt_slot) * slot_words
            loc_ccw = local + Int64(ccw_loc_slot) * slot_words
            prv_ccw = rem_prv + Int64(ccw_prv_slot) * slot_words

            if Int32(tid) < Int32(half_threads):
                self._push_contiguous_bar1_strided(
                    loc_cw, nxt_cw, b_start, b_end, tid, half_threads, True
                )
            else:
                self._push_contiguous_bar1_strided(
                    loc_ccw,
                    prv_ccw,
                    b_start,
                    b_end,
                    Int32(tid) - Int32(half_threads),
                    half_threads,
                    True,
                )
            cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                _threadfence_sys()
                _store_relaxed_sys_u32(
                    _lr4_flag(signals[self.next], self._rank, block, slot, 17 + hop),
                    tag,
                )
                _store_relaxed_sys_u32(
                    _lr4_flag(
                        signals[self.previous], self._rank, block, slot, 21 + hop
                    ),
                    tag,
                )

            # Overlap local output writes for both newly forwarded shards.
            self._store_output_shard_2(
                loc_cw,
                loc_ccw,
                output,
                cw_r,
                ccw_r,
                packs,
                packs64,
                b_start,
                b_end,
                tid,
            )

            if Int32(tid) == Int32(0):
                f_cw = _lr4_flag(
                    signals[self._rank], self.previous, block, slot, 17 + hop
                )
                obs = _load_acquire_sys_u32(f_cw)
                while Int32(obs - tag) < Int32(0):
                    obs = _load_acquire_sys_u32(f_cw)
                f_ccw = _lr4_flag(
                    signals[self._rank], self.next, block, slot, 21 + hop
                )
                obs = _load_acquire_sys_u32(f_ccw)
                while Int32(obs - tag) < Int32(0):
                    obs = _load_acquire_sys_u32(f_ccw)
            cute.arch.sync_threads()

        # Hop 3 (CW-only): all warps forward local[p-3] -> next to deliver p-4.
        cw2_r = self._ring_order[(self._ring_pos - 3) % 8]
        ccw2_r = self._ring_order[(self._ring_pos + 3) % 8]
        cw2_loc_slot = cw2_r if cw2_r < self._rank else cw2_r - 1
        cw2_nxt_slot = cw2_r if cw2_r < self.next else cw2_r - 1
        ccw2_loc_slot = ccw2_r if ccw2_r < self._rank else ccw2_r - 1
        loc_cw2 = local + Int64(cw2_loc_slot) * slot_words
        nxt_cw2 = rem_nxt + Int64(cw2_nxt_slot) * slot_words
        loc_ccw2 = local + Int64(ccw2_loc_slot) * slot_words

        self._push_contiguous_bar1(loc_cw2, nxt_cw2, b_start, b_end, tid, True)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[self.next], self._rank, block, slot, 19), tag
            )

        # Overlap local output writes for both p-3 and p+3 behind Hop 3 transit.
        self._store_output_shard_2(
            loc_cw2,
            loc_ccw2,
            output,
            cw2_r,
            ccw2_r,
            packs,
            packs64,
            b_start,
            b_end,
            tid,
        )

        if Int32(tid) == Int32(0):
            f_cw3 = _lr4_flag(signals[self._rank], self.previous, block, slot, 19)
            obs = _load_acquire_sys_u32(f_cw3)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_cw3)
        cute.arch.sync_threads()

        # Tail: copy the final 1/8 shard (p-4) received on Hop 3 CW.
        cw3_r = self._ring_order[(self._ring_pos - 4) % 8]
        cw3_loc_slot = cw3_r if cw3_r < self._rank else cw3_r - 1
        loc_cw3 = local + Int64(cw3_loc_slot) * slot_words
        self._store_output_shard_1(
            loc_cw3,
            output,
            cw3_r,
            packs,
            packs64,
            b_start,
            b_end,
            full2,
            stride2,
            tid,
            True,
        )

        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            graph_epoch_arrive_serialized(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                Uint32(self.blocks),
            )

    @cute.jit
    def _run_hier4x2_bidir_sm89(
        self, source, output, stages, signals, rows, stride, block, tid
    ):
        """Bidirectional Dual-Socket Hier4x2 gather (3 barriers total) for SM89 TP8.

        - Stage 0 (1-hop cross-socket 4-twin): push own shard -> partner (4S
          total across xGMI, the physical minimum cross-socket volume).
        - Stage 1, Hop 0 (bidir intra-socket 4-ring): warps ``0..W/2-1`` push
          ``{r0, t0}`` CW -> ``intra_nxt`` while warps ``W/2..W-1`` push
          ``{r0, t0}`` CCW -> ``intra_prv``, delivering ``{r1, t1}`` and
          ``{r3, t3}`` in one hop.
        - Stage 1, Hop 1 (split-pair bidir intra-socket 4-ring): warps
          ``0..W/2-1`` push ONLY ``r1`` CW -> ``intra_nxt`` while warps
          ``W/2..W-1`` push ONLY ``t3`` CCW -> ``intra_prv``, delivering
          opposite pair ``{r2, t2}`` in parallel (1 shard/dir, 2x less wire
          volume per link than unidirectional Stage 1's 3-hop 6S).

        Uses isolated ``_FLAG_STRIDE`` offsets ``+24..+28`` and 100% disjoint
        staging slots with zero extra VRAM.
        """
        partner = self._h4_partner
        intra_nxt = self._h4_nxt
        intra_prv = self._h4_prv
        r0, r1, r2, r3 = self._h4_ring_ranks
        t0, t1, t2, t3 = self._h4_twin_ranks

        generation = ld_relaxed_gpu_u32(
            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
        )
        generation = sync_threads_after_u32(generation)
        slot = generation % Uint32(2)
        tag = generation + Uint32(1)
        bank = Int64(slot) * stride
        local = self._staging_words(stages[self._rank] + bank)
        rem_partner = self._staging_words(stages[partner] + bank)
        rem_nxt = self._staging_words(stages[intra_nxt] + bank)
        rem_prv = self._staging_words(stages[intra_prv] + bank)

        packs = Int32(self.row_words // 4)
        packs64 = Int64(packs)
        total = rows * packs
        slot_words = Int64(total) * Int64(4)
        raw_chunk = (total + Int32(self.blocks) - Int32(1)) // Int32(self.blocks)
        blk_chunk = ((raw_chunk + Int32(7)) // Int32(8)) * Int32(8)
        b_start = cutlass.min(total, Int32(block) * blk_chunk)
        b_end = cutlass.min(total, b_start + blk_chunk)
        stride2 = Int32(self._threads * 2)
        full2 = b_start + ((b_end - b_start) // stride2) * stride2
        half_threads = self._threads // 2

        # Stage 0: 1-hop cross-socket twin push.
        slot_p0_r0 = r0 if r0 < partner else r0 - 1
        p0_dst_base = rem_partner + Int64(slot_p0_r0) * slot_words
        self._push_contiguous_bar1(source, p0_dst_base, b_start, b_end, tid, False)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[partner], self._rank, block, slot, 24), tag
            )

        self._store_output_shard_1(
            source,
            output,
            r0,
            packs,
            packs64,
            b_start,
            b_end,
            full2,
            stride2,
            tid,
            False,
        )

        if Int32(tid) == Int32(0):
            f0 = _lr4_flag(signals[self._rank], partner, block, slot, 24)
            obs = _load_acquire_sys_u32(f0)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f0)
        cute.arch.sync_threads()

        # Stage 1, Hop 0: push {r0, t0} CW -> intra_nxt AND CCW -> intra_prv.
        slot_loc_t0 = t0 if t0 < self._rank else t0 - 1
        slot_nxt_r0 = r0 if r0 < intra_nxt else r0 - 1
        slot_nxt_t0 = t0 if t0 < intra_nxt else t0 - 1
        slot_prv_r0 = r0 if r0 < intra_prv else r0 - 1
        slot_prv_t0 = t0 if t0 < intra_prv else t0 - 1
        loc_t0 = local + Int64(slot_loc_t0) * slot_words
        nxt_r0 = rem_nxt + Int64(slot_nxt_r0) * slot_words
        nxt_t0 = rem_nxt + Int64(slot_nxt_t0) * slot_words
        prv_r0 = rem_prv + Int64(slot_prv_r0) * slot_words
        prv_t0 = rem_prv + Int64(slot_prv_t0) * slot_words

        if Int32(tid) < Int32(half_threads):
            self._push_contiguous_bar1_strided(
                source, nxt_r0, b_start, b_end, tid, half_threads, False
            )
            self._push_contiguous_bar1_strided(
                loc_t0, nxt_t0, b_start, b_end, tid, half_threads, True
            )
        else:
            ltid = Int32(tid) - Int32(half_threads)
            self._push_contiguous_bar1_strided(
                source, prv_r0, b_start, b_end, ltid, half_threads, False
            )
            self._push_contiguous_bar1_strided(
                loc_t0, prv_t0, b_start, b_end, ltid, half_threads, True
            )
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_nxt], self._rank, block, slot, 25), tag
            )
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_prv], self._rank, block, slot, 26), tag
            )

        # Overlap partner output copy behind Hop 0 intra-socket push.
        self._store_output_shard_1(
            loc_t0,
            output,
            t0,
            packs,
            packs64,
            b_start,
            b_end,
            full2,
            stride2,
            tid,
            True,
        )

        if Int32(tid) == Int32(0):
            f_cw0 = _lr4_flag(signals[self._rank], intra_prv, block, slot, 25)
            obs = _load_acquire_sys_u32(f_cw0)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_cw0)
            f_ccw0 = _lr4_flag(signals[self._rank], intra_nxt, block, slot, 26)
            obs = _load_acquire_sys_u32(f_ccw0)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_ccw0)
        cute.arch.sync_threads()

        # Stage 1, Hop 1: split opposite pair -> push r1 CW and t3 CCW concurrently.
        slot_loc_r1 = r1 if r1 < self._rank else r1 - 1
        slot_loc_t1 = t1 if t1 < self._rank else t1 - 1
        slot_loc_r3 = r3 if r3 < self._rank else r3 - 1
        slot_loc_t3 = t3 if t3 < self._rank else t3 - 1
        slot_nxt_r1 = r1 if r1 < intra_nxt else r1 - 1
        slot_prv_t3 = t3 if t3 < intra_prv else t3 - 1
        loc_r1 = local + Int64(slot_loc_r1) * slot_words
        loc_t1 = local + Int64(slot_loc_t1) * slot_words
        loc_r3 = local + Int64(slot_loc_r3) * slot_words
        loc_t3 = local + Int64(slot_loc_t3) * slot_words
        nxt_r1 = rem_nxt + Int64(slot_nxt_r1) * slot_words
        prv_t3 = rem_prv + Int64(slot_prv_t3) * slot_words

        if Int32(tid) < Int32(half_threads):
            self._push_contiguous_bar1_strided(
                loc_r1, nxt_r1, b_start, b_end, tid, half_threads, True
            )
        else:
            self._push_contiguous_bar1_strided(
                loc_t3,
                prv_t3,
                b_start,
                b_end,
                Int32(tid) - Int32(half_threads),
                half_threads,
                True,
            )
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_nxt], self._rank, block, slot, 27), tag
            )
            _store_relaxed_sys_u32(
                _lr4_flag(signals[intra_prv], self._rank, block, slot, 28), tag
            )

        # Overlap local output writes for {r1, t1, r3, t3} behind Hop 1 transit.
        self._store_output_shard_2(
            loc_r1, loc_t1, output, r1, t1, packs, packs64, b_start, b_end, tid
        )
        self._store_output_shard_2(
            loc_r3, loc_t3, output, r3, t3, packs, packs64, b_start, b_end, tid
        )

        if Int32(tid) == Int32(0):
            f_cw1 = _lr4_flag(signals[self._rank], intra_prv, block, slot, 27)
            obs = _load_acquire_sys_u32(f_cw1)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_cw1)
            f_ccw1 = _lr4_flag(signals[self._rank], intra_nxt, block, slot, 28)
            obs = _load_acquire_sys_u32(f_ccw1)
            while Int32(obs - tag) < Int32(0):
                obs = _load_acquire_sys_u32(f_ccw1)
        cute.arch.sync_threads()

        # Tail: copy opposite pair {r2, t2} received in parallel on Hop 1.
        slot_loc_r2 = r2 if r2 < self._rank else r2 - 1
        slot_loc_t2 = t2 if t2 < self._rank else t2 - 1
        loc_r2 = local + Int64(slot_loc_r2) * slot_words
        loc_t2 = local + Int64(slot_loc_t2) * slot_words
        self._store_output_shard_2(
            loc_r2, loc_t2, output, r2, t2, packs, packs64, b_start, b_end, tid
        )

        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            graph_epoch_arrive_serialized(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                Uint32(self.blocks),
            )

    @cute.kernel
    def selected(
        self, source, output, selector, stages, signals, rows, stride, offset, counter
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        profile = Uint32(cute.arch.load(selector, Uint32))
        if profile == Uint32(self.blocks):
            if cutlass.const_expr(self._world_size == 16):
                _run_lane_ring4_sw4_tp16(
                    self, source, output, stages, signals, rows, stride, block, tid
                )
            elif cutlass.const_expr(
                self._world_size == 8
                and target_is_pre_hopper()
                and self._hier4x2_enabled
            ):
                if cutlass.const_expr(self._w13b_mode == "bidir_ring"):
                    self._run_ring_bidir_sm89(
                        source, output, stages, signals, rows, stride, block, tid
                    )
                elif cutlass.const_expr(self._w13b_mode == "bidir_hier"):
                    self._run_hier4x2_bidir_sm89(
                        source, output, stages, signals, rows, stride, block, tid
                    )
                elif cutlass.const_expr(self._w13b_mode == "auto"):
                    shard_bytes = Int64(rows) * Int64(self.row_words * 4)
                    if cutlass.const_expr(self._w13b_hier_max_shard_bytes >= 0):
                        if shard_bytes <= Int64(self._w13b_hier_max_shard_bytes):
                            self._run_hier4x2_bidir_sm89(
                                source, output, stages, signals, rows, stride, block, tid
                            )
                        else:
                            self._run_ring_bidir_sm89(
                                source, output, stages, signals, rows, stride, block, tid
                            )
                    else:
                        if shard_bytes <= Int64(
                            _SM89_TP8_RING_GATHER_W13B_SMALL_BIDIR_MAX_BYTES
                        ):
                            self._run_ring_bidir_sm89(
                                source, output, stages, signals, rows, stride, block, tid
                            )
                        elif shard_bytes <= Int64(
                            _SM89_TP8_RING_GATHER_W13B_MID_HIER_MAX_BYTES
                        ):
                            self._run_hier4x2_sm89(
                                source, output, stages, signals, rows, stride, block, tid
                            )
                        elif shard_bytes <= Int64(
                            _SM89_TP8_RING_GATHER_W13B_BIDIR_MAX_BYTES
                        ):
                            self._run_ring_bidir_sm89(
                                source, output, stages, signals, rows, stride, block, tid
                            )
                        else:
                            self._run_ring_flat_sm89(
                                source, output, stages, signals, rows, stride, block, tid
                            )
                elif cutlass.const_expr(self._w11c_mode == "ring_flat"):
                    self._run_ring_flat_sm89(
                        source, output, stages, signals, rows, stride, block, tid
                    )
                elif cutlass.const_expr(self._w11c_mode == "auto"):
                    shard_bytes = Int64(rows) * Int64(self.row_words * 4)
                    if shard_bytes <= Int64(self._w11c_hier_max_shard_bytes):
                        self._run_hier4x2_sm89(
                            source, output, stages, signals, rows, stride, block, tid
                        )
                    else:
                        self._run_ring_flat_sm89(
                            source, output, stages, signals, rows, stride, block, tid
                        )
                else:
                    self._run_hier4x2_sm89(
                        source, output, stages, signals, rows, stride, block, tid
                    )
            else:
                self._run_ring(
                    source, output, stages, signals, rows, stride, block, tid
                )

    @cute.jit
    def _ready(self, signals, block, tid):
        incoming, outgoing = Uint32(0), Uint32(0)
        # Single-leader system fence after CTA sync releases all segment writes.
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own = signals[self._rank] + Int64(block) * Int64(16)
            outgoing = Uint32(cute.arch.load(own + Int64(self.next), Uint32)) + Uint32(
                1
            )
            incoming = Uint32(
                cute.arch.load(own + Int64(self.previous), Uint32)
            ) + Uint32(1)
            cute.arch.store(own + Int64(self.next), outgoing)
            cute.arch.store(own + Int64(self.previous), incoming)
            _store_relaxed_sys_u32(
                self._flag(signals[self.next], self._rank, block, outgoing),
                outgoing,
            )
            ready = self._flag(signals[self._rank], self.previous, block, incoming)
            observed = _load_acquire_sys_u32(ready)
            while observed != incoming:
                observed = _load_acquire_sys_u32(ready)
        cute.arch.sync_threads()
        return incoming, outgoing

    @cute.jit
    def _acknowledge(self, signals, block, tid, incoming, outgoing):
        # Consume incoming staging into final output before acknowledging
        # it. Waiting for downstream ack bounds each flag to one live hop.
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                self._flag(signals[self.previous], self._rank, block, incoming, True),
                incoming,
            )
            # Two ranks share a sender; skip ready and the two graph-epoch words.
            acknowledged = self._flag(
                signals[self._rank], self.next, block, outgoing, True
            )
            observed = _load_acquire_sys_u32(acknowledged)
            while observed != outgoing:
                observed = _load_acquire_sys_u32(acknowledged)
        cute.arch.sync_threads()


class VarlenRingGather(RingGather):
    """In-place byte rows streamed through bounded, CTA-owned neighbor banks.

    All ranks use the maximum count for the chunk loop, including one empty
    chunk. Each CTA sends, receives into output, and awaits acknowledgement
    before reusing its segment. Relays read output, never acknowledged staging.

    On SM89 TP8 (when ``B12X_PCIE_DMA_HIER4X2`` is not ``0``), replaces the
    7-hop 8-GPU ring with a 2-phase dual-socket Hier4x2 schedule: 1-hop
    parallel 4-twin cross-socket exchange (7x fewer xGMI bytes/link) followed
    by two 3-hop unidirectional 4-GPU intra-socket rings using contiguous
    per-CTA BAR1 bursts.
    """

    def __init__(self, world, rank, capacity, bank_bytes):
        super().__init__(world, rank, capacity // 4, 128, 8, 0)
        self.capacity, self.bank_packs = capacity, bank_bytes // 16

    @cute.jit
    def _flag_peer(
        self,
        signal,
        sender: cutlass.Constexpr,
        block,
        value,
        ack: cutlass.Constexpr = False,
        same_peer: cutlass.Constexpr = False,
    ):
        slot = Int64(value % Uint32(2))
        index = (
            Int64(_MAX_BLOCKS * _MAX_RANKS)
            + (
                (slot * Int64(_MAX_BLOCKS) + Int64(block))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            + Int64(sender * _FLAG_STRIDE)
            + Int64(3 if (self._world_size == 2 or same_peer) and ack else 0)
        )
        return signal + index

    @cute.jit
    def _ready_peer(
        self,
        signals,
        send_peer: cutlass.Constexpr,
        recv_peer: cutlass.Constexpr,
        block,
        tid,
        same_peer: cutlass.Constexpr = False,
    ):
        incoming, outgoing = Uint32(0), Uint32(0)
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own = signals[self._rank] + Int64(block) * Int64(16)
            if cutlass.const_expr(same_peer):
                outgoing = Uint32(
                    cute.arch.load(own + Int64(send_peer), Uint32)
                ) + Uint32(1)
                incoming = outgoing
                cute.arch.store(own + Int64(send_peer), outgoing)
            else:
                outgoing = Uint32(
                    cute.arch.load(own + Int64(send_peer), Uint32)
                ) + Uint32(1)
                incoming = Uint32(
                    cute.arch.load(own + Int64(recv_peer), Uint32)
                ) + Uint32(1)
                cute.arch.store(own + Int64(send_peer), outgoing)
                cute.arch.store(own + Int64(recv_peer), incoming)
            _store_relaxed_sys_u32(
                self._flag_peer(
                    signals[send_peer], self._rank, block, outgoing, False, same_peer
                ),
                outgoing,
            )
            ready = self._flag_peer(
                signals[self._rank], recv_peer, block, incoming, False, same_peer
            )
            observed = _load_acquire_sys_u32(ready)
            while observed != incoming:
                observed = _load_acquire_sys_u32(ready)
        cute.arch.sync_threads()
        return incoming, outgoing

    @cute.jit
    def _ack_peer(
        self,
        signals,
        send_peer: cutlass.Constexpr,
        recv_peer: cutlass.Constexpr,
        block,
        tid,
        incoming,
        outgoing,
        same_peer: cutlass.Constexpr = False,
    ):
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            _store_relaxed_sys_u32(
                self._flag_peer(
                    signals[recv_peer], self._rank, block, incoming, True, same_peer
                ),
                incoming,
            )
            acknowledged = self._flag_peer(
                signals[self._rank], send_peer, block, outgoing, True, same_peer
            )
            observed = _load_acquire_sys_u32(acknowledged)
            while observed != outgoing:
                observed = _load_acquire_sys_u32(acknowledged)
        cute.arch.sync_threads()

    @cute.jit
    def _varlen_step(
        self,
        output,
        counts,
        local,
        remote,
        signals,
        base,
        block,
        tid,
        sending: cutlass.Constexpr,
        receiving: cutlass.Constexpr,
        send_peer: cutlass.Constexpr,
        recv_peer: cutlass.Constexpr,
        same_peer: cutlass.Constexpr,
    ):
        send_packs = cute.arch.load(counts + sending, Int64) // Int64(16)
        recv_packs = cute.arch.load(counts + receiving, Int64) // Int64(16)
        n_send = cutlass.min(
            Int64(self.bank_packs), cutlass.max(Int64(0), send_packs - base)
        )
        n_recv = cutlass.min(
            Int64(self.bank_packs), cutlass.max(Int64(0), recv_packs - base)
        )
        s_chunk = (n_send + Int64(7)) // Int64(8)
        s_start = Int64(block) * s_chunk
        s_end = cutlass.min(n_send, s_start + s_chunk)
        pack = s_start + Int64(tid)
        while pack < s_end:
            source = Int64(sending * self.row_words) + (base + pack) * Int64(4)
            _copy_16b(output + source, remote + pack * Int64(4))
            pack += Int64(128)
        incoming, outgoing = self._ready_peer(
            signals, send_peer, recv_peer, block, tid, same_peer
        )
        r_chunk = (n_recv + Int64(7)) // Int64(8)
        r_start = Int64(block) * r_chunk
        r_end = cutlass.min(n_recv, r_start + r_chunk)
        pack = r_start + Int64(tid)
        while pack < r_end:
            destination = Int64(receiving * self.row_words) + (base + pack) * Int64(4)
            _copy_16b(local + pack * Int64(4), output + destination)
            pack += Int64(128)
        self._ack_peer(
            signals, send_peer, recv_peer, block, tid, incoming, outgoing, same_peer
        )

    @cute.jit
    def _gather_hier4x2_sm89(
        self, output, counts, stages, signals, stride, chunks, block, tid
    ):
        partner = self._h4_partner
        intra_nxt = self._h4_nxt
        intra_prv = self._h4_prv

        generation = ld_relaxed_gpu_u32(
            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
        )
        generation = sync_threads_after_u32(generation)
        bank = Int64(generation % Uint32(2)) * stride
        local = self._staging_words(stages[self._rank] + bank)
        rem_partner = self._staging_words(stages[partner] + bank)
        rem_nxt = self._staging_words(stages[intra_nxt] + bank)
        for chunk in cutlass.range(chunks):
            base = chunk * Int64(self.bank_packs)
            # Stage 1: 1-hop parallel 4-twin cross-socket exchange (rank <-> partner).
            self._varlen_step(
                output,
                counts,
                local,
                rem_partner,
                signals,
                base,
                block,
                tid,
                self._rank,
                partner,
                partner,
                partner,
                True,
            )
            # Stage 2a: 3-hop intra-socket 4-ring for own-socket ranks.
            for phase in cutlass.range_constexpr(3):
                sending = self._h4_ring_ranks[phase]
                receiving = self._h4_ring_ranks[phase + 1]
                self._varlen_step(
                    output,
                    counts,
                    local,
                    rem_nxt,
                    signals,
                    base,
                    block,
                    tid,
                    sending,
                    receiving,
                    intra_nxt,
                    intra_prv,
                    False,
                )
            # Stage 2b: 3-hop intra-socket 4-ring for cross-socket twin ranks.
            for phase in cutlass.range_constexpr(3):
                sending = self._h4_twin_ranks[phase]
                receiving = self._h4_twin_ranks[phase + 1]
                self._varlen_step(
                    output,
                    counts,
                    local,
                    rem_nxt,
                    signals,
                    base,
                    block,
                    tid,
                    sending,
                    receiving,
                    intra_nxt,
                    intra_prv,
                    False,
                )

    @cute.jit
    def __call__(
        self,
        output: cute.Pointer,
        counts: cute.Pointer,
        stages: tuple,
        signals: tuple,
        stride: Int64,
        stream,
    ):
        self.gather(output, counts, stages, signals, stride).launch(
            grid=(8, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def gather(self, output, counts, stages, signals, stride):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        maximum = Int64(0)
        for rank in cutlass.range_constexpr(self._world_size):
            count = cute.arch.load(counts + rank, Int64)
            if (
                count < Int64(0)
                or count > Int64(self.capacity)
                or (count & Int64(15)) != Int64(0)
            ):
                _invalid_count()
            maximum = cutlass.max(maximum, count)
        # Replicated counts yield identical maximum on every rank. When all ranks
        # hold zero bytes (e.g. inactive slab windows past active context length),
        # skip staging, PCIe barriers, and epoch advancement completely.
        if maximum > Int64(0):
            if cutlass.const_expr(
                self._world_size == 8
                and target_is_pre_hopper()
                and self._hier4x2_enabled
            ):
                chunks = (maximum + Int64(self.bank_packs * 16 - 1)) // Int64(
                    self.bank_packs * 16
                )
                self._gather_hier4x2_sm89(
                    output, counts, stages, signals, stride, chunks, block, tid
                )
                cute.arch.sync_threads()
                if Int32(tid) == Int32(0):
                    graph_epoch_arrive_serialized(
                        (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                        (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                        Uint32(8),
                    )
            else:
                active_blocks = cutlass.min(
                    Int64(8), (maximum + Int64(4095)) // Int64(4096)
                )
                if Int64(block) < active_blocks:
                    stride_packs = active_blocks * Int64(128)
                    chunks = (maximum + Int64(self.bank_packs * 16 - 1)) // Int64(
                        self.bank_packs * 16
                    )
                    generation = ld_relaxed_gpu_u32(
                        (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
                    )
                    generation = sync_threads_after_u32(generation)
                    bank = Int64(generation % Uint32(2)) * stride
                    local = self._staging_words(stages[self._rank] + bank)
                    remote = self._staging_words(stages[self.next] + bank)
                    for chunk in cutlass.range(chunks):
                        base = chunk * Int64(self.bank_packs)
                        for phase in cutlass.range_constexpr(self._world_size - 1):
                            sending = self._ring_order[
                                (self._ring_pos - phase) % self._world_size
                            ]
                            receiving = self._ring_order[
                                (self._ring_pos - phase - 1) % self._world_size
                            ]
                            send_packs = cute.arch.load(
                                counts + sending, Int64
                            ) // Int64(16)
                            recv_packs = cute.arch.load(
                                counts + receiving, Int64
                            ) // Int64(16)
                            pack = Int64(block) * Int64(128) + Int64(tid)
                            while (
                                pack < Int64(self.bank_packs)
                                and base + pack < send_packs
                            ):
                                source = Int64(sending * self.row_words) + (
                                    base + pack
                                ) * Int64(4)
                                _copy_16b(output + source, remote + pack * Int64(4))
                                pack += stride_packs
                            incoming, outgoing = self._ready(signals, block, tid)
                            pack = Int64(block) * Int64(128) + Int64(tid)
                            while (
                                pack < Int64(self.bank_packs)
                                and base + pack < recv_packs
                            ):
                                destination = Int64(receiving * self.row_words) + (
                                    base + pack
                                ) * Int64(4)
                                words = ld_global_cg_v4_u32(
                                    (local + pack * Int64(4)).toint()
                                )
                                st_global_v4_u32(
                                    (output + destination).toint(), *words
                                )
                                pack += stride_packs
                            self._acknowledge(signals, block, tid, incoming, outgoing)
                    cute.arch.sync_threads()
                    if Int32(tid) == Int32(0):
                        graph_epoch_arrive_serialized(
                            (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                            (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                            Uint32(active_blocks),
                        )


def _varlen_ring_context_key(world, rank, capacity, bank_bytes):
    del rank, capacity, bank_bytes
    return _ring_gather_compile_facts(world)


@program_cache(scope="preparation", context_key=_varlen_ring_context_key)
def compile_varlen_ring(world, rank, capacity, bank_bytes):
    facts = _ring_gather_compile_facts(world)
    operation = VarlenRingGather(world, rank, capacity, bank_bytes)

    def pointer(dtype, address=16, alignment=16):
        return make_ptr(
            dtype, address, mem_space=cute.AddressSpace.gmem, assumed_align=alignment
        )

    raw = compile_kernel(
        operation,
        pointer(Uint32),
        pointer(Int64, alignment=8),
        tuple(pointer(Uint8) for _ in range(16)),
        tuple(pointer(Uint32, alignment=4) for _ in range(16)),
        Int64(256),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.varlen_ring", 5, (world, rank, capacity, bank_bytes, facts)
        ),
    )

    def run(output, counts, stages, signals, stride):
        if len(stages) != world or len(signals) != world:
            raise ValueError("gather requires one staging and signal address per rank")
        if output % 16 or counts % 8:
            raise ValueError(
                "variable-length gather requires 16-byte output and 8-byte count alignment"
            )
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            8,
            stream=launch_stream,
            owner="PCIe varlen_ring",
        )
        raw(
            pointer(Uint32, output),
            pointer(Int64, counts, 8),
            tuple(pointer(Uint8, address) for address in (tuple(stages) * 16)[:16]),
            tuple(
                pointer(Uint32, address, 4) for address in (tuple(signals) * 16)[:16]
            ),
            Int64(stride),
            launch_stream,
        )

    return attach_programs(run, raw)
