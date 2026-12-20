"""CE-driven PCIe ring allreduce for prefill-size tensors.

NCCL's SM-copy transport sustains ~34 GB/s bus bandwidth on this fabric
while CE peer copies run at ~56 GB/s on every ring hop concurrently
(including the two root-complex crossings, which each own a partition
uplink per direction). This runtime drives a classic reduce-scatter +
all-gather ring where the data plane is CE copies and the SM only
synchronizes (monotonic flag kernels) and reduces, so captured graphs
replay without host patching.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from typing import Optional
from weakref import finalize

import cuda.bindings.driver as cuda
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x.preparation.types import Plan, require_prepared

from ._dma_kernels import DmaKernels, supports_stream_mem_ops
from ._cuda_ipc import CudaRTLibrary
from .pcie_oneshot import (
    PCIeOneshotAllReduce,
    _is_sm89_cuda_device,
    _normalize_device,
    _require_collective_contract,
    _run_collective_preallocation_setup,
)

logger = logging.getLogger(__name__)

SUPPORTED_DTYPES = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}
ALL_TO_ALL_DTYPES = frozenset((*SUPPORTED_DTYPES, torch.float8_e4m3fn, torch.uint8))
ALL_TO_ALL_WORLD_SIZES = (2, 3, 4, 6, 8, 10)
SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 10, 16)
FLAG_STRIDE = 128
FLAG_SLOTS = 272
_CROSS_FLAG_BASE = 64
_DONE_INTRA_SLOT = FLAG_SLOTS - 4
_DONE_CROSS_SLOT = FLAG_SLOTS - 3
MAX_PIECES = 8
SCRATCH_ALIGN = 256
FP8_QUANT_BLOCK = 128
# Flag slots [0 .. 2 * (max_world - 1) * MAX_PIECES - 1] (= 0..143 for TP10)
# belong to ring/FP8 data steps. Slots 144..255 hold all_to_all data and
# shared all-peer entry/exit barriers (used by both all_to_all and
# _all_reduce_fp8); slots 256..267 hold disjoint TP4/TP3 memop completion slots;
# slots 268..271 hold intra/cross done, ring done, and priming.
_A2A_DATA_FLAG_BASE = 144
# Disjoint TP3 1-hop sub-round phase-lock slots (2 * MAX_PIECES = 16 slots, 208..223).
# On world_size=3, A2A/1-hop data slots occupy 144..159 (SM-flag) or 0..15 (memop),
# leaving 208..223 unused across every TP3 collective.
_TP3_PHASE_FLAG_BASE = 208
# TP8-only Hier4x2 flag slots inside FLAG_SLOTS=272 (disjoint across all worlds):
# - 112..121: TP8 2-phase 4-ring + twin ReduceScatter (1D TP8 ring uses 0..111)
# - 122..131: TP8 2-phase 4-ring + twin AllGather
# - 200..213: TP8 Butterfly RS/AG/AR data (14 slots; TP8 A2A data uses 144..199;
#             _TP3_PHASE_FLAG_BASE 208..223 is TP3-only)
# - 249:      1D ring fused 1-peer done handshake
# - 250:      priming sync_peers3 / sync_peer1 probe
# - 251..253: hier4x2 3-peer end sync (disjoint from A2A done 240..248 & TP4 memop 256..267)
_HIER4X2_RING_RS_FLAG_BASE = 112
_HIER4X2_RING_AG_FLAG_BASE = 122
HIER4X2_FLAG_BASE = 200
_A2A_READY_FLAG_BASE = 224
_A2A_DONE_FLAG_BASE = 240
_RING_FUSED_DONE_SLOT = 249
_HIER4X2_PRIME_SYNC_SLOT = 250
_HIER4X2_SYNC3_FLAG_BASE = 251
_MEMOP_DONE_TP4_FLAG_BASE = 256
# Default SM89 2-socket TP8 ring order avoids half-rate xGMI edges while keeping
# symmetric 2-hop cross-socket crossings (3->5, 4->0).
SM89_TP8_DEFAULT_RING_ORDER = (0, 1, 2, 3, 5, 7, 6, 4)
SM89_TP8_DEFAULT_TWIN_PAIRS = ((0, 4), (1, 6), (2, 5), (3, 7))
SM89_TP8_DEFAULT_SOCKET_RINGS = ((0, 1, 2, 3), (4, 5, 6, 7))
SM89_TP8_HIER4X2_SOCKETS = ((0, 1, 2, 3), (4, 6, 5, 7))
DEFAULT_HIER4X2_MAX_BYTES = 2 << 20
DEFAULT_HIER4X2_RS_MAX_BYTES = 5 << 20
DEFAULT_HIER4X2_AG_MAX_BYTES = 3 << 20
DEFAULT_HIER4X2_AR_COMPRESSED_MAX_BYTES = 5 << 20
# Measured on 8x RTX 4090 D dual-socket PCIe Gen4: keep Butterfly ONLY for <= 1.5 MiB RS
# and route larger prefill DMA shapes through pipelined Ring1D with 256 KiB wire pieces.
DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES = 0
DEFAULT_SM89_W12B_HIER4X2_RS_MAX_BYTES = 1536 << 10
DEFAULT_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES = 0
DEFAULT_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES = 0
DEFAULT_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES = 0
# Measured on 8x RTX 4090 D dual-socket PCIe Gen4 (Wave 3C):
# - <= 1 MiB wire/shard (e.g. 512 KiB kv_ag): 2-phase Hier4x2 (204.1 us) beats Ring1D (246.2 us).
# - > 1 MiB wire/shard (e.g. 2.66 MiB ffn_ag, 2.56 MiB kv5_ag): single-piece Ring1D (1,003.1 us)
#   beats 2-phase Hier4x2 (1,248.9 us) and 2-piece Ring1D (1,272.8 us) by 20-27%.
# - Compressed i4_ring mlp_rs stays on 2-piece Ring1D (538.1 us vs 2-phase 767 us).
DEFAULT_SM89_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES = 1 << 20
DEFAULT_SM89_TP8_MIN_WIRE_PIECE_BYTES = 256 << 10
_LEGACY_W10A_SM89_TP8_MIN_WIRE_PIECE_BYTES = 2 << 20
PCIE_DMA_AG_SUPPORTS_1HOP = True
PCIE_DMA_AG_SUPPORTS_ASYMMETRIC_SHARDS = True
PCIE_DMA_AG_SUPPORTS_SCRATCH_VIEWS = True
PCIE_DMA_AG_SUPPORTS_TO_DST = True
PCIE_DMA_RS_SUPPORTS_1HOP = True
PCIE_DMA_RS_SUPPORTS_PIECE_SLICE = True
PCIE_DMA_SUPPORTS_PHASE_LOCK = True
PCIE_DMA_SUPPORTS_RS_AG_SLOTS = True
PCIE_DMA_A2A_SUPPORTS_MEMOP = True
PCIE_DMA_A2A_SUPPORTS_SM_LOCAL_COPY = True
PCIE_DMA_A2A_SUPPORTS_DMA_COPY = True
PCIE_DMA_SUPPORTS_HALF_SLOT_AR = True
PCIE_DMA_RS_SUPPORTS_P2P_DONE_EVENT = True
PCIE_DMA_SUPPORTS_SYM_AG_FAST = True
_AG_SINGLE_PIECE_MAX_BYTES = 3 << 20


class _ScratchSlabView:
    """Zero-copy __cuda_array_interface__ view over a local DMA scratch slot."""

    def __init__(self, ptr: int, nbytes: int, owner: object) -> None:
        self._owner = owner
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


def _pcie_dma_w11c_enabled(w11c: Optional[bool] = None) -> bool:
    """Resolve ``B12X_PCIE_DMA_W11C`` (default True; 0/off restores Wave 10A defaults)."""
    if w11c is not None:
        return bool(w11c)
    raw = os.getenv("B12X_PCIE_DMA_W11C", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_PCIE_DMA_W11C must be a boolean (0/1/true/false), got {raw!r}"
    )


def _pcie_dma_w12b_enabled(
    w12b: Optional[bool] = None, *, w11c_enabled: bool = True
) -> bool:
    """Resolve ``B12X_PCIE_DMA_W12B`` (default True when W11C is enabled; 0 restores W11 caps)."""
    if w12b is not None:
        return bool(w12b)
    raw = os.getenv("B12X_PCIE_DMA_W12B", "").strip().lower()
    if raw == "":
        return bool(w11c_enabled)
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_PCIE_DMA_W12B must be a boolean (0/1/true/false), got {raw!r}"
    )


def _pcie_dma_fused_wait_enabled(
    fused_wait: Optional[bool] = None,
    *,
    device: object = None,
    world_size: Optional[int] = None,
) -> bool:
    """Resolve ``B12X_PCIE_DMA_FUSED_WAIT`` (default False; 1/on opts in)."""
    del device, world_size
    if fused_wait is not None:
        return bool(fused_wait)
    raw = os.getenv("B12X_PCIE_DMA_FUSED_WAIT", "").strip().lower()
    if raw == "":
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_PCIE_DMA_FUSED_WAIT must be a boolean (0/1/true/false), got {raw!r}"
    )


def _parse_pieces_override(pieces: Optional[int | str] = None) -> int:
    """Resolve ``B12X_PCIE_DMA_PIECES`` (0/auto = auto, 1..MAX_PIECES = forced)."""
    if pieces is None:
        raw = os.getenv("B12X_PCIE_DMA_PIECES", "").strip().lower()
    else:
        raw = str(pieces).strip().lower()
    if raw in ("", "0", "auto"):
        return 0
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"B12X_PCIE_DMA_PIECES must be 'auto', 0, or 1..{MAX_PIECES}, got {raw!r}"
        ) from exc
    if not 0 <= value <= MAX_PIECES:
        raise ValueError(
            f"B12X_PCIE_DMA_PIECES must be in 0..{MAX_PIECES}, got {value}"
        )
    return value


def _parse_min_wire_piece_bytes(
    min_wire_piece_bytes: Optional[int | str] = None,
    *,
    is_sm89_tp8: bool = False,
    w11c_enabled: bool = True,
) -> tuple[int | None, bool]:
    """Resolve ``B12X_PCIE_DMA_MIN_WIRE_PIECE_BYTES`` into ``(bytes_or_none, explicit)``."""
    sm89_default = (
        DEFAULT_SM89_TP8_MIN_WIRE_PIECE_BYTES
        if w11c_enabled
        else _LEGACY_W10A_SM89_TP8_MIN_WIRE_PIECE_BYTES
    )
    if min_wire_piece_bytes is None:
        raw = os.getenv("B12X_PCIE_DMA_MIN_WIRE_PIECE_BYTES", "").strip().lower()
        if raw in ("", "auto"):
            return (sm89_default if is_sm89_tp8 else None, False)
        explicit = True
    else:
        raw = str(min_wire_piece_bytes).strip().lower()
        if raw in ("", "auto"):
            return (sm89_default if is_sm89_tp8 else None, False)
        explicit = True
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            "B12X_PCIE_DMA_MIN_WIRE_PIECE_BYTES must be 'auto' or a non-negative int, "
            f"got {raw!r}"
        ) from exc
    if value < 0:
        raise ValueError(
            f"B12X_PCIE_DMA_MIN_WIRE_PIECE_BYTES must be non-negative, got {value}"
        )
    return value, explicit


def _wire_codec_for_mode(fp8_mode: str) -> str:
    mode = str(fp8_mode)
    if mode.startswith("i8"):
        return "i8"
    if mode.startswith("i6"):
        return "i6"
    if mode.startswith("i4"):
        return "i4"
    if mode.startswith("mx"):
        return "mx"
    return "e4m3"


def _compressed_payload_bytes(elems: int, codec: str = "e4m3") -> int:
    """Payload byte length for a 128-element aligned compressed slice."""
    blocks = elems // FP8_QUANT_BLOCK
    if codec == "i6":
        return blocks * 96
    if codec == "i4":
        return blocks * 64
    return elems


def _compressed_scales_bytes(elems: int, codec: str = "e4m3") -> int:
    """Scale table byte length for a 128-element aligned compressed slice."""
    blocks = elems // FP8_QUANT_BLOCK
    if codec in ("i6", "i4"):
        return blocks * 8
    return blocks * 4


def _compressed_wire_bytes(elems: int, codec: str = "e4m3") -> int:
    """Wire footprint of a 128-element block-quantized slice ([payload][scales])."""
    return _compressed_payload_bytes(elems, codec) + _compressed_scales_bytes(
        elems, codec
    )


def _create_high_priority_stream(device: torch.device) -> torch.cuda.ExternalStream:
    """Create a dedicated non-pooled high-priority CUDA stream.

    A pooled torch.cuda.Stream can alias a caller's later graph capture stream,
    silently serializing DMA copies and flag kernels onto the capture stream.
    Highest stream priority lets lightweight FlagLaunch/AddLaunch kernels
    preempt concurrent multi-wave compute GEMMs instead of stalling the ring.
    """
    with torch.cuda.device(device):
        # Ensure the primary CUDA context is active on this device before driver calls.
        torch.cuda.current_stream(device)
        pstatus, _least, greatest = cuda.cuCtxGetStreamPriorityRange()
        if pstatus == cuda.CUresult.CUDA_SUCCESS and greatest < 0:
            status, handle = cuda.cuStreamCreateWithPriority(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, greatest
            )
        else:
            status, handle = cuda.cuStreamCreate(
                cuda.CUstream_flags.CU_STREAM_NON_BLOCKING
            )
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"creating high-priority DMA stream failed: {status}")
        try:
            stream = torch.cuda.ExternalStream(int(handle), device=device)
        except BaseException:
            cuda.cuStreamDestroy(handle)
            raise

    def release() -> None:
        try:
            with torch.cuda.device(device):
                status = cuda.cuStreamDestroy(handle)
                code = status[0] if isinstance(status, tuple) else status
                if code not in (
                    cuda.CUresult.CUDA_SUCCESS,
                    cuda.CUresult.CUDA_ERROR_DEINITIALIZED,
                    cuda.CUresult.CUDA_ERROR_CONTEXT_IS_DESTROYED,
                    cuda.CUresult.CUDA_ERROR_INVALID_CONTEXT,
                ):
                    logger.debug(
                        "ignoring cuStreamDestroy error during stream release: %s", code
                    )
        except Exception as exc:
            logger.debug("ignoring CUDA stream release error during GC: %s", exc)

    stream._b12x_release = finalize(stream, release)
    stream._b12x_release.atexit = False
    return stream


def _eager_replay_capacities(
    max_bytes: int,
    min_bytes: int,
    itemsize: int,
    world_size: int,
    *,
    max_elements: int | None = None,
) -> tuple[int, ...]:
    """Fixed element capacities with eight-value shards on every supported ring."""
    multiple = world_size * 8
    elements = max_bytes // itemsize
    if max_elements is not None:
        if max_elements <= 0 or max_elements > elements:
            raise ValueError("DMA dtype capacity must fit the positive ring byte bound")
        elements = max_elements
    elements -= elements % multiple
    if elements <= 0:
        raise ValueError("DMA replay capacity is too small")
    size_bytes = 1 << (max(1 << 20, min_bytes) - 1).bit_length()
    capacities = []
    while size_bytes < elements * itemsize:
        capacity = size_bytes // itemsize
        capacity -= capacity % multiple
        if capacity > 0:
            capacities.append(capacity)
        size_bytes *= 2
    return (*capacities, elements)


def _fp8_mode() -> str:
    """Opt-in compressed wire transport mode.

    "ag" (also "1"): keep the saturated bf16 reduce-scatter ring and
    quantize only the allgather phase. Final values quantize exactly once
    at their owner and are forwarded verbatim around the ring, so the
    error cost is a single rounding while AG wire bytes halve.

    "ring": quantize every reduce-scatter hop and the allgather payload,
    keeping the saturated neighbor-only topology while halving both phases.

    "a2a": quantize-once all-to-all (two roundings, half the wire in both
    phases).

    "i8" / "i8_ring" / "i8_a2a": the matching topology with a symmetric
    signed-INT8 payload. Both codecs use the same layout: one payload byte
    per value plus one fp32 scale per 128 values.

    "mx" / "mx_ring" / "mx_a2a": standard MXFP8, with E4M3 payload values
    and one E8M0 scale per 32 values. Four scale bytes per 128 values retain
    the same wire footprint as the other compressed codecs.

    Every compressed mode materializes the locally owned reduced shard through
    the same wire payload as its peers. An all-reduce result must be
    rank-identical; retaining a pre-wire BF16 owner shard while peers dequantize
    that shard gives every TP rank a different replicated activation.
    """

    return _normalize_fp8_mode(os.getenv("B12X_PCIE_DMA_FP8", "0"))


def _normalize_fp8_mode(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if raw in ("", "0", "false", "off", "no", "bf16", "lossless"):
        return ""
    if raw in ("a2a", "ring"):
        return raw
    if raw in (
        "i8",
        "int8",
        "i8_ag",
        "i8-ag",
        "ag_i8",
        "int8_ag",
        "int8-ag",
    ):
        return "i8"
    if raw in ("i8_ring", "i8-ring", "int8_ring", "int8-ring", "ring_i8"):
        return "i8_ring"
    if raw in ("i8_a2a", "i8-a2a", "int8_a2a", "int8-a2a", "a2a_i8"):
        return "i8_a2a"
    if raw in (
        "i6",
        "int6",
        "i6_ag",
        "i6-ag",
        "ag_i6",
        "int6_ag",
        "int6-ag",
    ):
        return "i6"
    if raw in ("i6_ring", "i6-ring", "int6_ring", "int6-ring", "ring_i6"):
        return "i6_ring"
    if raw in ("i6_a2a", "i6-a2a", "int6_a2a", "int6-a2a", "a2a_i6"):
        return "i6_a2a"
    if raw in (
        "i4",
        "int4",
        "i4_ag",
        "i4-ag",
        "ag_i4",
        "int4_ag",
        "int4-ag",
    ):
        return "i4"
    if raw in ("i4_ring", "i4-ring", "int4_ring", "int4-ring", "ring_i4"):
        return "i4_ring"
    if raw in ("i4_a2a", "i4-a2a", "int4_a2a", "int4-a2a", "a2a_i4"):
        return "i4_a2a"
    if raw in (
        "mx",
        "mxfp8",
        "mx_ag",
        "mx-ag",
        "mxfp8_ag",
        "mxfp8-ag",
        "ag_mx",
    ):
        return "mx"
    if raw in (
        "mx_ring",
        "mx-ring",
        "mxfp8_ring",
        "mxfp8-ring",
        "ring_mx",
    ):
        return "mx_ring"
    if raw in (
        "mx_a2a",
        "mx-a2a",
        "mxfp8_a2a",
        "mxfp8-a2a",
        "a2a_mx",
    ):
        return "mx_a2a"
    if raw in ("ag", "1"):
        return "ag"
    raise ValueError(f"unrecognized PCIe DMA wire mode: {value!r}")


def _load_kernels(ipc: CudaRTLibrary) -> DmaKernels:
    """Construct an unprepared transport façade for this IPC channel."""

    return DmaKernels(ipc)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _normalize_piece_slice(
    piece_slice: Optional[tuple[int, int]],
    *,
    shard_bytes: int,
    pieces: int,
) -> tuple[int, int, int]:
    """Resolve ``(p_start, p_end, effective_pieces)`` for ``reduce_scatter``.

    When ``piece_slice`` is ``None``, returns ``(0, pieces, pieces)``.
    When ``piece_slice=(slice_index, num_slices)`` is supplied:
    - validates ``1 <= num_slices <= MAX_PIECES``, ``0 <= slice_index < num_slices``,
      and ``shard_bytes % (num_slices * 16) == 0``;
    - adjusts ``pieces`` to a valid multiple of ``num_slices`` in
      ``[num_slices, MAX_PIECES]`` so every piece stays 16-byte aligned;
    - returns ``(p_start, p_end, effective_pieces)`` covering the exact disjoint
      piece slice assigned to ``slice_index``.
    """
    if piece_slice is None:
        return 0, int(pieces), int(pieces)
    if not isinstance(piece_slice, (tuple, list)) or len(piece_slice) != 2:
        raise ValueError(
            f"piece_slice must be a (slice_index, num_slices) pair, got {piece_slice!r}"
        )
    s_idx, n_slices = piece_slice
    if (
        isinstance(s_idx, bool)
        or isinstance(n_slices, bool)
        or not isinstance(s_idx, int)
        or not isinstance(n_slices, int)
    ):
        raise TypeError(f"piece_slice elements must be integers, got {piece_slice!r}")
    if n_slices < 1 or n_slices > MAX_PIECES:
        raise ValueError(
            f"piece_slice num_slices={n_slices} must be in [1, {MAX_PIECES}]"
        )
    if not (0 <= s_idx < n_slices):
        raise ValueError(f"piece_slice slice_index={s_idx} must be in [0, {n_slices})")
    if shard_bytes <= 0 or shard_bytes % (n_slices * 16) != 0:
        raise ValueError(
            f"shard_bytes={shard_bytes} must be positive and divisible by "
            f"num_slices * 16 ({n_slices * 16}) for piece_slice={piece_slice!r}"
        )
    effective_pieces = int(pieces)
    if (
        effective_pieces < n_slices
        or effective_pieces > MAX_PIECES
        or effective_pieces % n_slices != 0
        or shard_bytes % (effective_pieces * 16) != 0
    ):
        valid = [
            cand
            for cand in range(n_slices, MAX_PIECES + 1, n_slices)
            if shard_bytes % (cand * 16) == 0
        ]
        # Prefer the largest valid multiple <= requested pieces; otherwise the smallest >= pieces.
        below = [cand for cand in valid if cand <= effective_pieces]
        effective_pieces = below[-1] if below else valid[0]
    per_slice = effective_pieces // n_slices
    return s_idx * per_slice, (s_idx + 1) * per_slice, effective_pieces


def _normalize_shard_bytes_per_rank(
    shard_bytes_per_rank: Optional[Sequence[int]],
    *,
    world_size: int,
    shard_bytes: int,
) -> tuple[int, ...]:
    if shard_bytes_per_rank is None:
        return (shard_bytes,) * world_size
    if len(shard_bytes_per_rank) != world_size:
        raise ValueError(
            f"shard_bytes_per_rank must have length {world_size}, "
            f"got {len(shard_bytes_per_rank)}"
        )
    normalized = tuple(int(v) for v in shard_bytes_per_rank)
    for r, nbytes in enumerate(normalized):
        if nbytes < 0 or nbytes > shard_bytes or (nbytes & 15) != 0:
            raise ValueError(
                f"shard_bytes_per_rank[{r}]={nbytes} must be 16-byte aligned and in [0, {shard_bytes}]"
            )
    return normalized


def _piece_span(active_bytes: int, piece: int, piece_bytes: int) -> tuple[int, int]:
    off = piece * piece_bytes
    if off >= active_bytes:
        return off, 0
    return off, min(piece_bytes, active_bytes - off)


def supports_segmented_all_gather() -> bool:
    """Return True when segmented ``dma_copy`` AllGather is supported."""
    return True


def _normalize_source_segments(
    segments: Optional[Sequence[torch.Tensor]],
    *,
    device: torch.device,
    local_bytes: int,
    shard_bytes: int,
) -> Optional[tuple[tuple[int, int], ...]]:
    """Validate and lower local source segments to ``((src_ptr, nbytes), ...)``."""
    if segments is None:
        return None
    segs = tuple(segments)
    if not segs:
        raise ValueError("segments must be a non-empty sequence of tensors")
    resolved: list[tuple[int, int]] = []
    total_bytes = 0
    for idx, seg in enumerate(segs):
        if not isinstance(seg, torch.Tensor):
            raise TypeError(
                f"segments[{idx}] must be a torch.Tensor, got {type(seg).__name__}"
            )
        if seg.device != device:
            raise ValueError(
                f"segments[{idx}] must be on channel device {device}, got {seg.device}"
            )
        if not seg.is_contiguous():
            raise ValueError(f"segments[{idx}] must be contiguous")
        nbytes = int(seg.numel()) * int(seg.element_size())
        total_bytes += nbytes
        if nbytes > 0:
            resolved.append((int(seg.data_ptr()), nbytes))
    if total_bytes < local_bytes or total_bytes > shard_bytes:
        raise ValueError(
            f"total segment bytes ({total_bytes}) must be in "
            f"[local_bytes={local_bytes}, shard_bytes={shard_bytes}]"
        )
    return tuple(resolved)


def _emit_segmented_dma_copy(
    copy_fn,
    dst_ptr: int,
    src_segments: Sequence[tuple[int, int]],
    logical_off: int,
    length: int,
) -> None:
    """Copy logical range ``[logical_off, logical_off + length)`` from disjoint
    source segments ``[(src_ptr, seg_bytes), ...]`` into contiguous ``dst_ptr``
    using back-to-back ``copy_fn`` transfers (zero intermediate pack buffer).
    """
    if length <= 0:
        return
    rem_skip = int(logical_off)
    rem_len = int(length)
    cur_dst = int(dst_ptr)
    for src_ptr, seg_bytes in src_segments:
        if rem_len <= 0:
            break
        if seg_bytes <= 0:
            continue
        if rem_skip >= seg_bytes:
            rem_skip -= seg_bytes
            continue
        take = min(rem_len, seg_bytes - rem_skip)
        copy_fn(cur_dst, int(src_ptr) + rem_skip, take)
        cur_dst += take
        rem_len -= take
        rem_skip = 0
    if rem_len != 0:
        raise ValueError(
            "segmented DMA source shorter than requested logical range "
            f"(logical_off={logical_off}, length={length}, remaining={rem_len})"
        )


SUPPORTS_DIRECT_DST_TARGETS = True
SUPPORTS_DATA_DONE_EVENT = True
PCIE_DMA_AG_SUPPORTS_DIRECT_DST_TARGETS = SUPPORTS_DIRECT_DST_TARGETS
PCIE_DMA_AG_SUPPORTS_DATA_DONE_EVENT = SUPPORTS_DATA_DONE_EVENT


def _normalize_dst_targets(
    dst_targets: Sequence[
        tuple[torch.Tensor, Sequence[int], Sequence[int], Sequence[int]]
    ],
    *,
    device: torch.device,
    world_size: int,
    active_bytes: tuple[int, ...],
    src_ranges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...]:
    """Validate and lower multi-target direct-dst all-gather specs.

    Each entry in ``dst_targets`` is ``(dst_tensor, src_offsets, dst_offsets, nbytes_per_rank)``,
    mapping logical byte slice ``[src_offsets[r], src_offsets[r] + nbytes_per_rank[r])`` of rank
    ``r``'s gathered shard directly into ``dst_tensor`` at byte offset ``dst_offsets[r]``.
    """
    specs = tuple(dst_targets)
    if not specs:
        raise ValueError("dst_targets must be a non-empty sequence")
    resolved: list[tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    for idx, spec in enumerate(specs):
        if len(spec) != 4:
            raise ValueError(
                f"dst_targets[{idx}] must be a 4-tuple (dst, src_offs, dst_offs, nbytes)"
            )
        dst, src_offs, dst_offs, lengths = spec
        if not isinstance(dst, torch.Tensor):
            raise TypeError(f"dst_targets[{idx}][0] must be a torch.Tensor")
        if dst.device != device or not dst.is_contiguous():
            raise ValueError(
                f"dst_targets[{idx}] must be contiguous on channel device {device}, "
                f"got device={dst.device} contiguous={dst.is_contiguous()}"
            )
        if (
            len(src_offs) != world_size
            or len(dst_offs) != world_size
            or len(lengths) != world_size
        ):
            raise ValueError(
                f"dst_targets[{idx}] offset/length tuples must have length {world_size}"
            )
        s_t = tuple(int(v) for v in src_offs)
        d_t = tuple(int(v) for v in dst_offs)
        n_t = tuple(int(v) for v in lengths)
        dst_ptr = int(dst.data_ptr())
        dst_nbytes = int(dst.numel()) * int(dst.element_size())
        for src_ptr, src_nbytes in src_ranges:
            if (
                src_nbytes > 0
                and dst_nbytes > 0
                and src_ptr < dst_ptr + dst_nbytes
                and dst_ptr < src_ptr + src_nbytes
            ):
                raise ValueError(f"dst_targets[{idx}] overlaps source storage")
        for r in range(world_size):
            if n_t[r] < 0 or s_t[r] < 0 or d_t[r] < 0:
                raise ValueError(
                    f"dst_targets[{idx}] rank {r} has negative offset/length"
                )
            if s_t[r] + n_t[r] > active_bytes[r]:
                raise ValueError(
                    f"dst_targets[{idx}] rank {r} source span [{s_t[r]}, {s_t[r] + n_t[r]}) "
                    f"exceeds active_bytes[{r}]={active_bytes[r]}"
                )
            if d_t[r] + n_t[r] > dst_nbytes:
                raise ValueError(
                    f"dst_targets[{idx}] rank {r} dst span [{d_t[r]}, {d_t[r] + n_t[r]}) "
                    f"exceeds dst_nbytes={dst_nbytes}"
                )
        resolved.append((dst_ptr, s_t, d_t, n_t))
    written_intervals: list[tuple[int, int, int, int]] = []
    for idx, (dst_ptr, _s_t, d_t, n_t) in enumerate(resolved):
        for r in range(world_size):
            if n_t[r] > 0:
                written_intervals.append(
                    (dst_ptr + d_t[r], dst_ptr + d_t[r] + n_t[r], idx, r)
                )
    written_intervals.sort(key=lambda item: (item[0], item[1]))
    for prev, curr in zip(written_intervals, written_intervals[1:]):
        if curr[0] < prev[1]:
            raise ValueError(
                f"dst_targets[{prev[2]}] rank {prev[3]} and dst_targets[{curr[2]}] "
                f"rank {curr[3]} write overlapping destination slices "
                f"[{prev[0]}, {prev[1]}) and [{curr[0]}, {curr[1]})"
            )
    return tuple(resolved)


def _emit_piece_to_targets(
    copy_fn,
    piece_scratch_ptr: int,
    piece_off: int,
    piece_len: int,
    rank_idx: int,
    targets: Sequence[tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
) -> None:
    """Clip a received logical piece ``[piece_off, piece_off + piece_len)`` of ``rank_idx``
    against each direct destination target and issue 0-SM ``copy_fn`` transfers."""
    if piece_len <= 0:
        return
    p_end = piece_off + piece_len
    for dst_base, src_offs, dst_offs, lengths in targets:
        t_len = lengths[rank_idx]
        if t_len <= 0:
            continue
        t_start = src_offs[rank_idx]
        t_end = t_start + t_len
        ov_start = piece_off if piece_off >= t_start else t_start
        ov_end = p_end if p_end <= t_end else t_end
        if ov_end > ov_start:
            copy_fn(
                dst_base + dst_offs[rank_idx] + (ov_start - t_start),
                piece_scratch_ptr + (ov_start - piece_off),
                ov_end - ov_start,
            )


def _parse_ring_order(
    ring_order: Optional[Sequence[int]],
    world_size: int,
    *,
    device: object = None,
) -> tuple[int, ...]:
    """Parse and validate a ring permutation over ``range(world_size)``.

    On dual-socket SM89 TP8 hosts with asymmetric cross-socket links (for example
    2-socket EPYC 7A23), defaulting to ``(0, 1, 2, 3, 5, 7, 6, 4)`` routes
    cross-socket edges through full-speed links (3->5, 4->0) and avoids
    half-rate xGMI hops (GPU7->S0, GPU5->GPU0/1).
    """
    if ring_order is None:
        raw = os.getenv("B12X_PCIE_DMA_RING_ORDER", "").strip()
        if not raw:
            if world_size == 8 and _is_sm89_cuda_device(device):
                return SM89_TP8_DEFAULT_RING_ORDER
            return tuple(range(world_size))
        try:
            parsed = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
        except ValueError as exc:
            raise ValueError(
                f"B12X_PCIE_DMA_RING_ORDER must be comma-separated ints, got {raw!r}"
            ) from exc
    else:
        parsed = tuple(int(r) for r in ring_order)
    if len(parsed) != world_size or set(parsed) != set(range(world_size)):
        raise ValueError(
            f"PCIe DMA ring_order must be a permutation of 0..{world_size - 1}, "
            f"got {parsed!r}"
        )
    return parsed


def _normalize_schedule(
    schedule: Optional[str],
    world_size: int,
    *,
    device: object = None,
) -> str:
    if schedule is None:
        env_raw = os.getenv("B12X_PCIE_DMA_SCHEDULE")
        if env_raw is None or not env_raw.strip():
            return (
                "auto"
                if (world_size == 8 and _is_sm89_cuda_device(device))
                else "ring"
            )
        raw = env_raw
    else:
        raw = str(schedule)
    normalized = raw.strip().lower()
    if normalized in ("", "ring", "flat", "flat_ring"):
        return "ring"
    if normalized == "auto":
        return "auto" if world_size == 8 else "ring"
    if normalized in ("hier4x2", "hier", "4x2", "dual4"):
        if world_size != 8:
            raise ValueError(
                f"PCIe DMA schedule='hier4x2' requires world_size=8, got {world_size}"
            )
        return "hier4x2"
    raise ValueError(
        f"unrecognized PCIe DMA schedule {raw!r}; expected 'auto', 'ring', or 'hier4x2'"
    )


def _hier4x2_max_bytes(default: int = DEFAULT_HIER4X2_MAX_BYTES) -> int:
    raw = os.getenv("B12X_PCIE_DMA_HIER4X2_MAX_BYTES", "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(
            f"B12X_PCIE_DMA_HIER4X2_MAX_BYTES must be non-negative, got {value}"
        )
    return value


def _hier4x2_threshold_bytes(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"{env_name} must be non-negative, got {value}")
    return value


def _hier4x2_staged(
    staged: Optional[bool | str],
    *,
    world_size: int,
    device: object = None,
) -> bool:
    """Whether hier4x2 Phase 2 stages cross-socket twins into two unidirectional waves.

    On dual-socket SM89 TP8 hosts, 8 simultaneous bidirectional cross-socket CE
    DMAs (0<->4, 1<->6, 2<->5, 3<->7) trigger xGMI credit thrash (~1.27 GB/s).
    Staging into Socket 0 -> Socket 1 followed by Socket 1 -> Socket 0 avoids
    bidirectional collision with zero extra flag slots.
    """
    if isinstance(staged, bool):
        return staged
    if staged is not None:
        raw = str(staged).strip().lower()
    else:
        raw = os.getenv("B12X_PCIE_DMA_HIER4X2_STAGED", "").strip().lower()
    if not raw:
        # Measured on dual-socket SM89 TP8: bidirectional Phase 2 beats
        # staged 2-wave by 13-16% across T=64..256 (169.6 vs 193.9 us, 200.4 vs
        # 227.0 us, 308.9 vs 358.2 us) because xGMI links are full-duplex.
        return False
    if raw in ("1", "true", "yes", "on", "staged"):
        return True
    if raw in ("0", "false", "no", "off", "bidir", "checker", "checkerboard", "2wave"):
        return False
    raise ValueError(
        "B12X_PCIE_DMA_HIER4X2_STAGED must be a boolean (0/1/true/false) or 'checker', "
        f"got {raw!r}"
    )


def _hier4x2_twin_mode(staged: Optional[bool | str]) -> str:
    """Resolve twin cross-socket schedule: ``'bidir'``, ``'staged'``, or ``'checker'``."""
    if isinstance(staged, bool):
        return "staged" if staged else "bidir"
    if staged is not None:
        raw = str(staged).strip().lower()
    else:
        raw = os.getenv("B12X_PCIE_DMA_HIER4X2_STAGED", "").strip().lower()
    if not raw or raw in ("0", "false", "no", "off", "bidir"):
        return "bidir"
    if raw in ("1", "true", "yes", "on", "staged"):
        return "staged"
    if raw in ("checker", "checkerboard", "2wave"):
        return "checker"
    raise ValueError(
        "B12X_PCIE_DMA_HIER4X2_STAGED must be a boolean (0/1/true/false) or 'checker', "
        f"got {raw!r}"
    )


def _parse_twin_pairs(
    twin_pairs: Optional[Sequence[tuple[int, int]] | str] = None,
    *,
    require_cross_socket: bool = True,
) -> tuple[tuple[tuple[int, int], ...], bool]:
    """Parse and validate 4 cross-socket twin pairs covering ranks ``0..7``.

    Accepts ``B12X_PCIE_DMA_TWIN_PAIRS="0:4,1:6,2:5,3:7"`` (or explicit sequence
    of 4 ``(a, b)`` pairs). Returns ``(pairs, explicitly_configured)``.
    """
    explicit = False
    if twin_pairs is None:
        raw = os.getenv("B12X_PCIE_DMA_TWIN_PAIRS", "").strip()
        if not raw:
            return SM89_TP8_DEFAULT_TWIN_PAIRS, False
        explicit = True
        pairs_list: list[tuple[int, int]] = []
        for token in raw.split(","):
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
            try:
                pairs_list.append((int(parts[0]), int(parts[1])))
            except ValueError as exc:
                raise ValueError(
                    f"B12X_PCIE_DMA_TWIN_PAIRS must contain integer ranks, got {raw!r}"
                ) from exc
        parsed = tuple(pairs_list)
    elif isinstance(twin_pairs, str):
        explicit = True
        pairs_list = []
        for token in twin_pairs.split(","):
            tok = token.strip()
            if not tok:
                continue
            sep = ":" if ":" in tok else "-" if "-" in tok else None
            if sep is None:
                raise ValueError(f"twin_pairs entry {tok!r} must use 'a:b' format")
            parts = [p.strip() for p in tok.split(sep)]
            if len(parts) != 2:
                raise ValueError(f"twin_pairs entry {tok!r} must have two rank ints")
            pairs_list.append((int(parts[0]), int(parts[1])))
        parsed = tuple(pairs_list)
    else:
        explicit = True
        parsed = tuple((int(a), int(b)) for a, b in twin_pairs)
    flat = [r for pair in parsed for r in pair]
    if len(parsed) != 4 or len(flat) != 8 or set(flat) != set(range(8)):
        raise ValueError(
            "PCIe DMA twin_pairs must contain 4 disjoint pairs covering 0..7, "
            f"got {parsed!r}"
        )
    if require_cross_socket:
        for a, b in parsed:
            if (a < 4) == (b < 4):
                raise ValueError(
                    "PCIe DMA twin_pairs must form a cross-socket involution "
                    f"(each pair must link 0..3 with 4..7), got {parsed!r}"
                )
    return parsed, explicit


def _parse_hier4x2_topology(
    twin_pairs: Optional[Sequence[tuple[int, int]] | str] = None,
    socket_rings: Optional[Sequence[Sequence[int]] | str] = None,
) -> tuple[
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    tuple[int, ...],
    tuple[tuple[int, int, int, int], tuple[int, int, int, int]],
    bool,
]:
    """Resolve dual-socket 4x2 rings, twin bijection, and Butterfly socket tables.

    Returns ``(s0_ring, s1_ring, twin_map, butterfly_sockets, explicit)`` where:
    - ``s0_ring`` and ``s1_ring`` are disjoint 4-rank intra-socket ring orders
      (default ``(0, 1, 2, 3)`` and ``(4, 5, 6, 7)``).
    - ``twin_map[r]`` is rank ``r``'s cross-socket twin (involution; default
      ``(4, 6, 5, 7, 0, 2, 1, 3)`` for ``0:4,1:6,2:5,3:7``).
    - ``butterfly_sockets`` aligns Socket 1's lane indices with ``s0_ring``'s
      twins: ``(s0_ring, tuple(twin_map[r] for r in s0_ring))``.
    """
    pairs, explicit_pairs = _parse_twin_pairs(twin_pairs)
    twin_list = [-1] * 8
    for a, b in pairs:
        twin_list[a] = b
        twin_list[b] = a
    twin_map = tuple(twin_list)

    explicit_rings = False
    if socket_rings is None:
        raw_rings = os.getenv("B12X_PCIE_DMA_SOCKET_RINGS", "").strip()
        if raw_rings:
            explicit_rings = True
            groups = [g.strip() for g in raw_rings.split(";") if g.strip()]
            if len(groups) != 2:
                raise ValueError(
                    "B12X_PCIE_DMA_SOCKET_RINGS must be 'r0,r1,r2,r3;r4,r5,r6,r7', "
                    f"got {raw_rings!r}"
                )
            try:
                s0_ring = tuple(int(x.strip()) for x in groups[0].split(",") if x.strip())
                s1_ring = tuple(int(x.strip()) for x in groups[1].split(",") if x.strip())
            except ValueError as exc:
                raise ValueError(
                    f"B12X_PCIE_DMA_SOCKET_RINGS must contain ints, got {raw_rings!r}"
                ) from exc
        else:
            s0_ring = tuple(a for a, _ in pairs)
            s1_set = {b for _, b in pairs}
            s1_ring = (
                SM89_TP8_DEFAULT_SOCKET_RINGS[1]
                if s1_set == set(SM89_TP8_DEFAULT_SOCKET_RINGS[1])
                else tuple(sorted(s1_set))
            )
    elif isinstance(socket_rings, str):
        explicit_rings = True
        groups = [g.strip() for g in socket_rings.split(";") if g.strip()]
        if len(groups) != 2:
            raise ValueError(
                f"socket_rings must be 'r0,r1,r2,r3;r4,r5,r6,r7', got {socket_rings!r}"
            )
        s0_ring = tuple(int(x.strip()) for x in groups[0].split(",") if x.strip())
        s1_ring = tuple(int(x.strip()) for x in groups[1].split(",") if x.strip())
    else:
        explicit_rings = True
        if len(socket_rings) != 2:
            raise ValueError(f"socket_rings must have 2 sockets, got {socket_rings!r}")
        s0_ring = tuple(int(x) for x in socket_rings[0])
        s1_ring = tuple(int(x) for x in socket_rings[1])

    s0_set, s1_set = set(s0_ring), set(s1_ring)
    if (
        len(s0_ring) != 4
        or len(s1_ring) != 4
        or len(s0_set) != 4
        or len(s1_set) != 4
        or (s0_set | s1_set) != set(range(8))
    ):
        raise ValueError(
            "PCIe DMA socket_rings must partition 0..7 into two 4-rank rings, "
            f"got {s0_ring!r} and {s1_ring!r}"
        )
    for a, b in pairs:
        if not ((a in s0_set and b in s1_set) or (a in s1_set and b in s0_set)):
            raise ValueError(
                f"twin pair ({a}, {b}) must connect Socket 0 {s0_ring} "
                f"and Socket 1 {s1_ring}"
            )
    butterfly_sockets = (
        s0_ring,
        tuple(twin_map[r] for r in s0_ring),
    )
    return (
        s0_ring,  # type: ignore[return-value]
        s1_ring,  # type: ignore[return-value]
        twin_map,
        butterfly_sockets,  # type: ignore[return-value]
        explicit_pairs or explicit_rings,
    )


def _normalize_hier4x2_mode(
    mode: Optional[str],
    world_size: int,
    *,
    device: object = None,
    twin_pairs_configured: bool = False,
) -> tuple[str, bool]:
    """Resolve ``B12X_PCIE_DMA_HIER4X2`` into ``(mode, explicit)``.

    Modes:
    - ``"off"``: disable Hier4x2 (when ``explicit=True``, forces 1D 8-GPU ring).
    - ``"2phase"``: force 2-Phase Hier4x2 4-Ring + Twin for all TP8 sizes.
    - ``"butterfly"``: force Wave 6A Butterfly Hier4x2 for all TP8 sizes.
    - ``"auto"``: Butterfly <= size cap, 2-Phase 4-Ring + Twin > size cap.
    """
    if mode is None:
        env_raw = os.getenv("B12X_PCIE_DMA_HIER4X2")
        if env_raw is None or not env_raw.strip():
            active = world_size == 8 and (
                _is_sm89_cuda_device(device) or twin_pairs_configured
            )
            return ("auto" if active else "off"), False
        raw = env_raw
        explicit = True
    else:
        raw = str(mode)
        explicit = True
    normalized = raw.strip().lower()
    if normalized in ("", "auto"):
        active = world_size == 8 and (
            _is_sm89_cuda_device(device) or twin_pairs_configured
        )
        return ("auto" if active else "off"), False
    if normalized in ("0", "off", "false", "no", "ring1d", "flat"):
        return "off", explicit
    if normalized in ("1", "on", "true", "yes", "2phase", "ring", "ring4x2", "hier4x2"):
        if world_size != 8:
            raise ValueError(
                f"B12X_PCIE_DMA_HIER4X2={raw!r} requires world_size=8, got {world_size}"
            )
        return "2phase", explicit
    if normalized in ("butterfly", "bfly"):
        if world_size != 8:
            raise ValueError(
                f"B12X_PCIE_DMA_HIER4X2={raw!r} requires world_size=8, got {world_size}"
            )
        return "butterfly", explicit
    raise ValueError(
        "B12X_PCIE_DMA_HIER4X2 must be auto, 1/on/2phase, butterfly, or 0/off; "
        f"got {raw!r}"
    )


def _normalize_rs_ag_schedule(
    schedule: str,
    rs_ag_schedule: Optional[str],
    world_size: int,
    *,
    device: object = None,
) -> str:
    """Resolve the schedule ('auto', 'hier4x2', or 'ring') for reduce_scatter and all_gather."""
    if rs_ag_schedule is None:
        env_raw = os.getenv("B12X_PCIE_DMA_RS_AG_SCHEDULE")
        if env_raw is None or not env_raw.strip():
            if schedule == "hier4x2":
                return "hier4x2"
            if schedule == "ring":
                return "ring"
            return (
                "auto"
                if (world_size == 8 and _is_sm89_cuda_device(device))
                else "ring"
            )
        raw = env_raw
    else:
        raw = str(rs_ag_schedule)
    normalized = raw.strip().lower()
    if normalized in ("", "auto"):
        if schedule == "hier4x2":
            return "hier4x2"
        if schedule == "ring":
            return "ring"
        return (
            "auto"
            if (world_size == 8 and _is_sm89_cuda_device(device))
            else "ring"
        )
    if normalized in ("ring", "flat", "flat_ring"):
        return "ring"
    if normalized in ("hier4x2", "hier", "4x2", "dual4", "butterfly"):
        if world_size != 8:
            raise ValueError(
                f"PCIe DMA rs_ag_schedule='hier4x2' requires world_size=8, got {world_size}"
            )
        return "hier4x2"
    raise ValueError(
        f"unrecognized PCIe DMA RS/AG schedule {raw!r}; expected 'auto', 'ring', or 'hier4x2'"
    )


class PCIeDmaAllReduce:
    """Single-channel ring allreduce over IPC scratch buffers.

    A channel is a single ordered stream context; concurrent use from
    multiple CUDA streams needs separate channels (same contract as the
    oneshot runtime).
    """

    SUPPORTS_DIRECT_DST_TARGETS = SUPPORTS_DIRECT_DST_TARGETS
    SUPPORTS_DATA_DONE_EVENT = SUPPORTS_DATA_DONE_EVENT

    def __init__(
        self,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_bytes: int,
        ext_module=None,
        fp8: Optional[str] = None,
        ipc=None,
        all_reduce_capable: bool = True,
        scratch_slots: Optional[int] = None,
        use_memop_sync: bool = False,
        use_ag_1hop: Optional[bool] = None,
        use_rs_1hop: Optional[bool] = None,
        use_ag_phase_lock: Optional[bool] = None,
        half_slot_all_reduce: bool = True,
        use_a2a_dma_copy: bool = True,
        use_rs_p2p_done: bool = True,
        use_halfslot_direct_dst: bool = True,
        sym_ag_fast_mode: int = 1,
        ring_order: Optional[Sequence[int]] = None,
        schedule: Optional[str] = None,
        hier4x2_staged: Optional[bool] = None,
        rs_ag_schedule: Optional[str] = None,
        hier4x2: Optional[str] = None,
        twin_pairs: Optional[Sequence[tuple[int, int]] | str] = None,
        socket_rings: Optional[Sequence[Sequence[int]] | str] = None,
        pieces: Optional[int | str] = None,
        min_wire_piece_bytes: Optional[int | str] = None,
        w11c: Optional[bool] = None,
        w12b: Optional[bool] = None,
        fused_wait: Optional[bool] = None,
    ) -> None:
        # Kept only as a source-compatible keyword for callers that used to
        # inject the removed C++ extension.  Device work is always CuTe DSL.
        del ext_module
        self.group = exchange_group
        self.rank = dist.get_rank(group=exchange_group)
        self.world_size = dist.get_world_size(group=exchange_group)
        self.device = _normalize_device(device)
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                "PCIe DMA all-reduce supports only the reviewed world sizes "
                f"{SUPPORTED_WORLD_SIZES}, got {self.world_size}"
            )
        if self.device.type != "cuda":
            raise ValueError("PCIe ring allreduce requires a CUDA device")
        self._is_sm89_tp8 = (
            self.world_size == 8 and _is_sm89_cuda_device(self.device)
        )
        self._w11c_enabled = _pcie_dma_w11c_enabled(w11c)
        self._w12b_enabled = _pcie_dma_w12b_enabled(
            w12b, w11c_enabled=self._w11c_enabled
        )
        self._fused_wait = _pcie_dma_fused_wait_enabled(
            fused_wait, device=self.device, world_size=self.world_size
        )
        self._ring_order = _parse_ring_order(
            ring_order, self.world_size, device=self.device
        )
        self._ring_pos = self._ring_order.index(self.rank)
        self._ring_next = self._ring_order[(self._ring_pos + 1) % self.world_size]
        self._ring_prev = self._ring_order[(self._ring_pos - 1) % self.world_size]
        (
            self._hier4x2_s0_ring,
            self._hier4x2_s1_ring,
            self._hier4x2_twin_map,
            self._hier4x2_sockets,
            twin_explicit,
        ) = _parse_hier4x2_topology(twin_pairs, socket_rings)
        self._hier4x2_mode, self._hier4x2_explicit = _normalize_hier4x2_mode(
            hier4x2,
            self.world_size,
            device=self.device,
            twin_pairs_configured=twin_explicit,
        )
        self._schedule = _normalize_schedule(
            schedule, self.world_size, device=self.device
        )
        sm89_w12b = self._is_sm89_tp8 and self._w12b_enabled
        self._hier4x2_max_bytes = _hier4x2_max_bytes(
            DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES
            if sm89_w12b
            else DEFAULT_HIER4X2_MAX_BYTES
        )
        self._hier4x2_rs_max_bytes = _hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_RS_MAX_BYTES",
            DEFAULT_SM89_W12B_HIER4X2_RS_MAX_BYTES
            if sm89_w12b
            else DEFAULT_HIER4X2_RS_MAX_BYTES,
        )
        self._hier4x2_ag_max_bytes = _hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_AG_MAX_BYTES",
            DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES
            if sm89_w12b
            else DEFAULT_HIER4X2_AG_MAX_BYTES,
        )
        self._hier4x2_ar_compressed_max_bytes = _hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_AR_MAX_BYTES",
            DEFAULT_SM89_W12B_HIER4X2_MAX_BYTES
            if sm89_w12b
            else DEFAULT_HIER4X2_AR_COMPRESSED_MAX_BYTES,
        )
        self._hier4x2_2phase_rs_max_wire_bytes = _hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES",
            DEFAULT_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES,
        )
        self._hier4x2_2phase_ar_max_wire_bytes = _hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES",
            DEFAULT_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES,
        )
        self._hier4x2_2phase_ag_max_wire_bytes = _hier4x2_threshold_bytes(
            "B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES",
            DEFAULT_SM89_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES
            if self._is_sm89_tp8
            else DEFAULT_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES,
        )
        self._hier4x2_staged = _hier4x2_staged(
            hier4x2_staged, world_size=self.world_size, device=self.device
        )
        self._hier4x2_twin_mode = _hier4x2_twin_mode(hier4x2_staged)
        self._rs_ag_schedule = _normalize_rs_ag_schedule(
            self._schedule, rs_ag_schedule, self.world_size, device=self.device
        )
        if self._hier4x2_mode == "off" and self._hier4x2_explicit:
            self._schedule = "ring"
            self._rs_ag_schedule = "ring"
        elif self._hier4x2_mode in ("2phase", "butterfly") and self.world_size == 8:
            if schedule is None and not os.getenv("B12X_PCIE_DMA_SCHEDULE", "").strip():
                self._schedule = "hier4x2"
            if (
                rs_ag_schedule is None
                and not os.getenv("B12X_PCIE_DMA_RS_AG_SCHEDULE", "").strip()
            ):
                self._rs_ag_schedule = "hier4x2"
        elif (
            self._hier4x2_mode == "auto"
            and twin_explicit
            and self.world_size == 8
        ):
            if schedule is None and not os.getenv("B12X_PCIE_DMA_SCHEDULE", "").strip():
                self._schedule = "auto"
            if (
                rs_ag_schedule is None
                and not os.getenv("B12X_PCIE_DMA_RS_AG_SCHEDULE", "").strip()
            ):
                self._rs_ag_schedule = "auto"
        self.max_bytes = int(max_bytes)

        def wire_mode() -> str:
            if fp8 is not None:
                return _normalize_fp8_mode(fp8)
            mode = _fp8_mode()
            if self._is_sm89_tp8:
                # Dual-socket SM89 TP8 explicitly permits B12X_PCIE_DMA_FP8 (e.g. i6_ring / i4_ring).
                return mode
            if self.world_size in (4, 8) and mode:
                raise ValueError(
                    "TP4/TP8 DMA requires B12X_PCIE_DMA_FP8=0 by default; "
                    "compressed modes require explicit fp8= on every rank"
                )
            return mode

        if self.world_size in (4, 8):
            # Resolve the effective wire once. No rank may enter IPC allocation
            # or the optional memop exchange if another rejected its policy.
            self._fp8 = _run_collective_preallocation_setup(
                owner="PCIe DMA wire policy",
                exchange_group=exchange_group,
                setup=wire_mode,
            )
            _require_collective_contract(
                owner="PCIe DMA channel",
                exchange_group=exchange_group,
                contract=(
                    self._fp8,
                    self.max_bytes,
                    all_reduce_capable,
                    scratch_slots,
                    half_slot_all_reduce,
                    use_memop_sync,
                    use_ag_phase_lock,
                    use_ag_1hop,
                    use_rs_1hop,
                    sym_ag_fast_mode,
                    self._ring_order,
                    self._schedule,
                    self._rs_ag_schedule,
                    self._hier4x2_mode,
                    self._hier4x2_s0_ring,
                    self._hier4x2_s1_ring,
                    self._hier4x2_twin_map,
                    self._fused_wait,
                    self._hier4x2_2phase_rs_max_wire_bytes,
                    self._hier4x2_2phase_ar_max_wire_bytes,
                    self._hier4x2_2phase_ag_max_wire_bytes,
                ),
            )
        else:
            self._fp8 = wire_mode()
        # Callers may supply the shared-memory allocator, e.g. VMM storage
        # that an exporter retains at recorded addresses.
        if ipc is None:
            ipc = CudaRTLibrary()
            ipc.cudaSetDevice(self.device.index or 0)
        self._ipc = ipc
        self._kernels = _load_kernels(self._ipc)
        self._closed = False
        self._capture_context_depth = 0
        self._eager_replays: dict[
            torch.dtype,
            tuple[tuple[torch.Tensor, torch.Tensor, torch.cuda.CUDAGraph], ...],
        ] = {}

        self.shard_capacity = _align_up(
            (self.max_bytes + self.world_size - 1) // self.world_size, SCRATCH_ALIGN
        )
        if self.world_size == 16 and self._fp8:
            raise ValueError(
                "TP16 4x4 PCIe DMA ring supports lossless BF16/FP16/FP32 only; "
                f"got compressed mode {self._fp8!r}"
            )
        self._owned_streams: list[torch.cuda.ExternalStream] = []
        self._copy_stream = None
        self._flag_stream = None
        self._ag_copy_stream = None
        self._ag_flag_stream = None
        self._local_accum: torch.Tensor | None = None
        self._flag_slots = FLAG_SLOTS
        flags_bytes = FLAG_SLOTS * FLAG_STRIDE
        if self.world_size == 16:
            self._scratch_slots = 16
            self.all_reduce_capable = True
            self.half_slot_all_reduce = False
            self._ar_slot_stride = self.shard_capacity
            self.all_reduce_max_bytes = self.max_bytes
            self._island, self._lane = divmod(self.rank, 4)
            self._intra_nxt = 4 * self._island + (self._lane + 1) % 4
            self._intra_prv = 4 * self._island + (self._lane - 1) % 4
            self._cross_nxt = 4 * ((self._island + 1) % 4) + self._lane
            self._cross_prv = 4 * ((self._island - 1) % 4) + self._lane
            peer_ranks = (
                self._intra_nxt,
                self._intra_prv,
                self._cross_nxt,
                self._cross_prv,
            )
            counters_bytes = _align_up(3 * FLAG_SLOTS * 4, SCRATCH_ALIGN)
            header_bytes = _align_up(flags_bytes + counters_bytes, SCRATCH_ALIGN)
            slab_bytes = header_bytes + 16 * self.shard_capacity
            self.slab_bytes = slab_bytes
            self._slab_nbytes = slab_bytes
            self._slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group,
                slab_bytes,
                zero_fill=True,
                ipc=self._ipc,
                peer_ranks=peer_ranks,
            )
            self._flags_base = list(self._slab.peer_ptrs)
            self._scratch_base = [
                ptr + header_bytes if ptr else 0 for ptr in self._slab.peer_ptrs
            ]
            self._scratch_u8_views: tuple[torch.Tensor, ...] = ()
            # Monotonic counters live inside the zero-initialized IPC slab so
            # exported cores retain zero-init semantics with no extra regions.
            self._send_counters = None
            self._wait_counters = None
            self._wait_done = None
            self._send_counters_base = self._slab.local_ptr + flags_bytes
            self._wait_counters_base = self._send_counters_base + FLAG_SLOTS * 4
            self._wait_done_base = self._wait_counters_base + FLAG_SLOTS * 4
            # Local-only ping-pong accumulators for RS (never IPC-exported).
            self._local_accum = torch.empty(
                8 * self.shard_capacity, dtype=torch.uint8, device=self.device
            )
            try:
                self._copy_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._copy_stream)
                self._flag_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._flag_stream)
                self._piece_events = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._p2_piece_events = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._copied_intra = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._copied_cross = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._sent_intra = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._sent_cross = [torch.cuda.Event() for _ in range(3 * MAX_PIECES)]
                self._copied_events = []
                self._sent_events = []
                self._input_ready = torch.cuda.Event()
                self._p1_done = torch.cuda.Event()
                self._p2p_done_event = torch.cuda.Event()
                self._ag_ready = None
                self._a2a_qdone = []
                self._a2a_ownq = []
            except BaseException:
                self._destroy_owned_streams()
                raise
        else:
            min_slots = self.world_size - 1
            full_slots = 2 * min_slots
            if scratch_slots is None:
                steps = full_slots if all_reduce_capable else min_slots
            else:
                steps = int(scratch_slots)
                if steps < min_slots:
                    raise ValueError(
                        f"PCIe DMA scratch_slots={steps} must be at least world_size - 1 ({min_slots})"
                    )
                if all_reduce_capable and steps < full_slots:
                    raise ValueError(
                        f"PCIe DMA all_reduce_capable=True requires at least {full_slots} scratch_slots, got {steps}"
                    )
            self._scratch_slots = steps
            self.all_reduce_capable = bool(all_reduce_capable) and steps >= full_slots
            self.half_slot_all_reduce = False
            self._ar_slot_stride = self.shard_capacity if self.all_reduce_capable else 0
            self.all_reduce_max_bytes = self.max_bytes if self.all_reduce_capable else 0
            counters_bytes = _align_up(3 * FLAG_SLOTS * 4, SCRATCH_ALIGN)
            header_bytes = _align_up(flags_bytes + counters_bytes, SCRATCH_ALIGN)
            slab_bytes = header_bytes + steps * self.shard_capacity
            self.slab_bytes = slab_bytes
            self._slab_nbytes = slab_bytes
            self._slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group, slab_bytes, zero_fill=True, ipc=self._ipc
            )
            self._flags_base = list(self._slab.peer_ptrs)
            self._scratch_base = [ptr + header_bytes for ptr in self._slab.peer_ptrs]
            # Pre-built zero-copy byte views over local scratch slots (allocated
            # once at channel init so consumer-direct all_gather is graph-capture safe).
            self._scratch_u8_views = tuple(
                torch.as_tensor(
                    _ScratchSlabView(
                        self._scratch_base[self.rank] + step * self.shard_capacity,
                        self.shard_capacity,
                        self._slab,
                    ),
                    device=self.device,
                )
                for step in range(self._scratch_slots)
            )
            # Monotonic counters live inside the zero-initialized IPC slab so
            # exported cores retain zero-init semantics with no extra regions.
            self._send_counters = None
            self._wait_counters = None
            self._wait_done = None
            self._send_counters_base = self._slab.local_ptr + flags_bytes
            self._wait_counters_base = self._send_counters_base + FLAG_SLOTS * 4
            self._wait_done_base = self._wait_counters_base + FLAG_SLOTS * 4
            try:
                self._copy_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._copy_stream)
                self._flag_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._flag_stream)
                # Separate CE/flag streams for the a2a broadcast phase (so allgather
                # traffic overlaps reduce-scatter traffic instead of queueing behind
                # it). Ring all_gather also reuses _ag_copy_stream for decoupled
                # local D2D output placement so main and copy_stream never stall
                # next-hop forwarding behind local copies.
                self._ag_copy_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._ag_copy_stream)
                self._ag_flag_stream = _create_high_priority_stream(self.device)
                self._owned_streams.append(self._ag_flag_stream)
                # Persistent cross-stream events: captured graphs keep references to
                # recorded events, so per-call temporaries must not be destroyed.
                self._piece_events = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._phase_events = [torch.cuda.Event() for _ in range(2 * MAX_PIECES)]
                self._ag_local_events = [
                    torch.cuda.Event() for _ in range(2 * MAX_PIECES)
                ]
                self._copied_events = [
                    torch.cuda.Event()
                    for _ in range(2 * (self.world_size - 1) * MAX_PIECES)
                ]
                self._sent_events = [
                    torch.cuda.Event()
                    for _ in range(2 * (self.world_size - 1) * MAX_PIECES)
                ]
                self._input_ready = torch.cuda.Event()
                self._ag_ready = torch.cuda.Event()
                self._p2p_done_event = torch.cuda.Event()
                self._a2a_qdone = [torch.cuda.Event() for _ in range(MAX_PIECES)]
                self._a2a_ownq = [torch.cuda.Event() for _ in range(MAX_PIECES)]
            except BaseException:
                self._destroy_owned_streams()
                raise
        self._fp8_stage = None
        self._fp8_stage_stride = 0
        if self._fp8:
            max_shard_elems = self.max_bytes // 2 // self.world_size
            codec = _wire_codec_for_mode(self._fp8)
            stride = max(
                SCRATCH_ALIGN,
                _align_up(
                    _compressed_wire_bytes(max_shard_elems, codec), SCRATCH_ALIGN
                ),
            )
            self._fp8_stage = torch.empty(
                self.world_size * stride, dtype=torch.uint8, device=self.device
            )
            self._fp8_stage_stride = stride
        # Persistent 4-byte device constant copied via CE to peer flag slots in
        # zero-SM stream-memop mode; kept outside zero-initialized peer storage
        # so exported checkpoints retain the constant value 1 across reload.
        self._const_one = torch.ones(1, dtype=torch.int32, device=self.device)
        memop_requested = (
            bool(use_memop_sync)
            and self.world_size != 16
            and self._fp8 not in ("a2a", "i8_a2a", "i6_a2a", "i4_a2a", "mx_a2a")
        )
        if memop_requested:
            local_supported = bool(supports_stream_mem_ops(self.device.index or 0))
            gathered = [False] * self.world_size
            dist.all_gather_object(gathered, local_supported, group=exchange_group)
            self._use_memop_sync = all(gathered)
        else:
            self._use_memop_sync = False
        self._use_ag_1hop: Optional[bool] = (
            None if use_ag_1hop is None else bool(use_ag_1hop)
        )
        self._use_rs_1hop: Optional[bool] = (
            None if use_rs_1hop is None else bool(use_rs_1hop)
        )
        self._last_ag_scratch_1hop: Optional[bool] = None
        if sym_ag_fast_mode not in (0, 1, 2, 3):
            raise ValueError(
                f"sym_ag_fast_mode must be 0, 1, 2, or 3, got {sym_ag_fast_mode!r}"
            )
        self._use_a2a_dma_copy = bool(use_a2a_dma_copy)
        self._use_rs_p2p_done = bool(use_rs_p2p_done)
        self._use_halfslot_direct_dst = bool(use_halfslot_direct_dst)
        self._use_sym_ag_fast = int(sym_ag_fast_mode)
        if (
            self.world_size != 16
            and not self.all_reduce_capable
            and not self._fp8
            and bool(half_slot_all_reduce)
        ):
            full_slots = 2 * (self.world_size - 1)
            total_scratch_bytes = self._scratch_slots * self.shard_capacity
            half_slot_cap = (total_scratch_bytes // full_slots) & ~(SCRATCH_ALIGN - 1)
            if half_slot_cap >= SCRATCH_ALIGN:
                self.half_slot_all_reduce = True
                self._ar_slot_stride = half_slot_cap
                self.all_reduce_max_bytes = min(
                    self.max_bytes, self.world_size * half_slot_cap
                )
        self._use_ag_phase_lock: Optional[bool] = (
            None if use_ag_phase_lock is None else bool(use_ag_phase_lock)
        )
        self._pieces_override = _parse_pieces_override(pieces)
        (
            self._min_wire_piece_bytes,
            self._min_wire_piece_bytes_explicit,
        ) = _parse_min_wire_piece_bytes(
            min_wire_piece_bytes,
            is_sm89_tp8=self._is_sm89_tp8,
            w11c_enabled=self._w11c_enabled,
        )
        self._a2a_chunks_override = int(os.getenv("B12X_PCIE_DMA_A2A_CHUNKS", "0"))
        self.min_bytes = 0
        wire_modes = {
            "i8": "int8-ag",
            "i8_ring": "int8-ring",
            "i8_a2a": "int8-a2a",
            "i6": "int6-ag",
            "i6_ring": "int6-ring",
            "i6_a2a": "int6-a2a",
            "i4": "int4-ag",
            "i4_ring": "int4-ring",
            "i4_a2a": "int4-a2a",
            "mx": "mxfp8-ag",
            "mx_ring": "mxfp8-ring",
            "mx_a2a": "mxfp8-a2a",
        }
        self.wire_mode = wire_modes.get(
            self._fp8, f"fp8-{self._fp8}" if self._fp8 else "bf16"
        )
        logger.debug("[PCIe DMA allreduce] wire mode: %s", self.wire_mode)

    def _flag_ptr(self, rank: int, slot: int) -> int:
        return self._flags_base[rank] + slot * FLAG_STRIDE

    def _send_counter_ptr(self, slot: int) -> int:
        return self._send_counters_base + slot * 4

    def _wait_counter_ptr(self, slot: int) -> int:
        return self._wait_counters_base + slot * 4

    def _wait_done_ptr(self, slot: int) -> int:
        return self._wait_done_base + slot * 4

    def _scratch_ptr(self, rank: int, step: int) -> int:
        return self._scratch_base[rank] + step * self.shard_capacity

    def _ar_scratch_ptr(self, rank: int, step: int) -> int:
        stride = (
            getattr(self, "_ar_slot_stride", self.shard_capacity) or self.shard_capacity
        )
        return self._scratch_base[rank] + step * stride

    def _wait_tuple(self, slot: int) -> tuple[int, int, int]:
        return (
            self._flag_ptr(self.rank, slot),
            self._wait_counter_ptr(slot),
            self._wait_done_ptr(slot),
        )

    def _ring_done_handshake(self, prv: int, fused_wait: bool) -> None:
        """Neighbor end handshake so the next call/replay cannot clobber scratch."""
        if fused_wait:
            done_sync1 = _RING_FUSED_DONE_SLOT
            self._kernels.dma_sync_peer1(
                self._flag_ptr(prv, done_sync1),
                self._flag_ptr(self.rank, done_sync1),
                self._send_counter_ptr(done_sync1),
            )
        else:
            done = FLAG_SLOTS - 2
            self._kernels.dma_set_flag(
                self._flag_ptr(prv, done), self._send_counter_ptr(done)
            )
            self._kernels.dma_wait_flag(
                self._flag_ptr(self.rank, done),
                self._wait_counter_ptr(done),
            )

    @property
    def p2p_done_event(self) -> torch.cuda.Event:
        """Persistent CUDA event recorded after ReduceScatter P2P finishes (before dma_add3)."""
        return self._p2p_done_event

    @staticmethod
    def _done_slot_tp4(dst: int, src: int) -> int:
        return _MEMOP_DONE_TP4_FLAG_BASE + dst * 3 + (src - int(src > dst))

    def _wait_flags(self, slots: Sequence[int], use_memop: bool) -> None:
        if use_memop:
            self._kernels.dma_memop_wait_reset(
                [self._flag_ptr(self.rank, slot) for slot in slots]
            )
            return
        for slot in slots:
            self._kernels.dma_wait_flag(
                self._flag_ptr(self.rank, slot),
                self._wait_counter_ptr(slot),
            )

    def _tp3_phase_lock_step(
        self,
        *,
        main: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        k: int,
        p: int,
        use_memop: bool,
        const_one: int,
    ) -> None:
        """Align TP3 1-hop sub-round transitions to eliminate 2-to-1 PCIe RX incast.

        Invoked on ``main`` immediately after this rank receives its incoming
        sub-round ``(p, k)`` payload (so this rank's RX link is idle). Notifies
        the peer that will send to this rank in the next sub-round
        (``(rank + 1 + k) % 3``), waits for the matching ready signal from this
        rank's next destination, and gates ``copy_stream`` before issuing the
        next sub-round transfer.
        """
        kernels = self._kernels
        next_sender = (self.rank + 1 + k) % 3
        pslot = _TP3_PHASE_FLAG_BASE + k * MAX_PIECES + p
        if use_memop:
            kernels.dma_copy(self._flag_ptr(next_sender, pslot), const_one, 4)
        else:
            kernels.dma_set_flag(
                self._flag_ptr(next_sender, pslot),
                self._send_counter_ptr(pslot),
            )
        self._wait_flags((pslot,), use_memop)
        phase_events = getattr(self, "_phase_events", None)
        pev = (
            phase_events[k * MAX_PIECES + p]
            if phase_events is not None
            else self._piece_events[p]
        )
        pev.record(main)
        copy_stream.wait_event(pev)

    def _finish_done_barrier(
        self,
        main: torch.cuda.Stream,
        *,
        use_memop: bool,
        extra_streams: Sequence[torch.cuda.Stream] = (),
        data_done_event: Optional[torch.cuda.Event] = None,
        fused_wait: bool = False,
    ) -> None:
        """Drain auxiliary streams and complete the end-of-collective credit handshake."""
        main.wait_stream(self._copy_stream)
        for stream in extra_streams:
            main.wait_stream(stream)
        if data_done_event is not None:
            data_done_event.record(main)
        if use_memop:
            # Flush all local scratch reads and 1 -> 0 flag resets at system
            # scope on `main` before signaling peers that scratch is reusable.
            self._kernels.dma_memop_barrier_sys()
            const_one = self._const_one.data_ptr()
            if self.world_size == 4:
                peers = tuple(p for p in range(4) if p != self.rank)
                for peer in peers:
                    self._kernels.dma_copy(
                        self._flag_ptr(peer, self._done_slot_tp4(peer, self.rank)),
                        const_one,
                        4,
                    )
                self._kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(self.rank, self._done_slot_tp4(self.rank, peer))
                        for peer in peers
                    ]
                )
            else:
                done = FLAG_SLOTS - 2
                prv = getattr(self, "_ring_prev", (self.rank - 1) % self.world_size)
                self._kernels.dma_copy(self._flag_ptr(prv, done), const_one, 4)
                self._kernels.dma_memop_wait_reset([self._flag_ptr(self.rank, done)])
            return
        main.wait_stream(self._flag_stream)
        prv = getattr(self, "_ring_prev", (self.rank - 1) % self.world_size)
        self._ring_done_handshake(prv, fused_wait)

    def _pick_pieces(
        self,
        shard_elems: int,
        shard_bytes: int,
        *,
        min_piece_bytes: Optional[int] = None,
        elem_align: int = 8,
    ) -> int:
        override = getattr(self, "_pieces_override", 0)
        if 1 <= override <= MAX_PIECES:
            if shard_elems % (override * elem_align) == 0:
                return override
            return 1
        configured = getattr(self, "_min_wire_piece_bytes", None)
        explicit_floor = getattr(self, "_min_wire_piece_bytes_explicit", False)
        if explicit_floor and configured is not None:
            threshold = int(configured)
        elif min_piece_bytes is not None:
            threshold = int(min_piece_bytes)
        elif configured is not None:
            threshold = int(configured)
        elif getattr(self, "_is_sm89_tp8", False):
            threshold = (
                DEFAULT_SM89_TP8_MIN_WIRE_PIECE_BYTES
                if getattr(self, "_w11c_enabled", True)
                else _LEGACY_W10A_SM89_TP8_MIN_WIRE_PIECE_BYTES
            )
        else:
            threshold = 512 << 10
        if (
            shard_elems % (2 * elem_align) == 0
            and shard_bytes // 2 >= threshold
        ):
            return 2
        return 1

    def _pick_ag_pieces(self, shard_elems: int, shard_bytes: int) -> int:
        """Select piece count for all-gather.

        Keep ``pieces=1`` for ``<= 3 MiB`` shards on both SM89 TP8 and SM120 unless
        an explicit ``B12X_PCIE_DMA_PIECES`` or ``B12X_PCIE_DMA_MIN_WIRE_PIECE_BYTES``
        override is set (Wave 3C 8-GPU SM89 proof: 2.66 MiB ffn_ag drops from
        1,272.8 us at pieces=2 to 1,003.1 us at pieces=1 while RS keeps pieces=2).
        """
        override = getattr(self, "_pieces_override", 0)
        if 1 <= override <= MAX_PIECES:
            return self._pick_pieces(shard_elems, shard_bytes)
        if getattr(self, "_min_wire_piece_bytes_explicit", False):
            return self._pick_pieces(
                shard_elems,
                shard_bytes,
                elem_align=16 if shard_bytes == shard_elems else 8,
            )
        if shard_bytes <= _AG_SINGLE_PIECE_MAX_BYTES:
            return 1
        return self._pick_pieces(shard_elems, shard_bytes)

    def _scratch_tensor_view(
        self, step: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Return a zero-copy CUDA tensor view of local scratch slot ``step``."""
        nbytes = 1
        for dim in shape:
            nbytes *= int(dim)
        nbytes *= dtype.itemsize
        if nbytes > self.shard_capacity:
            raise ValueError(
                f"requested scratch view ({nbytes} B) exceeds shard_capacity ({self.shard_capacity} B)"
            )
        views = getattr(self, "_scratch_u8_views", ())
        if step < len(views):
            raw = views[step]
        else:
            raw = torch.as_tensor(
                _ScratchSlabView(
                    self._scratch_ptr(self.rank, step),
                    self.shard_capacity,
                    getattr(self, "_slab", None),
                ),
                device=self.device,
            )
        return raw[:nbytes].view(dtype).view(shape)

    def scratch_slot_views(
        self, *, shape: tuple[int, ...], dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        """Return zero-copy views for this rank's ``world_size - 1`` incoming AG scratch slots."""
        if self._closed:
            raise RuntimeError("PCIe DMA channel is closed")
        return tuple(
            self._scratch_tensor_view(k, tuple(shape), dtype)
            for k in range(self.world_size - 1)
        )

    def should_allreduce(self, inp: torch.Tensor) -> bool:
        ar_capable = bool(getattr(self, "all_reduce_capable", True))
        half_slot = bool(getattr(self, "half_slot_all_reduce", False))
        if (
            self._closed
            or (not ar_capable and not half_slot)
            or inp.device != self.device
        ):
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        numel = inp.numel()
        if numel <= 0 or numel % (self.world_size * 8) != 0:
            return False
        size_bytes = numel * inp.element_size()
        if size_bytes < self.min_bytes:
            return False
        return inp.is_contiguous() and size_bytes <= self.max_bytes

    def should_all_gather(self, inp: torch.Tensor) -> bool:
        if self._closed or inp.device != self.device:
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        numel = inp.numel()
        if numel <= 0 or numel % 8 != 0:
            return False
        size_bytes = numel * inp.element_size()
        return inp.is_contiguous() and size_bytes <= self.shard_capacity

    def should_reduce_scatter(self, inp: torch.Tensor) -> bool:
        if self._closed or inp.device != self.device:
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        if inp.ndim < 1 or inp.shape[0] % self.world_size != 0:
            return False
        numel = inp.numel()
        if numel <= 0 or numel % (self.world_size * 8) != 0:
            return False
        size_bytes = numel * inp.element_size()
        return inp.is_contiguous() and size_bytes <= self.max_bytes

    def _pick_a2a_pieces(self, slice_bytes: int) -> int:
        override = getattr(self, "_pieces_override", 0)
        if 1 <= override <= MAX_PIECES:
            if slice_bytes % (override * 16) == 0:
                return override
            return 1
        configured = getattr(self, "_min_wire_piece_bytes", None)
        if configured is not None:
            threshold = int(configured)
        elif getattr(self, "_is_sm89_tp8", False):
            threshold = (
                DEFAULT_SM89_TP8_MIN_WIRE_PIECE_BYTES
                if getattr(self, "_w11c_enabled", True)
                else _LEGACY_W10A_SM89_TP8_MIN_WIRE_PIECE_BYTES
            )
        else:
            threshold = 512 << 10
        if slice_bytes % 32 == 0 and slice_bytes // 2 >= threshold:
            return 2
        return 1

    def should_all_to_all(self, inp: torch.Tensor) -> bool:
        if (
            self._closed
            or self.world_size not in ALL_TO_ALL_WORLD_SIZES
            or inp.device != self.device
        ):
            return False
        if inp.dtype not in ALL_TO_ALL_DTYPES:
            return False
        if inp.ndim < 2 or inp.shape[0] != self.world_size:
            return False
        if not inp.is_contiguous():
            return False
        slice_elems = inp.numel() // self.world_size
        slice_bytes = slice_elems * inp.element_size()
        if slice_bytes <= 0 or slice_bytes % 16 != 0:
            return False
        if slice_bytes > self.shard_capacity:
            return False
        return slice_bytes * self.world_size <= self.max_bytes

    def prepare_eager_replay(
        self, dtype: torch.dtype, *, max_elements: int | None = None
    ) -> None:
        """Precapture bounded-capacity lossless rings for later eager calls.

        Call collectively before serving. Powers-of-two capacities, capped at
        max_bytes, bound padding traffic without capturing on a request path.
        Graphs borrow one private input/output allocation per dtype. Live sizes
        select a covering graph, not a compilation or allocation cache entry.
        The private output cannot alias a retained result.
        max_elements bounds this dtype independently of the ring byte capacity,
        so preparing FP32 reductions does not double BF16 replay storage.
        """
        if self._closed or self._fp8:
            raise ValueError("eager replay requires an open lossless DMA ring")
        if dtype not in SUPPORTED_DTYPES:
            raise TypeError(f"unsupported DMA replay dtype: {dtype}")
        if max_elements is None:
            elements = self.max_bytes // dtype.itemsize
        else:
            if isinstance(max_elements, bool) or not isinstance(max_elements, int):
                raise TypeError("DMA replay max_elements must be an integer")
            if max_elements * dtype.itemsize > self.max_bytes:
                raise ValueError(
                    f"DMA replay max_elements={max_elements} for {dtype} "
                    f"exceeds max_bytes={self.max_bytes}"
                )
            elements = max_elements
        alignment = self.world_size * 8
        elements -= elements % alignment
        if elements <= 0:
            raise ValueError(
                f"DMA replay capacity must contain at least {alignment} elements"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare DMA eager replay before CUDA graph capture")
        capacities = _eager_replay_capacities(
            self.max_bytes,
            self.min_bytes,
            dtype.itemsize,
            self.world_size,
            max_elements=max_elements,
        )
        if dtype in self._eager_replays:
            if capacities[-1] != self._eager_replays[dtype][-1][0].numel():
                raise ValueError(
                    "DMA dtype replay capacity cannot change after preparation"
                )
            return
        elements = capacities[-1]
        with torch.cuda.device(self.device):
            source = torch.zeros(elements, dtype=dtype, device=self.device)
            result = torch.empty_like(source)
            replays = []
            for capacity in capacities:
                source_view, result_view = source[:capacity], result[:capacity]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._all_reduce_on_device(source_view, out=result_view)
                replays.append((source_view, result_view, graph))
        self._eager_replays[dtype] = tuple(replays)

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run only the already-prepared fixed DMA channel."""

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(state, "run"):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if out is None:
            out = torch.empty_like(inp)
        return state.run(inp, out=out)

    def supports_segmented_all_gather(self) -> bool:
        """Return True: this channel supports multi-segment ``dma_copy`` AllGather."""
        return True

    def all_gather(
        self,
        inp: Optional[torch.Tensor],
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        dst_targets: Optional[
            Sequence[tuple[torch.Tensor, Sequence[int], Sequence[int], Sequence[int]]]
        ] = None,
        shard_shape: Optional[Sequence[int]] = None,
        dtype: Optional[torch.dtype] = None,
        data_done_event: Optional[torch.cuda.Event] = None,
    ) -> Optional[torch.Tensor]:
        """Experimental Copy-Engine all-gather `[shape] -> [world_size, *shape]`.

        Experimental API: opt in by preparing a DMA plan for this channel via
        ``b12x.comm.pcie.plan(query, runtime=channel)`` and passing the
        materialized ``plan`` here.

        Limitations:
            - Supported dtypes: ``torch.bfloat16``, ``torch.float16``, ``torch.float32``.
            - ``inp`` (and ``out`` when provided) must be contiguous on this
              channel's CUDA device, with ``inp.numel()`` nonzero and divisible by 8.
            - ``inp.nbytes`` must not exceed ``self.shard_capacity``.
            - ``out`` must have shape ``(world_size, *inp.shape)`` and storage
              strictly disjoint from ``inp`` (in-place / aliased outputs are rejected).
            - Optional ``shard_bytes_per_rank`` specifies per-rank live prefix byte
              lengths (each 16-byte aligned and ``<= inp.nbytes``) so asymmetric
              shards avoid transferring and copying zero-padded tails.
            - Optional ``segments`` supplies disjoint contiguous local source slices
              (e.g., ``(vals_slice, sc_slice)``) sent via back-to-back ``dma_copy``
              transfers into contiguous offsets on peers with zero pack buffer.
            - Optional ``dst_targets`` lands gathered slices directly into disjoint
              destination tensors via 0-SM Copy-Engine D2D writes instead of ``out``.
            - Optional ``data_done_event`` is recorded once all local destination
              writes complete and before the all-peer exit barrier.
            - Channel submissions must be serialized across invocations and graphs.
        """

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if dst_targets is not None:
            if out is not None:
                raise ValueError("DMA all_gather cannot combine out and dst_targets")
            return state.run_all_gather(
                inp,
                out=None,
                shard_bytes_per_rank=shard_bytes_per_rank,
                segments=segments,
                dst_targets=dst_targets,
                shard_shape=shard_shape,
                dtype=dtype,
                data_done_event=data_done_event,
            )
        if inp is None or not self.should_all_gather(inp):
            shape_desc = None if inp is None else tuple(inp.shape)
            dtype_desc = None if inp is None else inp.dtype
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={shape_desc}, dtype={dtype_desc})"
            )
        if out is None:
            out = torch.empty(
                (self.world_size, *inp.shape), dtype=inp.dtype, device=inp.device
            )
        if (
            shard_bytes_per_rank is None
            and segments is None
            and data_done_event is None
        ):
            return state.run_all_gather(inp, out=out)
        kwargs = {}
        if shard_bytes_per_rank is not None:
            kwargs["shard_bytes_per_rank"] = shard_bytes_per_rank
        if segments is not None:
            kwargs["segments"] = segments
        if data_done_event is not None:
            kwargs["data_done_event"] = data_done_event
        return state.run_all_gather(inp, out=out, **kwargs)

    def all_gather_to_dst(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        data_done_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """Zero-SM Copy-Engine all-gather directly into ``out`` (0 ``CopyLaunch`` SMs).

        Identical semantics and synchronization to :meth:`all_gather`, but uses
        Copy-Engine 1D D2D ``dma_copy`` (``cudaMemcpyAsync``) for own-shard and
        received-piece placement instead of SM-launched ``dma_sm_copy`` so
        concurrent saturated compute kernels never starve placement copies.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if out is None:
            out = torch.empty(
                (self.world_size, *inp.shape), dtype=inp.dtype, device=inp.device
            )
        return self._run_prepared_all_gather(
            inp,
            out=out,
            state=state,
            shard_bytes_per_rank=shard_bytes_per_rank,
            segments=segments,
            zero_sm_copy=True,
            data_done_event=data_done_event,
        )

    def all_gather_to_dst_targets(
        self,
        inp: Optional[torch.Tensor],
        dst_targets: Sequence[
            tuple[torch.Tensor, Sequence[int], Sequence[int], Sequence[int]]
        ],
        *,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        shard_shape: Optional[Sequence[int]] = None,
        dtype: Optional[torch.dtype] = None,
        data_done_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Zero-SM multi-target Copy-Engine all-gather landing directly into disjoint
        destination slices ``[(dst_tensor, src_offs, dst_offs, nbytes_per_rank), ...]``.

        Pipelines per-piece Copy-Engine D2D writes directly into final rank slices on
        ``_ag_copy_stream`` with zero SM unpack launches and zero extra VRAM.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        self._run_prepared_all_gather(
            inp,
            out=None,
            state=state,
            shard_bytes_per_rank=shard_bytes_per_rank,
            segments=segments,
            zero_sm_copy=True,
            dst_targets=dst_targets,
            shard_shape=shard_shape,
            dtype=dtype,
            data_done_event=data_done_event,
        )

    def all_gather_to_scratch(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, ...]:
        """Zero-copy all-gather returning rank-indexed views ``(r0, ..., r{W-1})``.

        Transfers peers' shards into this rank's pre-allocated DMA scratch slots
        with ZERO intermediate ``CopyLaunch``es and ZERO ``shared_raw`` output
        allocation. ``views[self.rank]`` is ``inp`` itself; remote rank
        ``(self.rank - 1 - k) % world_size`` is a zero-copy view of local
        scratch slot ``k``.

        The caller MUST invoke :meth:`release_all_gather_scratch` (or use the
        :meth:`all_gather_scratch_views` context manager) on the same stream
        after its consumer kernel finishes reading the returned views, before
        issuing any subsequent collective on this channel.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather_to_scratch"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy ring allgather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if segments is None:
            return state.run_all_gather_to_scratch(
                inp, shard_bytes_per_rank=shard_bytes_per_rank
            )
        return state.run_all_gather_to_scratch(
            inp, shard_bytes_per_rank=shard_bytes_per_rank, segments=segments
        )

    def all_gather_segments_to_scratch(
        self,
        segments: Sequence[torch.Tensor],
        *,
        shard_shape: Sequence[int],
        dtype: torch.dtype,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        local_view: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, ...]:
        """Zero-copy segmented all-gather directly from disjoint local ``segments``.

        Issues back-to-back ``dma_copy`` transfers directly from ``segments``
        into contiguous offsets in peer DMA scratch slots (0 B extra VRAM).
        Returns rank-indexed views ``(r0, ..., r{W-1})`` where remote peers have
        shape ``tuple(shard_shape)`` and ``dtype`` and ``views[self.rank]`` is
        ``local_view`` when provided (else ``segments[0]``).
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_gather_segments_to_scratch"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        return state.run_all_gather_segments_to_scratch(
            segments,
            shard_shape=tuple(int(d) for d in shard_shape),
            dtype=dtype,
            shard_bytes_per_rank=shard_bytes_per_rank,
            local_view=local_view,
        )

    def release_all_gather_scratch(self, *, plan: Plan) -> None:
        """Complete the all-peer exit barrier after consumer kernels read scratch views."""
        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "release_all_gather_scratch"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        state.release_all_gather_scratch()

    @contextmanager
    def all_gather_scratch_views(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
    ):
        """Context manager yielding rank-indexed zero-copy scratch views and releasing on exit."""
        views = self.all_gather_to_scratch(
            inp, plan=plan, shard_bytes_per_rank=shard_bytes_per_rank
        )
        try:
            yield views
        finally:
            self.release_all_gather_scratch(plan=plan)

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        piece_slice: Optional[tuple[int, int]] = None,
        p2p_done_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        """Experimental Copy-Engine ring reduce-scatter `[world_size * rows, *tail] -> [rows, *tail]`.

        Runs ``world_size - 1`` Copy-Engine peer-copy and ``dma_add`` reduction
        hops across the channel's preallocated IPC scratch slots and writes
        this rank's summed shard directly into ``out`` without a trailing
        all-gather phase.

        Optional ``piece_slice=(slice_index, num_slices)`` executes only the
        corresponding disjoint contiguous piece range of the unsplit ``inp``
        and writes directly into the matching slice of ``out`` with zero extra
        buffers or copies.

        Experimental API: opt in by preparing a DMA plan for this channel via
        ``b12x.comm.pcie.plan(query, runtime=channel)`` and passing the
        materialized ``plan`` here.

        Limitations:
            - Supported dtypes: ``torch.bfloat16``, ``torch.float16``, ``torch.float32``.
            - ``inp`` (and ``out`` when provided) must be contiguous on this
              channel's CUDA device, with ``inp.ndim >= 1``,
              ``inp.shape[0] % world_size == 0``, ``inp.numel()`` nonzero, and
              ``inp.numel() % (world_size * 8) == 0``.
            - ``inp.nbytes`` must not exceed ``self.max_bytes``.
            - ``out`` must have shape ``(inp.shape[0] // world_size, *inp.shape[1:])``
              and storage strictly disjoint from ``inp`` (in-place or aliased
              outputs are rejected).
            - Executes lossless ``dma_add`` ring reductions regardless of any
              compressed ``all_reduce`` wire mode configured on the channel.
            - Channel submissions must be serialized across invocations and graphs.
        """

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_reduce_scatter"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_reduce_scatter(inp):
            raise ValueError(
                "input does not satisfy ring reduce_scatter requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        if out is None:
            out = torch.empty(
                (inp.shape[0] // self.world_size, *inp.shape[1:]),
                dtype=inp.dtype,
                device=self.device,
            )
        if piece_slice is None and p2p_done_event is None:
            return state.run_reduce_scatter(inp, out=out)
        kwargs = {}
        if piece_slice is not None:
            kwargs["piece_slice"] = piece_slice
        if p2p_done_event is not None:
            kwargs["p2p_done_event"] = p2p_done_event
        return state.run_reduce_scatter(inp, out=out, **kwargs)

    def all_to_all(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Experimental Copy-Engine all-to-all `[world_size, *slice] -> [world_size, *slice]`.

        Exchanges ``inp[peer]`` from this rank to ``out[self.rank]`` on ``peer``
        across the channel's preallocated IPC scratch slots without arithmetic.
        Each rank transfers ``(world_size - 1) * slice_bytes`` over PCIe.

        Experimental API: opt in by preparing a DMA plan for this channel via
        ``b12x.comm.pcie.plan(query, runtime=channel)`` and passing the
        materialized ``plan`` here.

        Limitations:
            - Supported dtypes: ``torch.bfloat16``, ``torch.float16``,
              ``torch.float32``, ``torch.float8_e4m3fn``, ``torch.uint8``.
            - ``inp`` (and ``out`` when provided) must be contiguous on this
              channel's CUDA device, with ``inp.ndim >= 2`` and
              ``inp.shape[0] == self.world_size``.
            - Each per-peer slice must be nonzero, 16-byte aligned, and at most
              ``self.shard_capacity`` bytes, with ``inp.nbytes <= self.max_bytes``.
            - ``out`` must match ``inp`` shape, dtype, and device, and be either
              storage-disjoint from ``inp`` or identical to ``inp`` (in-place);
              partially overlapping storage is rejected.
            - Channel submissions must be serialized across invocations and graphs.
        """

        state = require_prepared(plan, "comm.pcie", self.device)
        if not hasattr(state, "require_runtime") or not hasattr(
            state, "run_all_to_all"
        ):
            raise TypeError("plan does not contain a prepared DMA channel")
        state.require_runtime(self)
        if not self.should_all_to_all(inp):
            raise ValueError(
                "input does not satisfy PCIe DMA all_to_all requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        if out is None:
            out = torch.empty_like(inp)
        return state.run_all_to_all(inp, out=out)

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        """Retain the ordered DMA channel while recording a CUDA graph.

        Persistent events join the auxiliary streams to the captured stream,
        and device counters advance during replay. Recording needs no counter
        reset or additional channel storage. Graphs sharing this owner must
        replay serially and drain before the owner closes.
        """
        if self._closed:
            raise RuntimeError("PCIe DMA channel is closed")
        if self._capture_context_depth:
            raise RuntimeError("overlapping PCIe DMA capture contexts are not allowed")
        if stream is not None and stream.device != self.device:
            raise ValueError(
                "PCIe DMA capture stream must belong to the channel device"
            )
        self._capture_context_depth = 1
        try:
            yield self
        finally:
            self._capture_context_depth = 0

    def _run_prepared(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor], state
    ) -> torch.Tensor:
        state.require_runtime(self)
        ar_capable = bool(getattr(self, "all_reduce_capable", True))
        half_slot = bool(getattr(self, "half_slot_all_reduce", False))
        if not ar_capable and not half_slot:
            raise ValueError(
                "PCIeDmaAllReduce channel was initialized with all_reduce_capable=False (RS/AG-only)"
            )
        torch.cuda.set_device(self.device)
        if not self.should_allreduce(inp):
            raise ValueError(
                "input does not satisfy ring allreduce requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if out is None:
            raise ValueError(
                "prepared DMA all_reduce requires a caller-owned output tensor"
            )
        if (
            out.shape != inp.shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "output must match input shape/dtype/device and be contiguous"
            )
        replays = self._eager_replays.get(inp.dtype)
        if replays is not None and not torch.cuda.is_current_stream_capturing():
            elements = inp.numel()
            replay = next(
                (item for item in replays if item[0].numel() >= elements), None
            )
            if replay is not None:
                source, result, graph = replay
                source[:elements].copy_(inp.view(-1))
                graph.replay()
                out.view(-1).copy_(result[:elements])
                return out
        if self.world_size == 16:
            return self._run_prepared_all_reduce_4x4(inp, out=out)
        world = self.world_size
        elem = inp.element_size()
        ar_slot_stride = (
            getattr(self, "_ar_slot_stride", self.shard_capacity) or self.shard_capacity
        )
        if not ar_capable and half_slot:
            shard_bytes_total = (inp.numel() // world) * elem
            if shard_bytes_total > ar_slot_stride:
                # Input exceeds single half-slot capacity: loop over contiguous
                # world*8-element-aligned chunks that each fit inside the half-slots.
                align = world * 8
                chunk_elems = ((world * ar_slot_stride) // elem // align) * align
                if chunk_elems <= 0:
                    raise ValueError(
                        f"half-slot stride ({ar_slot_stride} B) too small for world={world} dtype={inp.dtype}"
                    )
                inp_flat = inp.view(-1)
                out_flat = out.view(-1)
                total_elems = inp_flat.numel()
                for off in range(0, total_elems, chunk_elems):
                    end = min(off + chunk_elems, total_elems)
                    self._run_prepared_ring(inp_flat[off:end], out_flat[off:end])
                return out
        return self._run_prepared_ring(inp, out)

    def _run_prepared_ring(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        pos = getattr(self, "_ring_pos", rank)
        nxt = getattr(self, "_ring_next", (rank + 1) % world)
        prv = getattr(self, "_ring_prev", (rank - 1) % world)
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        elem = inp.element_size()
        shard_elems = inp.numel() // world
        shard_bytes = shard_elems * elem

        compressed_eligible = (
            bool(self._fp8)
            and inp.dtype == torch.bfloat16
            and shard_elems % FP8_QUANT_BLOCK == 0
        )
        wire_codec = _wire_codec_for_mode(self._fp8) if compressed_eligible else "e4m3"
        a2a_wire = compressed_eligible and self._fp8 in (
            "a2a",
            "i8_a2a",
            "i6_a2a",
            "i4_a2a",
            "mx_a2a",
        )
        compressed_ring = compressed_eligible and self._fp8 in (
            "ring",
            "i8_ring",
            "i6_ring",
            "i4_ring",
            "mx_ring",
        )
        compressed_ag = compressed_eligible and self._fp8 in (
            "ag",
            "ring",
            "i8",
            "i8_ring",
            "i6",
            "i6_ring",
            "i4",
            "i4_ring",
            "mx",
            "mx_ring",
        )
        wire_shard_bytes = (
            _compressed_wire_bytes(shard_elems, wire_codec)
            if compressed_ag
            else shard_bytes
        )
        use_memop = getattr(self, "_use_memop_sync", False)
        ar_capable = bool(getattr(self, "all_reduce_capable", True))
        if ar_capable and not use_memop:
            hier_variant = self._resolve_hier4x2_variant(
                "ar",
                inp.numel() * elem,
                compressed=compressed_ring,
                a2a_wire=a2a_wire,
                wire_shard_bytes=wire_shard_bytes,
            )
            if hier_variant == "2phase":
                return self._run_prepared_hier4x2_ring_all_reduce(
                    inp,
                    out,
                    dtype_code=dtype_code,
                    compressed_ring=compressed_ring,
                    compressed_ag=compressed_ag,
                    wire_codec=wire_codec,
                )
            if hier_variant == "butterfly":
                return self._run_prepared_hier4x2(
                    inp,
                    out,
                    dtype_code=dtype_code,
                    compressed_ring=compressed_ring,
                    wire_codec=wire_codec,
                )
        if a2a_wire:
            return self._all_reduce_fp8(inp, out, shard_elems, wire_codec=wire_codec)
        if wire_codec == "i8":
            quantize = kernels.dma_quant_i8
            dequantize_store = kernels.dma_dequant_store_i8
            dequantize_add_quant = kernels.dma_dequant_add_quant_i8
        elif wire_codec == "i6":
            quantize = kernels.dma_quant_i6
            dequantize_store = kernels.dma_dequant_store_i6
            dequantize_add_quant = kernels.dma_dequant_add_quant_i6
        elif wire_codec == "i4":
            quantize = kernels.dma_quant_i4
            dequantize_store = kernels.dma_dequant_store_i4
            dequantize_add_quant = kernels.dma_dequant_add_quant_i4
        elif wire_codec == "mx":
            quantize = kernels.dma_quant_mx
            dequantize_store = kernels.dma_dequant_store_mx
            dequantize_add_quant = kernels.dma_dequant_add_quant_mx
        else:
            quantize = kernels.dma_quant
            dequantize_store = kernels.dma_dequant_store
            dequantize_add_quant = kernels.dma_dequant_add_quant

        base = out.data_ptr()

        pieces = self._pick_pieces(
            shard_elems,
            wire_shard_bytes,
            elem_align=FP8_QUANT_BLOCK if compressed_ag else 8,
        )
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        piece_payload_bytes = _compressed_payload_bytes(piece_elems, wire_codec)
        piece_slice_bytes = _compressed_wire_bytes(piece_elems, wire_codec)
        steps = 2 * (world - 1)

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream

        # No upfront out.copy_(inp): the first send of each chunk reads the
        # caller's input directly and every reduce-scatter add is a first
        # touch (out = inp + scratch), so the accumulation base folds into
        # the add instead of a full-size copy on the critical path.
        in_base = inp.data_ptr()
        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)

        def piece_ptr(chunk: int, piece: int) -> int:
            return base + chunk * shard_bytes + piece * piece_bytes

        def in_piece_ptr(chunk: int, piece: int) -> int:
            return in_base + chunk * shard_bytes + piece * piece_bytes

        def scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._ar_scratch_ptr(owner, step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        # Events gating each step's send on the previous step's reduce of
        # the same payload piece (persistent; re-recorded per step). In
        # stream-memop mode, a 4-byte CE copy on copy_stream publishes each flag
        # immediately after its payload copy with zero SM launches; otherwise
        # flag kernels run on their own stream, gated per copy by copied[] events.
        add_done = self._piece_events
        flag_stream = self._flag_stream
        copied = self._copied_events
        sent = self._sent_events
        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        def fp8_scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._ar_scratch_ptr(owner, step) + piece * piece_slice_bytes

        stage = self._fp8_stage.data_ptr() if compressed_ag else 0

        def fp8_stage_piece(chunk: int, piece: int) -> int:
            return stage + chunk * self._fp8_stage_stride + piece * piece_slice_bytes

        for k in range(steps):
            reduce_phase = k < world - 1
            if reduce_phase:
                send_chunk = (pos - k) % world
                recv_chunk = (pos - k - 1) % world
            else:
                send_chunk = (pos + 1 - (k - (world - 1))) % world
                recv_chunk = (pos - (k - (world - 1))) % world
            compressed_reduce = compressed_ring and reduce_phase
            compressed_step = compressed_reduce or (compressed_ag and not reduce_phase)
            if compressed_step and k == world - 1:
                if not compressed_ring:
                    for p in range(pieces):
                        ag_stage = fp8_stage_piece(send_chunk, p)
                        quantize(
                            piece_ptr(send_chunk, p),
                            ag_stage,
                            ag_stage + piece_payload_bytes,
                            piece_elems,
                        )
                self._ag_ready.record(main)
                for p in range(pieces):
                    owner_stage = fp8_stage_piece(send_chunk, p)
                    dequantize_store(
                        piece_ptr(send_chunk, p),
                        owner_stage,
                        owner_stage + piece_payload_bytes,
                        piece_elems,
                    )
            if compressed_reduce and k == 0:
                for p in range(pieces):
                    send_src = fp8_stage_piece(send_chunk, p)
                    quantize(
                        in_piece_ptr(send_chunk, p),
                        send_src,
                        send_src + piece_payload_bytes,
                        piece_elems,
                    )
                    self._a2a_qdone[p].record(main)
            for p in range(pieces):
                if compressed_reduce:
                    send_src = fp8_stage_piece(send_chunk, p)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_scratch_piece(nxt, k, p)
                elif not compressed_step:
                    if k == 0:
                        send_src = in_piece_ptr(send_chunk, p)
                    elif k > world - 1:
                        # Forward directly from the received AG scratch buffer,
                        # overlapping the next hop's CE copy with local output copy.
                        send_src = scratch_piece(rank, k - 1, p)
                    else:
                        send_src = piece_ptr(send_chunk, p)
                    send_bytes = piece_bytes
                    send_dst = scratch_piece(nxt, k, p)
                elif k == world - 1:
                    send_src = fp8_stage_piece(send_chunk, p)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_scratch_piece(nxt, k, p)
                else:
                    send_src = fp8_scratch_piece(rank, k - 1, p)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_scratch_piece(nxt, k, p)
                s_idx = slot(k, p)
                with torch.cuda.stream(copy_stream):
                    if compressed_reduce:
                        copy_stream.wait_event(
                            self._a2a_qdone[p] if k == 0 else add_done[p]
                        )
                    elif compressed_step and k == world - 1:
                        copy_stream.wait_event(self._ag_ready)
                    elif k > 0:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, send_bytes)
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                        sent[s_idx].record(copy_stream)
                    else:
                        copied[s_idx].record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[s_idx])
                        kernels.dma_set_flag(
                            self._flag_ptr(nxt, s_idx),
                            self._send_counter_ptr(s_idx),
                        )
                        sent[s_idx].record(flag_stream)
                main.wait_event(sent[s_idx])
                fused_wait = bool(getattr(self, "_fused_wait", False)) and not use_memop
                if reduce_phase:
                    wait = self._wait_tuple(s_idx) if fused_wait else None
                    if not fused_wait:
                        self._wait_flags((s_idx,), use_memop)
                    if compressed_reduce:
                        payload = fp8_scratch_piece(rank, k, p)
                        reduced = fp8_stage_piece(recv_chunk, p)
                        if fused_wait:
                            dequantize_add_quant(
                                piece_ptr(recv_chunk, p),
                                in_piece_ptr(recv_chunk, p),
                                payload,
                                payload + piece_payload_bytes,
                                reduced,
                                reduced + piece_payload_bytes,
                                piece_elems,
                                False,
                                wait=wait,
                            )
                        else:
                            dequantize_add_quant(
                                piece_ptr(recv_chunk, p),
                                in_piece_ptr(recv_chunk, p),
                                payload,
                                payload + piece_payload_bytes,
                                reduced,
                                reduced + piece_payload_bytes,
                                piece_elems,
                                False,
                            )
                    else:
                        if fused_wait:
                            kernels.dma_add(
                                piece_ptr(recv_chunk, p),
                                in_piece_ptr(recv_chunk, p),
                                scratch_piece(rank, k, p),
                                piece_elems,
                                dtype_code,
                                wait=wait,
                            )
                        else:
                            kernels.dma_add(
                                piece_ptr(recv_chunk, p),
                                in_piece_ptr(recv_chunk, p),
                                scratch_piece(rank, k, p),
                                piece_elems,
                                dtype_code,
                            )
                elif compressed_step:
                    payload = fp8_scratch_piece(rank, k, p)
                    if fused_wait:
                        dequantize_store(
                            piece_ptr(recv_chunk, p),
                            payload,
                            payload + piece_payload_bytes,
                            piece_elems,
                            wait=self._wait_tuple(s_idx),
                        )
                        if k < steps - 1:
                            add_done[p].record(main)
                    else:
                        self._wait_flags((s_idx,), use_memop)
                        add_done[p].record(main)
                        dequantize_store(
                            piece_ptr(recv_chunk, p),
                            payload,
                            payload + piece_payload_bytes,
                            piece_elems,
                        )
                else:
                    # Forwarding reads scratch_piece(rank, k, p) verbatim, so
                    # publish readiness right after waiting to overlap the
                    # next hop's CE copy with this rank's local copy into out.
                    # On the final AG hop (k == steps - 1) there is no next hop:
                    # when direct-dst is enabled, skip the unused add_done event
                    # record and transfer directly into out via 0-SM Copy Engine
                    # dma_copy (eliminating 4x CopyLaunch per AR).
                    dst_p = piece_ptr(recv_chunk, p)
                    src_p = scratch_piece(rank, k, p)
                    if (
                        fused_wait
                        and piece_bytes % 16 == 0
                        and ((dst_p | src_p) & 15) == 0
                    ):
                        kernels.dma_wait_copy(
                            dst_p,
                            src_p,
                            piece_bytes,
                            wait=self._wait_tuple(s_idx),
                        )
                        if k < steps - 1:
                            add_done[p].record(main)
                    else:
                        self._wait_flags((s_idx,), use_memop)
                        if k == steps - 1 and getattr(
                            self, "_use_halfslot_direct_dst", True
                        ):
                            kernels.dma_copy(dst_p, src_p, piece_bytes)
                        else:
                            add_done[p].record(main)
                            kernels.dma_sm_copy(dst_p, src_p, piece_bytes)
                if reduce_phase:
                    add_done[p].record(main)

        # Neighbor handshake so the next call (or graph replay) cannot
        # overwrite scratch a lagging neighbor still reads. The main stream
        # must also drain the copy and flag streams before the op is done.
        # Use a fixed slot below FLAG_SLOTS - 1 (reserved for priming) so
        # calls with different piece counts never alias done with data slots.
        rs_p2p_ev = getattr(self, "_p2p_done_event", None)
        if rs_p2p_ev is not None:
            rs_p2p_ev.record(main)
        ring_fused_wait = bool(getattr(self, "_fused_wait", False)) and not use_memop
        self._finish_done_barrier(
            main, use_memop=use_memop, fused_wait=ring_fused_wait
        )
        return out

    def _resolve_hier4x2_variant(
        self,
        op: str,
        nbytes: int,
        *,
        compressed: bool = False,
        a2a_wire: bool = False,
        wire_shard_bytes: int = 0,
    ) -> str:
        """Select ``"ring1d"``, ``"butterfly"``, or ``"2phase"`` for TP8 DMA ops."""
        if self.world_size != 8:
            return "ring1d"
        hmode = getattr(self, "_hier4x2_mode", "off")
        hexplicit = getattr(self, "_hier4x2_explicit", False)
        if hmode == "off" and hexplicit:
            return "ring1d"
        if hmode == "2phase":
            return "2phase"
        if hmode == "butterfly":
            return "butterfly"
        sched = (
            getattr(self, "_schedule", "ring")
            if op == "ar"
            else getattr(self, "_rs_ag_schedule", "ring")
        )
        if sched == "ring":
            return "ring1d"
        if op == "rs":
            cap = getattr(self, "_hier4x2_rs_max_bytes", DEFAULT_HIER4X2_RS_MAX_BYTES)
        elif op == "ag":
            cap = getattr(self, "_hier4x2_ag_max_bytes", DEFAULT_HIER4X2_AG_MAX_BYTES)
        else:
            cap = (
                getattr(
                    self,
                    "_hier4x2_ar_compressed_max_bytes",
                    DEFAULT_HIER4X2_AR_COMPRESSED_MAX_BYTES,
                )
                if compressed
                else getattr(self, "_hier4x2_max_bytes", DEFAULT_HIER4X2_MAX_BYTES)
            )
        if nbytes <= cap:
            return "butterfly"
        # Measured on 8x RTX 4090 D dual-socket PCIe Gen4:
        # 2-Phase Hier4x2 beats 1D Ring below the 4-twin xGMI bridge burst ceiling
        # (RS <= 1.5 MiB wire/shard: 1792x5120 i8 = 416.8 us / 38.52 GB/s,
        # 2048x5120 i8 = 473.1 us / 38.79 GB/s; AR/AG <= 1.25 MiB wire/shard:
        # 1792x5120 i8 AR = 849.9 us / 37.78 GB/s), while larger wire shards
        # (2048x5120 AR, 4096x5120 RS/AR, 20-40 MiB BF16) saturate the shared
        # ~24 GB/s/dir xGMI bridge and route to pipelined Ring1D (37.7-39.2 GB/s).
        if (
            not a2a_wire
            and getattr(self, "_w11c_enabled", False)
            and hmode == "auto"
            and sched != "ring"
        ):
            wire_shard = wire_shard_bytes if wire_shard_bytes > 0 else (nbytes // 8)
            if op == "rs":
                max_wire = getattr(
                    self,
                    "_hier4x2_2phase_rs_max_wire_bytes",
                    DEFAULT_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES,
                )
            elif op == "ag":
                max_wire = getattr(
                    self,
                    "_hier4x2_2phase_ag_max_wire_bytes",
                    DEFAULT_SM89_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES
                    if getattr(self, "_is_sm89_tp8", False)
                    else DEFAULT_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES,
                )
            else:
                max_wire = getattr(
                    self,
                    "_hier4x2_2phase_ar_max_wire_bytes",
                    DEFAULT_HIER4X2_2PHASE_AR_MAX_WIRE_BYTES,
                )
            if wire_shard <= max_wire:
                return "2phase"
        return "ring1d"

    def _hier4x2_topology(self):
        sockets = getattr(self, "_hier4x2_sockets", SM89_TP8_HIER4X2_SOCKETS)
        sock_id = 0 if self.rank in sockets[0] else 1
        my_ring = sockets[sock_id]
        other_ring = sockets[1 - sock_id]
        lr = my_ring.index(self.rank)
        return (
            sock_id,
            lr,
            other_ring[lr],
            my_ring[lr ^ 1],
            my_ring[lr ^ 2],
            my_ring[lr ^ 3],
            other_ring[lr ^ 1],
            other_ring[lr ^ 2],
            other_ring[lr ^ 3],
            my_ring,
            other_ring,
        )

    def _hier4x2_ring_topology(self):
        s0_ring = getattr(self, "_hier4x2_s0_ring", SM89_TP8_DEFAULT_SOCKET_RINGS[0])
        s1_ring = getattr(self, "_hier4x2_s1_ring", SM89_TP8_DEFAULT_SOCKET_RINGS[1])
        twin_map = getattr(self, "_hier4x2_twin_map", (4, 6, 5, 7, 0, 2, 1, 3))
        sock_id = 0 if self.rank in s0_ring else 1
        my_ring = s0_ring if sock_id == 0 else s1_ring
        lr = my_ring.index(self.rank)
        intra_nxt = my_ring[(lr + 1) & 3]
        intra_prv = my_ring[(lr - 1) & 3]
        partner = twin_map[self.rank]
        return sock_id, lr, partner, intra_nxt, intra_prv, my_ring, twin_map

    def _hier4x2_ring_sync2(
        self, intra_prv: int, partner: int, d_intra: int, d_twin: int
    ) -> None:
        """Single-launch 2-peer asymmetric handshake (intra-ring predecessor + twin).

        Publishes done to ``intra_prv`` (on ``d_intra``) and ``partner`` (on
        ``d_twin``), then waits for ``intra_nxt`` (on our ``d_intra``) and
        ``partner`` (on our ``d_twin``) using the existing 1-CTA ``sync_peers3``
        kernel with ``peer2 == peer1`` (idempotent write of the same epoch).
        """
        self._kernels.dma_sync_peers3(
            self._flag_ptr(intra_prv, d_intra),
            self._flag_ptr(partner, d_twin),
            self._flag_ptr(partner, d_twin),
            self._flag_ptr(self.rank, d_intra),
            self._flag_ptr(self.rank, d_twin),
            self._flag_ptr(self.rank, d_twin),
            self._send_counter_ptr(d_intra),
        )

    def _hier4x2_sync3(self, partner: int, p1: int, p2: int) -> None:
        d0, d1, d2 = _HIER4X2_SYNC3_FLAG_BASE, _HIER4X2_SYNC3_FLAG_BASE + 1, _HIER4X2_SYNC3_FLAG_BASE + 2
        self._kernels.dma_sync_peers3(
            self._flag_ptr(partner, d0),
            self._flag_ptr(p1, d1),
            self._flag_ptr(p2, d2),
            self._flag_ptr(self.rank, d0),
            self._flag_ptr(self.rank, d1),
            self._flag_ptr(self.rank, d2),
            self._send_counter_ptr(d0),
        )

    def _run_prepared_hier4x2_ring_reduce_scatter(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        dtype_code: int,
        compressed_ring: bool,
        wire_codec: str,
        out_base_override: int = 0,
        canonical_stage: bool = False,
        defer_owner_dequant: bool = False,
    ) -> torch.Tensor:
        """Pipelined 2-Phase Dual-Socket Hier4x2 (4-Ring + 4-Twin) CE DMA ReduceScatter.

        Eliminates the 1D 8-GPU ring's 2-link cross-socket bottleneck (3->5, 4->0):
        - Stage 1 (3-hop Intra-Socket 4-GPU Pipelined Ring on s0_ring & s1_ring):
          Each ring position q owns the twin-pair {twin(my_ring[q]), my_ring[q]}
          (2 shards = S/4). Piece p=0 is twin(my_ring[q]) and p=1 is my_ring[q],
          pipelining back-to-back CE transfers (0.75 S intra-socket, 0 xGMI bytes).
          After 3 hops, rank r holds the 4-GPU socket sum for both twin(r) and r.
        - Stage 2 (1-hop Parallel 4-Twin Cross-Socket Exchange + Final Add):
          Each rank r sends ONLY slice(twin(r)) (S/8 bytes, 7x less data per xGMI
          link than 1D ring) across all 4 parallel twin pairs (0<->4, 1<->6, 2<->5,
          3<->7) while overlapping its own Stage 1 k=2 p=1 socket reduction, then
          writes local_own_4sum + peer_own_4sum directly into ``out``.

        Works for arbitrary bijective twin_pairs and independent socket rings,
        reuses existing scratch slots 0..12 (zero extra VRAM), uses dedicated
        flag slots 112..121 (disjoint from world=8 1D ring, a2a, and Butterfly),
        and is 100% CUDA-Graph capture and in-place (for AR) safe.
        """
        kernels = self._kernels
        rank = self.rank
        (
            sock_id,
            lr,
            partner,
            intra_nxt,
            intra_prv,
            my_ring,
            twin_map,
        ) = self._hier4x2_ring_topology()
        twin_mode = getattr(
            self,
            "_hier4x2_twin_mode",
            "staged" if getattr(self, "_hier4x2_staged", False) else "bidir",
        )
        staged = twin_mode != "bidir"
        if twin_mode == "checker":
            s0_ring = getattr(
                self, "_hier4x2_s0_ring", SM89_TP8_DEFAULT_SOCKET_RINGS[0]
            )
            s0_rank = rank if sock_id == 0 else partner
            send_first = sock_id == (s0_ring.index(s0_rank) & 1)
        else:
            send_first = sock_id == 0
        elem = inp.element_size()
        shard_elems = inp.numel() // 8
        shard_bytes = shard_elems * elem
        in_base = inp.data_ptr()
        out_base = out_base_override if out_base_override else out.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream

        if compressed_ring:
            if wire_codec == "i8":
                quantize = kernels.dma_quant_i8
                dequantize_add_quant = kernels.dma_dequant_add_quant_i8
                dequantize_store = kernels.dma_dequant_store_i8
                payload_bytes = shard_elems
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 4
            elif wire_codec == "i6":
                quantize = kernels.dma_quant_i6
                dequantize_add_quant = kernels.dma_dequant_add_quant_i6
                dequantize_store = kernels.dma_dequant_store_i6
                payload_bytes = shard_elems // FP8_QUANT_BLOCK * 96
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 8
            elif wire_codec == "i4":
                quantize = kernels.dma_quant_i4
                dequantize_add_quant = kernels.dma_dequant_add_quant_i4
                dequantize_store = kernels.dma_dequant_store_i4
                payload_bytes = shard_elems // FP8_QUANT_BLOCK * 64
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 8
            elif wire_codec == "mx":
                quantize = kernels.dma_quant_mx
                dequantize_add_quant = kernels.dma_dequant_add_quant_mx
                dequantize_store = kernels.dma_dequant_store_mx
                payload_bytes = shard_elems
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 4
            else:
                quantize = kernels.dma_quant
                dequantize_add_quant = kernels.dma_dequant_add_quant
                dequantize_store = kernels.dma_dequant_store
                payload_bytes = shard_elems
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 4
            slice_bytes = payload_bytes + scales_bytes
            stage_base = self._fp8_stage.data_ptr()
            stage_stride = self._fp8_stage_stride

            def stage_slot(shard: int) -> int:
                return stage_base + shard * stage_stride
        else:
            payload_bytes = shard_elems
            slice_bytes = shard_bytes

        def in_shard(shard: int) -> int:
            return in_base + shard * shard_bytes

        def recv_s1(owner: int, hop: int, piece: int) -> int:
            # Stage 1 receive slots: 0..5 (3 hops x 2 shards).
            return self._scratch_ptr(owner, hop * 2 + piece)

        def recv_s2(owner: int) -> int:
            # Stage 2 cross-socket twin receive slot: 6.
            return self._scratch_ptr(owner, 6)

        def accum_s1(hop: int, piece: int) -> int:
            # Local Stage 1 accumulation slots on rank: 7..12 (never peer-written).
            return self._scratch_ptr(rank, 7 + hop * 2 + piece)

        dummy_out = self._scratch_ptr(rank, 13)

        def f_s1(hop: int, piece: int) -> int:
            return _HIER4X2_RING_RS_FLAG_BASE + hop * 2 + piece

        f_s2 = _HIER4X2_RING_RS_FLAG_BASE + 6
        d_intra = _HIER4X2_RING_RS_FLAG_BASE + 8
        d_twin = _HIER4X2_RING_RS_FLAG_BASE + 9

        ev_q = (self._a2a_qdone[0], self._a2a_qdone[1])
        add_done = (self._piece_events[0], self._piece_events[1])
        ev_twin_ready = self._piece_events[2]
        copied = self._copied_events
        sent = self._sent_events
        fused_wait = bool(getattr(self, "_fused_wait", False))

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # Stage 1: 3-hop pipelined intra-socket 4-GPU ring reduce-scatter.
        for k in range(3):
            send_q = (lr - 1 - k) & 3
            recv_q = (lr - 2 - k) & 3
            send_shards = (twin_map[my_ring[send_q]], my_ring[send_q])
            recv_shards = (twin_map[my_ring[recv_q]], my_ring[recv_q])
            for p in (0, 1):
                if compressed_ring:
                    if k == 0:
                        st = stage_slot(send_shards[p])
                        quantize(
                            in_shard(send_shards[p]),
                            st,
                            st + payload_bytes,
                            shard_elems,
                        )
                        ev_q[p].record(main)
                    send_src = stage_slot(send_shards[p])
                else:
                    send_src = (
                        in_shard(send_shards[p])
                        if k == 0
                        else accum_s1(k - 1, p)
                    )
                ev_idx = k * 2 + p
                with torch.cuda.stream(copy_stream):
                    if compressed_ring and k == 0:
                        copy_stream.wait_event(ev_q[p])
                    elif k > 0:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(recv_s1(intra_nxt, k, p), send_src, slice_bytes)
                    copied[ev_idx].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[ev_idx])
                    kernels.dma_set_flag(
                        self._flag_ptr(intra_nxt, f_s1(k, p)),
                        self._send_counter_ptr(f_s1(k, p)),
                    )
                    sent[ev_idx].record(flag_stream)
            for p in (0, 1):
                ev_idx = k * 2 + p
                main.wait_event(sent[ev_idx])
                w_s1 = self._wait_tuple(f_s1(k, p)) if fused_wait else None
                if not fused_wait:
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, f_s1(k, p)),
                        self._wait_counter_ptr(f_s1(k, p)),
                    )
                rs = recv_shards[p]
                if compressed_ring:
                    payload = recv_s1(rank, k, p)
                    st = stage_slot(rs)
                    if k == 2 and p == 1:
                        # Retain full BF16 precision for own 4-GPU socket sum
                        # before the final Stage 2 cross-socket add.
                        if fused_wait:
                            dequantize_add_quant(
                                accum_s1(2, 1),
                                in_shard(rs),
                                payload,
                                payload + payload_bytes,
                                st,
                                st + payload_bytes,
                                shard_elems,
                                True,
                                wait=w_s1,
                            )
                        else:
                            dequantize_add_quant(
                                accum_s1(2, 1),
                                in_shard(rs),
                                payload,
                                payload + payload_bytes,
                                st,
                                st + payload_bytes,
                                shard_elems,
                                True,
                            )
                    else:
                        if fused_wait:
                            dequantize_add_quant(
                                dummy_out,
                                in_shard(rs),
                                payload,
                                payload + payload_bytes,
                                st,
                                st + payload_bytes,
                                shard_elems,
                                False,
                                wait=w_s1,
                            )
                        else:
                            dequantize_add_quant(
                                dummy_out,
                                in_shard(rs),
                                payload,
                                payload + payload_bytes,
                                st,
                                st + payload_bytes,
                                shard_elems,
                                False,
                            )
                else:
                    if fused_wait:
                        kernels.dma_add(
                            accum_s1(k, p),
                            in_shard(rs),
                            recv_s1(rank, k, p),
                            shard_elems,
                            dtype_code,
                            wait=w_s1,
                        )
                    else:
                        kernels.dma_add(
                            accum_s1(k, p),
                            in_shard(rs),
                            recv_s1(rank, k, p),
                            shard_elems,
                            dtype_code,
                        )
                if k < 2:
                    add_done[p].record(main)
                elif p == 0:
                    # k=2, p=0 just completed partner's 4-GPU socket sum!
                    # Enqueue Stage 2 cross-socket copy behind k=2, p=1 on
                    # copy_stream so it overlaps k=2, p=1's local reduction.
                    ev_twin_ready.record(main)
                    if not staged:
                        src_s2 = (
                            stage_slot(partner) if compressed_ring else accum_s1(2, 0)
                        )
                        with torch.cuda.stream(copy_stream):
                            copy_stream.wait_event(ev_twin_ready)
                            kernels.dma_copy(recv_s2(partner), src_s2, slice_bytes)
                            copied[6].record(copy_stream)
                        with torch.cuda.stream(flag_stream):
                            flag_stream.wait_event(copied[6])
                            kernels.dma_set_flag(
                                self._flag_ptr(partner, f_s2),
                                self._send_counter_ptr(f_s2),
                            )
                            sent[6].record(flag_stream)

        # Stage 2: 1-hop parallel 4-twin cross-socket exchange (S/8 bytes/link).
        s2_fused_wait = False
        if staged:
            src_s2 = stage_slot(partner) if compressed_ring else accum_s1(2, 0)
            if send_first:
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ev_twin_ready)
                    kernels.dma_copy(recv_s2(partner), src_s2, slice_bytes)
                    copied[6].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[6])
                    kernels.dma_set_flag(
                        self._flag_ptr(partner, f_s2),
                        self._send_counter_ptr(f_s2),
                    )
                    sent[6].record(flag_stream)
                main.wait_event(sent[6])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, f_s2),
                    self._wait_counter_ptr(f_s2),
                )
            else:
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, f_s2),
                    self._wait_counter_ptr(f_s2),
                )
                self._ag_ready.record(main)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(self._ag_ready)
                    kernels.dma_copy(recv_s2(partner), src_s2, slice_bytes)
                    copied[6].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[6])
                    kernels.dma_set_flag(
                        self._flag_ptr(partner, f_s2),
                        self._send_counter_ptr(f_s2),
                    )
        else:
            main.wait_event(sent[6])
            s2_fused_wait = fused_wait
            if not s2_fused_wait:
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, f_s2),
                    self._wait_counter_ptr(f_s2),
                )

        # Final add: own 4-GPU socket sum (slot 12) + partner's 4-GPU sum (slot 6) -> out.
        w_s2 = self._wait_tuple(f_s2) if s2_fused_wait else None
        if compressed_ring:
            payload = recv_s2(rank)
            st = stage_slot(rank)
            if canonical_stage:
                if s2_fused_wait:
                    dequantize_add_quant(
                        out_base,
                        accum_s1(2, 1),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        False,
                        wait=w_s2,
                    )
                else:
                    dequantize_add_quant(
                        out_base,
                        accum_s1(2, 1),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        False,
                    )
                if not defer_owner_dequant:
                    dequantize_store(out_base, st, st + payload_bytes, shard_elems)
            else:
                if s2_fused_wait:
                    dequantize_add_quant(
                        out_base,
                        accum_s1(2, 1),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        True,
                        wait=w_s2,
                    )
                else:
                    dequantize_add_quant(
                        out_base,
                        accum_s1(2, 1),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        True,
                    )
        else:
            if s2_fused_wait:
                kernels.dma_add(
                    out_base,
                    accum_s1(2, 1),
                    recv_s2(rank),
                    shard_elems,
                    dtype_code,
                    wait=w_s2,
                )
            else:
                kernels.dma_add(
                    out_base,
                    accum_s1(2, 1),
                    recv_s2(rank),
                    shard_elems,
                    dtype_code,
                )

        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        self._hier4x2_ring_sync2(intra_prv, partner, d_intra, d_twin)
        return out

    def _run_prepared_hier4x2_ring_all_gather(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        compressed_codec: str = "",
        in_base_override: int = 0,
        shard_elems_override: int = 0,
        skip_self_copy: bool = False,
        dequant_self_from_in: bool = False,
    ) -> torch.Tensor:
        """Pipelined 2-Phase Dual-Socket Hier4x2 (4-Twin + 4-Ring) CE DMA AllGather.

        - Stage 1 (1-hop Parallel 4-Twin Cross-Socket Exchange):
          Each rank r exchanges its S/8 slice with twin(r) across 4 parallel xGMI
          links (7x less data per link than 1D ring). Now r holds {twin(r), r}.
        - Stage 2 (3-hop Pipelined Intra-Socket 4-GPU Ring on s0_ring & s1_ring):
          Each rank circulates 2-slice pairs around its local 4-GPU ring
          (0.75 S intra-socket, 0 xGMI bytes), forwarding directly from scratch
          so local output copies/dequantizations overlap P2P transit.

        Supports all lossless dtypes (BF16/FP16/FP32/uint8/float8_e4m3fn) and
        compressed AR broadcast (i8/mx/e4m3), reuses scratch slots 0..6, uses
        disjoint flag slots 122..131, and is 100% CUDA-Graph capture safe.
        """
        kernels = self._kernels
        rank = self.rank
        (
            sock_id,
            lr,
            partner,
            intra_nxt,
            intra_prv,
            my_ring,
            twin_map,
        ) = self._hier4x2_ring_topology()
        twin_mode = getattr(
            self,
            "_hier4x2_twin_mode",
            "staged" if getattr(self, "_hier4x2_staged", False) else "bidir",
        )
        staged = twin_mode != "bidir"
        if twin_mode == "checker":
            s0_ring = getattr(
                self, "_hier4x2_s0_ring", SM89_TP8_DEFAULT_SOCKET_RINGS[0]
            )
            s0_rank = rank if sock_id == 0 else partner
            send_first = sock_id == (s0_ring.index(s0_rank) & 1)
        else:
            send_first = sock_id == 0
        elem = inp.element_size()
        shard_elems = shard_elems_override if shard_elems_override else inp.numel()
        shard_bytes = shard_elems * elem
        compressed = bool(compressed_codec)
        if compressed:
            if compressed_codec == "i8":
                dequantize_store = kernels.dma_dequant_store_i8
                payload_bytes = shard_elems
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 4
            elif compressed_codec == "i6":
                dequantize_store = kernels.dma_dequant_store_i6
                payload_bytes = shard_elems // FP8_QUANT_BLOCK * 96
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 8
            elif compressed_codec == "i4":
                dequantize_store = kernels.dma_dequant_store_i4
                payload_bytes = shard_elems // FP8_QUANT_BLOCK * 64
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 8
            elif compressed_codec == "mx":
                dequantize_store = kernels.dma_dequant_store_mx
                payload_bytes = shard_elems
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 4
            else:
                dequantize_store = kernels.dma_dequant_store
                payload_bytes = shard_elems
                scales_bytes = shard_elems // FP8_QUANT_BLOCK * 4
            wire_bytes = payload_bytes + scales_bytes
        else:
            payload_bytes = shard_elems
            wire_bytes = shard_bytes

        in_base = in_base_override if in_base_override else inp.data_ptr()
        out_base = out.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream

        def out_shard(shard: int) -> int:
            return out_base + shard * shard_bytes

        def recv_s1(owner: int) -> int:
            return self._scratch_ptr(owner, 0)

        def recv_s2(owner: int, hop: int, piece: int) -> int:
            return self._scratch_ptr(owner, 1 + hop * 2 + piece)

        fused_wait = bool(getattr(self, "_fused_wait", False))

        def place_shard(dst_shard: int, slot_idx: int, *, wait=None) -> None:
            src_ptr = self._scratch_ptr(rank, slot_idx)
            dst_ptr = out_shard(dst_shard)
            if compressed:
                if wait is not None:
                    dequantize_store(
                        dst_ptr,
                        src_ptr,
                        src_ptr + payload_bytes,
                        shard_elems,
                        wait=wait,
                    )
                else:
                    dequantize_store(
                        dst_ptr, src_ptr, src_ptr + payload_bytes, shard_elems
                    )
            elif (
                wait is not None
                and shard_bytes % 16 == 0
                and ((dst_ptr | src_ptr) & 15) == 0
            ):
                kernels.dma_wait_copy(dst_ptr, src_ptr, shard_bytes, wait=wait)
            else:
                if wait is not None:
                    kernels.dma_wait_flag(*wait[:2])
                kernels.dma_copy(dst_ptr, src_ptr, shard_bytes)

        f_twin = _HIER4X2_RING_AG_FLAG_BASE + 0

        def f_s2(hop: int, piece: int) -> int:
            return _HIER4X2_RING_AG_FLAG_BASE + 2 + hop * 2 + piece

        d_intra = _HIER4X2_RING_AG_FLAG_BASE + 8
        d_twin = _HIER4X2_RING_AG_FLAG_BASE + 9

        ev_twin_recv = self._piece_events[0]
        add_done = (self._piece_events[1], self._piece_events[2])
        copied = self._copied_events
        sent = self._sent_events

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        if not compressed and not skip_self_copy:
            kernels.dma_copy(out_shard(rank), in_base, shard_bytes)

        # Stage 1: 1-hop parallel 4-twin cross-socket exchange (S/8 bytes/link).
        s1_fused = False
        if staged:
            if send_first:
                with torch.cuda.stream(copy_stream):
                    kernels.dma_copy(recv_s1(partner), in_base, wire_bytes)
                    copied[0].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[0])
                    kernels.dma_set_flag(
                        self._flag_ptr(partner, f_twin),
                        self._send_counter_ptr(f_twin),
                    )
                    sent[0].record(flag_stream)
                if compressed and dequant_self_from_in:
                    dequantize_store(
                        out_shard(rank), in_base, in_base + payload_bytes, shard_elems
                    )
                main.wait_event(sent[0])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, f_twin),
                    self._wait_counter_ptr(f_twin),
                )
            else:
                if compressed and dequant_self_from_in:
                    dequantize_store(
                        out_shard(rank), in_base, in_base + payload_bytes, shard_elems
                    )
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, f_twin),
                    self._wait_counter_ptr(f_twin),
                )
                self._ag_ready.record(main)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(self._ag_ready)
                    kernels.dma_copy(recv_s1(partner), in_base, wire_bytes)
                    copied[0].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[0])
                    kernels.dma_set_flag(
                        self._flag_ptr(partner, f_twin),
                        self._send_counter_ptr(f_twin),
                    )
        else:
            with torch.cuda.stream(copy_stream):
                kernels.dma_copy(recv_s1(partner), in_base, wire_bytes)
                copied[0].record(copy_stream)
            with torch.cuda.stream(flag_stream):
                flag_stream.wait_event(copied[0])
                kernels.dma_set_flag(
                    self._flag_ptr(partner, f_twin),
                    self._send_counter_ptr(f_twin),
                )
                sent[0].record(flag_stream)
            # Overlap owner shard BF16 materialization behind Stage 1 xGMI DMA.
            if compressed and dequant_self_from_in:
                dequantize_store(
                    out_shard(rank), in_base, in_base + payload_bytes, shard_elems
                )
            main.wait_event(sent[0])
            s1_fused = fused_wait
            if not s1_fused:
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, f_twin),
                    self._wait_counter_ptr(f_twin),
                )

        if s1_fused:
            place_shard(partner, 0, wait=self._wait_tuple(f_twin))
            ev_twin_recv.record(main)
        else:
            ev_twin_recv.record(main)
            place_shard(partner, 0)

        # Stage 2: 3-hop pipelined intra-socket 4-GPU ring all-gather.
        for k in range(3):
            recv_q = (lr - k - 1) & 3
            recv_shards = (twin_map[my_ring[recv_q]], my_ring[recv_q])
            for p in (0, 1):
                if k == 0:
                    send_src = recv_s1(rank) if p == 0 else in_base
                else:
                    send_src = recv_s2(rank, k - 1, p)
                ev_idx = 1 + k * 2 + p
                with torch.cuda.stream(copy_stream):
                    if k == 0:
                        if p == 0:
                            copy_stream.wait_event(ev_twin_recv)
                    else:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(recv_s2(intra_nxt, k, p), send_src, wire_bytes)
                    copied[ev_idx].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[ev_idx])
                    kernels.dma_set_flag(
                        self._flag_ptr(intra_nxt, f_s2(k, p)),
                        self._send_counter_ptr(f_s2(k, p)),
                    )
                    sent[ev_idx].record(flag_stream)
            for p in (0, 1):
                ev_idx = 1 + k * 2 + p
                main.wait_event(sent[ev_idx])
                if fused_wait:
                    place_shard(
                        recv_shards[p],
                        1 + k * 2 + p,
                        wait=self._wait_tuple(f_s2(k, p)),
                    )
                    if k < 2:
                        add_done[p].record(main)
                else:
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, f_s2(k, p)),
                        self._wait_counter_ptr(f_s2(k, p)),
                    )
                    if k < 2:
                        add_done[p].record(main)
                    place_shard(recv_shards[p], 1 + k * 2 + p)


        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        self._hier4x2_ring_sync2(intra_prv, partner, d_intra, d_twin)
        return out

    def _run_prepared_hier4x2_ring_all_reduce(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        dtype_code: int,
        compressed_ring: bool,
        compressed_ag: bool,
        wire_codec: str,
    ) -> torch.Tensor:
        """2-Phase Dual-Socket Hier4x2 AllReduce composed as Hier4x2-Ring RS + AG.

        Guarantees rank-identical outputs across all 8 GPUs (both lossless and
        compressed) and full in-place (``out is inp``) safety with zero extra VRAM.
        """
        elem = inp.element_size()
        shard_elems = inp.numel() // 8
        shard_bytes = shard_elems * elem
        owner_out_ptr = out.data_ptr() + self.rank * shard_bytes
        overlap_owner = bool(getattr(self, "_w11c_enabled", True))
        self._run_prepared_hier4x2_ring_reduce_scatter(
            inp,
            out,
            dtype_code=dtype_code,
            compressed_ring=compressed_ring,
            wire_codec=wire_codec,
            out_base_override=owner_out_ptr,
            canonical_stage=compressed_ring,
            defer_owner_dequant=compressed_ring and overlap_owner,
        )
        if compressed_ring:
            stage_ptr = (
                self._fp8_stage.data_ptr() + self.rank * self._fp8_stage_stride
            )
            return self._run_prepared_hier4x2_ring_all_gather(
                inp,
                out,
                compressed_codec=wire_codec,
                in_base_override=stage_ptr,
                shard_elems_override=shard_elems,
                skip_self_copy=True,
                dequant_self_from_in=overlap_owner,
            )
        if compressed_ag:
            kernels = self._kernels
            if wire_codec == "i8":
                quantize = kernels.dma_quant_i8
                dequantize_store = kernels.dma_dequant_store_i8
                payload_bytes = shard_elems
            elif wire_codec == "i6":
                quantize = kernels.dma_quant_i6
                dequantize_store = kernels.dma_dequant_store_i6
                payload_bytes = shard_elems // FP8_QUANT_BLOCK * 96
            elif wire_codec == "i4":
                quantize = kernels.dma_quant_i4
                dequantize_store = kernels.dma_dequant_store_i4
                payload_bytes = shard_elems // FP8_QUANT_BLOCK * 64
            elif wire_codec == "mx":
                quantize = kernels.dma_quant_mx
                dequantize_store = kernels.dma_dequant_store_mx
                payload_bytes = shard_elems
            else:
                quantize = kernels.dma_quant
                dequantize_store = kernels.dma_dequant_store
                payload_bytes = shard_elems
            stage_ptr = (
                self._fp8_stage.data_ptr() + self.rank * self._fp8_stage_stride
            )
            quantize(owner_out_ptr, stage_ptr, stage_ptr + payload_bytes, shard_elems)
            if not overlap_owner:
                dequantize_store(
                    owner_out_ptr, stage_ptr, stage_ptr + payload_bytes, shard_elems
                )
            return self._run_prepared_hier4x2_ring_all_gather(
                inp,
                out,
                compressed_codec=wire_codec,
                in_base_override=stage_ptr,
                shard_elems_override=shard_elems,
                skip_self_copy=True,
                dequant_self_from_in=overlap_owner,
            )
        return self._run_prepared_hier4x2_ring_all_gather(
            inp,
            out,
            compressed_codec="",
            in_base_override=owner_out_ptr,
            shard_elems_override=shard_elems,
            skip_self_copy=True,
        )

    def _run_prepared_hier4x2_reduce_scatter(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        dtype_code: int,
        compressed_ring: bool,
        wire_codec: str,
        out_base_override: int = 0,
        canonical_stage: bool = False,
    ) -> torch.Tensor:
        """3-hop 2-socket (4+4) hierarchical Butterfly CE DMA reduce-scatter for TP8.

        Hop 0 (intra-socket full-duplex pair p1 = lr^1): exchange 4 shards (N/2)
              in two sub-waves (0A = p1's p2 lane, 0B = p1's own lane).
        Hop 1 (intra-socket full-duplex pair p2 = lr^2): exchange 2 shards (N/4)
              in two sub-waves (1A = twin(p2), 1B = p2), hiding Hop-0 reductions.
        Hop 2 (cross-socket 4-twin full-duplex 0<->4, 1<->6, 2<->5, 3<->7):
              exchange only 1 shard (N/8) per link (7x fewer cross-socket bytes
              per link than 1D ring), then reduce directly into ``out``.

        Strictly 1 outbound peer per GPU at every instant (no multi-target P2P
        cliff) and zero extra VRAM beyond the existing 14-shard IPC slab.
        """
        kernels = self._kernels
        rank = self.rank
        _, _, partner, p1, p2, p3, tp1, tp2, tp3, _, _ = self._hier4x2_topology()
        elem = inp.element_size()
        shard_elems = inp.numel() // 8
        shard_bytes = shard_elems * elem
        in_base = inp.data_ptr()
        out_base = out_base_override if out_base_override else out.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream

        if compressed_ring:
            if wire_codec == "i8":
                quantize = kernels.dma_quant_i8
                dequantize_add_quant = kernels.dma_dequant_add_quant_i8
                dequantize_store = kernels.dma_dequant_store_i8
            elif wire_codec == "i6":
                quantize = kernels.dma_quant_i6
                dequantize_add_quant = kernels.dma_dequant_add_quant_i6
                dequantize_store = kernels.dma_dequant_store_i6
            elif wire_codec == "i4":
                quantize = kernels.dma_quant_i4
                dequantize_add_quant = kernels.dma_dequant_add_quant_i4
                dequantize_store = kernels.dma_dequant_store_i4
            elif wire_codec == "mx":
                quantize = kernels.dma_quant_mx
                dequantize_add_quant = kernels.dma_dequant_add_quant_mx
                dequantize_store = kernels.dma_dequant_store_mx
            else:
                quantize = kernels.dma_quant
                dequantize_add_quant = kernels.dma_dequant_add_quant
                dequantize_store = kernels.dma_dequant_store
            payload_bytes = _compressed_payload_bytes(shard_elems, wire_codec)
            slice_bytes = _compressed_wire_bytes(shard_elems, wire_codec)
            stage_base = self._fp8_stage.data_ptr()
            stage_stride = self._fp8_stage_stride

            def stage_slot(shard: int) -> int:
                return stage_base + shard * stage_stride
        else:
            payload_bytes = shard_elems
            slice_bytes = shard_bytes

        def in_shard(shard: int) -> int:
            return in_base + shard * shard_bytes

        def recv_slot(owner: int, idx: int) -> int:
            return self._scratch_ptr(owner, idx)

        f_0a = HIER4X2_FLAG_BASE + 0
        f_0b = HIER4X2_FLAG_BASE + 1
        f_1a = HIER4X2_FLAG_BASE + 2
        f_1b = HIER4X2_FLAG_BASE + 3
        f_2 = HIER4X2_FLAG_BASE + 4
        ev_q0a, ev_q0b = self._a2a_qdone[0], self._a2a_qdone[1]
        ev_hop1_ready, ev_hop2_ready = self._piece_events[0], self._piece_events[1]
        c0a, c0b, c1a, c1b, c2 = self._copied_events[:5]
        s0a, s0b, s1a, s1b, s2 = self._sent_events[:5]

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        if compressed_ring:
            for s in (tp3, p3):
                st = stage_slot(s)
                quantize(in_shard(s), st, st + payload_bytes, shard_elems)
            ev_q0a.record(main)
            for s in (tp1, p1):
                st = stage_slot(s)
                quantize(in_shard(s), st, st + payload_bytes, shard_elems)
            ev_q0b.record(main)

        # Hop 0 (intra-socket p1): sub-wave 0A (p1's p2 lane), then 0B (p1's own lane).
        with torch.cuda.stream(copy_stream):
            if compressed_ring:
                copy_stream.wait_event(ev_q0a)
                src_0a0, src_0a1 = stage_slot(tp3), stage_slot(p3)
            else:
                src_0a0, src_0a1 = in_shard(tp3), in_shard(p3)
            kernels.dma_copy(recv_slot(p1, 0), src_0a0, slice_bytes)
            kernels.dma_copy(recv_slot(p1, 1), src_0a1, slice_bytes)
            c0a.record(copy_stream)
            if compressed_ring:
                copy_stream.wait_event(ev_q0b)
                src_0b0, src_0b1 = stage_slot(tp1), stage_slot(p1)
            else:
                src_0b0, src_0b1 = in_shard(tp1), in_shard(p1)
            kernels.dma_copy(recv_slot(p1, 2), src_0b0, slice_bytes)
            kernels.dma_copy(recv_slot(p1, 3), src_0b1, slice_bytes)
            c0b.record(copy_stream)
        with torch.cuda.stream(flag_stream):
            flag_stream.wait_event(c0a)
            kernels.dma_set_flag(
                self._flag_ptr(p1, f_0a),
                self._send_counter_ptr(f_0a),
            )
            s0a.record(flag_stream)
            flag_stream.wait_event(c0b)
            kernels.dma_set_flag(
                self._flag_ptr(p1, f_0b),
                self._send_counter_ptr(f_0b),
            )
            s0b.record(flag_stream)

        fused_wait = bool(getattr(self, "_fused_wait", False))
        # Ensure our own Hop 0A flag publish has completed before any spinning
        # wait kernel occupies SMs (prevents circular SM starvation with flag_stream).
        main.wait_event(s0a)
        # Wait 0A and reduce shards (tp2, p2) needed for Hop 1 while 0B copies.
        w_0a = self._wait_tuple(f_0a)
        if not fused_wait:
            kernels.dma_wait_flag(*w_0a[:2])
        if compressed_ring:
            for recv_idx, s in ((0, tp2), (1, p2)):
                payload = recv_slot(rank, recv_idx)
                st = stage_slot(s)
                if fused_wait and recv_idx == 0:
                    dequantize_add_quant(
                        out_base,
                        in_shard(s),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        False,
                        wait=w_0a,
                    )
                else:
                    dequantize_add_quant(
                        out_base,
                        in_shard(s),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        False,
                    )
        else:
            if fused_wait:
                kernels.dma_add(
                    recv_slot(rank, 10),
                    in_shard(tp2),
                    recv_slot(rank, 0),
                    shard_elems,
                    dtype_code,
                    wait=w_0a,
                )
            else:
                kernels.dma_add(
                    recv_slot(rank, 10),
                    in_shard(tp2),
                    recv_slot(rank, 0),
                    shard_elems,
                    dtype_code,
                )
            kernels.dma_add(
                recv_slot(rank, 11),
                in_shard(p2),
                recv_slot(rank, 1),
                shard_elems,
                dtype_code,
            )
        ev_hop1_ready.record(main)

        # Hop 1 (intra-socket p2): 1A = tp2 (p2's partner shard), 1B = p2 (p2's own).
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev_hop1_ready)
            if compressed_ring:
                src_1a, src_1b = stage_slot(tp2), stage_slot(p2)
            else:
                src_1a, src_1b = recv_slot(rank, 10), recv_slot(rank, 11)
            kernels.dma_copy(recv_slot(p2, 4), src_1a, slice_bytes)
            c1a.record(copy_stream)
            kernels.dma_copy(recv_slot(p2, 5), src_1b, slice_bytes)
            c1b.record(copy_stream)
        with torch.cuda.stream(flag_stream):
            flag_stream.wait_event(c1a)
            kernels.dma_set_flag(
                self._flag_ptr(p2, f_1a),
                self._send_counter_ptr(f_1a),
            )
            s1a.record(flag_stream)
            flag_stream.wait_event(c1b)
            kernels.dma_set_flag(
                self._flag_ptr(p2, f_1b),
                self._send_counter_ptr(f_1b),
            )
            s1b.record(flag_stream)

        # Wait 0B and reduce local lane shards (partner, rank) into local slots 7, 8.
        main.wait_event(s0b)
        w_0b = self._wait_tuple(f_0b)
        if not fused_wait:
            kernels.dma_wait_flag(*w_0b[:2])
        if compressed_ring:
            for recv_idx, local_idx, s in ((2, 7, partner), (3, 8, rank)):
                payload = recv_slot(rank, recv_idx)
                st = stage_slot(s)
                if fused_wait and recv_idx == 2:
                    dequantize_add_quant(
                        recv_slot(rank, local_idx),
                        in_shard(s),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        True,
                        wait=w_0b,
                    )
                else:
                    dequantize_add_quant(
                        recv_slot(rank, local_idx),
                        in_shard(s),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        True,
                    )
        else:
            if fused_wait:
                kernels.dma_add(
                    recv_slot(rank, 7),
                    in_shard(partner),
                    recv_slot(rank, 2),
                    shard_elems,
                    dtype_code,
                    wait=w_0b,
                )
            else:
                kernels.dma_add(
                    recv_slot(rank, 7),
                    in_shard(partner),
                    recv_slot(rank, 2),
                    shard_elems,
                    dtype_code,
                )
            kernels.dma_add(
                recv_slot(rank, 8),
                in_shard(rank),
                recv_slot(rank, 3),
                shard_elems,
                dtype_code,
            )

        # Wait 1A (shard partner from p2) and produce 4-GPU socket sum for Hop 2.
        main.wait_event(s1a)
        w_1a = self._wait_tuple(f_1a)
        if not fused_wait:
            kernels.dma_wait_flag(*w_1a[:2])
        if compressed_ring:
            payload = recv_slot(rank, 4)
            st = stage_slot(partner)
            if fused_wait:
                dequantize_add_quant(
                    out_base,
                    recv_slot(rank, 7),
                    payload,
                    payload + payload_bytes,
                    st,
                    st + payload_bytes,
                    shard_elems,
                    False,
                    wait=w_1a,
                )
            else:
                dequantize_add_quant(
                    out_base,
                    recv_slot(rank, 7),
                    payload,
                    payload + payload_bytes,
                    st,
                    st + payload_bytes,
                    shard_elems,
                    False,
                )
        else:
            if fused_wait:
                kernels.dma_add(
                    recv_slot(rank, 12),
                    recv_slot(rank, 7),
                    recv_slot(rank, 4),
                    shard_elems,
                    dtype_code,
                    wait=w_1a,
                )
            else:
                kernels.dma_add(
                    recv_slot(rank, 12),
                    recv_slot(rank, 7),
                    recv_slot(rank, 4),
                    shard_elems,
                    dtype_code,
                )
        ev_hop2_ready.record(main)

        # Hop 2 (cross-socket 4-twin full-duplex): only 1/8 tensor per link!
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev_hop2_ready)
            src_2 = stage_slot(partner) if compressed_ring else recv_slot(rank, 12)
            kernels.dma_copy(recv_slot(partner, 6), src_2, slice_bytes)
            c2.record(copy_stream)
        with torch.cuda.stream(flag_stream):
            flag_stream.wait_event(c2)
            kernels.dma_set_flag(
                self._flag_ptr(partner, f_2),
                self._send_counter_ptr(f_2),
            )
            s2.record(flag_stream)

        # Overlap own 4-GPU socket sum (1B) behind Hop 2 cross-socket DMA.
        main.wait_event(s1b)
        w_1b = self._wait_tuple(f_1b)
        if not fused_wait:
            kernels.dma_wait_flag(*w_1b[:2])
        if compressed_ring:
            payload = recv_slot(rank, 5)
            st = stage_slot(rank)
            if fused_wait:
                dequantize_add_quant(
                    recv_slot(rank, 9),
                    recv_slot(rank, 8),
                    payload,
                    payload + payload_bytes,
                    st,
                    st + payload_bytes,
                    shard_elems,
                    True,
                    wait=w_1b,
                )
            else:
                dequantize_add_quant(
                    recv_slot(rank, 9),
                    recv_slot(rank, 8),
                    payload,
                    payload + payload_bytes,
                    st,
                    st + payload_bytes,
                    shard_elems,
                    True,
                )
        else:
            if fused_wait:
                kernels.dma_add(
                    recv_slot(rank, 9),
                    recv_slot(rank, 8),
                    recv_slot(rank, 5),
                    shard_elems,
                    dtype_code,
                    wait=w_1b,
                )
            else:
                kernels.dma_add(
                    recv_slot(rank, 9),
                    recv_slot(rank, 8),
                    recv_slot(rank, 5),
                    shard_elems,
                    dtype_code,
                )

        # Wait Hop 2 from cross-socket twin and write final 8-rank sum into out.
        main.wait_event(s2)
        w_2 = self._wait_tuple(f_2)
        if not fused_wait:
            kernels.dma_wait_flag(*w_2[:2])
        if compressed_ring:
            payload = recv_slot(rank, 6)
            st = stage_slot(rank)
            if canonical_stage:
                if fused_wait:
                    dequantize_add_quant(
                        out_base,
                        recv_slot(rank, 9),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        False,
                        wait=w_2,
                    )
                else:
                    dequantize_add_quant(
                        out_base,
                        recv_slot(rank, 9),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        False,
                    )
                dequantize_store(out_base, st, st + payload_bytes, shard_elems)
            else:
                if fused_wait:
                    dequantize_add_quant(
                        out_base,
                        recv_slot(rank, 9),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        True,
                        wait=w_2,
                    )
                else:
                    dequantize_add_quant(
                        out_base,
                        recv_slot(rank, 9),
                        payload,
                        payload + payload_bytes,
                        st,
                        st + payload_bytes,
                        shard_elems,
                        True,
                    )
        else:
            if fused_wait:
                kernels.dma_add(
                    out_base,
                    recv_slot(rank, 9),
                    recv_slot(rank, 6),
                    shard_elems,
                    dtype_code,
                    wait=w_2,
                )
            else:
                kernels.dma_add(
                    out_base,
                    recv_slot(rank, 9),
                    recv_slot(rank, 6),
                    shard_elems,
                    dtype_code,
                )

        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        self._hier4x2_sync3(partner, p1, p2)
        return out

    def _run_prepared_hier4x2_all_gather(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        compressed_codec: str = "",
        in_base_override: int = 0,
        shard_elems_override: int = 0,
    ) -> torch.Tensor:
        """3-hop 2-socket (4+4) hierarchical Butterfly CE DMA all-gather for TP8.

        Hop 0 (cross-socket 4-twin full-duplex 0<->4, 1<->6, 2<->5, 3<->7):
              exchange 1 shard (N/8) per link (7x fewer cross-socket bytes than 1D ring).
        Hop 1 (intra-socket full-duplex pair p1 = lr^1): exchange 2 shards (N/4),
              starting own shard immediately after Hop 0 TX to hide xGMI skew.
        Hop 2 (intra-socket full-duplex pair p2 = lr^2): exchange 4 shards (N/2),
              starting own+partner shards immediately after Hop 1 TX.

        Supports lossless BF16/FP16/FP32/uint8/float8_e4m3fn AND compressed AR
        broadcast (i8/mx/e4m3), with only 7 kernel launches total vs 30 in 1D ring.
        """
        kernels = self._kernels
        rank = self.rank
        _, _, partner, p1, p2, p3, tp1, tp2, tp3, _, _ = self._hier4x2_topology()
        elem = inp.element_size()
        shard_elems = shard_elems_override if shard_elems_override else inp.numel()
        shard_bytes = shard_elems * elem
        compressed = bool(compressed_codec)
        if compressed:
            if compressed_codec == "i8":
                dequantize_store = kernels.dma_dequant_store_i8
            elif compressed_codec == "i6":
                dequantize_store = kernels.dma_dequant_store_i6
            elif compressed_codec == "i4":
                dequantize_store = kernels.dma_dequant_store_i4
            elif compressed_codec == "mx":
                dequantize_store = kernels.dma_dequant_store_mx
            else:
                dequantize_store = kernels.dma_dequant_store
            payload_bytes = _compressed_payload_bytes(shard_elems, compressed_codec)
            wire_bytes = _compressed_wire_bytes(shard_elems, compressed_codec)
        else:
            payload_bytes = shard_elems
            wire_bytes = shard_bytes

        in_base = in_base_override if in_base_override else inp.data_ptr()
        out_base = out.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream

        def out_shard(shard: int) -> int:
            return out_base + shard * shard_bytes

        def recv_slot(owner: int, idx: int) -> int:
            return self._scratch_ptr(owner, idx)

        fused_wait = bool(getattr(self, "_fused_wait", False))

        def place_shard(dst_shard: int, slot_idx: int, *, wait=None) -> None:
            src_ptr = recv_slot(rank, slot_idx)
            dst_ptr = out_shard(dst_shard)
            if compressed:
                if wait is not None:
                    dequantize_store(
                        dst_ptr,
                        src_ptr,
                        src_ptr + payload_bytes,
                        shard_elems,
                        wait=wait,
                    )
                else:
                    dequantize_store(
                        dst_ptr, src_ptr, src_ptr + payload_bytes, shard_elems
                    )
            elif (
                wait is not None
                and shard_bytes % 16 == 0
                and ((dst_ptr | src_ptr) & 15) == 0
            ):
                kernels.dma_wait_copy(dst_ptr, src_ptr, shard_bytes, wait=wait)
            else:
                if wait is not None:
                    kernels.dma_wait_flag(*wait[:2])
                kernels.dma_copy(dst_ptr, src_ptr, shard_bytes)

        f_0 = HIER4X2_FLAG_BASE + 5
        f_1 = HIER4X2_FLAG_BASE + 6
        f_2 = HIER4X2_FLAG_BASE + 7
        ev_h0_recv, ev_h1_recv = self._piece_events[0], self._piece_events[1]
        c0, c1, c2 = self._copied_events[:3]
        s0, s1, s2 = self._sent_events[:3]

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # In lossless AG, place own shard locally while Hop 0 P2P runs on copy_stream.
        # In compressed AR, RS already materialized out[rank] via dequantize_store.
        if not compressed:
            kernels.dma_copy(out_shard(rank), in_base, shard_bytes)

        # Hop 0 (cross-socket 4-twin ONLY): 1/8 tensor per link.
        # Keep Hop 1 strictly gated on ev_h0_recv and Hop 2 strictly gated on
        # ev_h1_recv so intra-socket P2P never overlaps cross-socket xGMI or
        # causes 2-to-1 PCIe RX incast on dual-socket EPYC I/O dies.
        with torch.cuda.stream(copy_stream):
            kernels.dma_copy(recv_slot(partner, 0), in_base, wire_bytes)
            c0.record(copy_stream)
        with torch.cuda.stream(flag_stream):
            flag_stream.wait_event(c0)
            kernels.dma_set_flag(
                self._flag_ptr(partner, f_0),
                self._send_counter_ptr(f_0),
            )
            s0.record(flag_stream)

        # Receive Hop 0 (partner shard) -> unlock Hop 1, then place out[partner].
        main.wait_event(s0)
        if fused_wait:
            place_shard(partner, 0, wait=self._wait_tuple(f_0))
            ev_h0_recv.record(main)
        else:
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_0),
                self._wait_counter_ptr(f_0),
            )
            ev_h0_recv.record(main)
            place_shard(partner, 0)

        # Hop 1 (intra-socket p1 ONLY): send {own, partner} back-to-back.
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev_h0_recv)
            kernels.dma_copy(recv_slot(p1, 1), in_base, wire_bytes)
            kernels.dma_copy(recv_slot(p1, 2), recv_slot(rank, 0), wire_bytes)
            c1.record(copy_stream)
        with torch.cuda.stream(flag_stream):
            flag_stream.wait_event(c1)
            kernels.dma_set_flag(
                self._flag_ptr(p1, f_1),
                self._send_counter_ptr(f_1),
            )
            s1.record(flag_stream)

        # Receive Hop 1 (p1, tp1 shards) -> unlock Hop 2, then place out[p1, tp1].
        main.wait_event(s1)
        if fused_wait:
            place_shard(p1, 1, wait=self._wait_tuple(f_1))
            ev_h1_recv.record(main)
            place_shard(tp1, 2)
        else:
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_1),
                self._wait_counter_ptr(f_1),
            )
            ev_h1_recv.record(main)
            place_shard(p1, 1)
            place_shard(tp1, 2)

        # Hop 2 (intra-socket p2 ONLY): send {own, partner, p1, tp1} back-to-back.
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(ev_h1_recv)
            kernels.dma_copy(recv_slot(p2, 3), in_base, wire_bytes)
            kernels.dma_copy(recv_slot(p2, 4), recv_slot(rank, 0), wire_bytes)
            kernels.dma_copy(recv_slot(p2, 5), recv_slot(rank, 1), wire_bytes)
            kernels.dma_copy(recv_slot(p2, 6), recv_slot(rank, 2), wire_bytes)
            c2.record(copy_stream)
        with torch.cuda.stream(flag_stream):
            flag_stream.wait_event(c2)
            kernels.dma_set_flag(
                self._flag_ptr(p2, f_2),
                self._send_counter_ptr(f_2),
            )
            s2.record(flag_stream)

        # Receive Hop 2 (p2, tp2, p3, tp3 shards) and place into out.
        main.wait_event(s2)
        if fused_wait:
            place_shard(p2, 3, wait=self._wait_tuple(f_2))

        else:
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_2),
                self._wait_counter_ptr(f_2),
            )
            place_shard(p2, 3)
        place_shard(tp2, 4)
        place_shard(p3, 5)
        place_shard(tp3, 6)

        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        self._hier4x2_sync3(partner, p1, p2)
        return out

    def _run_prepared_hier4x2(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        *,
        dtype_code: int,
        compressed_ring: bool = False,
        wire_codec: str = "i8",
    ) -> torch.Tensor:
        """2-socket (4+4) hierarchical CE DMA all-reduce for TP8.

        - Compressed (i8/mx/e4m3): 3-hop Butterfly RS (canonical quantized owner
          shard) + 3-hop Butterfly compressed AG (rank-identical across all 8 GPUs).
        - Lossless bidirectional (default): 5-hop Quarter Butterfly AR
          (p1 N/2 -> p2 N/4 -> partner N/4 -> p2 N/4 -> p1 N/2) with 1-kernel
          3-peer end sync.
        - Lossless staged (hier4x2_staged=True): 7-step 4-ring + 2-wave twin + 4-ring.

        Reuses the existing 14-shard IPC slab with zero additional VRAM allocation
        and full CUDA-graph capture/replay safety.
        """
        if compressed_ring:
            elem = inp.element_size()
            shard_elems = inp.numel() // 8
            shard_bytes = shard_elems * elem
            self._run_prepared_hier4x2_reduce_scatter(
                inp,
                out,
                dtype_code=dtype_code,
                compressed_ring=True,
                wire_codec=wire_codec,
                out_base_override=out.data_ptr() + self.rank * shard_bytes,
                canonical_stage=True,
            )
            stage_ptr = (
                self._fp8_stage.data_ptr() + self.rank * self._fp8_stage_stride
            )
            return self._run_prepared_hier4x2_all_gather(
                inp,
                out,
                compressed_codec=wire_codec,
                in_base_override=stage_ptr,
                shard_elems_override=shard_elems,
            )

        if not getattr(self, "_hier4x2_staged", False):
            # 5-hop Quarter Butterfly AR: strictly 1 outbound peer per GPU at all
            # times, 5 hops instead of 7 (or 14 in 1D ring), exact IEEE FP32
            # commutativity across twin pairs -> bit-identical on all 8 ranks.
            kernels = self._kernels
            rank = self.rank
            _, lr, partner, p1, p2, _, _, _, _, _, _ = self._hier4x2_topology()
            elem = inp.element_size()
            quarter_elems = inp.numel() // 4
            quarter_bytes = quarter_elems * elem
            in_base = inp.data_ptr()
            out_base = out.data_ptr()
            main = torch.cuda.current_stream(self.device)
            copy_stream = self._copy_stream
            flag_stream = self._flag_stream

            def in_q(q: int) -> int:
                return in_base + q * quarter_bytes

            def out_q(q: int) -> int:
                return out_base + q * quarter_bytes

            def scratch_q(owner: int, sq: int) -> int:
                return self._scratch_ptr(owner, sq * 2)

            f_0a = HIER4X2_FLAG_BASE + 8
            f_0b = HIER4X2_FLAG_BASE + 9
            f_1 = HIER4X2_FLAG_BASE + 10
            f_2 = HIER4X2_FLAG_BASE + 11
            f_3 = HIER4X2_FLAG_BASE + 12
            f_4 = HIER4X2_FLAG_BASE + 13
            ev_h1, ev_h2, ev_ag1, ev_ag2 = self._piece_events[:4]
            c0a, c0b, c1, c2, c3, c4 = self._copied_events[:6]

            self._input_ready.record(main)
            copy_stream.wait_event(self._input_ready)
            flag_stream.wait_event(self._input_ready)

            # Hop 0 (intra-socket p1): send p1's p2 quarter (lr^3) then own (lr^1).
            with torch.cuda.stream(copy_stream):
                kernels.dma_copy(scratch_q(p1, 0), in_q(lr ^ 3), quarter_bytes)
                c0a.record(copy_stream)
                kernels.dma_copy(scratch_q(p1, 1), in_q(lr ^ 1), quarter_bytes)
                c0b.record(copy_stream)
            with torch.cuda.stream(flag_stream):
                flag_stream.wait_event(c0a)
                kernels.dma_set_flag(
                    self._flag_ptr(p1, f_0a),
                    self._send_counter_ptr(f_0a),
                )
                flag_stream.wait_event(c0b)
                kernels.dma_set_flag(
                    self._flag_ptr(p1, f_0b),
                    self._send_counter_ptr(f_0b),
                )

            # Receive 0A (quarter lr^2) and reduce for Hop 1 while 0B copies.
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_0a),
                self._wait_counter_ptr(f_0a),
            )
            kernels.dma_add(
                out_q(lr ^ 2),
                in_q(lr ^ 2),
                scratch_q(rank, 0),
                quarter_elems,
                dtype_code,
            )
            ev_h1.record(main)

            # Hop 1 (intra-socket p2): send quarter lr^2 to p2.
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_h1)
                kernels.dma_copy(scratch_q(p2, 2), out_q(lr ^ 2), quarter_bytes)
                c1.record(copy_stream)
            with torch.cuda.stream(flag_stream):
                flag_stream.wait_event(c1)
                kernels.dma_set_flag(
                    self._flag_ptr(p2, f_1),
                    self._send_counter_ptr(f_1),
                )

            # Receive 0B (own quarter lr), then receive Hop 1 -> 4-GPU socket sum.
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_0b),
                self._wait_counter_ptr(f_0b),
            )
            kernels.dma_add(
                out_q(lr), in_q(lr), scratch_q(rank, 1), quarter_elems, dtype_code
            )
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_1),
                self._wait_counter_ptr(f_1),
            )
            kernels.dma_add(
                out_q(lr), out_q(lr), scratch_q(rank, 2), quarter_elems, dtype_code
            )
            ev_h2.record(main)

            # Hop 2 (cross-socket twin): exchange 4-GPU socket sum of quarter lr.
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_h2)
                kernels.dma_copy(scratch_q(partner, 3), out_q(lr), quarter_bytes)
                c2.record(copy_stream)
            with torch.cuda.stream(flag_stream):
                flag_stream.wait_event(c2)
                kernels.dma_set_flag(
                    self._flag_ptr(partner, f_2),
                    self._send_counter_ptr(f_2),
                )
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_2),
                self._wait_counter_ptr(f_2),
            )
            main.wait_event(c2)
            kernels.dma_add(
                out_q(lr), out_q(lr), scratch_q(rank, 3), quarter_elems, dtype_code
            )
            ev_ag1.record(main)

            # Hop 3 (AG p2 ONLY): strictly phase-isolated from Hop 4 to avoid 2-to-1 RX incast.
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_ag1)
                kernels.dma_copy(scratch_q(p2, 4), out_q(lr), quarter_bytes)
                c3.record(copy_stream)
            with torch.cuda.stream(flag_stream):
                flag_stream.wait_event(c3)
                kernels.dma_set_flag(
                    self._flag_ptr(p2, f_3),
                    self._send_counter_ptr(f_3),
                )

            # Receive Hop 3 (quarter lr^2) -> unlock Hop 4, then copy to out.
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_3),
                self._wait_counter_ptr(f_3),
            )
            ev_ag2.record(main)
            kernels.dma_copy(out_q(lr ^ 2), scratch_q(rank, 4), quarter_bytes)

            # Hop 4 (AG p1 ONLY): send {lr, lr^2} back-to-back after Hop 3 completes.
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_ag2)
                kernels.dma_copy(scratch_q(p1, 5), out_q(lr), quarter_bytes)
                kernels.dma_copy(scratch_q(p1, 6), scratch_q(rank, 4), quarter_bytes)
                c4.record(copy_stream)
            with torch.cuda.stream(flag_stream):
                flag_stream.wait_event(c4)
                kernels.dma_set_flag(
                    self._flag_ptr(p1, f_4),
                    self._send_counter_ptr(f_4),
                )

            # Receive Hop 4 (quarters lr^1 and lr^3) and place into out.
            kernels.dma_wait_flag(
                self._flag_ptr(rank, f_4),
                self._wait_counter_ptr(f_4),
            )
            kernels.dma_copy(out_q(lr ^ 1), scratch_q(rank, 5), quarter_bytes)
            kernels.dma_copy(out_q(lr ^ 3), scratch_q(rank, 6), quarter_bytes)

            main.wait_stream(copy_stream)
            main.wait_stream(flag_stream)
            self._hier4x2_sync3(partner, p1, p2)
            return out

        kernels = self._kernels
        rank = self.rank
        sock_rings = SM89_TP8_HIER4X2_SOCKETS
        sock_id = 0 if rank < 4 else 1
        my_ring = sock_rings[sock_id]
        other_ring = sock_rings[1 - sock_id]
        lr = my_ring.index(rank)
        nxt_in = my_ring[(lr + 1) & 3]
        prv_in = my_ring[(lr - 1) & 3]
        partner = other_ring[lr]
        elem = inp.element_size()
        quarter_elems = inp.numel() // 4
        quarter_bytes = quarter_elems * elem
        # Require >= 2 MiB per quarter piece (total >= 16 MiB) before splitting
        # into pieces=2 so T=512..1024 avoid doubling FlagLaunch count.
        pieces = self._pick_pieces(
            quarter_elems, quarter_bytes, min_piece_bytes=2 << 20
        )
        piece_elems = quarter_elems // pieces
        piece_bytes = piece_elems * elem

        in_base = inp.data_ptr()
        out_base = out.data_ptr()
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        copied = self._copied_events

        def in_q_piece(q: int, p: int) -> int:
            return in_base + q * quarter_bytes + p * piece_bytes

        def out_q_piece(q: int, p: int) -> int:
            return out_base + q * quarter_bytes + p * piece_bytes

        def scratch_q_piece(owner: int, step_q: int, p: int) -> int:
            # Each quarter slot spans 2 consecutive shard_capacity slots.
            return self._scratch_ptr(owner, step_q * 2) + p * piece_bytes

        def slot(step_q: int, p: int) -> int:
            return step_q * pieces + p

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # Phase 1: 3-step intra-socket 4-GPU CE ring reduce-scatter.
        for k in range(3):
            send_q = (lr - k) & 3
            recv_q = (lr - k - 1) & 3
            for p in range(pieces):
                send_src = (
                    in_q_piece(send_q, p) if k == 0 else out_q_piece(send_q, p)
                )
                send_dst = scratch_q_piece(nxt_in, k, p)
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, piece_bytes)
                    copied[slot(k, p)].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[slot(k, p)])
                    kernels.dma_set_flag(
                        self._flag_ptr(nxt_in, slot(k, p)),
                        self._send_counter_ptr(slot(k, p)),
                    )
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot(k, p)),
                    self._wait_counter_ptr(slot(k, p)),
                )
                kernels.dma_add(
                    out_q_piece(recv_q, p),
                    in_q_piece(recv_q, p),
                    scratch_q_piece(rank, k, p),
                    piece_elems,
                    dtype_code,
                )
                add_done[p].record(main)

        # Phase 2: paired cross-socket exchange (0<->4, 1<->6, 2<->5, 3<->7).
        own_q = (lr + 1) & 3
        if getattr(self, "_hier4x2_staged", False):
            # Two unidirectional 4-way waves (S0->S1 then S1->S0) avoid the
            # 8-way bidirectional xGMI credit thrash observed on dual-socket SM89.
            if sock_id == 0:
                for p in range(pieces):
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(add_done[p])
                        kernels.dma_copy(
                            scratch_q_piece(partner, 3, p),
                            out_q_piece(own_q, p),
                            piece_bytes,
                        )
                        copied[slot(3, p)].record(copy_stream)
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[slot(3, p)])
                        kernels.dma_set_flag(
                            self._flag_ptr(partner, slot(3, p)),
                            self._send_counter_ptr(slot(3, p)),
                        )
                for p in range(pieces):
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, slot(3, p)),
                        self._wait_counter_ptr(slot(3, p)),
                    )
                    main.wait_event(copied[slot(3, p)])
                    kernels.dma_add(
                        out_q_piece(own_q, p),
                        out_q_piece(own_q, p),
                        scratch_q_piece(rank, 3, p),
                        piece_elems,
                        dtype_code,
                    )
                    add_done[p].record(main)
            else:
                for p in range(pieces):
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, slot(3, p)),
                        self._wait_counter_ptr(slot(3, p)),
                    )
                self._ag_ready.record(main)
                for p in range(pieces):
                    with torch.cuda.stream(copy_stream):
                        if p == 0:
                            copy_stream.wait_event(self._ag_ready)
                        kernels.dma_copy(
                            scratch_q_piece(partner, 3, p),
                            out_q_piece(own_q, p),
                            piece_bytes,
                        )
                        copied[slot(3, p)].record(copy_stream)
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[slot(3, p)])
                        kernels.dma_set_flag(
                            self._flag_ptr(partner, slot(3, p)),
                            self._send_counter_ptr(slot(3, p)),
                        )
                for p in range(pieces):
                    main.wait_event(copied[slot(3, p)])
                    kernels.dma_add(
                        out_q_piece(own_q, p),
                        out_q_piece(own_q, p),
                        scratch_q_piece(rank, 3, p),
                        piece_elems,
                        dtype_code,
                    )
                    add_done[p].record(main)
        else:
            for p in range(pieces):
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(
                        scratch_q_piece(partner, 3, p),
                        out_q_piece(own_q, p),
                        piece_bytes,
                    )
                    copied[slot(3, p)].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[slot(3, p)])
                    kernels.dma_set_flag(
                        self._flag_ptr(partner, slot(3, p)),
                        self._send_counter_ptr(slot(3, p)),
                    )
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot(3, p)),
                    self._wait_counter_ptr(slot(3, p)),
                )
                # Ensure outbound CE read of out_q_piece(own_q, p) completes before
                # updating out_q_piece(own_q, p) in place.
                main.wait_event(copied[slot(3, p)])
                kernels.dma_add(
                    out_q_piece(own_q, p),
                    out_q_piece(own_q, p),
                    scratch_q_piece(rank, 3, p),
                    piece_elems,
                    dtype_code,
                )
                add_done[p].record(main)

        # Phase 3: 3-step intra-socket 4-GPU CE ring all-gather.
        for ag_s in range(3):
            k = 4 + ag_s
            send_q = (lr + 1 - ag_s) & 3
            recv_q = (lr - ag_s) & 3
            for p in range(pieces):
                send_src = (
                    out_q_piece(send_q, p)
                    if ag_s == 0
                    else scratch_q_piece(rank, k - 1, p)
                )
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(
                        scratch_q_piece(nxt_in, k, p),
                        send_src,
                        piece_bytes,
                    )
                    copied[slot(k, p)].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied[slot(k, p)])
                    kernels.dma_set_flag(
                        self._flag_ptr(nxt_in, slot(k, p)),
                        self._send_counter_ptr(slot(k, p)),
                    )
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot(k, p)),
                    self._wait_counter_ptr(slot(k, p)),
                )
                # Publish readiness before local D2D copy so hop ag_s+1 reads
                # scratch_q_piece(rank, k, p) in parallel with the local copy.
                if ag_s < 2:
                    add_done[p].record(main)
                kernels.dma_copy(
                    out_q_piece(recv_q, p),
                    scratch_q_piece(rank, k, p),
                    piece_bytes,
                )

        # Drain auxiliary streams and synchronize both intra-socket predecessor
        # and cross-socket partner before the next graph replay can reuse scratch.
        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        done_intra = FLAG_SLOTS - 2
        done_cross = _DONE_CROSS_SLOT
        kernels.dma_set_flag(
            self._flag_ptr(prv_in, done_intra),
            self._send_counter_ptr(done_intra),
        )
        kernels.dma_set_flag(
            self._flag_ptr(partner, done_cross),
            self._send_counter_ptr(done_cross),
        )
        kernels.dma_wait_flag(
            self._flag_ptr(rank, done_intra),
            self._wait_counter_ptr(done_intra),
        )
        kernels.dma_wait_flag(
            self._flag_ptr(rank, done_cross),
            self._wait_counter_ptr(done_cross),
        )
        return out


    def _resolve_ag_1hop(self, active_bytes: Sequence[int]) -> bool:
        if self.world_size != 3:
            return False
        pref = getattr(self, "_use_ag_1hop", None)
        if pref is not None:
            return bool(pref)
        if not getattr(self, "all_reduce_capable", True):
            return True
        return not (active_bytes[0] == active_bytes[1] == active_bytes[2])

    def _resolve_rs_1hop(
        self, *, p2p_done_event: Optional[torch.cuda.Event] = None
    ) -> bool:
        if self.world_size != 3:
            return False
        pref = getattr(self, "_use_rs_1hop", None)
        if pref is not None:
            return bool(pref)
        return (
            not getattr(self, "all_reduce_capable", True)
            or getattr(self, "_scratch_slots", 2 * (self.world_size - 1))
            < 2 * self.world_size - 3
            or p2p_done_event is not None
        )

    def _run_prepared_all_gather(
        self,
        inp: Optional[torch.Tensor],
        *,
        out: Optional[torch.Tensor],
        state,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        zero_sm_copy: bool = False,
        dst_targets: Optional[
            Sequence[tuple[torch.Tensor, Sequence[int], Sequence[int], Sequence[int]]]
        ] = None,
        shard_shape: Optional[Sequence[int]] = None,
        dtype: Optional[torch.dtype] = None,
        data_done_event: Optional[torch.cuda.Event] = None,
    ) -> Optional[torch.Tensor]:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if inp is not None:
            if not self.should_all_gather(inp):
                raise ValueError(
                    "input does not satisfy ring allgather requirements "
                    f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
                )
            elem = inp.element_size()
            shard_elems = inp.numel()
            in_base = inp.data_ptr()
            in_shape = tuple(inp.shape)
            in_dtype = inp.dtype
        else:
            if self._closed:
                raise ValueError("PCIe DMA channel is closed")
            if (
                dst_targets is None
                or segments is None
                or shard_shape is None
                or dtype is None
            ):
                raise ValueError(
                    "inp=None requires dst_targets, segments, shard_shape, and dtype"
                )
            if dtype not in ALL_TO_ALL_DTYPES:
                raise ValueError(f"unsupported DMA all_gather dtype={dtype}")
            in_shape = tuple(int(d) for d in shard_shape)
            in_dtype = dtype
            elem = int(dtype.itemsize)
            shard_elems = 1
            for d in in_shape:
                if d < 0:
                    raise ValueError(f"invalid shard_shape={in_shape}")
                shard_elems *= d
            if (
                shard_elems <= 0
                or shard_elems % 8 != 0
                or (shard_elems * elem) % 16 != 0
            ):
                raise ValueError(
                    f"shard_shape={in_shape} numel={shard_elems} bytes={shard_elems * elem} "
                    "must be positive, divisible by 8 elements, and 16-byte aligned"
                )
            if shard_elems * elem > self.shard_capacity:
                raise ValueError(
                    f"shard bytes ({shard_elems * elem}) exceeds channel shard_capacity ({self.shard_capacity})"
                )
            in_base = 0
        if self.world_size == 16:
            if (
                segments is not None
                or shard_bytes_per_rank is not None
                or zero_sm_copy
                or dst_targets is not None
                or data_done_event is not None
            ):
                raise ValueError(
                    "4x4 TP=16 DMA all_gather does not support segments, "
                    "shard_bytes_per_rank, zero_sm_copy, dst_targets, or data_done_event"
                )
        world = self.world_size
        rank = self.rank
        use_memop_check = getattr(self, "_use_memop_sync", False)
        if (
            inp is not None
            and shard_bytes_per_rank is None
            and segments is None
            and dst_targets is None
            and data_done_event is None
            and not zero_sm_copy
            and not use_memop_check
            and world == 8
        ):
            in_bytes = shard_elems * elem
            hier_variant = self._resolve_hier4x2_variant(
                "ag", in_bytes * world, wire_shard_bytes=in_bytes
            )
            if hier_variant == "2phase":
                return self._run_prepared_hier4x2_ring_all_gather(inp, out)
            if hier_variant == "butterfly":
                return self._run_prepared_hier4x2_all_gather(inp, out)
        pos = getattr(self, "_ring_pos", rank)
        order = getattr(self, "_ring_order", tuple(range(world)))
        nxt = getattr(self, "_ring_next", (rank + 1) % world)
        shard_bytes = shard_elems * elem
        active_bytes = _normalize_shard_bytes_per_rank(
            shard_bytes_per_rank, world_size=world, shard_bytes=shard_bytes
        )
        local_bytes = active_bytes[rank]
        src_segments = _normalize_source_segments(
            segments,
            device=self.device,
            local_bytes=local_bytes,
            shard_bytes=shard_bytes,
        )
        resolved_targets = None
        if dst_targets is not None:
            src_ranges = (
                src_segments if src_segments is not None else ((in_base, shard_bytes),)
            )
            resolved_targets = _normalize_dst_targets(
                dst_targets,
                device=self.device,
                world_size=world,
                active_bytes=active_bytes,
                src_ranges=src_ranges,
            )
            base = 0
        else:
            expected_shape = (self.world_size, *in_shape)
            if (
                out is None
                or tuple(out.shape) != expected_shape
                or out.dtype != in_dtype
                or out.device != self.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"DMA all_gather output must be contiguous {expected_shape} {in_dtype}"
                )
            if (
                inp is not None
                and in_base < out.data_ptr() + out.nbytes
                and out.data_ptr() < in_base + shard_bytes
            ):
                raise ValueError(
                    "DMA all_gather requires disjoint input and output storage"
                )
            base = out.data_ptr()
        if self.world_size == 16:
            return self._run_prepared_all_gather_4x4(inp, out=out)
        kernels = self._kernels
        pieces = self._pick_ag_pieces(shard_elems, shard_bytes)
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        steps = world - 1

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        local_stream = self._ag_copy_stream
        add_done = self._piece_events
        copied = self._copied_events
        sent = self._sent_events

        def piece_ptr(chunk: int, piece: int) -> int:
            return base + chunk * shard_bytes + piece * piece_bytes

        def in_piece_ptr(piece: int) -> int:
            return in_base + piece * piece_bytes

        def scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._scratch_ptr(owner, step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        use_1hop = self._resolve_ag_1hop(active_bytes)
        sym_ag_mode = int(getattr(self, "_use_sym_ag_fast", 1))
        is_sym_tp3 = use_1hop and active_bytes[0] == active_bytes[1] == active_bytes[2]
        sym_skip_phase_lock = is_sym_tp3 and sym_ag_mode in (1, 3)
        sym_ce_copy = is_sym_tp3 and sym_ag_mode in (2, 3)
        eff_zero_sm_copy = bool(
            zero_sm_copy or sym_ce_copy or resolved_targets is not None
        )
        local_copy = kernels.dma_copy if eff_zero_sm_copy else kernels.dma_sm_copy
        self._input_ready.record(main)
        local_stream.wait_event(self._input_ready)
        # Copy local shard into output[rank] (or direct targets) on local_stream via SM copy by default
        # (or Copy-Engine dma_copy when zero_sm_copy=True, dst_targets is set, or sym_ag_fast_mode in (2, 3)).
        if local_bytes > 0:
            with torch.cuda.stream(local_stream):
                if resolved_targets is not None:
                    for dst_base, src_offs, dst_offs, lengths in resolved_targets:
                        s_off = src_offs[rank]
                        d_off = dst_offs[rank]
                        n = lengths[rank]
                        if n <= 0:
                            continue
                        if src_segments is not None:
                            _emit_segmented_dma_copy(
                                kernels.dma_copy,
                                dst_base + d_off,
                                src_segments,
                                s_off,
                                n,
                            )
                        else:
                            kernels.dma_copy(dst_base + d_off, in_base + s_off, n)
                elif src_segments is not None:
                    local_copy_fn = (
                        kernels.dma_copy
                        if eff_zero_sm_copy
                        else (
                            kernels.dma_sm_copy
                            if all(
                                ((ptr | nbytes) & 15) == 0
                                for ptr, nbytes in src_segments
                            )
                            else kernels.dma_copy
                        )
                    )
                    _emit_segmented_dma_copy(
                        local_copy_fn,
                        base + rank * shard_bytes,
                        src_segments,
                        0,
                        local_bytes,
                    )
                else:
                    local_copy(base + rank * shard_bytes, in_base, local_bytes)

        if use_1hop:
            ag_ready = getattr(self, "_ag_ready", self._input_ready)

            def slot_1hop(step: int, piece: int) -> int:
                return (
                    step * pieces + piece
                    if use_memop
                    else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
                )

            # All-peer entry handshake protects peer scratch/flags from any
            # preceding ring collective (which only synchronizes ring neighbors)
            # while overlapping with local_stream's own-shard SM copy.
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _MEMOP_DONE_TP4_FLAG_BASE + k
                    kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, rslot),
                        self._send_counter_ptr(rslot),
                    )
                for k in range(steps):
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, rslot),
                        self._wait_counter_ptr(rslot),
                    )

            ag_ready.record(main)
            copy_stream.wait_event(ag_ready)
            if not use_memop:
                flag_stream.wait_event(ag_ready)

            # Push local shard directly in 1 hop to both peers (k=0: +1, k=1: +2)
            # in piece-outer, step-inner order. With TP3 phase-lock enabled, each
            # sub-round waits for the destination's RX link to finish the previous
            # sub-round so asymmetric shards or rank skew cannot trigger 2-to-1
            # PCIe RX incast. When sym_ag_fast_mode in (1, 3) and all 3 ranks
            # transfer identical active_bytes, the all-peer entry handshake already
            # aligns symmetric sub-rounds without inter-step stalls.
            if getattr(self, "_use_ag_phase_lock", None) is not None:
                use_phase_lock = bool(self._use_ag_phase_lock)
            elif sym_skip_phase_lock:
                use_phase_lock = False
            else:
                use_phase_lock = True
            local_events = getattr(self, "_ag_local_events", None)
            if use_phase_lock:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        src_peer = (rank - 1 - k) % world
                        src_off, src_len = _piece_span(
                            active_bytes[src_peer], p, piece_bytes
                        )
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)
                        main.wait_event(sent_ev)
                        self._wait_flags((fslot,), use_memop)
                        lev = (
                            local_events[k * MAX_PIECES + p]
                            if local_events is not None
                            else add_done[p]
                        )
                        lev.record(main)
                        if src_len > 0:
                            with torch.cuda.stream(local_stream):
                                local_stream.wait_event(lev)
                                if resolved_targets is not None:
                                    _emit_piece_to_targets(
                                        kernels.dma_copy,
                                        self._scratch_ptr(rank, k) + src_off,
                                        src_off,
                                        src_len,
                                        src_peer,
                                        resolved_targets,
                                    )
                                else:
                                    local_copy(
                                        base + src_peer * shard_bytes + src_off,
                                        self._scratch_ptr(rank, k) + src_off,
                                        src_len,
                                    )
                        if (k + 1 < steps) or (p + 1 < pieces):
                            self._tp3_phase_lock_step(
                                main=main,
                                copy_stream=copy_stream,
                                k=k,
                                p=p,
                                use_memop=use_memop,
                                const_one=const_one,
                            )
            else:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)

                for p in range(pieces):
                    for k in range(steps):
                        src_peer = (rank - 1 - k) % world
                        src_bytes = active_bytes[src_peer]
                        p_off, p_len = _piece_span(src_bytes, p, piece_bytes)
                        fslot = slot_1hop(k, p)
                        main.wait_event(sent[k * pieces + p])
                        self._wait_flags((fslot,), use_memop)
                        lev = (
                            local_events[k * MAX_PIECES + p]
                            if local_events is not None
                            else add_done[p]
                        )
                        lev.record(main)
                        if p_len > 0:
                            with torch.cuda.stream(local_stream):
                                local_stream.wait_event(lev)
                                if resolved_targets is not None:
                                    _emit_piece_to_targets(
                                        kernels.dma_copy,
                                        self._scratch_ptr(rank, k) + p_off,
                                        p_off,
                                        p_len,
                                        src_peer,
                                        resolved_targets,
                                    )
                                else:
                                    local_copy(
                                        base + src_peer * shard_bytes + p_off,
                                        self._scratch_ptr(rank, k) + p_off,
                                        p_len,
                                    )

            # All-peer exit barrier guarantees both peers finished reading their
            # scratch slots and resetting data flags before any rank enters a
            # subsequent collective or graph replay.
            main.wait_stream(copy_stream)
            main.wait_stream(local_stream)
            if data_done_event is not None:
                data_done_event.record(main)
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _MEMOP_DONE_TP4_FLAG_BASE + 2 + k
                    kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + 2 + k)
                        for k in range(steps)
                    ]
                )
            else:
                main.wait_stream(flag_stream)
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, dslot),
                        self._send_counter_ptr(dslot),
                    )
                for k in range(steps):
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, dslot),
                        self._wait_counter_ptr(dslot),
                    )
            return out

        copy_stream.wait_event(self._input_ready)
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        ag_fused_wait = bool(getattr(self, "_fused_wait", False)) and not use_memop
        for k in range(steps):
            send_chunk = order[(pos - k) % world]
            recv_chunk = order[(pos - k - 1) % world]
            send_chunk_bytes = active_bytes[send_chunk]
            recv_chunk_bytes = active_bytes[recv_chunk]
            for p in range(pieces):
                _, send_len = _piece_span(send_chunk_bytes, p, piece_bytes)
                _, recv_len = _piece_span(recv_chunk_bytes, p, piece_bytes)
                send_src = in_piece_ptr(p) if k == 0 else scratch_piece(rank, k - 1, p)
                send_dst = scratch_piece(nxt, k, p)
                s_idx = slot(k, p)
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(add_done[p])
                    if send_len > 0:
                        if k == 0 and src_segments is not None:
                            _emit_segmented_dma_copy(
                                kernels.dma_copy,
                                send_dst,
                                src_segments,
                                p * piece_bytes,
                                send_len,
                            )
                        else:
                            kernels.dma_copy(send_dst, send_src, send_len)
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                        sent[s_idx].record(copy_stream)
                    else:
                        copied[s_idx].record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[s_idx])
                        kernels.dma_set_flag(
                            self._flag_ptr(nxt, s_idx),
                            self._send_counter_ptr(s_idx),
                        )
                        sent[s_idx].record(flag_stream)
                main.wait_event(sent[s_idx])
                dst_p = piece_ptr(recv_chunk, p)
                src_p = scratch_piece(rank, k, p)
                if (
                    ag_fused_wait
                    and resolved_targets is None
                    and not eff_zero_sm_copy
                    and recv_len > 0
                    and recv_len % 16 == 0
                    and ((dst_p | src_p) & 15) == 0
                ):
                    kernels.dma_wait_copy(
                        dst_p,
                        src_p,
                        recv_len,
                        wait=self._wait_tuple(s_idx),
                    )
                    if k < steps - 1:
                        add_done[p].record(main)
                else:
                    self._wait_flags((s_idx,), use_memop)
                    # Forwarding reads the received scratch piece verbatim, so hop k + 1
                    # depends only on the receive flag, not on local D2D output placement.
                    add_done[p].record(main)
                    if recv_len > 0:
                        with torch.cuda.stream(local_stream):
                            local_stream.wait_event(add_done[p])
                            if resolved_targets is not None:
                                _emit_piece_to_targets(
                                    kernels.dma_copy,
                                    src_p,
                                    p * piece_bytes,
                                    recv_len,
                                    recv_chunk,
                                    resolved_targets,
                                )
                            else:
                                local_copy(dst_p, src_p, recv_len)

        self._finish_done_barrier(
            main,
            use_memop=use_memop,
            extra_streams=(local_stream,),
            data_done_event=data_done_event,
            fused_wait=ag_fused_wait,
        )
        return out

    def _run_prepared_all_gather_to_scratch(
        self,
        inp: Optional[torch.Tensor],
        *,
        state,
        shard_bytes_per_rank: Optional[Sequence[int]] = None,
        segments: Optional[Sequence[torch.Tensor]] = None,
        shard_shape: Optional[Sequence[int]] = None,
        dtype: Optional[torch.dtype] = None,
        local_view: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, ...]:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if self.world_size == 16:
            raise NotImplementedError(
                "all_gather_to_scratch is not supported on 4x4 TP=16 DMA channels"
            )
        if inp is not None:
            if not self.should_all_gather(inp):
                raise ValueError(
                    "input does not satisfy ring allgather requirements "
                    f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
                )
            shape = tuple(inp.shape)
            resolved_dtype = inp.dtype
            elem = inp.element_size()
            shard_elems = inp.numel()
            in_base = inp.data_ptr()
            resolved_local_view = inp if local_view is None else local_view
        else:
            if segments is None or shard_shape is None or dtype is None:
                raise ValueError(
                    "segmented all_gather_to_scratch without inp requires segments, shard_shape, and dtype"
                )
            if self._closed or dtype not in SUPPORTED_DTYPES:
                raise ValueError(
                    f"unsupported DMA all_gather dtype={dtype} (closed={self._closed})"
                )
            shape = tuple(int(d) for d in shard_shape)
            shard_elems = 1
            for d in shape:
                if d < 0:
                    raise ValueError(f"invalid shard_shape={shape}")
                shard_elems *= d
            resolved_dtype = dtype
            elem = int(torch.empty((), dtype=dtype).element_size())
            if shard_elems <= 0 or shard_elems % 8 != 0:
                raise ValueError(
                    f"shard_shape={shape} numel={shard_elems} must be positive and divisible by 8"
                )
            if shard_elems * elem > self.shard_capacity:
                raise ValueError(
                    f"shard bytes ({shard_elems * elem}) exceeds channel shard_capacity ({self.shard_capacity})"
                )
            in_base = 0
            resolved_local_view = local_view
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        pos = getattr(self, "_ring_pos", rank)
        order = getattr(self, "_ring_order", tuple(range(world)))
        nxt = getattr(self, "_ring_next", (rank + 1) % world)
        shard_bytes = shard_elems * elem
        active_bytes = _normalize_shard_bytes_per_rank(
            shard_bytes_per_rank, world_size=world, shard_bytes=shard_bytes
        )
        local_bytes = active_bytes[rank]
        src_segments = _normalize_source_segments(
            segments,
            device=self.device,
            local_bytes=local_bytes,
            shard_bytes=shard_bytes,
        )
        if inp is None and resolved_local_view is None:
            resolved_local_view = tuple(segments)[0]
        pieces = self._pick_ag_pieces(shard_elems, shard_bytes)
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        steps = world - 1

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        copied = self._copied_events
        sent = self._sent_events

        def in_piece_ptr(piece: int) -> int:
            return in_base + piece * piece_bytes

        def scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._scratch_ptr(owner, step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        use_1hop = self._resolve_ag_1hop(active_bytes)
        self._last_ag_scratch_1hop = use_1hop
        self._input_ready.record(main)

        if use_1hop:
            ag_ready = getattr(self, "_ag_ready", self._input_ready)

            def slot_1hop(step: int, piece: int) -> int:
                return (
                    step * pieces + piece
                    if use_memop
                    else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
                )

            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _MEMOP_DONE_TP4_FLAG_BASE + k
                    kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, rslot),
                        self._send_counter_ptr(rslot),
                    )
                for k in range(steps):
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, rslot),
                        self._wait_counter_ptr(rslot),
                    )

            ag_ready.record(main)
            copy_stream.wait_event(ag_ready)
            if not use_memop:
                flag_stream.wait_event(ag_ready)

            # Piece-outer, step-inner ordering with conflict-free TP3 sub-round
            # phase locking prevents asymmetric shards from jumping ahead into
            # 2->1 while 0->1 is still in flight. When sym_ag_fast_mode in (1, 3)
            # and active_bytes are identical across all 3 ranks, the all-peer
            # entry barrier aligns symmetric transfers cleanly.
            sym_ag_mode_scratch = int(getattr(self, "_use_sym_ag_fast", 1))
            sym_skip_phase_lock_scratch = (
                sym_ag_mode_scratch in (1, 3)
                and active_bytes[0] == active_bytes[1] == active_bytes[2]
            )
            if getattr(self, "_use_ag_phase_lock", None) is not None:
                use_phase_lock = bool(self._use_ag_phase_lock)
            elif sym_skip_phase_lock_scratch:
                use_phase_lock = False
            else:
                use_phase_lock = True
            if use_phase_lock:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)
                        main.wait_event(sent_ev)
                        self._wait_flags((fslot,), use_memop)
                        if (k + 1 < steps) or (p + 1 < pieces):
                            self._tp3_phase_lock_step(
                                main=main,
                                copy_stream=copy_stream,
                                k=k,
                                p=p,
                                use_memop=use_memop,
                                const_one=const_one,
                            )
            else:
                for p in range(pieces):
                    p_off, p_len = _piece_span(local_bytes, p, piece_bytes)
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            if p_len > 0:
                                if src_segments is not None:
                                    _emit_segmented_dma_copy(
                                        kernels.dma_copy,
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        src_segments,
                                        p_off,
                                        p_len,
                                    )
                                else:
                                    kernels.dma_copy(
                                        self._scratch_ptr(dst_peer, k) + p_off,
                                        in_base + p_off,
                                        p_len,
                                    )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)

                for p in range(pieces):
                    for k in range(steps):
                        main.wait_event(sent[k * pieces + p])
                        self._wait_flags((slot_1hop(k, p),), use_memop)

            main.wait_stream(copy_stream)
            if not use_memop:
                main.wait_stream(flag_stream)
        else:
            copy_stream.wait_event(self._input_ready)
            if not use_memop:
                flag_stream.wait_event(self._input_ready)

            for k in range(steps):
                send_chunk = order[(pos - k) % world]
                send_chunk_bytes = active_bytes[send_chunk]
                for p in range(pieces):
                    _, send_len = _piece_span(send_chunk_bytes, p, piece_bytes)
                    send_src = (
                        in_piece_ptr(p) if k == 0 else scratch_piece(rank, k - 1, p)
                    )
                    send_dst = scratch_piece(nxt, k, p)
                    s_idx = slot(k, p)
                    with torch.cuda.stream(copy_stream):
                        if k > 0:
                            copy_stream.wait_event(add_done[p])
                        if send_len > 0:
                            if k == 0 and src_segments is not None:
                                _emit_segmented_dma_copy(
                                    kernels.dma_copy,
                                    send_dst,
                                    src_segments,
                                    p * piece_bytes,
                                    send_len,
                                )
                            else:
                                kernels.dma_copy(send_dst, send_src, send_len)
                        if use_memop:
                            kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                            sent[s_idx].record(copy_stream)
                        else:
                            copied[s_idx].record(copy_stream)
                    if not use_memop:
                        with torch.cuda.stream(flag_stream):
                            flag_stream.wait_event(copied[s_idx])
                            kernels.dma_set_flag(
                                self._flag_ptr(nxt, s_idx),
                                self._send_counter_ptr(s_idx),
                            )
                            sent[s_idx].record(flag_stream)
                    main.wait_event(sent[s_idx])
                    self._wait_flags((s_idx,), use_memop)
                    add_done[p].record(main)

            main.wait_stream(copy_stream)
            if not use_memop:
                main.wait_stream(flag_stream)

        rank_views: list[torch.Tensor | None] = [None] * world
        rank_views[rank] = resolved_local_view
        for k in range(steps):
            src_peer = (
                (rank - 1 - k) % world
                if use_1hop
                else order[(pos - 1 - k) % world]
            )
            rank_views[src_peer] = self._scratch_tensor_view(k, shape, resolved_dtype)
        return tuple(v for v in rank_views if v is not None)

    def _release_prepared_all_gather_scratch(self, *, state) -> None:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        steps = world - 1
        main = torch.cuda.current_stream(self.device)
        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        last_1hop = getattr(self, "_last_ag_scratch_1hop", None)
        if last_1hop is not None:
            use_1hop = world == 3 and bool(last_1hop)
        else:
            ag_pref = getattr(self, "_use_ag_1hop", None)
            use_1hop = world == 3 and (
                bool(ag_pref)
                if ag_pref is not None
                else not getattr(self, "all_reduce_capable", True)
            )
        if use_1hop:
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _MEMOP_DONE_TP4_FLAG_BASE + 2 + k
                    kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + 2 + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, dslot),
                        self._send_counter_ptr(dslot),
                    )
                for k in range(steps):
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, dslot),
                        self._wait_counter_ptr(dslot),
                    )
            return
        self._finish_done_barrier(main, use_memop=use_memop)

    def _run_prepared_reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        state,
        piece_slice: Optional[tuple[int, int]] = None,
        p2p_done_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if not self.should_reduce_scatter(inp):
            raise ValueError(
                "input does not satisfy ring reduce_scatter requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        expected_shape = (inp.shape[0] // self.world_size, *inp.shape[1:])
        if (
            out is None
            or tuple(out.shape) != expected_shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"DMA reduce_scatter output must be contiguous {expected_shape} {inp.dtype} on {self.device}"
            )
        in_ptr = inp.data_ptr()
        out_ptr = out.data_ptr()
        in_bytes = inp.numel() * inp.element_size()
        out_bytes = out.numel() * out.element_size()
        if in_ptr < out_ptr + out_bytes and out_ptr < in_ptr + in_bytes:
            raise ValueError(
                "DMA reduce_scatter requires disjoint input and output storage"
            )
        if self.world_size == 16:
            if piece_slice is not None or p2p_done_event is not None:
                raise ValueError(
                    "4x4 TP=16 DMA reduce_scatter does not support piece_slice "
                    "or p2p_done_event"
                )
            return self._run_prepared_reduce_scatter_4x4(inp, out=out)
        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        pos = getattr(self, "_ring_pos", rank)
        order = getattr(self, "_ring_order", tuple(range(world)))
        nxt = getattr(self, "_ring_next", (rank + 1) % world)
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        elem = inp.element_size()
        shard_elems = inp.numel() // world
        shard_bytes = shard_elems * elem
        fp8_mode = getattr(self, "_fp8", "")
        fp8_stage = getattr(self, "_fp8_stage", None)
        use_memop_check = getattr(self, "_use_memop_sync", False)
        use_1hop_check = self._resolve_rs_1hop(p2p_done_event=p2p_done_event)
        compressed_ring = (
            piece_slice is None
            and not use_1hop_check
            and fp8_mode in ("ring", "i8_ring", "i6_ring", "i4_ring", "mx_ring")
            and fp8_stage is not None
            and inp.dtype == torch.bfloat16
            and shard_elems % FP8_QUANT_BLOCK == 0
        )
        wire_codec = _wire_codec_for_mode(fp8_mode) if compressed_ring else "e4m3"
        wire_shard_bytes = (
            _compressed_wire_bytes(shard_elems, wire_codec)
            if compressed_ring
            else shard_bytes
        )
        if (
            piece_slice is None
            and not use_1hop_check
            and not use_memop_check
            and bool(getattr(self, "all_reduce_capable", True))
            and world == 8
        ):
            hier_variant = self._resolve_hier4x2_variant(
                "rs",
                in_bytes,
                compressed=compressed_ring,
                wire_shard_bytes=wire_shard_bytes,
            )
            if hier_variant == "2phase":
                res = self._run_prepared_hier4x2_ring_reduce_scatter(
                    inp,
                    out,
                    dtype_code=dtype_code,
                    compressed_ring=compressed_ring,
                    wire_codec=wire_codec,
                )
                rs_p2p_ev = getattr(self, "_p2p_done_event", None)
                if rs_p2p_ev is not None:
                    rs_p2p_ev.record(torch.cuda.current_stream(self.device))
                if p2p_done_event is not None:
                    p2p_done_event.record(torch.cuda.current_stream(self.device))
                return res
            if hier_variant == "butterfly":
                res = self._run_prepared_hier4x2_reduce_scatter(
                    inp,
                    out,
                    dtype_code=dtype_code,
                    compressed_ring=compressed_ring,
                    wire_codec=wire_codec,
                )
                rs_p2p_ev = getattr(self, "_p2p_done_event", None)
                if rs_p2p_ev is not None:
                    rs_p2p_ev.record(torch.cuda.current_stream(self.device))
                if p2p_done_event is not None:
                    p2p_done_event.record(torch.cuda.current_stream(self.device))
                return res
        pieces = self._pick_pieces(
            shard_elems,
            wire_shard_bytes,
            elem_align=FP8_QUANT_BLOCK if compressed_ring else 8,
        )
        p_start, p_end, pieces = _normalize_piece_slice(
            piece_slice, shard_bytes=shard_bytes, pieces=pieces
        )
        piece_elems = shard_elems // pieces
        piece_bytes = piece_elems * elem
        steps = world - 1

        in_base = in_ptr
        out_base = out_ptr
        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        copied = self._copied_events
        sent = self._sent_events

        def in_piece_ptr(chunk: int, piece: int) -> int:
            return in_base + chunk * shard_bytes + piece * piece_bytes

        def out_piece_ptr(piece: int) -> int:
            return out_base + piece * piece_bytes

        def recv_scratch_piece(owner: int, step: int, piece: int) -> int:
            return self._scratch_ptr(owner, step) + piece * piece_bytes

        def accum_scratch_piece(owner: int, step: int, piece: int) -> int:
            # Slots [0 .. world - 2] receive peer payloads; slots
            # [world - 1 .. 2 * world - 4] hold intermediate partial sums when world > 2.
            return self._scratch_ptr(owner, (world - 1) + step) + piece * piece_bytes

        def slot(step: int, piece: int) -> int:
            return step * pieces + piece

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0
        use_1hop = self._resolve_rs_1hop(p2p_done_event=p2p_done_event)
        self._input_ready.record(main)

        if use_1hop:
            rs_ready = getattr(self, "_ag_ready", self._input_ready)

            def slot_1hop(step: int, piece: int) -> int:
                return (
                    step * pieces + piece
                    if use_memop
                    else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
                )

            # All-peer entry handshake protects peer scratch/flags from any
            # preceding ring collective (which only synchronizes ring neighbors)
            # before any rank overwrites peer scratch slots 0..1.
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _MEMOP_DONE_TP4_FLAG_BASE + k
                    kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + k)
                        for k in range(steps)
                    ]
                )
            else:
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, rslot),
                        self._send_counter_ptr(rslot),
                    )
                for k in range(steps):
                    rslot = _A2A_READY_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, rslot),
                        self._wait_counter_ptr(rslot),
                    )

            rs_ready.record(main)
            copy_stream.wait_event(rs_ready)
            if not use_memop:
                flag_stream.wait_event(rs_ready)

            # Push each peer's shard directly in 1 hop (k=0: +1, k=1: +2) using
            # disjoint permutations per step, reading inp directly with zero
            # store-and-forward wait or intermediate accum_scratch writes.
            use_p2p_done = (
                getattr(self, "_use_rs_p2p_done", True) or p2p_done_event is not None
            )
            if use_p2p_done:
                for p in range(p_start, p_end):
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            kernels.dma_copy(
                                recv_scratch_piece(dst_peer, k, p),
                                in_piece_ptr(dst_peer, p),
                                piece_bytes,
                            )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)
                for p in range(p_start, p_end):
                    main.wait_event(sent[0 * pieces + p])
                    main.wait_event(sent[1 * pieces + p])
                    self._wait_flags((slot_1hop(0, p), slot_1hop(1, p)), use_memop)
                main.wait_stream(copy_stream)
                # All outgoing and incoming PCIe P2P transfers are now complete:
                # record p2p_done_event BEFORE dma_add3 so downstream PCIe consumers
                # (e.g. Engram H2D lookup) start immediately without stalling on SM add3,
                # and launch dma_add3 on high-priority flag_stream to preempt W4A8 MoE.
                rs_p2p_ev = getattr(self, "_p2p_done_event", None)
                if rs_p2p_ev is not None:
                    rs_p2p_ev.record(main)
                if p2p_done_event is not None:
                    p2p_done_event.record(main)
                if rs_p2p_ev is not None:
                    flag_stream.wait_event(rs_p2p_ev)
                    with torch.cuda.stream(flag_stream):
                        for p in range(p_start, p_end):
                            own_ptr = in_piece_ptr(rank, p)
                            s0_ptr = recv_scratch_piece(rank, 0, p)
                            s1_ptr = recv_scratch_piece(rank, 1, p)
                            if rank == 0:
                                a_ptr, b_ptr, c_ptr = own_ptr, s1_ptr, s0_ptr
                            elif rank == 1:
                                a_ptr, b_ptr, c_ptr = s0_ptr, own_ptr, s1_ptr
                            else:
                                a_ptr, b_ptr, c_ptr = s1_ptr, s0_ptr, own_ptr
                            kernels.dma_add3(
                                out_piece_ptr(p),
                                a_ptr,
                                b_ptr,
                                c_ptr,
                                piece_elems,
                                dtype_code,
                            )
                    main.wait_stream(flag_stream)
                else:
                    for p in range(p_start, p_end):
                        own_ptr = in_piece_ptr(rank, p)
                        s0_ptr = recv_scratch_piece(rank, 0, p)
                        s1_ptr = recv_scratch_piece(rank, 1, p)
                        if rank == 0:
                            a_ptr, b_ptr, c_ptr = own_ptr, s1_ptr, s0_ptr
                        elif rank == 1:
                            a_ptr, b_ptr, c_ptr = s0_ptr, own_ptr, s1_ptr
                        else:
                            a_ptr, b_ptr, c_ptr = s1_ptr, s0_ptr, own_ptr
                        kernels.dma_add3(
                            out_piece_ptr(p),
                            a_ptr,
                            b_ptr,
                            c_ptr,
                            piece_elems,
                            dtype_code,
                        )
            else:
                for p in range(p_start, p_end):
                    for k in range(steps):
                        dst_peer = (rank + 1 + k) % world
                        fslot = slot_1hop(k, p)
                        ev_idx = k * pieces + p
                        ev = copied[ev_idx]
                        sent_ev = sent[ev_idx]
                        with torch.cuda.stream(copy_stream):
                            kernels.dma_copy(
                                recv_scratch_piece(dst_peer, k, p),
                                in_piece_ptr(dst_peer, p),
                                piece_bytes,
                            )
                            if use_memop:
                                kernels.dma_copy(
                                    self._flag_ptr(dst_peer, fslot), const_one, 4
                                )
                                sent_ev.record(copy_stream)
                            else:
                                ev.record(copy_stream)
                        if not use_memop:
                            with torch.cuda.stream(flag_stream):
                                flag_stream.wait_event(ev)
                                kernels.dma_set_flag(
                                    self._flag_ptr(dst_peer, fslot),
                                    self._send_counter_ptr(fslot),
                                )
                                sent_ev.record(flag_stream)

                    main.wait_event(sent[0 * pieces + p])
                    main.wait_event(sent[1 * pieces + p])
                    self._wait_flags((slot_1hop(0, p), slot_1hop(1, p)), use_memop)
                    # Reduce in canonical rank order (rank 0, rank 1, rank 2) in FP32
                    # with one final rounding: slot 0 holds (rank - 1) % 3 and slot 1
                    # holds (rank - 2) % 3.
                    own_ptr = in_piece_ptr(rank, p)
                    s0_ptr = recv_scratch_piece(rank, 0, p)
                    s1_ptr = recv_scratch_piece(rank, 1, p)
                    if rank == 0:
                        a_ptr, b_ptr, c_ptr = own_ptr, s1_ptr, s0_ptr
                    elif rank == 1:
                        a_ptr, b_ptr, c_ptr = s0_ptr, own_ptr, s1_ptr
                    else:
                        a_ptr, b_ptr, c_ptr = s1_ptr, s0_ptr, own_ptr
                    kernels.dma_add3(
                        out_piece_ptr(p),
                        a_ptr,
                        b_ptr,
                        c_ptr,
                        piece_elems,
                        dtype_code,
                    )
                rs_p2p_ev = getattr(self, "_p2p_done_event", None)
                if rs_p2p_ev is not None:
                    rs_p2p_ev.record(main)

            # All-peer exit barrier guarantees both peers finished reading their
            # scratch slots and resetting data flags before any rank enters a
            # subsequent collective or graph replay.
            main.wait_stream(copy_stream)
            if use_memop:
                kernels.dma_memop_barrier_sys()
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _MEMOP_DONE_TP4_FLAG_BASE + 2 + k
                    kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
                kernels.dma_memop_wait_reset(
                    [
                        self._flag_ptr(rank, _MEMOP_DONE_TP4_FLAG_BASE + 2 + k)
                        for k in range(steps)
                    ]
                )
            else:
                main.wait_stream(flag_stream)
                for k in range(steps):
                    src_peer = (rank - 1 - k) % world
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_set_flag(
                        self._flag_ptr(src_peer, dslot),
                        self._send_counter_ptr(dslot),
                    )
                for k in range(steps):
                    dslot = _A2A_DONE_FLAG_BASE + k
                    kernels.dma_wait_flag(
                        self._flag_ptr(rank, dslot),
                        self._wait_counter_ptr(dslot),
                    )
            return out

        if (
            world > 2
            and getattr(self, "_scratch_slots", 2 * (world - 1)) < 2 * world - 3
        ):
            raise ValueError(
                "ring reduce_scatter for world_size > 2 requires at least "
                f"{2 * world - 3} scratch slots (got {self._scratch_slots}); "
                "enable use_rs_1hop=True or allocate with all_reduce_capable=True"
            )
        copy_stream.wait_event(self._input_ready)
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        if compressed_ring:
            piece_payload_bytes = _compressed_payload_bytes(piece_elems, wire_codec)
            piece_slice_bytes = _compressed_wire_bytes(piece_elems, wire_codec)
            if wire_codec == "i8":
                quantize = kernels.dma_quant_i8
                dequantize_add_quant = kernels.dma_dequant_add_quant_i8
                dequantize_add_store = getattr(kernels, "dma_dequant_add_store_i8", None)
            elif wire_codec == "i6":
                quantize = kernels.dma_quant_i6
                dequantize_add_quant = kernels.dma_dequant_add_quant_i6
                dequantize_add_store = getattr(kernels, "dma_dequant_add_store_i6", None)
            elif wire_codec == "i4":
                quantize = kernels.dma_quant_i4
                dequantize_add_quant = kernels.dma_dequant_add_quant_i4
                dequantize_add_store = getattr(kernels, "dma_dequant_add_store_i4", None)
            elif wire_codec == "mx":
                quantize = kernels.dma_quant_mx
                dequantize_add_quant = kernels.dma_dequant_add_quant_mx
                dequantize_add_store = getattr(kernels, "dma_dequant_add_store_mx", None)
            else:
                quantize = kernels.dma_quant
                dequantize_add_quant = kernels.dma_dequant_add_quant
                dequantize_add_store = getattr(kernels, "dma_dequant_add_store", None)
            stage_base = fp8_stage.data_ptr()

            def fp8_recv_scratch_piece(owner: int, step: int, piece: int) -> int:
                return self._scratch_ptr(owner, step) + piece * piece_slice_bytes

            def fp8_stage_piece(chunk: int, piece: int) -> int:
                return (
                    stage_base
                    + chunk * self._fp8_stage_stride
                    + piece * piece_slice_bytes
                )

        for k in range(steps):
            send_chunk = order[(pos - 1 - k) % world]
            recv_chunk = order[(pos - 2 - k) % world]
            final_step = k == steps - 1
            if compressed_ring and k == 0:
                for p in range(p_start, p_end):
                    stage_send = fp8_stage_piece(send_chunk, p)
                    quantize(
                        in_piece_ptr(send_chunk, p),
                        stage_send,
                        stage_send + piece_payload_bytes,
                        piece_elems,
                    )
                    self._a2a_qdone[p].record(main)
            for p in range(p_start, p_end):
                if compressed_ring:
                    send_src = fp8_stage_piece(send_chunk, p)
                    send_bytes = piece_slice_bytes
                    send_dst = fp8_recv_scratch_piece(nxt, k, p)
                else:
                    send_src = (
                        in_piece_ptr(send_chunk, p)
                        if k == 0
                        else accum_scratch_piece(rank, k - 1, p)
                    )
                    send_bytes = piece_bytes
                    send_dst = recv_scratch_piece(nxt, k, p)
                s_idx = slot(k, p)
                with torch.cuda.stream(copy_stream):
                    if compressed_ring:
                        copy_stream.wait_event(
                            self._a2a_qdone[p] if k == 0 else add_done[p]
                        )
                    elif k > 0:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, send_bytes)
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(nxt, s_idx), const_one, 4)
                        sent[s_idx].record(copy_stream)
                    else:
                        copied[s_idx].record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(copied[s_idx])
                        kernels.dma_set_flag(
                            self._flag_ptr(nxt, s_idx),
                            self._send_counter_ptr(s_idx),
                        )
                        sent[s_idx].record(flag_stream)
                main.wait_event(sent[s_idx])
                rs_fused_wait = (
                    bool(getattr(self, "_fused_wait", False)) and not use_memop
                )
                wait = self._wait_tuple(s_idx) if rs_fused_wait else None
                if not rs_fused_wait:
                    self._wait_flags((s_idx,), use_memop)
                if compressed_ring:
                    payload = fp8_recv_scratch_piece(rank, k, p)
                    if final_step and dequantize_add_store is not None:
                        if rs_fused_wait:
                            dequantize_add_store(
                                out_piece_ptr(p),
                                in_piece_ptr(recv_chunk, p),
                                payload,
                                payload + piece_payload_bytes,
                                piece_elems,
                                wait=wait,
                            )
                        else:
                            dequantize_add_store(
                                out_piece_ptr(p),
                                in_piece_ptr(recv_chunk, p),
                                payload,
                                payload + piece_payload_bytes,
                                piece_elems,
                            )
                    else:
                        reduced = fp8_stage_piece(recv_chunk, p)
                        if rs_fused_wait:
                            dequantize_add_quant(
                                out_piece_ptr(p),
                                in_piece_ptr(recv_chunk, p),
                                payload,
                                payload + piece_payload_bytes,
                                reduced,
                                reduced + piece_payload_bytes,
                                piece_elems,
                                final_step,
                                wait=wait,
                            )
                        else:
                            dequantize_add_quant(
                                out_piece_ptr(p),
                                in_piece_ptr(recv_chunk, p),
                                payload,
                                payload + piece_payload_bytes,
                                reduced,
                                reduced + piece_payload_bytes,
                                piece_elems,
                                final_step,
                            )
                else:
                    dst_ptr = (
                        out_piece_ptr(p) if final_step else accum_scratch_piece(rank, k, p)
                    )
                    if rs_fused_wait:
                        kernels.dma_add(
                            dst_ptr,
                            in_piece_ptr(recv_chunk, p),
                            recv_scratch_piece(rank, k, p),
                            piece_elems,
                            dtype_code,
                            wait=wait,
                        )
                    else:
                        kernels.dma_add(
                            dst_ptr,
                            in_piece_ptr(recv_chunk, p),
                            recv_scratch_piece(rank, k, p),
                            piece_elems,
                            dtype_code,
                        )
                if not final_step or not compressed_ring:
                    add_done[p].record(main)

        main.wait_stream(copy_stream)
        rs_p2p_ev = getattr(self, "_p2p_done_event", None)
        if rs_p2p_ev is not None:
            rs_p2p_ev.record(main)
        if p2p_done_event is not None:
            p2p_done_event.record(main)
        self._finish_done_barrier(
            main,
            use_memop=use_memop,
            fused_wait=bool(getattr(self, "_fused_wait", False)) and not use_memop,
        )
        return out

    def _run_prepared_all_to_all(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor], state
    ) -> torch.Tensor:
        state.require_runtime(self)
        torch.cuda.set_device(self.device)
        if not self.should_all_to_all(inp):
            raise ValueError(
                "input does not satisfy PCIe DMA all_to_all requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype}, device={inp.device})"
            )
        if (
            out is None
            or out.shape != inp.shape
            or out.dtype != inp.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"DMA all_to_all output must be contiguous {tuple(inp.shape)} "
                f"{inp.dtype} on {self.device}"
            )
        in_base = inp.data_ptr()
        out_base = out.data_ptr()
        total_bytes = inp.numel() * inp.element_size()
        in_place = in_base == out_base
        if (
            not in_place
            and in_base < out_base + total_bytes
            and out_base < in_base + total_bytes
        ):
            raise ValueError(
                "DMA all_to_all requires disjoint or identical input and output storage"
            )

        kernels = self._kernels
        world = self.world_size
        rank = self.rank
        steps = world - 1
        slice_bytes = total_bytes // world
        pieces = self._pick_a2a_pieces(slice_bytes)
        piece_bytes = slice_bytes // pieces

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        copied = self._copied_events
        sent = self._sent_events

        use_memop = getattr(self, "_use_memop_sync", False)
        const_one = self._const_one.data_ptr() if use_memop else 0

        # Disjoint ready/done barrier slots in zero-SM stream-memop mode:
        # - For world <= 3 (steps <= 2), mirror 1-hop all_gather / reduce_scatter
        #   using _MEMOP_DONE_TP4_FLAG_BASE + step (ready) and + steps + step
        #   (done), staying disjoint from ring done (FLAG_SLOTS - 2) and data
        #   slots while matching the 1-hop TP3 layout (256..257 / 258..259).
        # - For world >= 4, use _A2A_READY_FLAG_BASE / _A2A_DONE_FLAG_BASE so
        #   all_to_all never collides with TP4's 12-slot _done_slot_tp4 ring
        #   barrier (256..267) and scales cleanly up to world=10.
        if use_memop and world <= 3:
            ready_base = _MEMOP_DONE_TP4_FLAG_BASE
            done_base = _MEMOP_DONE_TP4_FLAG_BASE + steps
        else:
            ready_base = _A2A_READY_FLAG_BASE
            done_base = _A2A_DONE_FLAG_BASE

        def data_slot(step: int, piece: int) -> int:
            return (
                step * pieces + piece
                if use_memop
                else _A2A_DATA_FLAG_BASE + step * MAX_PIECES + piece
            )

        # Entry handshake across every peer prevents overwriting peer scratch
        # slots still being read by a preceding ring collective or replay.
        # Use 0-SM Copy-Engine dma_copy by default so concurrent persistent
        # W4A8 Phase2 never starves all_to_all local/recv placement.
        use_dma_copy = getattr(self, "_use_a2a_dma_copy", True)
        a2a_local_copy = kernels.dma_copy if use_dma_copy else kernels.dma_sm_copy
        if use_memop:
            kernels.dma_memop_barrier_sys()
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                rslot = ready_base + step
                kernels.dma_copy(self._flag_ptr(src_peer, rslot), const_one, 4)
            if not in_place:
                a2a_local_copy(
                    out_base + rank * slice_bytes,
                    in_base + rank * slice_bytes,
                    slice_bytes,
                )
            kernels.dma_memop_wait_reset(
                [self._flag_ptr(rank, ready_base + step) for step in range(steps)]
            )
        else:
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                rslot = ready_base + step
                kernels.dma_set_flag(
                    self._flag_ptr(src_peer, rslot),
                    self._send_counter_ptr(rslot),
                )
            if not in_place:
                a2a_local_copy(
                    out_base + rank * slice_bytes,
                    in_base + rank * slice_bytes,
                    slice_bytes,
                )
            for step in range(steps):
                rslot = ready_base + step
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, rslot),
                    self._wait_counter_ptr(rslot),
                )

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        if not use_memop:
            flag_stream.wait_event(self._input_ready)

        for p in range(pieces):
            for step in range(steps):
                dst_peer = (rank + 1 + step) % world
                ev_idx = step * pieces + p
                ev = copied[ev_idx]
                sent_ev = sent[ev_idx]
                fslot = data_slot(step, p)
                with torch.cuda.stream(copy_stream):
                    kernels.dma_copy(
                        self._scratch_ptr(dst_peer, step) + p * piece_bytes,
                        in_base + dst_peer * slice_bytes + p * piece_bytes,
                        piece_bytes,
                    )
                    if use_memop:
                        kernels.dma_copy(self._flag_ptr(dst_peer, fslot), const_one, 4)
                        sent_ev.record(copy_stream)
                    else:
                        ev.record(copy_stream)
                if not use_memop:
                    with torch.cuda.stream(flag_stream):
                        flag_stream.wait_event(ev)
                        kernels.dma_set_flag(
                            self._flag_ptr(dst_peer, fslot),
                            self._send_counter_ptr(fslot),
                        )
                        sent_ev.record(flag_stream)

        if in_place:
            # All outgoing reads from inp must finish before main overwrites out.
            main.wait_stream(copy_stream)

        for p in range(pieces):
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                fslot = data_slot(step, p)
                main.wait_event(sent[step * pieces + p])
                self._wait_flags((fslot,), use_memop)
                a2a_local_copy(
                    out_base + src_peer * slice_bytes + p * piece_bytes,
                    self._scratch_ptr(rank, step) + p * piece_bytes,
                    piece_bytes,
                )

        main.wait_stream(copy_stream)
        if use_memop:
            kernels.dma_memop_barrier_sys()
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                dslot = done_base + step
                kernels.dma_copy(self._flag_ptr(src_peer, dslot), const_one, 4)
            kernels.dma_memop_wait_reset(
                [self._flag_ptr(rank, done_base + step) for step in range(steps)]
            )
        else:
            main.wait_stream(flag_stream)
            for step in range(steps):
                src_peer = (rank - 1 - step) % world
                dslot = done_base + step
                kernels.dma_set_flag(
                    self._flag_ptr(src_peer, dslot),
                    self._send_counter_ptr(dslot),
                )
            for step in range(steps):
                dslot = done_base + step
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, dslot),
                    self._wait_counter_ptr(dslot),
                )
        return out

    def _finish_4x4_handshake(self, main: torch.cuda.Stream) -> None:
        kernels = self._kernels
        main.wait_stream(self._copy_stream)
        main.wait_stream(self._flag_stream)
        kernels.dma_set_flag(
            self._flag_ptr(self._intra_prv, _DONE_INTRA_SLOT),
            self._send_counter_ptr(_DONE_INTRA_SLOT),
        )
        kernels.dma_set_flag(
            self._flag_ptr(self._cross_prv, _DONE_CROSS_SLOT),
            self._send_counter_ptr(_DONE_CROSS_SLOT),
        )
        kernels.dma_wait_flag(
            self._flag_ptr(self.rank, _DONE_INTRA_SLOT),
            self._wait_counter_ptr(_DONE_INTRA_SLOT),
        )
        kernels.dma_wait_flag(
            self._flag_ptr(self.rank, _DONE_CROSS_SLOT),
            self._wait_counter_ptr(_DONE_CROSS_SLOT),
        )

    def _run_prepared_reduce_scatter_4x4(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        out_ptr_override: int | None = None,
    ) -> torch.Tensor | None:
        kernels = self._kernels
        rank = self.rank
        island, lane = self._island, self._lane
        intra_nxt = self._intra_nxt
        cross_nxt = self._cross_nxt
        dtype_code = SUPPORTED_DTYPES[inp.dtype]
        elem = inp.element_size()
        shard_elems = inp.numel() // 16
        shard_bytes = shard_elems * elem
        half_bytes = 2 * shard_bytes
        in_base = inp.data_ptr()
        out_base = out.data_ptr() if out_ptr_override is None else int(out_ptr_override)
        accum_a = self._local_accum.data_ptr()
        accum_b = accum_a + 4 * self.shard_capacity

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        add_done = self._piece_events
        p2_add_done = self._p2_piece_events
        copied_intra = self._copied_intra
        copied_cross = self._copied_cross
        sent_intra = self._sent_intra
        sent_cross = self._sent_cross

        def in_shard_ptr(t_island: int, t_lane: int) -> int:
            return in_base + (4 * t_island + t_lane) * shard_bytes

        def p1_recv(owner: int, step: int) -> int:
            return self._scratch_base[owner] + step * 4 * self.shard_capacity

        def p2_recv(owner: int, step: int) -> int:
            return self._scratch_base[owner] + (12 + step) * self.shard_capacity

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # Phase 1: Intra-4 ring RS (3 hops x 4*S packed contiguously as 2 pieces of 2*S).
        for k in range(3):
            send_lane = (lane - 1 - k) % 4
            recv_lane = (lane - 2 - k) % 4
            dst_buf = accum_b if k == 1 else accum_a
            for p in range(2):
                slot = k * 2 + p
                t0, t1 = 2 * p, 2 * p + 1
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(add_done[p])
                    if k == 0:
                        kernels.dma_copy(
                            p1_recv(intra_nxt, 0) + t0 * shard_bytes,
                            in_shard_ptr(t0, send_lane),
                            shard_bytes,
                        )
                        kernels.dma_copy(
                            p1_recv(intra_nxt, 0) + t1 * shard_bytes,
                            in_shard_ptr(t1, send_lane),
                            shard_bytes,
                        )
                    else:
                        src_buf = accum_a if k == 1 else accum_b
                        kernels.dma_copy(
                            p1_recv(intra_nxt, k) + p * half_bytes,
                            src_buf + p * half_bytes,
                            half_bytes,
                        )
                    copied_intra[slot].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_intra[slot])
                    kernels.dma_set_flag(
                        self._flag_ptr(intra_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_intra[slot].record(flag_stream)
                if k == 2:
                    # Wait for k=1 CE read of accum_a[p] before overwriting with intra_sum.
                    main.wait_event(copied_intra[2 + p])
                main.wait_event(sent_intra[slot])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                kernels.dma_add(
                    dst_buf + t0 * shard_bytes,
                    in_shard_ptr(t0, recv_lane),
                    p1_recv(rank, k) + t0 * shard_bytes,
                    shard_elems,
                    dtype_code,
                )
                kernels.dma_add(
                    dst_buf + t1 * shard_bytes,
                    in_shard_ptr(t1, recv_lane),
                    p1_recv(rank, k) + t1 * shard_bytes,
                    shard_elems,
                    dtype_code,
                )
                add_done[p].record(main)

        # Ensure Phase 1 k=2 CE reads of accum_b have completed before Phase 2 reuses accum_b.
        main.wait_event(copied_intra[4])
        main.wait_event(copied_intra[5])

        # Phase 2: Cross-4 ring RS (3 hops x 1*S -> direct write into out on k=2).
        p2 = 2 if (shard_elems % 16 == 0 and shard_bytes >= (512 << 10)) else 1
        if (
            1 <= self._pieces_override <= 2
            and shard_elems % (self._pieces_override * 8) == 0
        ):
            p2 = self._pieces_override
        p2_elems = shard_elems // p2
        p2_bytes = p2_elems * elem
        cross_acc0 = accum_b
        cross_acc1 = accum_b + self.shard_capacity

        for k in range(3):
            send_island = (island - 1 - k) % 4
            recv_island = (island - 2 - k) % 4
            final_step = k == 2
            for p in range(p2):
                ev_idx = k * p2 + p
                slot = _CROSS_FLAG_BASE + ev_idx
                if k == 0:
                    send_src = accum_a + send_island * shard_bytes + p * p2_bytes
                elif k == 1:
                    send_src = cross_acc0 + p * p2_bytes
                else:
                    send_src = cross_acc1 + p * p2_bytes
                send_dst = p2_recv(cross_nxt, k) + p * p2_bytes
                with torch.cuda.stream(copy_stream):
                    if k == 0:
                        if p == 0:
                            copy_stream.wait_event(add_done[send_island // 2])
                    else:
                        copy_stream.wait_event(p2_add_done[p])
                    kernels.dma_copy(send_dst, send_src, p2_bytes)
                    copied_cross[ev_idx].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_cross[ev_idx])
                    kernels.dma_set_flag(
                        self._flag_ptr(cross_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_cross[ev_idx].record(flag_stream)
                dst_ptr = (
                    out_base + p * p2_bytes
                    if final_step
                    else (cross_acc0 if k == 0 else cross_acc1) + p * p2_bytes
                )
                main.wait_event(sent_cross[ev_idx])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                kernels.dma_add(
                    dst_ptr,
                    accum_a + recv_island * shard_bytes + p * p2_bytes,
                    p2_recv(rank, k) + p * p2_bytes,
                    p2_elems,
                    dtype_code,
                )
                p2_add_done[p].record(main)

        self._finish_4x4_handshake(main)
        return out

    def _run_prepared_all_gather_4x4(
        self,
        inp: torch.Tensor | None,
        *,
        out: torch.Tensor,
        in_ptr_override: int | None = None,
        shard_elems_override: int | None = None,
        elem_size_override: int | None = None,
    ) -> torch.Tensor:
        kernels = self._kernels
        rank = self.rank
        island, lane = self._island, self._lane
        intra_nxt = self._intra_nxt
        cross_nxt = self._cross_nxt
        elem = (
            inp.element_size()
            if elem_size_override is None
            else int(elem_size_override)
        )
        shard_elems = (
            inp.numel() if shard_elems_override is None else int(shard_elems_override)
        )
        shard_bytes = shard_elems * elem
        half_bytes = 2 * shard_bytes
        in_base = inp.data_ptr() if in_ptr_override is None else int(in_ptr_override)
        out_base = out.data_ptr()

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        p1_recv_done = self._p2_piece_events
        add_done = self._piece_events
        copied_cross = self._copied_cross
        copied_intra = self._copied_intra
        sent_cross = self._sent_cross
        sent_intra = self._sent_intra

        def out_shard_ptr(t_island: int, t_lane: int) -> int:
            return out_base + (4 * t_island + t_lane) * shard_bytes

        def p1_slot(owner: int, t_island: int) -> int:
            # Packed contiguously by shard_bytes within the first 4*shard_capacity region
            # so Phase 2 forwards [0..3] as two contiguous 2*shard_bytes pieces.
            return self._scratch_base[owner] + t_island * shard_bytes

        def p2_slot(owner: int, step: int) -> int:
            return self._scratch_base[owner] + (step + 1) * 4 * self.shard_capacity

        p1 = 2 if (shard_elems % 16 == 0 and shard_bytes >= (512 << 10)) else 1
        if (
            1 <= self._pieces_override <= 2
            and shard_elems % (self._pieces_override * 8) == 0
        ):
            p1 = self._pieces_override
        p1_elems = shard_elems // p1
        p1_bytes = p1_elems * elem

        self._input_ready.record(main)
        copy_stream.wait_event(self._input_ready)
        flag_stream.wait_event(self._input_ready)

        # Copy own shard into p1_slot[island] and out[rank] on main while Phase 1 hop 0 runs.
        kernels.dma_sm_copy(p1_slot(rank, island), in_base, shard_bytes)
        kernels.dma_sm_copy(out_shard_ptr(island, lane), in_base, shard_bytes)

        # Phase 1: Cross-4 ring AG (3 hops x 1*S).
        for k in range(3):
            send_island = (island - k) % 4
            recv_island = (island - k - 1) % 4
            for p in range(p1):
                ev_idx = k * p1 + p
                slot = _CROSS_FLAG_BASE + ev_idx
                send_src = (
                    in_base if k == 0 else p1_slot(rank, send_island)
                ) + p * p1_bytes
                send_dst = p1_slot(cross_nxt, send_island) + p * p1_bytes
                with torch.cuda.stream(copy_stream):
                    if k > 0:
                        copy_stream.wait_event(p1_recv_done[p])
                    kernels.dma_copy(send_dst, send_src, p1_bytes)
                    copied_cross[ev_idx].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_cross[ev_idx])
                    kernels.dma_set_flag(
                        self._flag_ptr(cross_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_cross[ev_idx].record(flag_stream)
                main.wait_event(sent_cross[ev_idx])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                # Publish readiness before local copy into out so next hop forwards immediately.
                p1_recv_done[p].record(main)
                kernels.dma_sm_copy(
                    out_shard_ptr(recv_island, lane) + p * p1_bytes,
                    p1_slot(rank, recv_island) + p * p1_bytes,
                    p1_bytes,
                )

        self._p1_done.record(main)

        # Phase 2: Intra-4 ring AG (3 hops x 4*S as 2 contiguous 2*S pieces).
        for k in range(3):
            recv_lane = (lane - k - 1) % 4
            for p in range(2):
                slot = k * 2 + p
                t0, t1 = 2 * p, 2 * p + 1
                send_src = (
                    p1_slot(rank, 0) if k == 0 else p2_slot(rank, k - 1)
                ) + p * half_bytes
                send_dst = p2_slot(intra_nxt, k) + p * half_bytes
                with torch.cuda.stream(copy_stream):
                    if k == 0:
                        if p == 0:
                            copy_stream.wait_event(self._p1_done)
                    else:
                        copy_stream.wait_event(add_done[p])
                    kernels.dma_copy(send_dst, send_src, half_bytes)
                    copied_intra[slot].record(copy_stream)
                with torch.cuda.stream(flag_stream):
                    flag_stream.wait_event(copied_intra[slot])
                    kernels.dma_set_flag(
                        self._flag_ptr(intra_nxt, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent_intra[slot].record(flag_stream)
                main.wait_event(sent_intra[slot])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                add_done[p].record(main)
                kernels.dma_sm_copy(
                    out_shard_ptr(t0, recv_lane),
                    p2_slot(rank, k) + t0 * shard_bytes,
                    shard_bytes,
                )
                kernels.dma_sm_copy(
                    out_shard_ptr(t1, recv_lane),
                    p2_slot(rank, k) + t1 * shard_bytes,
                    shard_bytes,
                )

        self._finish_4x4_handshake(main)
        return out

    def _run_prepared_all_reduce_4x4(
        self, inp: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        # Slot 6 of _local_accum is unused by RS Phase 2 (which uses slots 0..5),
        # so RS writes the reduced shard there and AG gathers it into out cleanly.
        shard_ptr = self._local_accum.data_ptr() + 6 * self.shard_capacity
        self._run_prepared_reduce_scatter_4x4(inp, out_ptr_override=shard_ptr)
        self._run_prepared_all_gather_4x4(
            None,
            out=out,
            in_ptr_override=shard_ptr,
            shard_elems_override=inp.numel() // 16,
            elem_size_override=inp.element_size(),
        )
        return out

    def _prime_prepared(self, state) -> None:
        """Prime selected code using this channel's fixed IPC buffers only."""

        state.require_runtime(self)
        self._kernels.install(state.launchers)
        with torch.cuda.device(self.device):
            # Local probes must not overwrite an arriving peer flag or payload.
            # The final slot is beyond both transport layouts for supported worlds.
            slot = FLAG_SLOTS - 1
            flag = self._flag_ptr(self.rank, slot)
            self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
            use_memop = getattr(self, "_use_memop_sync", False)
            if use_memop:
                # Probe the 1 -> 0 stream-memop path on a dedicated word inside
                # the priming slot so repeat priming stays idempotent and does
                # not interfere with the monotonic SM counter at flag + 0.
                memop_flag = flag + 8
                self._kernels.dma_copy(memop_flag, self._const_one.data_ptr(), 4)
                self._kernels.dma_memop_wait_reset((memop_flag,))
                self._kernels.dma_memop_barrier_sys()
            self._kernels.dma_wait_flag(flag, self._wait_counter_ptr(slot))
            scratch = flag + 16
            self._kernels.dma_copy(scratch, scratch, 16)
            self._kernels.dma_sm_copy(scratch, scratch, 16)
            prime_wait = (
                flag,
                self._wait_counter_ptr(slot),
                self._wait_done_ptr(slot),
            )
            if getattr(state.launchers, "wait_copy", None) is not None:
                self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                self._kernels.dma_wait_copy(scratch, scratch, 16, wait=prime_wait)
            for dtype_code, elems in ((0, 8), (1, 8), (2, 4)):
                self._kernels.dma_add(scratch, scratch, scratch, elems, dtype_code)
                self._kernels.dma_add3(
                    scratch, scratch, scratch, scratch, elems, dtype_code
                )
                self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                self._kernels.dma_add(
                    scratch,
                    scratch,
                    scratch,
                    elems,
                    dtype_code,
                    wait=prime_wait,
                )
            sync_slot = _HIER4X2_PRIME_SYNC_SLOT
            sync_flag = self._flag_ptr(self.rank, sync_slot)
            if getattr(state.launchers, "sync_peers3", None) is not None:
                self._kernels.dma_sync_peers3(
                    sync_flag,
                    sync_flag,
                    sync_flag,
                    sync_flag,
                    sync_flag,
                    sync_flag,
                    self._send_counter_ptr(sync_slot),
                )
            if getattr(state.launchers, "sync_peer1", None) is not None:
                self._kernels.dma_sync_peer1(
                    sync_flag,
                    sync_flag,
                    self._send_counter_ptr(sync_slot),
                )
            if self._fp8:
                if self._fp8_stage is None or self._fp8_stage.numel() < 512:
                    raise RuntimeError(
                        "compressed DMA stage buffer is too small to prime"
                    )
                codec = _wire_codec_for_mode(self._fp8)
                stage = self._fp8_stage.data_ptr()
                source, payload, scales = stage, stage + 256, stage + 384
                self._kernels._quant(codec, source, payload, scales, FP8_QUANT_BLOCK)
                self._kernels._dequant_store(
                    codec, source, payload, scales, FP8_QUANT_BLOCK
                )
                if getattr(state.launchers, "wait_dequant_store", None) is not None:
                    self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                    self._kernels._dequant_store(
                        codec, source, payload, scales, FP8_QUANT_BLOCK, wait=prime_wait
                    )
                if getattr(state.launchers, "dequant_add_store", None) is not None:
                    self._kernels._dequant_add_store(
                        codec, source, source, payload, scales, FP8_QUANT_BLOCK
                    )
                if getattr(state.launchers, "wait_dequant_add_store", None) is not None:
                    self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                    self._kernels._dequant_add_store(
                        codec,
                        source,
                        source,
                        payload,
                        scales,
                        FP8_QUANT_BLOCK,
                        wait=prime_wait,
                    )
                self._kernels._dequant_add_quant(
                    codec,
                    source,
                    source,
                    payload,
                    scales,
                    payload,
                    scales,
                    FP8_QUANT_BLOCK,
                    False,
                )
                if getattr(state.launchers, "wait_dequant_add_quant_false", None) is not None:
                    self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                    self._kernels._dequant_add_quant(
                        codec,
                        source,
                        source,
                        payload,
                        scales,
                        payload,
                        scales,
                        FP8_QUANT_BLOCK,
                        False,
                        wait=prime_wait,
                    )
                self._kernels._dequant_add_quant(
                    codec,
                    source,
                    source,
                    payload,
                    scales,
                    payload,
                    scales,
                    FP8_QUANT_BLOCK,
                    True,
                )
                if getattr(state.launchers, "wait_dequant_add_quant_true", None) is not None:
                    self._kernels.dma_set_flag(flag, self._send_counter_ptr(slot))
                    self._kernels._dequant_add_quant(
                        codec,
                        source,
                        source,
                        payload,
                        scales,
                        payload,
                        scales,
                        FP8_QUANT_BLOCK,
                        True,
                        wait=prime_wait,
                    )
                if self._fp8 == "a2a" or self._fp8.endswith("a2a"):
                    sources = [payload] * (self.world_size - 1)
                    self._kernels._dequant_accum(
                        codec,
                        source,
                        source,
                        sources,
                        [scales] * len(sources),
                        FP8_QUANT_BLOCK,
                    )
            torch.cuda.current_stream(self.device).synchronize()

    def _pick_a2a_chunks(self, shard_elems: int) -> int:
        override = self._a2a_chunks_override
        candidates = (override,) if 1 <= override <= MAX_PIECES else (4, 3, 2)
        for chunks in candidates:
            if (
                shard_elems % (chunks * FP8_QUANT_BLOCK) == 0
                and shard_elems // chunks >= 384 << 10
            ):
                return chunks
        return 1

    def _all_reduce_fp8(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        shard_elems: int,
        *,
        wire_codec: str = "e4m3",
    ) -> torch.Tensor:
        """Pipelined quantize-once compressed all-to-all.

        Slices are split into chunks; each chunk's quantize -> scatter ->
        fp32 dequant-accumulate -> quantize-once broadcast wave overlaps the
        next chunk's, with broadcast copies on their own CE stream so the
        two phases' wire time overlaps rather than queues.

        All-peer entry (ready) and exit (done) handshakes on the shared A2A
        barrier slots keep scratch buffers and monotonic flag slots race-free
        when interleaved on the same channel with ring collectives (whose
        neighbor-only exit handshake does not synchronize non-neighbor peers)
        or with differently chunked compressed all-reduce calls.
        """

        kernels = self._kernels
        if wire_codec == "i8":
            quantize = kernels.dma_quant_i8
            dequantize_accum = kernels.dma_dequant_accum_i8
            dequantize_store = kernels.dma_dequant_store_i8
        elif wire_codec == "i6":
            quantize = kernels.dma_quant_i6
            dequantize_accum = kernels.dma_dequant_accum_i6
            dequantize_store = kernels.dma_dequant_store_i6
        elif wire_codec == "i4":
            quantize = kernels.dma_quant_i4
            dequantize_accum = kernels.dma_dequant_accum_i4
            dequantize_store = kernels.dma_dequant_store_i4
        elif wire_codec == "mx":
            quantize = kernels.dma_quant_mx
            dequantize_accum = kernels.dma_dequant_accum_mx
            dequantize_store = kernels.dma_dequant_store_mx
        else:
            quantize = kernels.dma_quant
            dequantize_accum = kernels.dma_dequant_accum
            dequantize_store = kernels.dma_dequant_store
        world = self.world_size
        rank = self.rank
        shard_bytes = shard_elems * 2
        chunks = self._pick_a2a_chunks(shard_elems)
        chunk_elems = shard_elems // chunks
        chunk_bytes = chunk_elems * 2
        chunk_payload = _compressed_payload_bytes(chunk_elems, wire_codec)
        chunk_slice = _compressed_wire_bytes(chunk_elems, wire_codec)
        in_base = inp.data_ptr()
        out_base = out.data_ptr()
        stage_base = self._fp8_stage.data_ptr()
        stride = self._fp8_stage_stride

        def stage_chunk(shard: int, c: int) -> int:
            return stage_base + shard * stride + c * chunk_slice

        def rs_chunk(owner: int, srcpos: int, c: int) -> int:
            return self._scratch_ptr(owner, srcpos) + c * chunk_slice

        def ag_chunk(owner: int, srcpos: int, c: int) -> int:
            return self._scratch_ptr(owner, (world - 1) + srcpos) + c * chunk_slice

        def rs_slot(srcpos: int, c: int) -> int:
            return srcpos * chunks + c

        def ag_slot(srcpos: int, c: int) -> int:
            return (world - 1) * chunks + srcpos * chunks + c

        main = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        flag_stream = self._flag_stream
        ag_copy = self._ag_copy_stream
        ag_flag = self._ag_flag_stream
        copied = self._copied_events
        sent = self._sent_events
        half = len(copied) // 2
        peers = [(rank + 1 + i) % world for i in range(world - 1)]
        pos_at = [(rank - j - 1) % world for j in peers]
        steps = world - 1

        # Entry handshake across every peer prevents overwriting remote scratch
        # or flag slots still in use by a preceding collective on this channel
        # (e.g. ring all_gather's decoupled local_stream reads on a non-neighbor
        # rank, or a differently chunked collective). Uses the same all-peer
        # bijection as _run_prepared_all_to_all so monotonic counters stay in
        # lockstep across arbitrary call sequences, while overlapping chunk-0
        # quantization on main.
        for step in range(steps):
            src_peer = (rank - 1 - step) % world
            slot = _A2A_READY_FLAG_BASE + step
            kernels.dma_set_flag(
                self._flag_ptr(src_peer, slot),
                self._send_counter_ptr(slot),
            )
        # Quantize chunk 0 into local _fp8_stage while ready flags propagate;
        # later chunks remain pipelined behind chunk 0's scatter.
        for j in peers:
            quantize(
                in_base + j * shard_bytes,
                stage_chunk(j, 0),
                stage_chunk(j, 0) + chunk_payload,
                chunk_elems,
            )
        for step in range(steps):
            slot = _A2A_READY_FLAG_BASE + step
            kernels.dma_wait_flag(
                self._flag_ptr(rank, slot),
                self._wait_counter_ptr(slot),
            )
        self._a2a_qdone[0].record(main)
        for c in range(1, chunks):
            for j in peers:
                quantize(
                    in_base + j * shard_bytes + c * chunk_bytes,
                    stage_chunk(j, c),
                    stage_chunk(j, c) + chunk_payload,
                    chunk_elems,
                )
            self._a2a_qdone[c].record(main)

        # Scatter: reduce-scatter slices, chunk-pipelined.
        for c in range(chunks):
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(self._a2a_qdone[c])
                for i, j in enumerate(peers):
                    kernels.dma_copy(
                        rs_chunk(j, pos_at[i], c), stage_chunk(j, c), chunk_slice
                    )
                    copied[i * chunks + c].record(copy_stream)
            with torch.cuda.stream(flag_stream):
                for i, j in enumerate(peers):
                    flag_stream.wait_event(copied[i * chunks + c])
                    slot = rs_slot(pos_at[i], c)
                    kernels.dma_set_flag(
                        self._flag_ptr(j, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent[i * chunks + c].record(flag_stream)

        # Accumulate own shard chunk by chunk; broadcast each chunk as soon
        # as it is reduced and quantized (once).
        for c in range(chunks):
            for i in range(world - 1):
                slot = rs_slot(i, c)
                main.wait_event(sent[i * chunks + c])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
            payloads = [rs_chunk(rank, i, c) for i in range(world - 1)]
            scales = [ptr + chunk_payload for ptr in payloads]
            own = rank * shard_bytes + c * chunk_bytes
            dequantize_accum(
                out_base + own, in_base + own, payloads, scales, chunk_elems
            )
            quantize(
                out_base + own,
                stage_chunk(rank, c),
                stage_chunk(rank, c) + chunk_payload,
                chunk_elems,
            )
            # Publish the payload first so its CE broadcast can overlap the
            # local read-only materialization below.
            self._a2a_ownq[c].record(main)
            # Peers materialize this reduced shard from the broadcast FP8
            # payload.  The owner must do the same or every rank enters the
            # next TP layer with a different replicated activation.
            dequantize_store(
                out_base + own,
                stage_chunk(rank, c),
                stage_chunk(rank, c) + chunk_payload,
                chunk_elems,
            )
            with torch.cuda.stream(ag_copy):
                ag_copy.wait_event(self._a2a_ownq[c])
                for i, j in enumerate(peers):
                    kernels.dma_copy(
                        ag_chunk(j, pos_at[i], c), stage_chunk(rank, c), chunk_slice
                    )
                    copied[half + i * chunks + c].record(ag_copy)
            with torch.cuda.stream(ag_flag):
                for i, j in enumerate(peers):
                    ag_flag.wait_event(copied[half + i * chunks + c])
                    slot = ag_slot(pos_at[i], c)
                    kernels.dma_set_flag(
                        self._flag_ptr(j, slot),
                        self._send_counter_ptr(slot),
                    )
                    sent[half + i * chunks + c].record(ag_flag)

        # Place incoming reduced shards.
        for c in range(chunks):
            for i in range(world - 1):
                src = peers[i]
                slot = ag_slot(i, c)
                main.wait_event(sent[half + i * chunks + c])
                kernels.dma_wait_flag(
                    self._flag_ptr(rank, slot),
                    self._wait_counter_ptr(slot),
                )
                payload = ag_chunk(rank, i, c)
                dequantize_store(
                    out_base + src * shard_bytes + c * chunk_bytes,
                    payload,
                    payload + chunk_payload,
                    chunk_elems,
                )
        main.wait_stream(copy_stream)
        main.wait_stream(flag_stream)
        main.wait_stream(ag_copy)
        main.wait_stream(ag_flag)
        # All-peer exit handshake guarantees every peer finished reading
        # ag_chunk scratch and waiting on ag_slot flags before any rank enters
        # a subsequent ring collective or differently chunked _all_reduce_fp8.
        for step in range(steps):
            src_peer = (rank - 1 - step) % world
            slot = _A2A_DONE_FLAG_BASE + step
            kernels.dma_set_flag(
                self._flag_ptr(src_peer, slot),
                self._send_counter_ptr(slot),
            )
        for step in range(steps):
            slot = _A2A_DONE_FLAG_BASE + step
            kernels.dma_wait_flag(
                self._flag_ptr(rank, slot),
                self._wait_counter_ptr(slot),
            )
        return out

    def _destroy_owned_streams(self) -> None:
        streams = getattr(self, "_owned_streams", None)
        self._copy_stream = None
        self._flag_stream = None
        self._ag_copy_stream = None
        self._ag_flag_stream = None
        if not streams:
            return
        self._owned_streams = []
        for stream in streams:
            with suppress(Exception):
                stream._b12x_release()

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        if getattr(self, "_capture_context_depth", 0) != 0:
            raise RuntimeError("cannot close PCIe DMA channel during capture")
        self._closed = True
        # Drain the main and four auxiliary streams before any rank unmaps a
        # peer allocation.  Every importer must unmap before its owner frees
        # the exported slab.
        torch.cuda.synchronize(self.device)
        self._eager_replays.clear()
        self._scratch_u8_views = ()
        dist.barrier(group=self.group)
        for ptr in self._slab.remote_ptrs:
            with suppress(Exception):
                self._ipc.cudaIpcCloseMemHandle(ptr)
        dist.barrier(group=self.group)
        with suppress(Exception):
            self._ipc.cudaFree(self._slab.local_ptr)
        self._destroy_owned_streams()
        dist.barrier(group=self.group)

    def __enter__(self) -> "PCIeDmaAllReduce":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def __del__(self) -> None:
        # Distributed barriers are unsafe during asymmetric interpreter
        # teardown. Explicit/context-manager close owns coordinated IPC
        # release, while local unclosed raw CUDA stream handles can still be
        # released safely here (skipping while inside an active capture).
        if getattr(self, "_capture_context_depth", 0) != 0:
            return
        self._destroy_owned_streams()


class Hier4x2DmaAllReduce(PCIeDmaAllReduce):
    """TP8 2-socket (4+4) hierarchical CE DMA all-reduce convenience wrapper."""

    def __init__(self, *, schedule: str = "hier4x2", **kwargs) -> None:
        super().__init__(schedule=schedule, **kwargs)


__all__ = [
    "PCIE_DMA_A2A_SUPPORTS_MEMOP",
    "PCIE_DMA_A2A_SUPPORTS_SM_LOCAL_COPY",
    "PCIE_DMA_AG_SUPPORTS_1HOP",
    "PCIE_DMA_AG_SUPPORTS_ASYMMETRIC_SHARDS",
    "PCIE_DMA_AG_SUPPORTS_DATA_DONE_EVENT",
    "PCIE_DMA_AG_SUPPORTS_DIRECT_DST_TARGETS",
    "PCIE_DMA_AG_SUPPORTS_SCRATCH_VIEWS",
    "PCIE_DMA_AG_SUPPORTS_TO_DST",
    "PCIE_DMA_RS_SUPPORTS_1HOP",
    "PCIE_DMA_RS_SUPPORTS_PIECE_SLICE",
    "PCIE_DMA_SUPPORTS_PHASE_LOCK",
    "PCIE_DMA_SUPPORTS_RS_AG_SLOTS",
    "Hier4x2DmaAllReduce",
    "PCIeDmaAllReduce",
    "SUPPORTS_DATA_DONE_EVENT",
    "SUPPORTS_DIRECT_DST_TARGETS",
    "supports_segmented_all_gather",
]
