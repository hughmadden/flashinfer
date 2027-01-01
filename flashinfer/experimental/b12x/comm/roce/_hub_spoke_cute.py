"""CuTe DSL kernels, ABI-16 layout constants, and packet helpers for hub-and-spoke RoCE.

Implements the GPU side of the asymmetric ABI-16 star protocol (see
``KIND_HUB_SPOKE_SCATTER = 10`` and ``KIND_HUB_SPOKE_GATHER = 11``):

* Persistent GPU-side monotonic ``u64`` sequence counters (``scatter_seq``,
  ``gather_seq``) starting at ``1`` drive ``slot = seq & 1`` across CUDA graph
  replays with zero host intervention.
* Every scatter and gather payload begins with a 64-byte ``AfdPacketHeader``
  carrying ``seq``, ``layer_idx``, ``t_live``, ``flags``, ``payload_format``,
  ``hidden_dim``, ``topk``, and 8 reserved ``u32`` words.
* Dynamic ``t_live`` wire slicing copies and posts only the live prefix
  (aligned up to 16 bytes) and writes ``live_nbytes`` into
  ``CTRL16_PEER_NBYTES[slot][peer]``.  When ``t_live == 0``, only the 64-byte
  header is sent (``live_nbytes = 64``).
* Two wire formats are supported: ``"bf16"`` (raw BF16) and ``"fp8"``
  (on-the-fly BF16 -> E4M3 with per-32 UE8M0 power-of-two scales).
* Multi-CTA launches (``copy_blocks > 1``) are 100% deadlock-free even when
  ``copy_blocks`` exceeds resident SMs: a 1-CTA wait kernel handles system-scope
  polling and ``CTRL16_PROXY_ABORT`` checks, followed on the same stream by an
  ``N``-CTA pack/unpack/reduce kernel using an ``atomic_add`` last-block-finishes
  epilogue.  When ``copy_blocks == 1``, wait and data work fuse into a single
  low-latency CTA launch.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass

import torch

# -- ABI-16 control-page and layout constants (matching abi.rs) ----------------

ROCE_ABI_VERSION_16 = 16
HUB_SPOKE_COMPILE_VERSION = 2
ROCE_CTRL_BYTES = 8192
ROCE_FLAG_STRIDE = 128
ROCE_SLOTS = 2
ROCE_MAX_PEERS = 16
ROCE_MAX_RAILS = 2

CTRL15_SEQ = 0x0000          # u64 doorbell sequence
CTRL15_ERROR = 0x0008        # u64 sticky error sequence (low u32 matches u32 readers)
CTRL15_SLOT_NBYTES = 0x0010  # u32[2], stride 4
CTRL15_SLOT_KIND = 0x0018    # u32[2], stride 4
CTRL15_ERROR_PEER = 0x0030   # u32 diagnostic peer rank
CTRL15_ERROR_HCA = 0x0034    # u32 diagnostic rail/HCA index
CTRL15_ERROR_KIND = 0x0038   # u32 diagnostic error kind
CTRL15_PIPE_DONE = 0x0080    # u64 proxy release sequence for send slot reuse
CTRL15_CREDIT = 0x1500       # u64[16], stride 8

CTRL16_PEER_OFFSET = 0x1600  # u64[2][16]: 0x1600 + (slot * 16 + peer) * 8
CTRL16_PEER_NBYTES = 0x1700  # u32[2][16]: 0x1700 + (slot * 16 + peer) * 4
CTRL16_HUB_RANK = 0x1780     # u32
CTRL16_PROXY_ABORT = 0x1788  # u64 sticky abort word written by proxy

KIND_HUB_SPOKE_SCATTER = 10
KIND_HUB_SPOKE_GATHER = 11

ERROR_KIND_TIMEOUT = 0
ERROR_KIND_PROXY_ABORT = 2

PACK_BYTES = 16
SLOT_ALIGNMENT = 4096
DEFAULT_SPIN_LIMIT = 20_000_000

# -- 64-byte packet header -----------------------------------------------------

PACKET_HEADER_BYTES = 64
PACKET_HEADER_STRUCT = struct.Struct("<QIIIIII8I")
assert PACKET_HEADER_STRUCT.size == PACKET_HEADER_BYTES

PAYLOAD_FORMAT_BF16 = 0
PAYLOAD_FORMAT_FP8_E4M3_UE8M0 = 1
FP8_GROUP_SIZE = 32
WIRE_DTYPES = ("bf16", "fp8")
_WIRE_FORMAT_CODES = {
    "bf16": PAYLOAD_FORMAT_BF16,
    "fp8": PAYLOAD_FORMAT_FP8_E4M3_UE8M0,
}

_PREPARED_LAUNCHERS: set[tuple[object, ...]] = set()


def align_up(value: int, alignment: int = PACK_BYTES) -> int:
    """Round non-negative ``value`` up to a multiple of ``alignment``."""
    v = int(value)
    a = int(alignment)
    if v < 0:
        raise ValueError(f"align_up expects non-negative value, got {v}")
    if a <= 0:
        raise ValueError(f"align_up expects positive alignment, got {a}")
    return (v + a - 1) // a * a


def wire_format_code(wire_dtype: str) -> int:
    """Map ``'bf16'`` or ``'fp8'`` to the packet-header format tag."""
    try:
        return _WIRE_FORMAT_CODES[str(wire_dtype)]
    except KeyError:
        raise ValueError(
            f"unsupported hub-and-spoke wire_dtype {wire_dtype!r}; expected one of {WIRE_DTYPES}"
        ) from None


def peer_offset_ctrl_off(slot: int, peer: int) -> int:
    """Byte offset of ``CTRL16_PEER_OFFSET[slot][peer]`` within the control page."""
    if not (0 <= int(slot) < ROCE_SLOTS):
        raise ValueError(f"slot out of range: {slot}")
    if not (0 <= int(peer) < ROCE_MAX_PEERS):
        raise ValueError(f"peer out of range: {peer}")
    return CTRL16_PEER_OFFSET + (int(slot) * ROCE_MAX_PEERS + int(peer)) * 8


def peer_nbytes_ctrl_off(slot: int, peer: int) -> int:
    """Byte offset of ``CTRL16_PEER_NBYTES[slot][peer]`` within the control page."""
    if not (0 <= int(slot) < ROCE_SLOTS):
        raise ValueError(f"slot out of range: {slot}")
    if not (0 <= int(peer) < ROCE_MAX_PEERS):
        raise ValueError(f"peer out of range: {peer}")
    return CTRL16_PEER_NBYTES + (int(slot) * ROCE_MAX_PEERS + int(peer)) * 4


def credit_ctrl_off(rank: int) -> int:
    """Byte offset of ``CTRL15_CREDIT[rank]`` within the control page."""
    if not (0 <= int(rank) < ROCE_MAX_PEERS):
        raise ValueError(f"rank out of range: {rank}")
    return CTRL15_CREDIT + int(rank) * 8


def flag_byte_offset(flag_off: int, src_rank: int, slot: int, n_rail: int, rail: int) -> int:
    """Byte offset of the completion flag for ``(src_rank, slot, rail)``."""
    if not (0 <= int(slot) < ROCE_SLOTS):
        raise ValueError(f"slot out of range: {slot}")
    if not (0 <= int(src_rank) < ROCE_MAX_PEERS):
        raise ValueError(f"src_rank out of range: {src_rank}")
    if not (1 <= int(n_rail) <= ROCE_MAX_RAILS):
        raise ValueError(f"n_rail out of range: {n_rail}")
    if not (0 <= int(rail) < int(n_rail)):
        raise ValueError(f"rail out of range: {rail}")
    return int(flag_off) + ((int(src_rank) * ROCE_SLOTS + int(slot)) * int(n_rail) + int(rail)) * ROCE_FLAG_STRIDE


def send_slot_offset(send_off: int, slot: int, slot_bytes: int) -> int:
    """Byte offset of local ``send_buf[slot]`` (with ``peer_off = 0``)."""
    if not (0 <= int(slot) < ROCE_SLOTS):
        raise ValueError(f"slot out of range: {slot}")
    return int(send_off) + int(slot) * int(slot_bytes)


def recv_slot_offset(recv_off: int, src_rank: int, slot: int, slot_bytes: int) -> int:
    """Byte offset of ``recv_buf[src_rank][slot]``."""
    if not (0 <= int(slot) < ROCE_SLOTS):
        raise ValueError(f"slot out of range: {slot}")
    if not (0 <= int(src_rank) < ROCE_MAX_PEERS):
        raise ValueError(f"src_rank out of range: {src_rank}")
    return int(recv_off) + (int(src_rank) * ROCE_SLOTS + int(slot)) * int(slot_bytes)


@dataclass(frozen=True)
class Abi16Layout:
    """Pinned-region offsets matching ``roce_layout_for_abi(V16U64, W, slot_bytes, 0, 0)``."""

    recv_off: int
    flag_off: int
    send_off: int
    ctrl_off: int
    total_bytes: int
    slot_bytes: int
    flag_stride: int = ROCE_FLAG_STRIDE
    slots: int = ROCE_SLOTS
    max_rails: int = ROCE_MAX_RAILS
    ctrl_bytes: int = ROCE_CTRL_BYTES
    max_chunks: int = 0
    varlen_max_chunks: int = 0
    pipe_bytes: int = 0
    varlen_bytes: int = 0
    credit_off: int = 0
    recv_region_len: int = 0


def compute_abi16_layout(world_size: int, slot_bytes: int) -> Abi16Layout:
    """Compute ABI-16 base-region byte offsets matching ``abi.rs``."""
    world = int(world_size)
    sb = int(slot_bytes)
    if not (2 <= world <= ROCE_MAX_PEERS):
        raise ValueError(f"world_size must be in 2..{ROCE_MAX_PEERS}, got {world}")
    if sb <= 0 or sb % SLOT_ALIGNMENT != 0:
        raise ValueError(f"slot_bytes must be a positive multiple of {SLOT_ALIGNMENT}, got {sb}")
    recv_bytes = world * ROCE_SLOTS * sb
    flag_bytes = world * ROCE_SLOTS * ROCE_MAX_RAILS * ROCE_FLAG_STRIDE
    send_bytes = ROCE_SLOTS * sb
    send_off = recv_bytes + flag_bytes
    ctrl_off = send_off + send_bytes
    total_bytes = ctrl_off + ROCE_CTRL_BYTES
    return Abi16Layout(
        recv_off=0,
        flag_off=recv_bytes,
        send_off=send_off,
        ctrl_off=ctrl_off,
        total_bytes=total_bytes,
        slot_bytes=sb,
        credit_off=ctrl_off + CTRL15_CREDIT,
        recv_region_len=send_off,
    )


@dataclass(frozen=True)
class AfdPacketHeader:
    """64-byte header placed at offset 0 of every hub-and-spoke scatter/gather packet."""

    seq: int
    layer_idx: int
    t_live: int
    flags: int
    payload_format: int
    hidden_dim: int
    topk: int
    reserved: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)

    def pack(self) -> bytes:
        if len(self.reserved) != 8:
            raise ValueError(f"reserved must have 8 u32 entries, got {len(self.reserved)}")
        return PACKET_HEADER_STRUCT.pack(
            int(self.seq),
            int(self.layer_idx),
            int(self.t_live),
            int(self.flags),
            int(self.payload_format),
            int(self.hidden_dim),
            int(self.topk),
            *(int(v) for v in self.reserved),
        )

    @classmethod
    def unpack(cls, buffer: bytes | bytearray | memoryview) -> "AfdPacketHeader":
        if len(buffer) < PACKET_HEADER_BYTES:
            raise ValueError(
                f"packet header requires {PACKET_HEADER_BYTES} bytes, got {len(buffer)}"
            )
        fields = PACKET_HEADER_STRUCT.unpack_from(buffer, 0)
        return cls(
            seq=int(fields[0]),
            layer_idx=int(fields[1]),
            t_live=int(fields[2]),
            flags=int(fields[3]),
            payload_format=int(fields[4]),
            hidden_dim=int(fields[5]),
            topk=int(fields[6]),
            reserved=tuple(int(v) for v in fields[7:15]),
        )


@dataclass(frozen=True)
class PacketLayout:
    """Exact byte offsets and total 16B-aligned wire length for a scatter or gather packet."""

    header_off: int
    hidden_off: int
    hidden_bytes: int
    scales_off: int
    scales_bytes: int
    topk_ids_off: int
    topk_ids_bytes: int
    topk_weights_off: int
    topk_weights_bytes: int
    live_nbytes: int
    payload_format: int
    t_live: int
    hidden_dim: int
    topk: int


def fp8_groups_per_row(hidden_dim: int) -> int:
    """Number of 32-element UE8M0 scale bytes per hidden row."""
    h = int(hidden_dim)
    if h < 0:
        raise ValueError(f"hidden_dim must be non-negative, got {h}")
    return (h + FP8_GROUP_SIZE - 1) // FP8_GROUP_SIZE


def hidden_row_wire_bytes(hidden_dim: int, payload_format: int) -> int:
    """Unpadded wire bytes for one token's hidden row (excluding cross-section alignment)."""
    h = int(hidden_dim)
    if payload_format == PAYLOAD_FORMAT_BF16:
        return h * 2
    if payload_format == PAYLOAD_FORMAT_FP8_E4M3_UE8M0:
        return h + fp8_groups_per_row(h)
    raise ValueError(f"unsupported payload_format {payload_format!r}")


def scatter_packet_layout(
    t_live: int,
    hidden_dim: int,
    topk: int,
    payload_format: int | str = PAYLOAD_FORMAT_BF16,
) -> PacketLayout:
    """Compute exact 16B-aligned section offsets for a hub -> peer scatter packet."""
    fmt = wire_format_code(payload_format) if isinstance(payload_format, str) else int(payload_format)
    if fmt not in (PAYLOAD_FORMAT_BF16, PAYLOAD_FORMAT_FP8_E4M3_UE8M0):
        raise ValueError(f"unsupported payload_format {fmt!r}")
    t = int(t_live)
    h = int(hidden_dim)
    k = int(topk)
    if t < 0 or h < 0 or k < 0:
        raise ValueError(f"negative geometry in scatter_packet_layout: t={t}, h={h}, k={k}")
    if t == 0:
        return PacketLayout(
            header_off=0,
            hidden_off=PACKET_HEADER_BYTES,
            hidden_bytes=0,
            scales_off=PACKET_HEADER_BYTES,
            scales_bytes=0,
            topk_ids_off=PACKET_HEADER_BYTES,
            topk_ids_bytes=0,
            topk_weights_off=PACKET_HEADER_BYTES,
            topk_weights_bytes=0,
            live_nbytes=PACKET_HEADER_BYTES,
            payload_format=fmt,
            t_live=0,
            hidden_dim=h,
            topk=k,
        )
    hidden_off = PACKET_HEADER_BYTES
    if fmt == PAYLOAD_FORMAT_BF16:
        hidden_bytes = t * h * 2
        scales_off = align_up(hidden_off + hidden_bytes, PACK_BYTES)
        scales_bytes = 0
        topk_ids_off = scales_off
    else:
        hidden_bytes = t * h
        scales_off = align_up(hidden_off + hidden_bytes, PACK_BYTES)
        scales_bytes = t * fp8_groups_per_row(h)
        topk_ids_off = align_up(scales_off + scales_bytes, PACK_BYTES)
    topk_ids_bytes = t * k * 4
    topk_weights_off = align_up(topk_ids_off + topk_ids_bytes, PACK_BYTES)
    topk_weights_bytes = t * k * 4
    live_nbytes = align_up(topk_weights_off + topk_weights_bytes, PACK_BYTES)
    return PacketLayout(
        header_off=0,
        hidden_off=hidden_off,
        hidden_bytes=hidden_bytes,
        scales_off=scales_off,
        scales_bytes=scales_bytes,
        topk_ids_off=topk_ids_off,
        topk_ids_bytes=topk_ids_bytes,
        topk_weights_off=topk_weights_off,
        topk_weights_bytes=topk_weights_bytes,
        live_nbytes=live_nbytes,
        payload_format=fmt,
        t_live=t,
        hidden_dim=h,
        topk=k,
    )


def gather_packet_layout(
    t_live: int,
    hidden_dim: int,
    payload_format: int | str = PAYLOAD_FORMAT_BF16,
) -> PacketLayout:
    """Compute exact 16B-aligned section offsets for a peer -> hub gather packet."""
    fmt = wire_format_code(payload_format) if isinstance(payload_format, str) else int(payload_format)
    if fmt not in (PAYLOAD_FORMAT_BF16, PAYLOAD_FORMAT_FP8_E4M3_UE8M0):
        raise ValueError(f"unsupported payload_format {fmt!r}")
    t = int(t_live)
    h = int(hidden_dim)
    if t < 0 or h < 0:
        raise ValueError(f"negative geometry in gather_packet_layout: t={t}, h={h}")
    if t == 0:
        return PacketLayout(
            header_off=0,
            hidden_off=PACKET_HEADER_BYTES,
            hidden_bytes=0,
            scales_off=PACKET_HEADER_BYTES,
            scales_bytes=0,
            topk_ids_off=PACKET_HEADER_BYTES,
            topk_ids_bytes=0,
            topk_weights_off=PACKET_HEADER_BYTES,
            topk_weights_bytes=0,
            live_nbytes=PACKET_HEADER_BYTES,
            payload_format=fmt,
            t_live=0,
            hidden_dim=h,
            topk=0,
        )
    hidden_off = PACKET_HEADER_BYTES
    if fmt == PAYLOAD_FORMAT_BF16:
        hidden_bytes = t * h * 2
        scales_off = align_up(hidden_off + hidden_bytes, PACK_BYTES)
        scales_bytes = 0
        live_nbytes = scales_off
    else:
        hidden_bytes = t * h
        scales_off = align_up(hidden_off + hidden_bytes, PACK_BYTES)
        scales_bytes = t * fp8_groups_per_row(h)
        live_nbytes = align_up(scales_off + scales_bytes, PACK_BYTES)
    return PacketLayout(
        header_off=0,
        hidden_off=hidden_off,
        hidden_bytes=hidden_bytes,
        scales_off=scales_off,
        scales_bytes=scales_bytes,
        topk_ids_off=live_nbytes,
        topk_ids_bytes=0,
        topk_weights_off=live_nbytes,
        topk_weights_bytes=0,
        live_nbytes=live_nbytes,
        payload_format=fmt,
        t_live=t,
        hidden_dim=h,
        topk=0,
    )


def compute_slot_bytes(max_tokens: int, hidden_size: int, topk: int) -> int:
    """Compute page-aligned ``slot_bytes`` fitting both BF16 and FP8 scatter/gather packets."""
    mx = 0
    for fmt in (PAYLOAD_FORMAT_BF16, PAYLOAD_FORMAT_FP8_E4M3_UE8M0):
        mx = max(
            mx,
            scatter_packet_layout(max_tokens, hidden_size, topk, fmt).live_nbytes,
            gather_packet_layout(max_tokens, hidden_size, fmt).live_nbytes,
        )
    return align_up(max(SLOT_ALIGNMENT, mx), SLOT_ALIGNMENT)


# -- Pure-PyTorch CPU reference pack/unpack (matches GPU math exactly) ---------


def _quantize_bf16_to_e4m3_ue8m0(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16 ``[T, H]`` into E4M3 uint8 bytes ``[T, H]`` and UE8M0 scales ``[T, G]``."""
    t, h = hidden.shape
    g = fp8_groups_per_row(h)
    padded_h = g * FP8_GROUP_SIZE
    vals = hidden.detach().to(torch.float32)
    if padded_h != h:
        pad = torch.zeros((t, padded_h - h), dtype=torch.float32, device=vals.device)
        vals = torch.cat((vals, pad), dim=1)
    grouped = vals.view(t, g, FP8_GROUP_SIZE)
    amax = grouped.abs().amax(dim=-1)
    raw = amax / 448.0
    raw_bits = raw.view(torch.int32)
    ceil_exp = ((raw_bits + 0x007FFFFF) >> 23) & 0xFF
    ue8m0 = torch.where(amax <= 0.0, torch.ones_like(ceil_exp), ceil_exp)
    ue8m0 = torch.where(raw_bits >= 0x7F000000, torch.full_like(ue8m0, 254), ue8m0)
    ue8m0 = ue8m0.clamp(1, 254).to(torch.int32)
    inv_scale = ((254 - ue8m0) << 23).view(torch.float32)
    scaled = (grouped * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    fp8_bytes = scaled.to(torch.float8_e4m3fn).view(torch.uint8).view(t, padded_h)[:, :h].contiguous()
    return fp8_bytes, ue8m0.to(torch.uint8).contiguous()


def _dequantize_e4m3_ue8m0_to_f32(fp8_bytes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize E4M3 uint8 bytes ``[T, H]`` and UE8M0 scales ``[T, G]`` to FP32 ``[T, H]``."""
    t, h = fp8_bytes.shape
    g = fp8_groups_per_row(h)
    padded_h = g * FP8_GROUP_SIZE
    vals = fp8_bytes.view(torch.float8_e4m3fn).to(torch.float32)
    if padded_h != h:
        pad = torch.zeros((t, padded_h - h), dtype=torch.float32, device=vals.device)
        vals = torch.cat((vals, pad), dim=1)
    s_i32 = scales.to(torch.int32)
    scale_bits = torch.where(s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23)
    scale_f32 = scale_bits.view(torch.float32)
    return (vals.view(t, g, FP8_GROUP_SIZE) * scale_f32.unsqueeze(-1)).view(t, padded_h)[:, :h].contiguous()


def pack_scatter_packet(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    seq: int,
    layer_idx: int = 0,
    t_live: int | None = None,
    flags: int = 0,
    wire_dtype: str = "bf16",
) -> bytes:
    """CPU reference encoder for a scatter packet matching ``hub_scatter_kernel``."""
    fmt = wire_format_code(wire_dtype)
    if hidden.dim() != 2 or hidden.dtype != torch.bfloat16:
        raise ValueError("hidden must be a 2D bfloat16 tensor")
    t_cap, hidden_dim = int(hidden.shape[0]), int(hidden.shape[1])
    topk = int(topk_ids.shape[1])
    live = t_cap if t_live is None else max(0, min(int(t_live), t_cap))
    layout = scatter_packet_layout(live, hidden_dim, topk, fmt)
    buf = bytearray(layout.live_nbytes)
    hdr = AfdPacketHeader(
        seq=seq,
        layer_idx=layer_idx,
        t_live=live,
        flags=flags,
        payload_format=fmt,
        hidden_dim=hidden_dim,
        topk=topk,
    )
    buf[:PACKET_HEADER_BYTES] = hdr.pack()
    if live > 0:
        h_live = hidden[:live].detach().cpu().contiguous()
        ids_live = topk_ids[:live].detach().cpu().to(torch.int32).contiguous()
        w_live = topk_weights[:live].detach().cpu().to(torch.float32).contiguous()
        if fmt == PAYLOAD_FORMAT_BF16:
            h_raw = h_live.view(torch.uint8).numpy().tobytes()
            buf[layout.hidden_off : layout.hidden_off + len(h_raw)] = h_raw
        else:
            q_bytes, q_scales = _quantize_bf16_to_e4m3_ue8m0(h_live)
            q_raw = q_bytes.numpy().tobytes()
            s_raw = q_scales.numpy().tobytes()
            buf[layout.hidden_off : layout.hidden_off + len(q_raw)] = q_raw
            buf[layout.scales_off : layout.scales_off + len(s_raw)] = s_raw
        id_raw = ids_live.view(torch.uint8).numpy().tobytes()
        w_raw = w_live.view(torch.uint8).numpy().tobytes()
        buf[layout.topk_ids_off : layout.topk_ids_off + len(id_raw)] = id_raw
        buf[layout.topk_weights_off : layout.topk_weights_off + len(w_raw)] = w_raw
    return bytes(buf)


def unpack_scatter_packet(
    packet: bytes | bytearray | memoryview,
) -> tuple[AfdPacketHeader, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference decoder for a scatter packet matching ``peer_recv_kernel``."""
    hdr = AfdPacketHeader.unpack(packet)
    layout = scatter_packet_layout(hdr.t_live, hdr.hidden_dim, hdr.topk, hdr.payload_format)
    if len(packet) < layout.live_nbytes:
        raise ValueError(
            f"scatter packet truncated: got {len(packet)} bytes, need {layout.live_nbytes}"
        )
    if hdr.t_live == 0:
        return (
            hdr,
            torch.empty((0, hdr.hidden_dim), dtype=torch.bfloat16),
            torch.empty((0, hdr.topk), dtype=torch.int32),
            torch.empty((0, hdr.topk), dtype=torch.float32),
        )
    raw = memoryview(packet)
    if hdr.payload_format == PAYLOAD_FORMAT_BF16:
        hidden = (
            torch.frombuffer(
                bytearray(raw[layout.hidden_off : layout.hidden_off + layout.hidden_bytes]),
                dtype=torch.bfloat16,
            )
            .reshape(hdr.t_live, hdr.hidden_dim)
            .clone()
        )
    else:
        q_bytes = torch.frombuffer(
            bytearray(raw[layout.hidden_off : layout.hidden_off + layout.hidden_bytes]),
            dtype=torch.uint8,
        ).reshape(hdr.t_live, hdr.hidden_dim)
        q_scales = torch.frombuffer(
            bytearray(raw[layout.scales_off : layout.scales_off + layout.scales_bytes]),
            dtype=torch.uint8,
        ).reshape(hdr.t_live, fp8_groups_per_row(hdr.hidden_dim))
        hidden = _dequantize_e4m3_ue8m0_to_f32(q_bytes, q_scales).to(torch.bfloat16)
    topk_ids = (
        torch.frombuffer(
            bytearray(raw[layout.topk_ids_off : layout.topk_ids_off + layout.topk_ids_bytes]),
            dtype=torch.int32,
        )
        .reshape(hdr.t_live, hdr.topk)
        .clone()
    )
    topk_weights = (
        torch.frombuffer(
            bytearray(
                raw[layout.topk_weights_off : layout.topk_weights_off + layout.topk_weights_bytes]
            ),
            dtype=torch.float32,
        )
        .reshape(hdr.t_live, hdr.topk)
        .clone()
    )
    return hdr, hidden, topk_ids, topk_weights


def pack_gather_packet(
    partial_out: torch.Tensor,
    *,
    seq: int,
    layer_idx: int = 0,
    t_live: int | None = None,
    flags: int = 0,
    wire_dtype: str = "bf16",
) -> bytes:
    """CPU reference encoder for a gather packet matching ``peer_gather_send_kernel``."""
    fmt = wire_format_code(wire_dtype)
    if partial_out.dim() != 2 or partial_out.dtype != torch.bfloat16:
        raise ValueError("partial_out must be a 2D bfloat16 tensor")
    t_cap, hidden_dim = int(partial_out.shape[0]), int(partial_out.shape[1])
    live = t_cap if t_live is None else max(0, min(int(t_live), t_cap))
    layout = gather_packet_layout(live, hidden_dim, fmt)
    buf = bytearray(layout.live_nbytes)
    hdr = AfdPacketHeader(
        seq=seq,
        layer_idx=layer_idx,
        t_live=live,
        flags=flags,
        payload_format=fmt,
        hidden_dim=hidden_dim,
        topk=0,
    )
    buf[:PACKET_HEADER_BYTES] = hdr.pack()
    if live > 0:
        p_live = partial_out[:live].detach().cpu().contiguous()
        if fmt == PAYLOAD_FORMAT_BF16:
            p_raw = p_live.view(torch.uint8).numpy().tobytes()
            buf[layout.hidden_off : layout.hidden_off + len(p_raw)] = p_raw
        else:
            q_bytes, q_scales = _quantize_bf16_to_e4m3_ue8m0(p_live)
            q_raw = q_bytes.numpy().tobytes()
            s_raw = q_scales.numpy().tobytes()
            buf[layout.hidden_off : layout.hidden_off + len(q_raw)] = q_raw
            buf[layout.scales_off : layout.scales_off + len(s_raw)] = s_raw
    return bytes(buf)


def unpack_gather_packet(packet: bytes | bytearray | memoryview) -> tuple[AfdPacketHeader, torch.Tensor]:
    """CPU reference decoder for a gather packet (returns FP32 tensor for reduction)."""
    hdr = AfdPacketHeader.unpack(packet)
    layout = gather_packet_layout(hdr.t_live, hdr.hidden_dim, hdr.payload_format)
    if len(packet) < layout.live_nbytes:
        raise ValueError(
            f"gather packet truncated: got {len(packet)} bytes, need {layout.live_nbytes}"
        )
    if hdr.t_live == 0:
        return hdr, torch.empty((0, hdr.hidden_dim), dtype=torch.float32)
    raw = memoryview(packet)
    if hdr.payload_format == PAYLOAD_FORMAT_BF16:
        t_bf16 = torch.frombuffer(
            bytearray(raw[layout.hidden_off : layout.hidden_off + layout.hidden_bytes]),
            dtype=torch.bfloat16,
        ).reshape(hdr.t_live, hdr.hidden_dim)
        return hdr, t_bf16.to(torch.float32)
    q_bytes = torch.frombuffer(
        bytearray(raw[layout.hidden_off : layout.hidden_off + layout.hidden_bytes]),
        dtype=torch.uint8,
    ).reshape(hdr.t_live, hdr.hidden_dim)
    q_scales = torch.frombuffer(
        bytearray(raw[layout.scales_off : layout.scales_off + layout.scales_bytes]),
        dtype=torch.uint8,
    ).reshape(hdr.t_live, fp8_groups_per_row(hdr.hidden_dim))
    return hdr, _dequantize_e4m3_ue8m0_to_f32(q_bytes, q_scales)


# -- CuTe DSL kernels (lazily imported when CUDA/CuTe compilation runs) --------


def _require_cute():
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32, Uint64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    from b12x._lib.compiler import KernelCompileSpec
    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.compile_plan import attach_programs
    from b12x._lib.program_cache import program_cache
    from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
    from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms

    from ._cute_intrinsics import (
        _asm,
        atomic_add_relaxed_gpu_u32,
        f32_as_u32,
        fence_sc_gpu,
        fence_sc_sys,
        ld_global_v4_u32,
        ld_relaxed_gpu_u32,
        ld_relaxed_gpu_u64,
        ld_relaxed_sys_u32,
        ld_relaxed_sys_u64,
        ld_relaxed_sys_v4_u32,
        pack_f32x2_to_bf16x2,
        st_global_v4_u32,
        st_release_gpu_u64,
        st_relaxed_sys_u32,
        st_relaxed_sys_u64,
        u32_as_f32,
        unpack_bf16x2,
    )

    ns = {
        "cuda": cuda,
        "cutlass": cutlass,
        "cute": cute,
        "Float32": Float32,
        "Int32": Int32,
        "Int64": Int64,
        "Uint32": Uint32,
        "Uint64": Uint64,
        "llvm": llvm,
        "T": T,
        "dsl_user_op": dsl_user_op,
        "KernelCompileSpec": KernelCompileSpec,
        "b12x_compile": b12x_compile,
        "attach_programs": attach_programs,
        "program_cache": program_cache,
        "raise_if_kernel_resolution_frozen": raise_if_kernel_resolution_frozen,
        "current_cuda_stream": current_cuda_stream,
        "require_min_compute_sms": require_min_compute_sms,
        "_asm": _asm,
        "atomic_add_relaxed_gpu_u32": atomic_add_relaxed_gpu_u32,
        "f32_as_u32": f32_as_u32,
        "fence_sc_gpu": fence_sc_gpu,
        "fence_sc_sys": fence_sc_sys,
        "ld_global_v4_u32": ld_global_v4_u32,
        "ld_relaxed_gpu_u32": ld_relaxed_gpu_u32,
        "ld_relaxed_gpu_u64": ld_relaxed_gpu_u64,
        "ld_relaxed_sys_u32": ld_relaxed_sys_u32,
        "ld_relaxed_sys_u64": ld_relaxed_sys_u64,
        "ld_relaxed_sys_v4_u32": ld_relaxed_sys_v4_u32,
        "pack_f32x2_to_bf16x2": pack_f32x2_to_bf16x2,
        "st_global_v4_u32": st_global_v4_u32,
        "st_release_gpu_u64": st_release_gpu_u64,
        "st_relaxed_sys_u32": st_relaxed_sys_u32,
        "st_relaxed_sys_u64": st_relaxed_sys_u64,
        "u32_as_f32": u32_as_f32,
        "unpack_bf16x2": unpack_bf16x2,
    }
    # Bind CuTe/CUTLASS annotation symbols at module scope so
    # ``inspect.signature(..., eval_str=True)`` resolves postponed annotations.
    globals().update(
        cuda=cuda,
        cutlass=cutlass,
        cute=cute,
        Float32=Float32,
        Int32=Int32,
        Int64=Int64,
        Uint32=Uint32,
        Uint64=Uint64,
    )
    return ns


def _build_cute_launch_classes():
    c = _require_cute()
    cuda = c["cuda"]
    cutlass = c["cutlass"]
    cute = c["cute"]
    Float32 = c["Float32"]
    Int32 = c["Int32"]
    Int64 = c["Int64"]
    Uint32 = c["Uint32"]
    Uint64 = c["Uint64"]
    llvm = c["llvm"]
    T = c["T"]
    dsl_user_op = c["dsl_user_op"]
    _asm = c["_asm"]
    atomic_add_relaxed_gpu_u32 = c["atomic_add_relaxed_gpu_u32"]
    f32_as_u32 = c["f32_as_u32"]
    fence_sc_gpu = c["fence_sc_gpu"]
    fence_sc_sys = c["fence_sc_sys"]
    ld_global_v4_u32 = c["ld_global_v4_u32"]
    ld_relaxed_gpu_u32 = c["ld_relaxed_gpu_u32"]
    ld_relaxed_gpu_u64 = c["ld_relaxed_gpu_u64"]
    ld_relaxed_sys_u32 = c["ld_relaxed_sys_u32"]
    ld_relaxed_sys_u64 = c["ld_relaxed_sys_u64"]
    ld_relaxed_sys_v4_u32 = c["ld_relaxed_sys_v4_u32"]
    pack_f32x2_to_bf16x2 = c["pack_f32x2_to_bf16x2"]
    st_global_v4_u32 = c["st_global_v4_u32"]
    st_release_gpu_u64 = c["st_release_gpu_u64"]
    st_relaxed_sys_u32 = c["st_relaxed_sys_u32"]
    st_relaxed_sys_u64 = c["st_relaxed_sys_u64"]
    u32_as_f32 = c["u32_as_f32"]
    unpack_bf16x2 = c["unpack_bf16x2"]

    @dsl_user_op
    def ld_acquire_sys_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
        return Uint64(
            _asm(
                T.i64(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.acquire.sys.global.u64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_release_sys_u64(addr: Int64, value: Uint64, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(value).ir_value(loc=loc, ip=ip)],
            "st.release.sys.global.u64 [$0], $1;",
            "l,l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_global_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_u64(addr: Int64, value: Uint64, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(value).ir_value(loc=loc, ip=ip)],
            "st.global.u64 [$0], $1;",
            "l,l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_relaxed_sys_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.relaxed.sys.global.u8 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_global_u8(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            "st.global.u8 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def shfl_bfly_f32(val: Float32, offset: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [
                    Float32(val).ir_value(loc=loc, ip=ip),
                    Int32(offset).ir_value(loc=loc, ip=ip),
                ],
                "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=f,f,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(val).ir_value(loc=loc, ip=ip),
                    Int32(src_lane).ir_value(loc=loc, ip=ip),
                ],
                "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                "=r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_release_gpu_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            "st.release.gpu.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def f32_abs(value: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(value).ir_value(loc=loc, ip=ip)],
                "abs.f32 $0, $1;",
                "=f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def f32_max(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                "max.f32 $0, $1, $2;",
                "=f,f,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def spin_eq_or_abort_sys_u64(
        flag_addr: Int64,
        expected: Uint64,
        abort_addr: Int64,
        limit: Uint32,
        backoff_ns: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        """Spin until ``*flag_addr == expected``; returns 0=ok, 1=timeout, 2=abort."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Int64(flag_addr).ir_value(loc=loc, ip=ip),
                    Uint64(expected).ir_value(loc=loc, ip=ip),
                    Int64(abort_addr).ir_value(loc=loc, ip=ip),
                    Uint32(limit).ir_value(loc=loc, ip=ip),
                    Uint32(backoff_ns).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .pred pending, aborted, expired, do_sleep;
                    .reg .b64 seen, ab;
                    .reg .b32 polls;
                    mov.u32 polls, 0;
                    mov.u32 $0, 0;
                    setp.ne.u32 do_sleep, $5, 0;
                hs_flag_loop:
                    ld.acquire.sys.global.u64 ab, [$3];
                    setp.ne.u64 aborted, ab, 0;
                    @aborted bra hs_flag_abort;
                    ld.acquire.sys.global.u64 seen, [$1];
                    setp.eq.u64 pending, seen, $2;
                    @pending bra hs_flag_ok;
                    add.u32 polls, polls, 1;
                    setp.ge.u32 expired, polls, $4;
                    @expired bra hs_flag_timeout;
                    @do_sleep nanosleep.u32 $5;
                    bra hs_flag_loop;
                hs_flag_abort:
                    mov.u32 $0, 2;
                    bra hs_flag_ok;
                hs_flag_timeout:
                    mov.u32 $0, 1;
                hs_flag_ok:
                }
                """,
                "=&r,l,l,l,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def spin_ge_or_abort_sys_u64(
        addr: Int64,
        needed: Uint64,
        abort_addr: Int64,
        limit: Uint32,
        backoff_ns: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        """Spin until signed ``(*addr - needed) >= 0``; returns 0=ok, 1=timeout, 2=abort."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Uint64(needed).ir_value(loc=loc, ip=ip),
                    Int64(abort_addr).ir_value(loc=loc, ip=ip),
                    Uint32(limit).ir_value(loc=loc, ip=ip),
                    Uint32(backoff_ns).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .pred ready, aborted, expired, do_sleep;
                    .reg .b64 seen, diff, ab;
                    .reg .b32 polls;
                    mov.u32 polls, 0;
                    mov.u32 $0, 0;
                    setp.ne.u32 do_sleep, $5, 0;
                hs_ge_loop:
                    ld.acquire.sys.global.u64 ab, [$3];
                    setp.ne.u64 aborted, ab, 0;
                    @aborted bra hs_ge_abort;
                    ld.acquire.sys.global.u64 seen, [$1];
                    sub.u64 diff, seen, $2;
                    setp.ge.s64 ready, diff, 0;
                    @ready bra hs_ge_ok;
                    add.u32 polls, polls, 1;
                    setp.ge.u32 expired, polls, $4;
                    @expired bra hs_ge_timeout;
                    @do_sleep nanosleep.u32 $5;
                    bra hs_ge_loop;
                hs_ge_abort:
                    mov.u32 $0, 2;
                    bra hs_ge_ok;
                hs_ge_timeout:
                    mov.u32 $0, 1;
                hs_ge_ok:
                }
                """,
                "=&r,l,l,l,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def scale_bf16x2_to_e4m3x2(
        packed_bf16x2: Uint32, inv_scale: Float32, *, loc=None, ip=None
    ) -> Uint32:
        """Convert packed BF16 pair to two saturated E4M3 bytes in low 16 bits."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(packed_bf16x2).ir_value(loc=loc, ip=ip),
                    Float32(inv_scale).ir_value(loc=loc, ip=ip),
                ],
                """
                {
                    .reg .b16 b0, b1, e;
                    .reg .f32 f0, f1;
                    mov.b32 {b0, b1}, $1;
                    cvt.f32.bf16 f0, b0;
                    cvt.f32.bf16 f1, b1;
                    mul.rn.f32 f0, f0, $2;
                    mul.rn.f32 f1, f1, $2;
                    min.f32 f0, f0, 0f43e00000;
                    max.f32 f0, f0, 0fc3e00000;
                    min.f32 f1, f1, 0f43e00000;
                    max.f32 f1, f1, 0fc3e00000;
                    cvt.rn.satfinite.e4m3x2.f32 e, f1, f0;
                    cvt.u32.u16 $0, e;
                }
                """,
                "=r,r,f",
                side_effects=False,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def unpack_e4m3x4_to_f32x4(packed_e4m3x4: Uint32, *, loc=None, ip=None):
        """Exact E4M3x4 -> 4x FP32 via ``cvt.rn.f16x2.e4m3x2`` + ``cvt.f32.f16``."""
        result = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            [Uint32(packed_e4m3x4).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 e01, e23, h0, h1, h2, h3;
                .reg .b32 p01, p23;
                mov.b32 {e01, e23}, $4;
                cvt.rn.f16x2.e4m3x2 p01, e01;
                cvt.rn.f16x2.e4m3x2 p23, e23;
                mov.b32 {h0, h1}, p01;
                mov.b32 {h2, h3}, p23;
                cvt.f32.f16 $0, h0;
                cvt.f32.f16 $1, h1;
                cvt.f32.f16 $2, h2;
                cvt.f32.f16 $3, h3;
            }
            """,
            "=f,=f,=f,=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
        return tuple(
            Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
            for i in range(4)
        )

    @cute.jit
    def _align16(x: Int64) -> Int64:
        return ((x + Int64(15)) // Int64(16)) * Int64(16)

    @cute.jit
    def _read_t_live(num_valid_addr: Int64, static_t: Int32, max_tokens: Int32) -> Int32:
        t_val = static_t
        if num_valid_addr != Int64(0):
            t_val = Int32(ld_global_u32(num_valid_addr))
        if t_val < Int32(0):
            t_val = Int32(0)
        if t_val > max_tokens:
            t_val = max_tokens
        return t_val

    @cute.jit
    def _record_error(
        ctrl_base: Int64,
        poison_addr: Int64,
        seq: Uint64,
        peer: Uint32,
        rail: Uint32,
        kind: Uint32,
    ) -> None:
        st_relaxed_sys_u32(ctrl_base + Int64(CTRL15_ERROR_PEER), peer)
        st_relaxed_sys_u32(ctrl_base + Int64(CTRL15_ERROR_HCA), rail)
        st_relaxed_sys_u32(ctrl_base + Int64(CTRL15_ERROR_KIND), kind)
        fence_sc_sys()
        st_relaxed_sys_u64(ctrl_base + Int64(CTRL15_ERROR), seq)
        st_release_gpu_u64(poison_addr, seq)

    @cute.jit
    def _write_header(
        base_addr: Int64,
        seq: Uint64,
        layer_idx: Uint32,
        t_live: Int32,
        flags: Uint32,
        payload_format: Uint32,
        hidden_dim: Uint32,
        topk: Uint32,
    ) -> None:
        st_global_u64(base_addr + Int64(0), seq)
        st_global_u32(base_addr + Int64(8), layer_idx)
        st_global_u32(base_addr + Int64(12), Uint32(t_live))
        st_global_u32(base_addr + Int64(16), flags)
        st_global_u32(base_addr + Int64(20), payload_format)
        st_global_u32(base_addr + Int64(24), hidden_dim)
        st_global_u32(base_addr + Int64(28), topk)
        for i in cutlass.range_constexpr(8):
            st_global_u32(base_addr + Int64(32 + i * 4), Uint32(0))

    @cute.jit
    def _ue8m0_from_amax(amax: Float32):
        byte_u32 = Uint32(1)
        if amax > Float32(0.0):
            raw_bits = f32_as_u32(amax * Float32(1.0 / 448.0))
            if raw_bits >= Uint32(0x7F000000):
                byte_u32 = Uint32(254)
            else:
                exp = ((raw_bits + Uint32(0x007FFFFF)) >> Uint32(23)) & Uint32(0xFF)
                if exp < Uint32(1):
                    exp = Uint32(1)
                if exp > Uint32(254):
                    exp = Uint32(254)
                byte_u32 = exp
        inv_scale = u32_as_f32((Uint32(254) - byte_u32) << Uint32(23))
        return byte_u32, inv_scale

    @cute.jit
    def _ue8m0_to_scale(byte_u32: Uint32) -> Float32:
        bits = Uint32(0x00400000)
        if byte_u32 != Uint32(0):
            bits = byte_u32 << Uint32(23)
        return u32_as_f32(bits)

    @cute.jit
    def _pack_fp8_groups(
        src_base: Int64,
        dst_data_base: Int64,
        dst_scale_base: Int64,
        t_live: Int32,
        hidden_dim: Int32,
        index: Int32,
        stride: Int32,
    ) -> None:
        # 2 threads per 32-element group (16 groups per warp, 16 elements/thread).
        # Loop is warp-uniform so shfl.sync with 0xffffffff always has all 32 lanes active.
        n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
        total_groups = t_live * n_groups
        warp_lane = index & Int32(31)
        grp_in_warp = warp_lane >> Int32(1)
        sub = warp_lane & Int32(1)
        shfl_base = (warp_lane & Int32(3)) * Int32(8)
        warp_idx = index >> Int32(5)
        warp_stride = stride >> Int32(5)
        warp_base_g = warp_idx * Int32(16)
        while warp_base_g < total_groups:
            gidx = warp_base_g + grp_in_warp
            elem_off = Int64(gidx) * Int64(FP8_GROUP_SIZE) + Int64(sub) * Int64(16)
            pa0 = Uint32(0)
            pa1 = Uint32(0)
            pa2 = Uint32(0)
            pa3 = Uint32(0)
            pb0 = Uint32(0)
            pb1 = Uint32(0)
            pb2 = Uint32(0)
            pb3 = Uint32(0)
            amax = Float32(0.0)
            if gidx < total_groups:
                pa = ld_global_v4_u32(src_base + elem_off * Int64(2))
                pb = ld_global_v4_u32(src_base + elem_off * Int64(2) + Int64(16))
                pa0 = pa[0]
                pa1 = pa[1]
                pa2 = pa[2]
                pa3 = pa[3]
                pb0 = pb[0]
                pb1 = pb[1]
                pb2 = pb[2]
                pb3 = pb[3]
                l0, h0 = unpack_bf16x2(pa0)
                amax = f32_max(amax, f32_max(f32_abs(l0), f32_abs(h0)))
                l1, h1 = unpack_bf16x2(pa1)
                amax = f32_max(amax, f32_max(f32_abs(l1), f32_abs(h1)))
                l2, h2 = unpack_bf16x2(pa2)
                amax = f32_max(amax, f32_max(f32_abs(l2), f32_abs(h2)))
                l3, h3 = unpack_bf16x2(pa3)
                amax = f32_max(amax, f32_max(f32_abs(l3), f32_abs(h3)))
                l4, h4 = unpack_bf16x2(pb0)
                amax = f32_max(amax, f32_max(f32_abs(l4), f32_abs(h4)))
                l5, h5 = unpack_bf16x2(pb1)
                amax = f32_max(amax, f32_max(f32_abs(l5), f32_abs(h5)))
                l6, h6 = unpack_bf16x2(pb2)
                amax = f32_max(amax, f32_max(f32_abs(l6), f32_abs(h6)))
                l7, h7 = unpack_bf16x2(pb3)
                amax = f32_max(amax, f32_max(f32_abs(l7), f32_abs(h7)))
            amax = f32_max(amax, shfl_bfly_f32(amax, Int32(1)))
            scale_byte, inv_scale = _ue8m0_from_amax(amax)
            if gidx < total_groups:
                out0 = Uint32(scale_bf16x2_to_e4m3x2(pa0, inv_scale)) | (
                    Uint32(scale_bf16x2_to_e4m3x2(pa1, inv_scale)) << Uint32(16)
                )
                out1 = Uint32(scale_bf16x2_to_e4m3x2(pa2, inv_scale)) | (
                    Uint32(scale_bf16x2_to_e4m3x2(pa3, inv_scale)) << Uint32(16)
                )
                out2 = Uint32(scale_bf16x2_to_e4m3x2(pb0, inv_scale)) | (
                    Uint32(scale_bf16x2_to_e4m3x2(pb1, inv_scale)) << Uint32(16)
                )
                out3 = Uint32(scale_bf16x2_to_e4m3x2(pb2, inv_scale)) | (
                    Uint32(scale_bf16x2_to_e4m3x2(pb3, inv_scale)) << Uint32(16)
                )
                st_global_v4_u32(dst_data_base + elem_off, out0, out1, out2, out3)
            sb0 = shfl_idx_u32(scale_byte, shfl_base + Int32(0))
            sb1 = shfl_idx_u32(scale_byte, shfl_base + Int32(2))
            sb2 = shfl_idx_u32(scale_byte, shfl_base + Int32(4))
            sb3 = shfl_idx_u32(scale_byte, shfl_base + Int32(6))
            if warp_base_g + Int32(16) <= total_groups:
                if warp_lane < Int32(4):
                    packed_s = (
                        (sb0 & Uint32(0xFF))
                        | ((sb1 & Uint32(0xFF)) << Uint32(8))
                        | ((sb2 & Uint32(0xFF)) << Uint32(16))
                        | ((sb3 & Uint32(0xFF)) << Uint32(24))
                    )
                    st_global_u32(
                        dst_scale_base + Int64(warp_base_g) + Int64(warp_lane) * Int64(4),
                        packed_s,
                    )
            else:
                if sub == Int32(0):
                    if gidx < total_groups:
                        st_global_u8(dst_scale_base + Int64(gidx), scale_byte)
            warp_base_g += warp_stride * Int32(16)

    @cute.jit
    def _unpack_fp8_groups_to_bf16(
        src_data_base: Int64,
        src_scale_base: Int64,
        dst_base: Int64,
        t_live: Int32,
        hidden_dim: Int32,
        index: Int32,
        stride: Int32,
    ) -> None:
        # 2 threads per 32-element group (16 groups per warp, 16 elements/thread).
        # Issue scale load and v4.u32 data load before any shfl.sync to hide PCIe latency.
        n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
        total_groups = t_live * n_groups
        warp_lane = index & Int32(31)
        grp_in_warp = warp_lane >> Int32(1)
        sub = warp_lane & Int32(1)
        grp_leader = warp_lane & Int32(30)
        scale_src_lane = grp_in_warp >> Int32(2)
        scale_shift = Uint32((grp_in_warp & Int32(3)) * Int32(8))
        warp_idx = index >> Int32(5)
        warp_stride = stride >> Int32(5)
        warp_base_g = warp_idx * Int32(16)
        while warp_base_g < total_groups:
            gidx = warp_base_g + grp_in_warp
            elem_off = Int64(gidx) * Int64(FP8_GROUP_SIZE) + Int64(sub) * Int64(16)
            if warp_base_g + Int32(16) <= total_groups:
                s_word = Uint32(0)
                if warp_lane < Int32(4):
                    s_word = ld_relaxed_sys_u32(
                        src_scale_base + Int64(warp_base_g) + Int64(warp_lane) * Int64(4)
                    )
                q = ld_relaxed_sys_v4_u32(src_data_base + elem_off)
                packed_s = shfl_idx_u32(s_word, scale_src_lane)
                s_byte = (packed_s >> scale_shift) & Uint32(0xFF)
                scale = _ue8m0_to_scale(s_byte)
                f0, f1, f2, f3 = unpack_e4m3x4_to_f32x4(q[0])
                f4, f5, f6, f7 = unpack_e4m3x4_to_f32x4(q[1])
                b0 = pack_f32x2_to_bf16x2(f0 * scale, f1 * scale)
                b1 = pack_f32x2_to_bf16x2(f2 * scale, f3 * scale)
                b2 = pack_f32x2_to_bf16x2(f4 * scale, f5 * scale)
                b3 = pack_f32x2_to_bf16x2(f6 * scale, f7 * scale)
                st_global_v4_u32(dst_base + elem_off * Int64(2), b0, b1, b2, b3)
                f8, f9, f10, f11 = unpack_e4m3x4_to_f32x4(q[2])
                f12, f13, f14, f15 = unpack_e4m3x4_to_f32x4(q[3])
                b4 = pack_f32x2_to_bf16x2(f8 * scale, f9 * scale)
                b5 = pack_f32x2_to_bf16x2(f10 * scale, f11 * scale)
                b6 = pack_f32x2_to_bf16x2(f12 * scale, f13 * scale)
                b7 = pack_f32x2_to_bf16x2(f14 * scale, f15 * scale)
                st_global_v4_u32(dst_base + elem_off * Int64(2) + Int64(16), b4, b5, b6, b7)
            else:
                tail_s = Uint32(0)
                q0 = Uint32(0)
                q1 = Uint32(0)
                q2 = Uint32(0)
                q3 = Uint32(0)
                if sub == Int32(0):
                    if gidx < total_groups:
                        tail_s = ld_relaxed_sys_u8(src_scale_base + Int64(gidx))
                if gidx < total_groups:
                    q = ld_relaxed_sys_v4_u32(src_data_base + elem_off)
                    q0 = q[0]
                    q1 = q[1]
                    q2 = q[2]
                    q3 = q[3]
                s_byte = shfl_idx_u32(tail_s, grp_leader)
                scale = _ue8m0_to_scale(s_byte)
                if gidx < total_groups:
                    f0, f1, f2, f3 = unpack_e4m3x4_to_f32x4(q0)
                    f4, f5, f6, f7 = unpack_e4m3x4_to_f32x4(q1)
                    b0 = pack_f32x2_to_bf16x2(f0 * scale, f1 * scale)
                    b1 = pack_f32x2_to_bf16x2(f2 * scale, f3 * scale)
                    b2 = pack_f32x2_to_bf16x2(f4 * scale, f5 * scale)
                    b3 = pack_f32x2_to_bf16x2(f6 * scale, f7 * scale)
                    st_global_v4_u32(dst_base + elem_off * Int64(2), b0, b1, b2, b3)
                    f8, f9, f10, f11 = unpack_e4m3x4_to_f32x4(q2)
                    f12, f13, f14, f15 = unpack_e4m3x4_to_f32x4(q3)
                    b4 = pack_f32x2_to_bf16x2(f8 * scale, f9 * scale)
                    b5 = pack_f32x2_to_bf16x2(f10 * scale, f11 * scale)
                    b6 = pack_f32x2_to_bf16x2(f12 * scale, f13 * scale)
                    b7 = pack_f32x2_to_bf16x2(f14 * scale, f15 * scale)
                    st_global_v4_u32(dst_base + elem_off * Int64(2) + Int64(16), b4, b5, b6, b7)
            warp_base_g += warp_stride * Int32(16)

    class _SendWaitLaunch:
        """1-CTA wait guarding local ``send_buf[slot]`` reuse via ``CTRL15_PIPE_DONE``."""

        def __init__(self, rank: int) -> None:
            self._rank = int(rank)

        @cute.jit
        def __call__(
            self,
            ctrl_base: Int64,
            seq_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                ctrl_base, seq_ptr, failed_ptr, poison_ptr, spin_limit, poll_backoff_ns
            ).launch(grid=(1, 1, 1), block=[32, 1, 1], cluster=(1, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            ctrl_base: Int64,
            seq_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            if Int32(tidx) == Int32(0):
                poisoned = ld_relaxed_gpu_u64(poison_ptr)
                if poisoned != Uint64(0):
                    st_release_gpu_u64(failed_ptr, Uint64(1))
                else:
                    seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
                    abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                    if ld_acquire_sys_u64(abort_addr) != Uint64(0):
                        _record_error(
                            ctrl_base,
                            poison_ptr,
                            seq,
                            Uint32(self._rank),
                            Uint32(0),
                            Uint32(ERROR_KIND_PROXY_ABORT),
                        )
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif seq > Uint64(ROCE_SLOTS):
                        status = spin_ge_or_abort_sys_u64(
                            ctrl_base + Int64(CTRL15_PIPE_DONE),
                            seq - Uint64(ROCE_SLOTS),
                            abort_addr,
                            spin_limit,
                            poll_backoff_ns,
                        )
                        if status != Uint32(0):
                            err_kind = Uint32(ERROR_KIND_TIMEOUT)
                            if status == Uint32(2):
                                err_kind = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(
                                ctrl_base,
                                poison_ptr,
                                seq,
                                Uint32(self._rank),
                                Uint32(0),
                                err_kind,
                            )
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                    else:
                        st_release_gpu_u64(failed_ptr, Uint64(0))

    class _HubScatterLaunch:
        """Pack scatter packet into ``send_buf[slot]`` and ring ``CTRL15_SEQ``."""

        def __init__(
            self,
            world_size: int,
            threads: int,
            wire_dtype: str,
            inline_wait: bool,
        ) -> None:
            self._world_size = int(world_size)
            self._threads = int(threads)
            self._wire_dtype = str(wire_dtype)
            self._fmt = wire_format_code(wire_dtype)
            self._inline_wait = bool(inline_wait)

        @cute.jit
        def __call__(
            self,
            hidden_addr: Int64,
            topk_ids_addr: Int64,
            topk_weights_addr: Int64,
            num_valid_addr: Int64,
            static_t: Int32,
            max_tokens: Int32,
            hidden_dim: Int32,
            topk: Int32,
            layer_idx: Uint32,
            send_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            stage_counter_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            grid_x: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                hidden_addr,
                topk_ids_addr,
                topk_weights_addr,
                num_valid_addr,
                static_t,
                max_tokens,
                hidden_dim,
                topk,
                layer_idx,
                send_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                stage_counter_ptr,
                failed_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self._threads, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            hidden_addr: Int64,
            topk_ids_addr: Int64,
            topk_weights_addr: Int64,
            num_valid_addr: Int64,
            static_t: Int32,
            max_tokens: Int32,
            hidden_dim: Int32,
            topk: Int32,
            layer_idx: Uint32,
            send_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            stage_counter_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
            slot = Int64(seq & Uint64(1))
            send_slot = send_base + slot * slot_bytes

            if cutlass.const_expr(self._inline_wait):
                if Int32(tidx) == Int32(0):
                    abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                    if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif ld_acquire_sys_u64(abort_addr) != Uint64(0):
                        _record_error(
                            ctrl_base,
                            poison_ptr,
                            seq,
                            Uint32(0),
                            Uint32(0),
                            Uint32(ERROR_KIND_PROXY_ABORT),
                        )
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif seq > Uint64(ROCE_SLOTS):
                        st = spin_ge_or_abort_sys_u64(
                            ctrl_base + Int64(CTRL15_PIPE_DONE),
                            seq - Uint64(ROCE_SLOTS),
                            abort_addr,
                            spin_limit,
                            poll_backoff_ns,
                        )
                        if st != Uint32(0):
                            ek = Uint32(ERROR_KIND_TIMEOUT)
                            if st == Uint32(2):
                                ek = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(ctrl_base, poison_ptr, seq, Uint32(0), Uint32(0), ek)
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                    else:
                        st_release_gpu_u64(failed_ptr, Uint64(0))
                cute.arch.sync_threads()

            if ld_relaxed_gpu_u64(failed_ptr) == Uint64(0):
              if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                t_live = _read_t_live(num_valid_addr, static_t, max_tokens)
                index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
                stride = Int32(gdim) * Int32(self._threads)

                if Int32(bidx) == Int32(0):
                    if Int32(tidx) == Int32(0):
                        _write_header(
                            send_slot,
                            seq,
                            layer_idx,
                            t_live,
                            Uint32(0),
                            Uint32(self._fmt),
                            Uint32(hidden_dim),
                            Uint32(topk),
                        )

                hidden_off = Int64(PACKET_HEADER_BYTES)
                live_nbytes = Int64(PACKET_HEADER_BYTES)
                if t_live > Int32(0):
                    if cutlass.const_expr(self._wire_dtype == "bf16"):
                        hidden_bytes = Int64(t_live) * Int64(hidden_dim) * Int64(2)
                        packs = hidden_bytes // Int64(PACK_BYTES)
                        pidx = Int64(index)
                        while pidx < packs:
                            off = pidx * Int64(PACK_BYTES)
                            words = ld_global_v4_u32(hidden_addr + off)
                            st_global_v4_u32(
                                send_slot + hidden_off + off,
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                            pidx += Int64(stride)
                        topk_ids_off = _align16(hidden_off + hidden_bytes)
                    else:
                        hidden_bytes = Int64(t_live) * Int64(hidden_dim)
                        scales_off = _align16(hidden_off + hidden_bytes)
                        _pack_fp8_groups(
                            hidden_addr,
                            send_slot + hidden_off,
                            send_slot + scales_off,
                            t_live,
                            hidden_dim,
                            index,
                            stride,
                        )
                        n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
                        topk_ids_off = _align16(scales_off + Int64(t_live) * Int64(n_groups))

                    n_topk = t_live * topk
                    topk_bytes = Int64(n_topk) * Int64(4)
                    topk_weights_off = _align16(topk_ids_off + topk_bytes)
                    tidx_i = index
                    while tidx_i < n_topk:
                        off = Int64(tidx_i) * Int64(4)
                        id_w = ld_global_u32(topk_ids_addr + off)
                        w_w = ld_global_u32(topk_weights_addr + off)
                        st_global_u32(send_slot + topk_ids_off + off, id_w)
                        st_global_u32(send_slot + topk_weights_off + off, w_w)
                        tidx_i += stride
                    live_nbytes = _align16(topk_weights_off + topk_bytes)

                fence_sc_sys()
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    last = Int32(gdim) == Int32(1)
                    if Int32(gdim) != Int32(1):
                        prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, Uint32(1))
                        last = (prior + Uint32(1)) == Uint32(gdim)
                        if last:
                            st_release_gpu_u32(stage_counter_ptr, Uint32(0))
                    if last:
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL16_HUB_RANK), Uint32(0)
                        )
                        for _p_idx in cutlass.range_constexpr(self._world_size - 1):
                            peer = _p_idx + 1
                            st_relaxed_sys_u64(
                                ctrl_base
                                + Int64(CTRL16_PEER_OFFSET)
                                + (slot * Int64(ROCE_MAX_PEERS) + Int64(peer)) * Int64(8),
                                Uint64(0),
                            )
                            st_relaxed_sys_u32(
                                ctrl_base
                                + Int64(CTRL16_PEER_NBYTES)
                                + (slot * Int64(ROCE_MAX_PEERS) + Int64(peer)) * Int64(4),
                                Uint32(live_nbytes),
                            )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL15_SLOT_NBYTES) + slot * Int64(4),
                            Uint32(live_nbytes),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL15_SLOT_KIND) + slot * Int64(4),
                            Uint32(KIND_HUB_SPOKE_SCATTER),
                        )
                        fence_sc_sys()
                        st_release_sys_u64(ctrl_base + Int64(CTRL15_SEQ), seq)
                        st_release_gpu_u64(seq_ptr, seq)

    class _PeerRecvWaitLaunch:
        """1-CTA wait polling all ``n_rail`` flags for ``(src=0, slot)`` + abort word."""

        def __init__(self, rank: int, hca_count: int) -> None:
            self._rank = int(rank)
            self._hca_count = int(hca_count)

        @cute.jit
        def __call__(
            self,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            num_valid_out_addr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                recv_base,
                flag_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                failed_ptr,
                t_live_ptr,
                num_valid_out_addr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(grid=(1, 1, 1), block=[32, 1, 1], cluster=(1, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            num_valid_out_addr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            if Int32(tidx) == Int32(0):
                if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                    st_release_gpu_u64(failed_ptr, Uint64(1))
                else:
                    seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
                    slot = Int64(seq & Uint64(1))
                    abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                    err = Uint32(0)
                    err_rail = Uint32(0)
                    for r in cutlass.range_constexpr(self._hca_count):
                        if err == Uint32(0):
                            flag_addr = flag_base + (
                                slot * Int64(self._hca_count) + Int64(r)
                            ) * Int64(ROCE_FLAG_STRIDE)
                            st = spin_eq_or_abort_sys_u64(
                                flag_addr, seq, abort_addr, spin_limit, poll_backoff_ns
                            )
                            if st != Uint32(0):
                                err = st
                                err_rail = Uint32(r)
                    if err != Uint32(0):
                        ek = Uint32(ERROR_KIND_TIMEOUT)
                        if err == Uint32(2):
                            ek = Uint32(ERROR_KIND_PROXY_ABORT)
                        _record_error(ctrl_base, poison_ptr, seq, Uint32(0), err_rail, ek)
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    else:
                        recv_slot = recv_base + slot * slot_bytes
                        t_live = ld_relaxed_sys_u32(recv_slot + Int64(12))
                        st_release_gpu_u32(t_live_ptr, t_live)
                        if num_valid_out_addr != Int64(0):
                            st_global_u32(num_valid_out_addr, t_live)
                        st_release_gpu_u64(failed_ptr, Uint64(0))

    class _PeerRecvUnpackLaunch:
        """Unpack hub scatter packet from ``recv_buf[0][slot]`` and post credit."""

        def __init__(
            self,
            rank: int,
            hca_count: int,
            threads: int,
            wire_dtype: str,
            inline_wait: bool,
        ) -> None:
            self._rank = int(rank)
            self._hca_count = int(hca_count)
            self._threads = int(threads)
            self._wire_dtype = str(wire_dtype)
            self._inline_wait = bool(inline_wait)

        @cute.jit
        def __call__(
            self,
            hidden_out_addr: Int64,
            topk_ids_out_addr: Int64,
            topk_weights_out_addr: Int64,
            num_valid_out_addr: Int64,
            max_tokens: Int32,
            hidden_dim: Int32,
            topk: Int32,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            tail_counter_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            grid_x: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                hidden_out_addr,
                topk_ids_out_addr,
                topk_weights_out_addr,
                num_valid_out_addr,
                max_tokens,
                hidden_dim,
                topk,
                recv_base,
                flag_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                tail_counter_ptr,
                failed_ptr,
                t_live_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self._threads, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            hidden_out_addr: Int64,
            topk_ids_out_addr: Int64,
            topk_weights_out_addr: Int64,
            num_valid_out_addr: Int64,
            max_tokens: Int32,
            hidden_dim: Int32,
            topk: Int32,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            tail_counter_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
            slot = Int64(seq & Uint64(1))
            recv_slot = recv_base + slot * slot_bytes

            if cutlass.const_expr(self._inline_wait):
                if Int32(tidx) == Int32(0):
                    if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    else:
                        abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                        err = Uint32(0)
                        err_rail = Uint32(0)
                        for r in cutlass.range_constexpr(self._hca_count):
                            if err == Uint32(0):
                                flag_addr = flag_base + (
                                    slot * Int64(self._hca_count) + Int64(r)
                                ) * Int64(ROCE_FLAG_STRIDE)
                                st = spin_eq_or_abort_sys_u64(
                                    flag_addr, seq, abort_addr, spin_limit, poll_backoff_ns
                                )
                                if st != Uint32(0):
                                    err = st
                                    err_rail = Uint32(r)
                        if err != Uint32(0):
                            ek = Uint32(ERROR_KIND_TIMEOUT)
                            if err == Uint32(2):
                                ek = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(ctrl_base, poison_ptr, seq, Uint32(0), err_rail, ek)
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            t_hdr = ld_relaxed_sys_u32(recv_slot + Int64(12))
                            st_release_gpu_u32(t_live_ptr, t_hdr)
                            if num_valid_out_addr != Int64(0):
                                st_global_u32(num_valid_out_addr, t_hdr)
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                cute.arch.sync_threads()

            if ld_relaxed_gpu_u64(failed_ptr) == Uint64(0):
              if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                t_live = Int32(ld_relaxed_gpu_u32(t_live_ptr))
                if t_live < Int32(0):
                    t_live = Int32(0)
                if t_live > max_tokens:
                    t_live = max_tokens
                index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
                stride = Int32(gdim) * Int32(self._threads)

                if t_live > Int32(0):
                    hidden_off = Int64(PACKET_HEADER_BYTES)
                    if cutlass.const_expr(self._wire_dtype == "bf16"):
                        hidden_bytes = Int64(t_live) * Int64(hidden_dim) * Int64(2)
                        packs = hidden_bytes // Int64(PACK_BYTES)
                        pidx = Int64(index)
                        while pidx < packs:
                            off = pidx * Int64(PACK_BYTES)
                            words = ld_relaxed_sys_v4_u32(recv_slot + hidden_off + off)
                            st_global_v4_u32(
                                hidden_out_addr + off,
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                            pidx += Int64(stride)
                        topk_ids_off = _align16(hidden_off + hidden_bytes)
                    else:
                        hidden_bytes = Int64(t_live) * Int64(hidden_dim)
                        scales_off = _align16(hidden_off + hidden_bytes)
                        _unpack_fp8_groups_to_bf16(
                            recv_slot + hidden_off,
                            recv_slot + scales_off,
                            hidden_out_addr,
                            t_live,
                            hidden_dim,
                            index,
                            stride,
                        )
                        n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
                        topk_ids_off = _align16(scales_off + Int64(t_live) * Int64(n_groups))

                    n_topk = t_live * topk
                    topk_bytes = Int64(n_topk) * Int64(4)
                    topk_weights_off = _align16(topk_ids_off + topk_bytes)
                    tidx_i = index
                    while tidx_i < n_topk:
                        off = Int64(tidx_i) * Int64(4)
                        id_w = ld_relaxed_sys_u32(recv_slot + topk_ids_off + off)
                        w_w = ld_relaxed_sys_u32(recv_slot + topk_weights_off + off)
                        st_global_u32(topk_ids_out_addr + off, id_w)
                        st_global_u32(topk_weights_out_addr + off, w_w)
                        tidx_i += stride

                max_topk = max_tokens * topk
                mask_i = t_live * topk + index
                while mask_i < max_topk:
                    off = Int64(mask_i) * Int64(4)
                    st_global_u32(topk_ids_out_addr + off, Uint32(0xFFFFFFFF))
                    st_global_u32(topk_weights_out_addr + off, Uint32(0))
                    mask_i += stride

                fence_sc_gpu()
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    last = Int32(gdim) == Int32(1)
                    if Int32(gdim) != Int32(1):
                        prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                        last = (prior + Uint32(1)) == Uint32(gdim)
                        if last:
                            st_release_gpu_u32(tail_counter_ptr, Uint32(0))
                    if last:
                        fence_sc_sys()
                        st_release_sys_u64(
                            ctrl_base + Int64(CTRL15_CREDIT) + Int64(self._rank * 8),
                            seq,
                        )
                        st_release_gpu_u64(seq_ptr, seq)

    class _PeerGatherSendLaunch:
        """Pack peer partial output into ``send_buf[slot]`` and ring ``CTRL15_SEQ``."""

        def __init__(self, rank: int, threads: int, wire_dtype: str, inline_wait: bool) -> None:
            self._rank = int(rank)
            self._threads = int(threads)
            self._wire_dtype = str(wire_dtype)
            self._fmt = wire_format_code(wire_dtype)
            self._inline_wait = bool(inline_wait)

        @cute.jit
        def __call__(
            self,
            partial_addr: Int64,
            num_valid_addr: Int64,
            static_t: Int32,
            max_tokens: Int32,
            hidden_dim: Int32,
            layer_idx: Uint32,
            send_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            stage_counter_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            grid_x: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                partial_addr,
                num_valid_addr,
                static_t,
                max_tokens,
                hidden_dim,
                layer_idx,
                send_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                stage_counter_ptr,
                failed_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self._threads, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            partial_addr: Int64,
            num_valid_addr: Int64,
            static_t: Int32,
            max_tokens: Int32,
            hidden_dim: Int32,
            layer_idx: Uint32,
            send_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            stage_counter_ptr: Int64,
            failed_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
            slot = Int64(seq & Uint64(1))
            send_slot = send_base + slot * slot_bytes

            if cutlass.const_expr(self._inline_wait):
                if Int32(tidx) == Int32(0):
                    abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                    if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif ld_acquire_sys_u64(abort_addr) != Uint64(0):
                        _record_error(
                            ctrl_base,
                            poison_ptr,
                            seq,
                            Uint32(self._rank),
                            Uint32(0),
                            Uint32(ERROR_KIND_PROXY_ABORT),
                        )
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    elif seq > Uint64(ROCE_SLOTS):
                        st = spin_ge_or_abort_sys_u64(
                            ctrl_base + Int64(CTRL15_PIPE_DONE),
                            seq - Uint64(ROCE_SLOTS),
                            abort_addr,
                            spin_limit,
                            poll_backoff_ns,
                        )
                        if st != Uint32(0):
                            ek = Uint32(ERROR_KIND_TIMEOUT)
                            if st == Uint32(2):
                                ek = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(
                                ctrl_base, poison_ptr, seq, Uint32(self._rank), Uint32(0), ek
                            )
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                    else:
                        st_release_gpu_u64(failed_ptr, Uint64(0))
                cute.arch.sync_threads()

            if ld_relaxed_gpu_u64(failed_ptr) == Uint64(0):
              if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                t_live = _read_t_live(num_valid_addr, static_t, max_tokens)
                index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
                stride = Int32(gdim) * Int32(self._threads)

                if Int32(bidx) == Int32(0):
                    if Int32(tidx) == Int32(0):
                        _write_header(
                            send_slot,
                            seq,
                            layer_idx,
                            t_live,
                            Uint32(0),
                            Uint32(self._fmt),
                            Uint32(hidden_dim),
                            Uint32(0),
                        )

                hidden_off = Int64(PACKET_HEADER_BYTES)
                live_nbytes = Int64(PACKET_HEADER_BYTES)
                if t_live > Int32(0):
                    if cutlass.const_expr(self._wire_dtype == "bf16"):
                        hidden_bytes = Int64(t_live) * Int64(hidden_dim) * Int64(2)
                        packs = hidden_bytes // Int64(PACK_BYTES)
                        pidx = Int64(index)
                        while pidx < packs:
                            off = pidx * Int64(PACK_BYTES)
                            words = ld_global_v4_u32(partial_addr + off)
                            st_global_v4_u32(
                                send_slot + hidden_off + off,
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                            pidx += Int64(stride)
                        live_nbytes = _align16(hidden_off + hidden_bytes)
                    else:
                        hidden_bytes = Int64(t_live) * Int64(hidden_dim)
                        scales_off = _align16(hidden_off + hidden_bytes)
                        _pack_fp8_groups(
                            partial_addr,
                            send_slot + hidden_off,
                            send_slot + scales_off,
                            t_live,
                            hidden_dim,
                            index,
                            stride,
                        )
                        n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
                        live_nbytes = _align16(scales_off + Int64(t_live) * Int64(n_groups))

                fence_sc_sys()
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    last = Int32(gdim) == Int32(1)
                    if Int32(gdim) != Int32(1):
                        prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, Uint32(1))
                        last = (prior + Uint32(1)) == Uint32(gdim)
                        if last:
                            st_release_gpu_u32(stage_counter_ptr, Uint32(0))
                    if last:
                        st_relaxed_sys_u32(ctrl_base + Int64(CTRL16_HUB_RANK), Uint32(0))
                        st_relaxed_sys_u64(
                            ctrl_base + Int64(CTRL16_PEER_OFFSET) + (slot * Int64(ROCE_MAX_PEERS)) * Int64(8),
                            Uint64(0),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL16_PEER_NBYTES) + (slot * Int64(ROCE_MAX_PEERS)) * Int64(4),
                            Uint32(live_nbytes),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL15_SLOT_NBYTES) + slot * Int64(4),
                            Uint32(live_nbytes),
                        )
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(CTRL15_SLOT_KIND) + slot * Int64(4),
                            Uint32(KIND_HUB_SPOKE_GATHER),
                        )
                        fence_sc_sys()
                        st_release_sys_u64(ctrl_base + Int64(CTRL15_SEQ), seq)
                        st_release_gpu_u64(seq_ptr, seq)

    class _HubGatherWaitLaunch:
        """1-CTA wait polling all ``n_rail`` flags from every peer ``p in 1..world-1``."""

        def __init__(self, world_size: int, hca_count: int) -> None:
            self._world_size = int(world_size)
            self._hca_count = int(hca_count)

        @cute.jit
        def __call__(
            self,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                recv_base,
                flag_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                failed_ptr,
                t_live_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(grid=(1, 1, 1), block=[32, 1, 1], cluster=(1, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            if Int32(tidx) == Int32(0):
                if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                    st_release_gpu_u64(failed_ptr, Uint64(1))
                else:
                    seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
                    slot = Int64(seq & Uint64(1))
                    abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                    err = Uint32(0)
                    err_peer = Uint32(0)
                    err_rail = Uint32(0)
                    for _p_idx in cutlass.range_constexpr(self._world_size - 1):
                        peer = _p_idx + 1
                        for r in cutlass.range_constexpr(self._hca_count):
                            if err == Uint32(0):
                                flag_addr = flag_base + (
                                    (Int64(peer * ROCE_SLOTS) + slot) * Int64(self._hca_count)
                                    + Int64(r)
                                ) * Int64(ROCE_FLAG_STRIDE)
                                st = spin_eq_or_abort_sys_u64(
                                    flag_addr, seq, abort_addr, spin_limit, poll_backoff_ns
                                )
                                if st != Uint32(0):
                                    err = st
                                    err_peer = Uint32(peer)
                                    err_rail = Uint32(r)
                    if err != Uint32(0):
                        ek = Uint32(ERROR_KIND_TIMEOUT)
                        if err == Uint32(2):
                            ek = Uint32(ERROR_KIND_PROXY_ABORT)
                        _record_error(ctrl_base, poison_ptr, seq, err_peer, err_rail, ek)
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    else:
                        peer1_slot = recv_base + (Int64(ROCE_SLOTS) + slot) * slot_bytes
                        t_live = ld_relaxed_sys_u32(peer1_slot + Int64(12))
                        st_release_gpu_u32(t_live_ptr, t_live)
                        st_release_gpu_u64(failed_ptr, Uint64(0))

    class _HubGatherReduceLaunch:
        """Fuse FP32 sum across peers ``1..world-1``, zero-fill tail, and post hub credit."""

        def __init__(
            self,
            world_size: int,
            hca_count: int,
            threads: int,
            wire_dtype: str,
            inline_wait: bool,
        ) -> None:
            self._world_size = int(world_size)
            self._hca_count = int(hca_count)
            self._threads = int(threads)
            self._wire_dtype = str(wire_dtype)
            self._inline_wait = bool(inline_wait)

        @cute.jit
        def __call__(
            self,
            out_addr: Int64,
            addend_addr: Int64,
            max_tokens: Int32,
            bucket_tokens: Int32,
            hidden_dim: Int32,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            tail_counter_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
            grid_x: Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                out_addr,
                addend_addr,
                max_tokens,
                bucket_tokens,
                hidden_dim,
                recv_base,
                flag_base,
                ctrl_base,
                slot_bytes,
                seq_ptr,
                tail_counter_ptr,
                failed_ptr,
                t_live_ptr,
                poison_ptr,
                spin_limit,
                poll_backoff_ns,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self._threads, 1, 1],
                cluster=(1, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            out_addr: Int64,
            addend_addr: Int64,
            max_tokens: Int32,
            bucket_tokens: Int32,
            hidden_dim: Int32,
            recv_base: Int64,
            flag_base: Int64,
            ctrl_base: Int64,
            slot_bytes: Int64,
            seq_ptr: Int64,
            tail_counter_ptr: Int64,
            failed_ptr: Int64,
            t_live_ptr: Int64,
            poison_ptr: Int64,
            spin_limit: Uint32,
            poll_backoff_ns: Uint32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            seq = ld_relaxed_gpu_u64(seq_ptr) + Uint64(1)
            slot = Int64(seq & Uint64(1))

            if cutlass.const_expr(self._inline_wait):
                if Int32(tidx) == Int32(0):
                    if ld_relaxed_gpu_u64(poison_ptr) != Uint64(0):
                        st_release_gpu_u64(failed_ptr, Uint64(1))
                    else:
                        abort_addr = ctrl_base + Int64(CTRL16_PROXY_ABORT)
                        err = Uint32(0)
                        err_peer = Uint32(0)
                        err_rail = Uint32(0)
                        for _p_idx in cutlass.range_constexpr(self._world_size - 1):
                            peer = _p_idx + 1
                            for r in cutlass.range_constexpr(self._hca_count):
                                if err == Uint32(0):
                                    flag_addr = flag_base + (
                                        (Int64(peer * ROCE_SLOTS) + slot) * Int64(self._hca_count)
                                        + Int64(r)
                                    ) * Int64(ROCE_FLAG_STRIDE)
                                    st = spin_eq_or_abort_sys_u64(
                                        flag_addr, seq, abort_addr, spin_limit, poll_backoff_ns
                                    )
                                    if st != Uint32(0):
                                        err = st
                                        err_peer = Uint32(peer)
                                        err_rail = Uint32(r)
                        if err != Uint32(0):
                            ek = Uint32(ERROR_KIND_TIMEOUT)
                            if err == Uint32(2):
                                ek = Uint32(ERROR_KIND_PROXY_ABORT)
                            _record_error(ctrl_base, poison_ptr, seq, err_peer, err_rail, ek)
                            st_release_gpu_u64(failed_ptr, Uint64(1))
                        else:
                            peer1_slot = recv_base + (Int64(ROCE_SLOTS) + slot) * slot_bytes
                            t_hdr = ld_relaxed_sys_u32(peer1_slot + Int64(12))
                            st_release_gpu_u32(t_live_ptr, t_hdr)
                            st_release_gpu_u64(failed_ptr, Uint64(0))
                cute.arch.sync_threads()

            if ld_relaxed_gpu_u64(failed_ptr) == Uint64(0):
              if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                t_live = Int32(ld_relaxed_gpu_u32(t_live_ptr))
                if t_live < Int32(0):
                    t_live = Int32(0)
                if t_live > max_tokens:
                    t_live = max_tokens
                if t_live > bucket_tokens:
                    t_live = bucket_tokens
                index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
                stride = Int32(gdim) * Int32(self._threads)
                hidden_off = Int64(PACKET_HEADER_BYTES)

                if t_live > Int32(0):
                    if cutlass.const_expr(self._wire_dtype == "bf16"):
                        live_packs = (Int64(t_live) * Int64(hidden_dim) * Int64(2)) // Int64(PACK_BYTES)
                        pidx = Int64(index)
                        while pidx < live_packs:
                            off = pidx * Int64(PACK_BYTES)
                            acc = cute.make_rmem_tensor((8,), cutlass.Float32)
                            for _p_idx in cutlass.range_constexpr(self._world_size - 1):
                                peer = _p_idx + 1
                                peer_slot = (
                                    recv_base
                                    + (Int64(peer * ROCE_SLOTS) + slot) * slot_bytes
                                    + hidden_off
                                )
                                words = ld_relaxed_sys_v4_u32(peer_slot + off)
                                for w in cutlass.range_constexpr(4):
                                    lo, hi = unpack_bf16x2(words[w])
                                    if cutlass.const_expr(peer == 1):
                                        acc[w * 2] = lo
                                        acc[w * 2 + 1] = hi
                                    else:
                                        acc[w * 2] = acc[w * 2] + lo
                                        acc[w * 2 + 1] = acc[w * 2 + 1] + hi
                            if addend_addr != Int64(0):
                                add_words = ld_global_v4_u32(addend_addr + off)
                                for w in cutlass.range_constexpr(4):
                                    alo, ahi = unpack_bf16x2(add_words[w])
                                    acc[w * 2] = acc[w * 2] + alo
                                    acc[w * 2 + 1] = acc[w * 2 + 1] + ahi
                            packed = cute.make_rmem_tensor((4,), cutlass.Uint32)
                            for w in cutlass.range_constexpr(4):
                                packed[w] = pack_f32x2_to_bf16x2(acc[w * 2], acc[w * 2 + 1])
                            st_global_v4_u32(
                                out_addr + off, packed[0], packed[1], packed[2], packed[3]
                            )
                            pidx += Int64(stride)
                    else:
                        # 2 threads per 32-element group (16 groups/warp, 16 elements/thread).
                        # Issue scale and v4.u32 data loads before shfl.sync to hide PCIe latency.
                        n_groups = hidden_dim // Int32(FP8_GROUP_SIZE)
                        total_groups = t_live * n_groups
                        scales_off = _align16(hidden_off + Int64(t_live) * Int64(hidden_dim))
                        warp_lane = index & Int32(31)
                        grp_in_warp = warp_lane >> Int32(1)
                        sub = warp_lane & Int32(1)
                        grp_leader = warp_lane & Int32(30)
                        scale_src_lane = grp_in_warp >> Int32(2)
                        scale_shift = Uint32((grp_in_warp & Int32(3)) * Int32(8))
                        warp_idx = index >> Int32(5)
                        warp_stride = stride >> Int32(5)
                        warp_base_g = warp_idx * Int32(16)
                        while warp_base_g < total_groups:
                            gidx = warp_base_g + grp_in_warp
                            elem_off = Int64(gidx) * Int64(FP8_GROUP_SIZE) + Int64(sub) * Int64(16)
                            if warp_base_g + Int32(16) <= total_groups:
                                if cutlass.const_expr(self._world_size == 3):
                                    p1_slot = recv_base + (Int64(ROCE_SLOTS) + slot) * slot_bytes
                                    p2_slot = recv_base + (Int64(2 * ROCE_SLOTS) + slot) * slot_bytes
                                    s1_word = Uint32(0)
                                    s2_word = Uint32(0)
                                    if warp_lane < Int32(4):
                                        s_off = scales_off + Int64(warp_base_g) + Int64(warp_lane) * Int64(4)
                                        s1_word = ld_relaxed_sys_u32(p1_slot + s_off)
                                        s2_word = ld_relaxed_sys_u32(p2_slot + s_off)
                                    q1 = ld_relaxed_sys_v4_u32(p1_slot + hidden_off + elem_off)
                                    q2 = ld_relaxed_sys_v4_u32(p2_slot + hidden_off + elem_off)
                                    packed_s1 = shfl_idx_u32(s1_word, scale_src_lane)
                                    packed_s2 = shfl_idx_u32(s2_word, scale_src_lane)
                                    scale1 = _ue8m0_to_scale((packed_s1 >> scale_shift) & Uint32(0xFF))
                                    scale2 = _ue8m0_to_scale((packed_s2 >> scale_shift) & Uint32(0xFF))
                                    a0, a1, a2, a3 = unpack_e4m3x4_to_f32x4(q1[0])
                                    c0, c1, c2, c3 = unpack_e4m3x4_to_f32x4(q2[0])
                                    v0 = a0 * scale1 + c0 * scale2
                                    v1 = a1 * scale1 + c1 * scale2
                                    v2 = a2 * scale1 + c2 * scale2
                                    v3 = a3 * scale1 + c3 * scale2
                                    a4, a5, a6, a7 = unpack_e4m3x4_to_f32x4(q1[1])
                                    c4, c5, c6, c7 = unpack_e4m3x4_to_f32x4(q2[1])
                                    v4 = a4 * scale1 + c4 * scale2
                                    v5 = a5 * scale1 + c5 * scale2
                                    v6 = a6 * scale1 + c6 * scale2
                                    v7 = a7 * scale1 + c7 * scale2
                                    a8, a9, a10, a11 = unpack_e4m3x4_to_f32x4(q1[2])
                                    c8, c9, c10, c11 = unpack_e4m3x4_to_f32x4(q2[2])
                                    v8 = a8 * scale1 + c8 * scale2
                                    v9 = a9 * scale1 + c9 * scale2
                                    v10 = a10 * scale1 + c10 * scale2
                                    v11 = a11 * scale1 + c11 * scale2
                                    a12, a13, a14, a15 = unpack_e4m3x4_to_f32x4(q1[3])
                                    c12, c13, c14, c15 = unpack_e4m3x4_to_f32x4(q2[3])
                                    v12 = a12 * scale1 + c12 * scale2
                                    v13 = a13 * scale1 + c13 * scale2
                                    v14 = a14 * scale1 + c14 * scale2
                                    v15 = a15 * scale1 + c15 * scale2
                                    if addend_addr != Int64(0):
                                        aw0 = ld_global_v4_u32(addend_addr + elem_off * Int64(2))
                                        aw1 = ld_global_v4_u32(addend_addr + elem_off * Int64(2) + Int64(16))
                                        l0, h0 = unpack_bf16x2(aw0[0])
                                        l1, h1 = unpack_bf16x2(aw0[1])
                                        l2, h2 = unpack_bf16x2(aw0[2])
                                        l3, h3 = unpack_bf16x2(aw0[3])
                                        l4, h4 = unpack_bf16x2(aw1[0])
                                        l5, h5 = unpack_bf16x2(aw1[1])
                                        l6, h6 = unpack_bf16x2(aw1[2])
                                        l7, h7 = unpack_bf16x2(aw1[3])
                                        v0 += l0; v1 += h0; v2 += l1; v3 += h1
                                        v4 += l2; v5 += h2; v6 += l3; v7 += h3
                                        v8 += l4; v9 += h4; v10 += l5; v11 += h5
                                        v12 += l6; v13 += h6; v14 += l7; v15 += h7
                                    b0 = pack_f32x2_to_bf16x2(v0, v1)
                                    b1 = pack_f32x2_to_bf16x2(v2, v3)
                                    b2 = pack_f32x2_to_bf16x2(v4, v5)
                                    b3 = pack_f32x2_to_bf16x2(v6, v7)
                                    st_global_v4_u32(out_addr + elem_off * Int64(2), b0, b1, b2, b3)
                                    b4 = pack_f32x2_to_bf16x2(v8, v9)
                                    b5 = pack_f32x2_to_bf16x2(v10, v11)
                                    b6 = pack_f32x2_to_bf16x2(v12, v13)
                                    b7 = pack_f32x2_to_bf16x2(v14, v15)
                                    st_global_v4_u32(out_addr + elem_off * Int64(2) + Int64(16), b4, b5, b6, b7)
                                else:
                                    acc = cute.make_rmem_tensor((16,), cutlass.Float32)
                                    for _p_idx in cutlass.range_constexpr(self._world_size - 1):
                                        peer = _p_idx + 1
                                        peer_slot = recv_base + (Int64(peer * ROCE_SLOTS) + slot) * slot_bytes
                                        s_word = Uint32(0)
                                        if warp_lane < Int32(4):
                                            s_word = ld_relaxed_sys_u32(
                                                peer_slot + scales_off + Int64(warp_base_g) + Int64(warp_lane) * Int64(4)
                                            )
                                        q = ld_relaxed_sys_v4_u32(peer_slot + hidden_off + elem_off)
                                        packed_s = shfl_idx_u32(s_word, scale_src_lane)
                                        scale = _ue8m0_to_scale((packed_s >> scale_shift) & Uint32(0xFF))
                                        f0, f1, f2, f3 = unpack_e4m3x4_to_f32x4(q[0])
                                        f4, f5, f6, f7 = unpack_e4m3x4_to_f32x4(q[1])
                                        f8, f9, f10, f11 = unpack_e4m3x4_to_f32x4(q[2])
                                        f12, f13, f14, f15 = unpack_e4m3x4_to_f32x4(q[3])
                                        if cutlass.const_expr(peer == 1):
                                            acc[0] = f0 * scale
                                            acc[1] = f1 * scale
                                            acc[2] = f2 * scale
                                            acc[3] = f3 * scale
                                            acc[4] = f4 * scale
                                            acc[5] = f5 * scale
                                            acc[6] = f6 * scale
                                            acc[7] = f7 * scale
                                            acc[8] = f8 * scale
                                            acc[9] = f9 * scale
                                            acc[10] = f10 * scale
                                            acc[11] = f11 * scale
                                            acc[12] = f12 * scale
                                            acc[13] = f13 * scale
                                            acc[14] = f14 * scale
                                            acc[15] = f15 * scale
                                        else:
                                            acc[0] = acc[0] + f0 * scale
                                            acc[1] = acc[1] + f1 * scale
                                            acc[2] = acc[2] + f2 * scale
                                            acc[3] = acc[3] + f3 * scale
                                            acc[4] = acc[4] + f4 * scale
                                            acc[5] = acc[5] + f5 * scale
                                            acc[6] = acc[6] + f6 * scale
                                            acc[7] = acc[7] + f7 * scale
                                            acc[8] = acc[8] + f8 * scale
                                            acc[9] = acc[9] + f9 * scale
                                            acc[10] = acc[10] + f10 * scale
                                            acc[11] = acc[11] + f11 * scale
                                            acc[12] = acc[12] + f12 * scale
                                            acc[13] = acc[13] + f13 * scale
                                            acc[14] = acc[14] + f14 * scale
                                            acc[15] = acc[15] + f15 * scale
                                    if addend_addr != Int64(0):
                                        aw0 = ld_global_v4_u32(addend_addr + elem_off * Int64(2))
                                        aw1 = ld_global_v4_u32(addend_addr + elem_off * Int64(2) + Int64(16))
                                        for w in cutlass.range_constexpr(4):
                                            alo, ahi = unpack_bf16x2(aw0[w])
                                            acc[w * 2] = acc[w * 2] + alo
                                            acc[w * 2 + 1] = acc[w * 2 + 1] + ahi
                                            blo, bhi = unpack_bf16x2(aw1[w])
                                            acc[8 + w * 2] = acc[8 + w * 2] + blo
                                            acc[8 + w * 2 + 1] = acc[8 + w * 2 + 1] + bhi
                                    b0 = pack_f32x2_to_bf16x2(acc[0], acc[1])
                                    b1 = pack_f32x2_to_bf16x2(acc[2], acc[3])
                                    b2 = pack_f32x2_to_bf16x2(acc[4], acc[5])
                                    b3 = pack_f32x2_to_bf16x2(acc[6], acc[7])
                                    st_global_v4_u32(out_addr + elem_off * Int64(2), b0, b1, b2, b3)
                                    b4 = pack_f32x2_to_bf16x2(acc[8], acc[9])
                                    b5 = pack_f32x2_to_bf16x2(acc[10], acc[11])
                                    b6 = pack_f32x2_to_bf16x2(acc[12], acc[13])
                                    b7 = pack_f32x2_to_bf16x2(acc[14], acc[15])
                                    st_global_v4_u32(out_addr + elem_off * Int64(2) + Int64(16), b4, b5, b6, b7)
                            else:
                                acc = cute.make_rmem_tensor((16,), cutlass.Float32)
                                for _p_idx in cutlass.range_constexpr(self._world_size - 1):
                                    peer = _p_idx + 1
                                    peer_slot = recv_base + (Int64(peer * ROCE_SLOTS) + slot) * slot_bytes
                                    tail_s = Uint32(0)
                                    q0 = Uint32(0)
                                    q1 = Uint32(0)
                                    q2 = Uint32(0)
                                    q3 = Uint32(0)
                                    if sub == Int32(0):
                                        if gidx < total_groups:
                                            tail_s = ld_relaxed_sys_u8(
                                                peer_slot + scales_off + Int64(gidx)
                                            )
                                    if gidx < total_groups:
                                        q = ld_relaxed_sys_v4_u32(peer_slot + hidden_off + elem_off)
                                        q0 = q[0]
                                        q1 = q[1]
                                        q2 = q[2]
                                        q3 = q[3]
                                    s_byte = shfl_idx_u32(tail_s, grp_leader)
                                    scale = _ue8m0_to_scale(s_byte)
                                    if gidx < total_groups:
                                        f0, f1, f2, f3 = unpack_e4m3x4_to_f32x4(q0)
                                        f4, f5, f6, f7 = unpack_e4m3x4_to_f32x4(q1)
                                        f8, f9, f10, f11 = unpack_e4m3x4_to_f32x4(q2)
                                        f12, f13, f14, f15 = unpack_e4m3x4_to_f32x4(q3)
                                        if cutlass.const_expr(peer == 1):
                                            acc[0] = f0 * scale
                                            acc[1] = f1 * scale
                                            acc[2] = f2 * scale
                                            acc[3] = f3 * scale
                                            acc[4] = f4 * scale
                                            acc[5] = f5 * scale
                                            acc[6] = f6 * scale
                                            acc[7] = f7 * scale
                                            acc[8] = f8 * scale
                                            acc[9] = f9 * scale
                                            acc[10] = f10 * scale
                                            acc[11] = f11 * scale
                                            acc[12] = f12 * scale
                                            acc[13] = f13 * scale
                                            acc[14] = f14 * scale
                                            acc[15] = f15 * scale
                                        else:
                                            acc[0] = acc[0] + f0 * scale
                                            acc[1] = acc[1] + f1 * scale
                                            acc[2] = acc[2] + f2 * scale
                                            acc[3] = acc[3] + f3 * scale
                                            acc[4] = acc[4] + f4 * scale
                                            acc[5] = acc[5] + f5 * scale
                                            acc[6] = acc[6] + f6 * scale
                                            acc[7] = acc[7] + f7 * scale
                                            acc[8] = acc[8] + f8 * scale
                                            acc[9] = acc[9] + f9 * scale
                                            acc[10] = acc[10] + f10 * scale
                                            acc[11] = acc[11] + f11 * scale
                                            acc[12] = acc[12] + f12 * scale
                                            acc[13] = acc[13] + f13 * scale
                                            acc[14] = acc[14] + f14 * scale
                                            acc[15] = acc[15] + f15 * scale
                                if gidx < total_groups:
                                    if addend_addr != Int64(0):
                                        aw0 = ld_global_v4_u32(addend_addr + elem_off * Int64(2))
                                        aw1 = ld_global_v4_u32(addend_addr + elem_off * Int64(2) + Int64(16))
                                        for w in cutlass.range_constexpr(4):
                                            alo, ahi = unpack_bf16x2(aw0[w])
                                            acc[w * 2] = acc[w * 2] + alo
                                            acc[w * 2 + 1] = acc[w * 2 + 1] + ahi
                                            blo, bhi = unpack_bf16x2(aw1[w])
                                            acc[8 + w * 2] = acc[8 + w * 2] + blo
                                            acc[8 + w * 2 + 1] = acc[8 + w * 2 + 1] + bhi
                                    b0 = pack_f32x2_to_bf16x2(acc[0], acc[1])
                                    b1 = pack_f32x2_to_bf16x2(acc[2], acc[3])
                                    b2 = pack_f32x2_to_bf16x2(acc[4], acc[5])
                                    b3 = pack_f32x2_to_bf16x2(acc[6], acc[7])
                                    st_global_v4_u32(out_addr + elem_off * Int64(2), b0, b1, b2, b3)
                                    b4 = pack_f32x2_to_bf16x2(acc[8], acc[9])
                                    b5 = pack_f32x2_to_bf16x2(acc[10], acc[11])
                                    b6 = pack_f32x2_to_bf16x2(acc[12], acc[13])
                                    b7 = pack_f32x2_to_bf16x2(acc[14], acc[15])
                                    st_global_v4_u32(out_addr + elem_off * Int64(2) + Int64(16), b4, b5, b6, b7)
                            warp_base_g += warp_stride * Int32(16)

                # Zero-fill (or copy addend) for [t_live .. bucket_tokens)
                if bucket_tokens > t_live:
                    row_bytes = Int64(hidden_dim) * Int64(2)
                    zero_start = (Int64(t_live) * row_bytes) // Int64(PACK_BYTES)
                    zero_end = (Int64(bucket_tokens) * row_bytes) // Int64(PACK_BYTES)
                    zidx = zero_start + Int64(index)
                    while zidx < zero_end:
                        z_off = zidx * Int64(PACK_BYTES)
                        if addend_addr != Int64(0):
                            aw = ld_global_v4_u32(addend_addr + z_off)
                            st_global_v4_u32(out_addr + z_off, aw[0], aw[1], aw[2], aw[3])
                        else:
                            st_global_v4_u32(
                                out_addr + z_off,
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                        zidx += Int64(stride)

                fence_sc_gpu()
                cute.arch.sync_threads()
                if Int32(tidx) == Int32(0):
                    last = Int32(gdim) == Int32(1)
                    if Int32(gdim) != Int32(1):
                        prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                        last = (prior + Uint32(1)) == Uint32(gdim)
                        if last:
                            st_release_gpu_u32(tail_counter_ptr, Uint32(0))
                    if last:
                        fence_sc_sys()
                        st_release_sys_u64(ctrl_base + Int64(CTRL15_CREDIT), seq)
                        st_release_gpu_u64(seq_ptr, seq)

    return (
        c,
        _SendWaitLaunch,
        _HubScatterLaunch,
        _PeerRecvWaitLaunch,
        _PeerRecvUnpackLaunch,
        _PeerGatherSendLaunch,
        _HubGatherWaitLaunch,
        _HubGatherReduceLaunch,
    )


def _process_key(
    role: str,
    world_size: int,
    rank: int,
    hca_count: int,
    threads: int,
    wire_dtype: str,
    device_index: int,
) -> tuple[object, ...]:
    return (
        str(role),
        int(world_size),
        int(rank),
        int(hca_count),
        int(threads),
        str(wire_dtype),
        int(device_index),
    )


def is_launcher_prepared(
    role: str,
    world_size: int,
    rank: int,
    hca_count: int,
    threads: int,
    wire_dtype: str,
    device_index: int,
) -> bool:
    """Return whether this hub-and-spoke CuTe launcher bundle is already compiled."""
    return _process_key(role, world_size, rank, hca_count, threads, wire_dtype, device_index) in _PREPARED_LAUNCHERS


@dataclass(frozen=True)
class HubSpokeLaunchers:
    """Compiled CuTe launcher bundle for one rank's hub-and-spoke role."""

    role: str
    wire_dtype: str
    threads: int
    send_wait: Callable[..., None]
    hub_scatter_single: Callable[..., None] | None = None
    hub_scatter_multi: Callable[..., None] | None = None
    hub_gather_wait: Callable[..., None] | None = None
    hub_gather_single: Callable[..., None] | None = None
    hub_gather_multi: Callable[..., None] | None = None
    peer_recv_wait: Callable[..., None] | None = None
    peer_recv_single: Callable[..., None] | None = None
    peer_recv_multi: Callable[..., None] | None = None
    peer_gather_send_single: Callable[..., None] | None = None
    peer_gather_send_multi: Callable[..., None] | None = None

    @property
    def __b12x_dependencies__(self) -> tuple[object, ...]:
        return tuple(
            fn
            for fn in (
                self.send_wait,
                self.hub_scatter_single,
                self.hub_scatter_multi,
                self.hub_gather_wait,
                self.hub_gather_single,
                self.hub_gather_multi,
                self.peer_recv_wait,
                self.peer_recv_single,
                self.peer_recv_multi,
                self.peer_gather_send_single,
                self.peer_gather_send_multi,
            )
            if fn is not None
        )


def get_hub_spoke_launchers(
    world_size: int,
    rank: int,
    hca_count: int,
    threads: int,
    wire_dtype: str,
    device_index: int,
) -> HubSpokeLaunchers:
    """Compile and return the CUDA-graph-capturable CuTe launchers for ``rank``."""
    wire_format_code(wire_dtype)
    if not (2 <= int(world_size) <= ROCE_MAX_PEERS):
        raise ValueError(f"world_size must be in 2..{ROCE_MAX_PEERS}, got {world_size}")
    if not (0 <= int(rank) < int(world_size)):
        raise ValueError(f"rank {rank} out of range for world_size={world_size}")
    if not (1 <= int(hca_count) <= ROCE_MAX_RAILS):
        raise ValueError(f"hca_count must be in 1..{ROCE_MAX_RAILS}, got {hca_count}")
    if int(threads) % 32 != 0 or not (32 <= int(threads) <= 1024):
        raise ValueError(f"threads must be a multiple of 32 in 32..1024, got {threads}")

    (
        c,
        SendWaitLaunch,
        HubScatterLaunch,
        PeerRecvWaitLaunch,
        PeerRecvUnpackLaunch,
        PeerGatherSendLaunch,
        HubGatherWaitLaunch,
        HubGatherReduceLaunch,
    ) = _build_cute_launch_classes()
    KernelCompileSpec = c["KernelCompileSpec"]
    b12x_compile = c["b12x_compile"]
    attach_programs = c["attach_programs"]
    raise_if_frozen = c["raise_if_kernel_resolution_frozen"]
    current_cuda_stream = c["current_cuda_stream"]
    require_min_compute_sms = c["require_min_compute_sms"]

    role = "hub" if int(rank) == 0 else "peer"
    cache_key = (
        role,
        int(world_size),
        int(rank),
        int(hca_count),
        int(threads),
        str(wire_dtype),
        HUB_SPOKE_COMPILE_VERSION,
    )
    stream = current_cuda_stream()

    def _compile(tag: str, launch_obj, *sample_args):
        raise_if_frozen("cute.compile", target=launch_obj, cache_key=(tag, *cache_key))
        raw = b12x_compile(
            launch_obj,
            *sample_args,
            stream,
            compile_spec=KernelCompileSpec.from_key(
                f"comm.roce.hub_spoke.{tag}", ROCE_ABI_VERSION_16, cache_key
            ),
        )

        def _wrap(*args, grid_x: int = 1):
            launch_stream = current_cuda_stream()
            # Multi-CTA data kernels do not spin across CTAs (wait runs in a separate 1-CTA kernel
            # and completion uses an atomic_add last-block epilogue), so grid_x may exceed SMs.
            if not tag.endswith("_multi"):
                require_min_compute_sms(int(grid_x), stream=launch_stream, owner=f"RoCE hub-spoke {tag}")
            raw(*args, launch_stream)

        return attach_programs(_wrap, raw)

    send_wait_raw = _compile(
        "send_wait", SendWaitLaunch(rank), 16, 16, 16, 16, 1, 0
    )

    def send_wait(ctrl_base, seq_ptr, failed_ptr, poison_ptr, spin_limit, poll_backoff_ns):
        send_wait_raw(ctrl_base, seq_ptr, failed_ptr, poison_ptr, spin_limit, poll_backoff_ns, grid_x=1)

    if role == "hub":
        sc_single_raw = _compile(
            "hub_scatter_single",
            HubScatterLaunch(world_size, threads, wire_dtype, True),
            16, 16, 16, 0, 1, 1, 512, 6, 0, 16, 16, 4096, 16, 16, 16, 16, 1, 0, 1,
        )
        sc_multi_raw = _compile(
            "hub_scatter_multi",
            HubScatterLaunch(world_size, threads, wire_dtype, False),
            16, 16, 16, 0, 1, 1, 512, 6, 0, 16, 16, 4096, 16, 16, 16, 16, 1, 0, 2,
        )
        gw_raw = _compile(
            "hub_gather_wait",
            HubGatherWaitLaunch(world_size, hca_count),
            16, 16, 16, 4096, 16, 16, 16, 16, 1, 0,
        )
        gr_single_raw = _compile(
            "hub_gather_single",
            HubGatherReduceLaunch(world_size, hca_count, threads, wire_dtype, True),
            16, 0, 1, 1, 512, 16, 16, 16, 4096, 16, 16, 16, 16, 16, 1, 0, 1,
        )
        gr_multi_raw = _compile(
            "hub_gather_multi",
            HubGatherReduceLaunch(world_size, hca_count, threads, wire_dtype, False),
            16, 0, 1, 1, 512, 16, 16, 16, 4096, 16, 16, 16, 16, 16, 1, 0, 2,
        )
        bundle = HubSpokeLaunchers(
            role=role,
            wire_dtype=wire_dtype,
            threads=int(threads),
            send_wait=send_wait,
            hub_scatter_single=lambda *args: sc_single_raw(*args, 1, grid_x=1),
            hub_scatter_multi=lambda *args, grid_x=2: sc_multi_raw(*args, int(grid_x), grid_x=int(grid_x)),
            hub_gather_wait=lambda *args: gw_raw(*args, grid_x=1),
            hub_gather_single=lambda *args: gr_single_raw(*args, 1, grid_x=1),
            hub_gather_multi=lambda *args, grid_x=2: gr_multi_raw(*args, int(grid_x), grid_x=int(grid_x)),
        )
    else:
        rw_raw = _compile(
            "peer_recv_wait",
            PeerRecvWaitLaunch(rank, hca_count),
            16, 16, 16, 4096, 16, 16, 16, 0, 16, 1, 0,
        )
        ru_single_raw = _compile(
            "peer_recv_single",
            PeerRecvUnpackLaunch(rank, hca_count, threads, wire_dtype, True),
            16, 16, 16, 0, 1, 512, 6, 16, 16, 16, 4096, 16, 16, 16, 16, 16, 1, 0, 1,
        )
        ru_multi_raw = _compile(
            "peer_recv_multi",
            PeerRecvUnpackLaunch(rank, hca_count, threads, wire_dtype, False),
            16, 16, 16, 0, 1, 512, 6, 16, 16, 16, 4096, 16, 16, 16, 16, 16, 1, 0, 2,
        )
        gs_single_raw = _compile(
            "peer_gather_send_single",
            PeerGatherSendLaunch(rank, threads, wire_dtype, True),
            16, 0, 1, 1, 512, 0, 16, 16, 4096, 16, 16, 16, 16, 1, 0, 1,
        )
        gs_multi_raw = _compile(
            "peer_gather_send_multi",
            PeerGatherSendLaunch(rank, threads, wire_dtype, False),
            16, 0, 1, 1, 512, 0, 16, 16, 4096, 16, 16, 16, 16, 1, 0, 2,
        )
        bundle = HubSpokeLaunchers(
            role=role,
            wire_dtype=wire_dtype,
            threads=int(threads),
            send_wait=send_wait,
            peer_recv_wait=lambda *args: rw_raw(*args, grid_x=1),
            peer_recv_single=lambda *args: ru_single_raw(*args, 1, grid_x=1),
            peer_recv_multi=lambda *args, grid_x=2: ru_multi_raw(*args, int(grid_x), grid_x=int(grid_x)),
            peer_gather_send_single=lambda *args: gs_single_raw(*args, 1, grid_x=1),
            peer_gather_send_multi=lambda *args, grid_x=2: gs_multi_raw(*args, int(grid_x), grid_x=int(grid_x)),
        )

    _PREPARED_LAUNCHERS.add(
        _process_key(role, world_size, rank, hca_count, threads, wire_dtype, device_index)
    )
    return bundle


__all__ = [
    "Abi16Layout",
    "AfdPacketHeader",
    "CTRL15_CREDIT",
    "CTRL15_ERROR",
    "CTRL15_ERROR_HCA",
    "CTRL15_ERROR_KIND",
    "CTRL15_ERROR_PEER",
    "CTRL15_PIPE_DONE",
    "CTRL15_SEQ",
    "CTRL15_SLOT_KIND",
    "CTRL15_SLOT_NBYTES",
    "CTRL16_HUB_RANK",
    "CTRL16_PEER_NBYTES",
    "CTRL16_PEER_OFFSET",
    "CTRL16_PROXY_ABORT",
    "DEFAULT_SPIN_LIMIT",
    "ERROR_KIND_PROXY_ABORT",
    "ERROR_KIND_TIMEOUT",
    "FP8_GROUP_SIZE",
    "HUB_SPOKE_COMPILE_VERSION",
    "HubSpokeLaunchers",
    "KIND_HUB_SPOKE_GATHER",
    "KIND_HUB_SPOKE_SCATTER",
    "PACKET_HEADER_BYTES",
    "PACKET_HEADER_STRUCT",
    "PACK_BYTES",
    "PAYLOAD_FORMAT_BF16",
    "PAYLOAD_FORMAT_FP8_E4M3_UE8M0",
    "PacketLayout",
    "ROCE_ABI_VERSION_16",
    "ROCE_CTRL_BYTES",
    "ROCE_FLAG_STRIDE",
    "ROCE_MAX_PEERS",
    "ROCE_MAX_RAILS",
    "ROCE_SLOTS",
    "SLOT_ALIGNMENT",
    "WIRE_DTYPES",
    "align_up",
    "compute_abi16_layout",
    "compute_slot_bytes",
    "credit_ctrl_off",
    "flag_byte_offset",
    "fp8_groups_per_row",
    "gather_packet_layout",
    "get_hub_spoke_launchers",
    "hidden_row_wire_bytes",
    "is_launcher_prepared",
    "pack_gather_packet",
    "pack_scatter_packet",
    "peer_nbytes_ctrl_off",
    "peer_offset_ctrl_off",
    "recv_slot_offset",
    "scatter_packet_layout",
    "send_slot_offset",
    "unpack_gather_packet",
    "unpack_scatter_packet",
    "wire_format_code",
]
