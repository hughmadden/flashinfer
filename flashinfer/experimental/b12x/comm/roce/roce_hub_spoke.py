"""ABI-16 hub-and-spoke RoCE transport runtime.

Owns the pinned host/device staging region (registered with ``core_storage``
when supplied), persistent GPU-side zero-based monotonic ``u64`` completed-epoch
counters (``_scatter_seq``, ``_gather_seq`` inside ``_state_buf``; ``0`` means
next wire sequence is ``1``), and an ABI-16 star proxy constructed via
``proxy_factory``.

Hub (``rank == 0``) calls ``begin_scatter`` / ``finish_gather`` (or
``scatter_gather``).  Compute peers (``rank in 1..world_size-1``) call
``peer_recv`` / ``peer_gather_send``.  ``dispatch`` / ``combine`` and
``prepare_hub_spoke`` connect cleanly to ``plan_hub_spoke``.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

import torch
import torch.distributed as dist

from ._hub_spoke_cute import (
    CTRL15_ERROR,
    CTRL15_ERROR_HCA,
    CTRL15_ERROR_KIND,
    CTRL15_ERROR_PEER,
    CTRL15_SEQ,
    CTRL16_PROXY_ABORT,
    DEFAULT_SPIN_LIMIT,
    ERROR_KIND_PROXY_ABORT,
    FP8_GROUP_SIZE,
    PACK_BYTES,
    ROCE_ABI_VERSION_16,
    ROCE_CTRL_BYTES,
    SLOT_ALIGNMENT,
    WIRE_DTYPES,
    Abi16Layout,
    HubSpokeLaunchers,
    compute_abi16_layout,
    compute_slot_bytes,
    get_hub_spoke_launchers,
    wire_format_code,
)
from ._hub_spoke_tuning import (
    COPY_BLOCKS_CANDIDATES,
    COPY_THREADS_CANDIDATES,
    POLL_BACKOFF_NS_CANDIDATES,
    RAIL_MODES,
    RoceHubSpokeConfig,
)
from ._routes import local_endpoints, plan_routes

# Byte offsets within ``_state_buf`` (GPU-resident scratch words for CUDA-graph safety).
_STATE_POISON_OFF = 0
_STATE_SCATTER_FAILED_OFF = 8
_STATE_RECV_FAILED_OFF = 16
_STATE_RECV_TLIVE_OFF = 24
_STATE_GATHER_SEND_FAILED_OFF = 32
_STATE_GATHER_REDUCE_FAILED_OFF = 40
_STATE_GATHER_TLIVE_OFF = 48
_STATE_SCATTER_STAGE_CTR_OFF = 56
_STATE_RECV_TAIL_CTR_OFF = 60
_STATE_GATHER_SEND_STAGE_CTR_OFF = 64
_STATE_GATHER_REDUCE_TAIL_CTR_OFF = 68
_STATE_SCATTER_EPOCH_OFF = 72
_STATE_GATHER_EPOCH_OFF = 80
_STATE_BUF_BYTES = 128


def _normalize_device(device: torch.device | int | str) -> torch.device:
    if isinstance(device, int):
        return torch.device("cuda", device)
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
    return dev


def _validate_hidden_alignment(hidden_size: int, wire_dtype: str) -> None:
    if hidden_size <= 0 or hidden_size % 8 != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of 8 (16B BF16 rows), got {hidden_size}"
        )
    if wire_dtype == "fp8" and hidden_size % FP8_GROUP_SIZE != 0:
        raise ValueError(
            f"wire_dtype='fp8' requires hidden_size divisible by {FP8_GROUP_SIZE}, got {hidden_size}"
        )


def _exchange_objects(local: object, group: Any, world_size: int) -> list[object]:
    gathered: list[object] = [None] * world_size
    dist.all_gather_object(gathered, local, group=group)
    return gathered


def _star_routes(rank: int, world_size: int, rail_count: int) -> list[list[tuple[int, int]]]:
    routes: list[list[tuple[int, int]]] = [[] for _ in range(world_size)]
    if rank == 0:
        for peer in range(1, world_size):
            routes[peer] = [(r, r) for r in range(rail_count)]
    else:
        routes[0] = [(r, r) for r in range(rail_count)]
    return routes


def _plan_star_routes(
    all_endpoints: Sequence[Sequence[Any]],
    rank: int,
    world_size: int,
    rail_count: int,
    *,
    hub_rank: int = 0,
) -> list[list[tuple[int, int]]]:
    """Plan subnet-aware star routes, falling back to index pairing without endpoint metadata."""
    if (
        len(all_endpoints) == world_size
        and all(bool(eps) for eps in all_endpoints)
        and all(getattr(ep, "ipv4", None) is not None for eps in all_endpoints for ep in eps)
    ):
        planned = plan_routes(all_endpoints, rank, rail_count)
        routes: list[list[tuple[int, int]]] = [[] for _ in range(world_size)]
        if rank == hub_rank:
            for peer in range(world_size):
                if peer != hub_rank:
                    routes[peer] = list(planned[peer])
        else:
            routes[hub_rank] = list(planned[hub_rank])
        return routes
    return _star_routes(rank, world_size, rail_count)


def _resolve_stream_context(device: torch.device, stream: object):
    if stream is not None and device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.stream(stream)
    return contextlib.nullcontext()


def _device_context(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(device)
    return contextlib.nullcontext()


class RoceHubSpokeRuntime:
    """Caller-owned ABI-16 hub-and-spoke RoCE transport runtime."""

    abi_version: int = ROCE_ABI_VERSION_16
    proxy_abi_version: int = ROCE_ABI_VERSION_16
    topology: str = "hub_spoke"
    hub_rank: int = 0
    supports_gather_addend: bool = True
    masks_invalid_routes: bool = True

    def __init__(
        self,
        group: Any,
        device: torch.device | int | str,
        *,
        max_tokens: int,
        hidden_size: int,
        topk: int = 6,
        rank: int = 0,
        world_size: int = 3,
        hca_names: Sequence[str] = (),
        gid_index: int | Sequence[int] | None = None,
        traffic_class: int = 0,
        lanes: int = 1,
        wire_dtype: str = "bf16",
        core_storage: Any = None,
        proxy_factory: Callable[..., Any] | None = None,
        copy_threads: int = 256,
        copy_blocks: int = 8,
        copy_blocks_schedule: Sequence[tuple[int, int]] | None = None,
        poll_backoff_ns: int = 0,
        rail_mode: str | None = None,
        spin_limit: int = DEFAULT_SPIN_LIMIT,
        region_allocator: Callable[[int], torch.Tensor] | None = None,
        launcher_factory: Callable[..., HubSpokeLaunchers] | None = None,
    ) -> None:
        if int(max_tokens) <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        if int(topk) <= 0:
            raise ValueError(f"topk must be positive, got {topk}")
        if not (2 <= int(world_size) <= 16):
            raise ValueError(f"world_size must be in 2..16, got {world_size}")
        if not (0 <= int(rank) < int(world_size)):
            raise ValueError(f"rank {rank} out of range for world_size={world_size}")
        if isinstance(traffic_class, bool) or not (0 <= int(traffic_class) <= 255):
            raise ValueError(f"traffic_class must be in 0..255, got {traffic_class!r}")
        if int(lanes) < 1:
            raise ValueError(f"lanes must be >= 1, got {lanes}")
        wire_format_code(wire_dtype)
        _validate_hidden_alignment(int(hidden_size), wire_dtype)
        if int(copy_threads) not in COPY_THREADS_CANDIDATES:
            raise ValueError(f"copy_threads must be in {COPY_THREADS_CANDIDATES}, got {copy_threads}")
        if int(copy_blocks) not in COPY_BLOCKS_CANDIDATES:
            raise ValueError(f"copy_blocks must be in {COPY_BLOCKS_CANDIDATES}, got {copy_blocks}")
        self.copy_blocks_schedule: tuple[tuple[int, int], ...] | None = (
            self._normalize_copy_blocks_schedule(copy_blocks_schedule)
        )
        if int(poll_backoff_ns) not in POLL_BACKOFF_NS_CANDIDATES:
            raise ValueError(
                f"poll_backoff_ns must be in {POLL_BACKOFF_NS_CANDIDATES}, got {poll_backoff_ns}"
            )

        self.group = group
        self.device = _normalize_device(device)
        self.max_tokens = int(max_tokens)
        self.hidden_size = int(hidden_size)
        self.topk = int(topk)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.hca_names = tuple(str(h) for h in hca_names)
        if isinstance(gid_index, int) and not isinstance(gid_index, bool):
            self.gid_indices: tuple[int, ...] = (int(gid_index),) * max(1, len(self.hca_names))
            self.gid_index: int | None = int(gid_index)
        elif gid_index is not None:
            self.gid_indices = tuple(int(g) for g in gid_index)
            self.gid_index = self.gid_indices[0] if self.gid_indices else None
        else:
            self.gid_indices = ()
            self.gid_index = None
        self.traffic_class = int(traffic_class)
        self.lanes = int(lanes)
        self.wire_dtype = str(wire_dtype)
        self.spin_limit = int(spin_limit)
        self.core_storage = core_storage
        self._launcher_factory = launcher_factory
        self._lock = threading.Lock()
        self._closed = False
        self._proxy: Any = None
        self._launchers: HubSpokeLaunchers | None = None
        self._p8_fused_launchers: Any = None

        self.hca_count = max(1, min(2, len(self.hca_names))) if self.hca_names else 1
        self.rail_count = self.hca_count
        default_rail = "dual_stripe" if self.rail_count >= 2 else "single_rail"
        chosen_rail = default_rail if rail_mode is None else str(rail_mode)
        if chosen_rail not in RAIL_MODES or (chosen_rail == "dual_stripe" and self.rail_count < 2):
            raise ValueError(f"rail_mode {chosen_rail!r} is ineligible for hca_count={self.hca_count}")

        self.selected_config = RoceHubSpokeConfig(
            backend="native",
            copy_threads=int(copy_threads),
            copy_blocks=int(copy_blocks),
            rail_mode=chosen_rail,
            poll_backoff_ns=int(poll_backoff_ns),
            transfer_path="sm_copy",
            wire_dtype=self.wire_dtype,
        )

        # Size slot_bytes for the worst-case wire format so config switches never reallocate.
        self._slot_bytes = compute_slot_bytes(self.max_tokens, self.hidden_size, self.topk)
        self._layout: Abi16Layout = compute_abi16_layout(self.world_size, self._slot_bytes)

        self._host_region_handle: Any = None
        self._region: torch.Tensor = self._allocate_region(region_allocator)
        self._region_ptr = int(self._region.data_ptr())
        self._recv_base = self._region_ptr + self._layout.recv_off
        self._flag_base = self._region_ptr + self._layout.flag_off
        self._send_base = self._region_ptr + self._layout.send_off
        self._ctrl_base = self._region_ptr + self._layout.ctrl_off

        ctrl_off = self._layout.ctrl_off
        self._ctrl_u64 = self._region[ctrl_off : ctrl_off + ROCE_CTRL_BYTES].view(torch.uint64)
        self._ctrl_u32 = self._region[ctrl_off : ctrl_off + ROCE_CTRL_BYTES].view(torch.uint32)
        self._ctrl_u64_np = self._ctrl_u64.numpy()
        self._ctrl_u32_np = self._ctrl_u32.numpy()

        # Persistent GPU-side zero-based monotonic u64 completed-epoch counters
        # stored inside ``_state_buf`` so zeroing ``counters`` on export/restore
        # resets cleanly to next wire sequence 1.
        seq_device = self.device if (self.device.type == "cuda" and torch.cuda.is_available()) else torch.device("cpu")
        with _device_context(self.device):
            self._state_buf = torch.zeros((_STATE_BUF_BYTES,), dtype=torch.uint8, device=seq_device)
            self._scatter_seq = self._state_buf[
                _STATE_SCATTER_EPOCH_OFF : _STATE_SCATTER_EPOCH_OFF + 8
            ].view(torch.uint64)
            self._gather_seq = self._state_buf[
                _STATE_GATHER_EPOCH_OFF : _STATE_GATHER_EPOCH_OFF + 8
            ].view(torch.uint64)

        self._host_scatter_seq = 1
        self._host_gather_seq = 1

        state_ptr = int(self._state_buf.data_ptr())
        self._poison_ptr = state_ptr + _STATE_POISON_OFF
        self._scatter_failed_ptr = state_ptr + _STATE_SCATTER_FAILED_OFF
        self._recv_failed_ptr = state_ptr + _STATE_RECV_FAILED_OFF
        self._recv_tlive_ptr = state_ptr + _STATE_RECV_TLIVE_OFF
        self._gather_send_failed_ptr = state_ptr + _STATE_GATHER_SEND_FAILED_OFF
        self._gather_reduce_failed_ptr = state_ptr + _STATE_GATHER_REDUCE_FAILED_OFF
        self._gather_tlive_ptr = state_ptr + _STATE_GATHER_TLIVE_OFF
        self._scatter_stage_ctr_ptr = state_ptr + _STATE_SCATTER_STAGE_CTR_OFF
        self._recv_tail_ctr_ptr = state_ptr + _STATE_RECV_TAIL_CTR_OFF
        self._gather_send_stage_ctr_ptr = state_ptr + _STATE_GATHER_SEND_STAGE_CTR_OFF
        self._gather_reduce_tail_ctr_ptr = state_ptr + _STATE_GATHER_REDUCE_TAIL_CTR_OFF

        self.routes: list[list[tuple[int, int]]] = _star_routes(
            self.rank, self.world_size, self.rail_count
        )
        self.peer_layouts: list[dict[str, int]] = [
            {
                "recv_off": self._layout.recv_off,
                "flag_off": self._layout.flag_off,
                "credit_off": self._layout.credit_off,
                "slot_bytes": self._slot_bytes,
                "recv_region_len": self._layout.recv_region_len,
            }
            for _ in range(self.world_size)
        ]

        if proxy_factory is None:
            raise RuntimeError(
                "RoceHubSpokeRuntime requires an ABI-16 proxy_factory (star=True, "
                "KIND_HUB_SPOKE_SCATTER/GATHER); the bundled C proxy is ABI-15 only"
            )
        self._proxy = proxy_factory(
            world_size=self.world_size,
            rank=self.rank,
            hca_names=self.hca_names,
            gid_index=self.gid_indices if self.gid_indices else 0,
            region_ptr=self._region_ptr,
            region_bytes=self._layout.total_bytes,
            slot_bytes=self._slot_bytes,
            pipe_bytes=0,
            varlen_bytes=0,
            star=True,
            traffic_class=self.traffic_class,
            lanes=self.lanes,
        )
        self._connect_proxy_if_needed()

        if self.core_storage is not None and hasattr(self.core_storage, "transports"):
            self.core_storage.transports.append(self)

    def _allocate_region(
        self, region_allocator: Callable[[int], torch.Tensor] | None
    ) -> torch.Tensor:
        nbytes = self._layout.total_bytes
        if region_allocator is not None:
            region = region_allocator(nbytes)
            if (
                region.device.type != "cpu"
                or region.dtype != torch.uint8
                or region.numel() < nbytes
                or not region.is_contiguous()
                or int(region.data_ptr()) % SLOT_ALIGNMENT != 0
            ):
                raise ValueError(
                    "region_allocator must return a contiguous, page-aligned CPU uint8 "
                    f"tensor of at least {nbytes} bytes"
                )
            sliced = region[:nbytes]
            sliced.zero_()
            return sliced
        if self.core_storage is not None and callable(
            getattr(self.core_storage, "host_allocate", None)
        ):
            handle = self.core_storage.host_allocate(
                f"roce_hub_spoke_r{self.rank}", (nbytes,), torch.uint8
            )
            self._host_region_handle = handle
            tensor = handle.tensor if hasattr(handle, "tensor") else handle
            sliced = tensor[:nbytes]
            sliced.zero_()
            return sliced
        if self.device.type == "cuda" and torch.cuda.is_available():
            return torch.zeros((nbytes,), dtype=torch.uint8, pin_memory=True)
        return torch.zeros((nbytes,), dtype=torch.uint8)

    def _connect_proxy_if_needed(self) -> None:
        proxy = self._proxy
        if proxy is None:
            return
        if not (
            callable(getattr(proxy, "local_blob", None))
            and callable(getattr(proxy, "connect", None))
        ):
            return
        if self.group is None or not (dist.is_available() and dist.is_initialized()):
            return
        blob = proxy.local_blob()
        local_layout = self.peer_layouts[self.rank]
        local_eps: tuple[Any, ...] = ()
        if self.hca_names:
            try:
                eps = local_endpoints(
                    self.hca_names,
                    self.gid_indices if self.gid_indices else 0,
                )
                if eps and all(getattr(ep, "ipv4", None) is not None for ep in eps):
                    local_eps = tuple(eps)
            except (OSError, ValueError, RuntimeError):
                local_eps = ()
        gathered = _exchange_objects(
            (blob, local_layout, self.hca_count, local_eps), self.group, self.world_size
        )
        blobs = [item[0] for item in gathered]
        self.peer_layouts = [dict(item[1]) for item in gathered]
        self.rail_count = min(self.rail_count, *(int(item[2]) for item in gathered))
        all_endpoints = [tuple(item[3]) if len(item) >= 4 else () for item in gathered]
        self.routes = _plan_star_routes(
            all_endpoints,
            self.rank,
            self.world_size,
            self.rail_count,
            hub_rank=self.hub_rank,
        )
        proxy.connect(blobs, self.routes)
        set_layouts = getattr(proxy, "set_peer_layouts", None)
        if callable(set_layouts):
            set_layouts(self.peer_layouts)
        start = getattr(proxy, "start", None)
        if callable(start):
            start()

    # -- preparation / health / spec ------------------------------------------

    def prepare_hub_spoke(self, config: RoceHubSpokeConfig) -> HubSpokeLaunchers | None:
        """Record selected ``RoceHubSpokeConfig`` and compile/load CuTe launchers."""
        if not isinstance(config, RoceHubSpokeConfig):
            raise TypeError("prepare_hub_spoke requires RoceHubSpokeConfig")
        wire_format_code(config.wire_dtype)
        _validate_hidden_alignment(self.hidden_size, config.wire_dtype)
        if config.copy_threads not in COPY_THREADS_CANDIDATES:
            raise ValueError(f"unsupported copy_threads {config.copy_threads!r}")
        if config.copy_blocks not in COPY_BLOCKS_CANDIDATES:
            raise ValueError(f"unsupported copy_blocks {config.copy_blocks!r}")
        if config.poll_backoff_ns not in POLL_BACKOFF_NS_CANDIDATES:
            raise ValueError(f"unsupported poll_backoff_ns {config.poll_backoff_ns!r}")
        if config.rail_mode not in RAIL_MODES:
            raise ValueError(f"unsupported rail_mode {config.rail_mode!r}")
        if config.rail_mode == "dual_stripe" and self.rail_count < 2:
            raise ValueError(f"rail_mode='dual_stripe' requires at least 2 rails, got {self.rail_count}")

        self.selected_config = config
        self.wire_dtype = config.wire_dtype
        if self._launcher_factory is not None:
            self._launchers = self._launcher_factory(
                self.world_size,
                self.rank,
                self.rail_count,
                config.copy_threads,
                config.wire_dtype,
                self.device.index or 0,
            )
            return self._launchers
        if self.device.type == "cuda" and torch.cuda.is_available():
            with _device_context(self.device):
                self._launchers = get_hub_spoke_launchers(
                    self.world_size,
                    self.rank,
                    self.rail_count,
                    config.copy_threads,
                    config.wire_dtype,
                    self.device.index or 0,
                )
        return self._launchers

    def _ensure_launchers(self) -> HubSpokeLaunchers:
        if self._launchers is None:
            self.prepare_hub_spoke(self.selected_config)
        if self._launchers is None:
            raise RuntimeError(
                "hub-and-spoke CuTe launchers are unavailable without CUDA or launcher_factory"
            )
        return self._launchers

    def _ensure_p8_fused_launchers(self) -> Any:
        if self.wire_dtype != "fp8":
            raise RuntimeError(
                f"fused P8 wire launchers require wire_dtype='fp8', got {self.wire_dtype!r}"
            )
        if self.rank == self.hub_rank:
            raise RuntimeError("fused P8 wire launchers are for compute peers only")
        if self._p8_fused_launchers is None:
            from ._hub_spoke_p8_fused import get_p8_fused_launchers

            with _device_context(self.device):
                self._p8_fused_launchers = get_p8_fused_launchers(
                    self.world_size,
                    self.rank,
                    self.hca_count,
                    self.topk,
                    self.device.index or 0,
                )
        return self._p8_fused_launchers

    def _resolve_p8_fused_grid(self, token_limit: int, grid_x: int | None) -> int:
        if grid_x is not None:
            g = int(grid_x)
            if g < 1:
                raise ValueError(f"grid_x must be >= 1, got {grid_x}")
            return g
        blocks = max(1, int(token_limit) * max(1, self.hidden_size // 512))
        return min(blocks, 192)

    def peer_recv_p8_prepack(
        self,
        packed_a: torch.Tensor,
        scale_flat: torch.Tensor,
        gate_up_suh: torch.Tensor,
        topk_ids_out: torch.Tensor,
        topk_weights_out: torch.Tensor,
        num_valid_tokens_out: torch.Tensor | None = None,
        *,
        input_mode: str = "rp2",
        rp2_stride: int = 0,
        layer_idx: int = 0,
        max_tokens: int | None = None,
        grid_x: int | None = None,
        stream: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Peer-side fused FP8 receive -> P8 H512/suh/H128/MXFP8 prepack (zero BF16 round-trip)."""
        del layer_idx
        if input_mode not in ("rp2", "1plane"):
            raise ValueError(f"input_mode must be 'rp2' or '1plane', got {input_mode!r}")
        with self._lock:
            self._assert_not_closed()
            if self.rank == self.hub_rank:
                raise RuntimeError(f"peer_recv_p8_prepack requires non-hub rank, got {self.rank}")
            if self.wire_dtype != "fp8":
                raise RuntimeError("peer_recv_p8_prepack requires wire_dtype='fp8'")
            if topk_ids_out.dim() != 2 or topk_ids_out.dtype != torch.int32 or not topk_ids_out.is_contiguous():
                raise ValueError("topk_ids_out must be a contiguous 2D int32 tensor")
            if topk_weights_out.dim() != 2 or topk_weights_out.dtype != torch.float32 or not topk_weights_out.is_contiguous():
                raise ValueError("topk_weights_out must be a contiguous 2D float32 tensor")
            nv_out_addr = self._validate_num_valid(num_valid_tokens_out)
            token_limit = (
                self.max_tokens
                if max_tokens is None
                else min(int(max_tokens), int(topk_ids_out.shape[0]))
            )
            base_launchers = self._ensure_launchers()
            fused = self._ensure_p8_fused_launchers()
            cfg = self.selected_config
            self._host_scatter_seq += 1

            with _device_context(self.device), _resolve_stream_context(self.device, stream):
                args = (
                    int(packed_a.data_ptr()),
                    int(scale_flat.data_ptr()),
                    int(gate_up_suh.data_ptr()),
                    int(rp2_stride),
                    int(topk_ids_out.data_ptr()),
                    int(topk_weights_out.data_ptr()),
                    nv_out_addr,
                    token_limit,
                    self.hidden_size,
                    self.topk,
                    self._recv_base,
                    self._flag_base,
                    self._ctrl_base,
                    self._slot_bytes,
                    int(self._scatter_seq.data_ptr()),
                    self._recv_tail_ctr_ptr,
                    self._recv_failed_ptr,
                    self._recv_tlive_ptr,
                    self._poison_ptr,
                    self.spin_limit,
                    cfg.poll_backoff_ns,
                )
                gx = self._resolve_p8_fused_grid(token_limit, grid_x)
                if gx == 1:
                    fn = fused.peer_recv_p8_rp2_single if input_mode == "rp2" else fused.peer_recv_p8_1plane_single
                    fn(*args)
                else:
                    base_launchers.peer_recv_wait(
                        self._recv_base,
                        self._flag_base,
                        self._ctrl_base,
                        self._slot_bytes,
                        int(self._scatter_seq.data_ptr()),
                        self._recv_failed_ptr,
                        self._recv_tlive_ptr,
                        nv_out_addr,
                        self._poison_ptr,
                        self.spin_limit,
                        cfg.poll_backoff_ns,
                    )
                    fn = fused.peer_recv_p8_rp2_multi if input_mode == "rp2" else fused.peer_recv_p8_1plane_multi
                    fn(*args, grid_x=gx)
            return topk_ids_out, topk_weights_out, num_valid_tokens_out

    def peer_gather_send_p8_coupled(
        self,
        route_output: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        down_svh: torch.Tensor,
        *,
        fp16_route_output: bool = False,
        num_experts: int,
        num_valid_tokens: torch.Tensor | None = None,
        layer_idx: int = 0,
        max_tokens: int | None = None,
        grid_x: int | None = None,
        stream: object = None,
    ) -> int:
        """Peer-side fused P8 deterministic top-k/H512 reduction -> FP8 RoCE send."""
        with self._lock:
            self._assert_not_closed()
            if self.rank == self.hub_rank:
                raise RuntimeError(f"peer_gather_send_p8_coupled requires non-hub rank, got {self.rank}")
            if self.wire_dtype != "fp8":
                raise RuntimeError("peer_gather_send_p8_coupled requires wire_dtype='fp8'")
            if topk_ids.dim() != 2 or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
                raise ValueError("topk_ids must be a contiguous 2D int32 tensor")
            if topk_weights.dim() != 2 or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
                raise ValueError("topk_weights must be a contiguous 2D float32 tensor")
            nv_addr = self._validate_num_valid(num_valid_tokens)
            token_limit = (
                int(topk_ids.shape[0])
                if max_tokens is None
                else min(int(max_tokens), int(topk_ids.shape[0]))
            )
            base_launchers = self._ensure_launchers()
            fused = self._ensure_p8_fused_launchers()
            cfg = self.selected_config
            seq_handle = self._host_gather_seq
            self._host_gather_seq += 1

            with _device_context(self.device), _resolve_stream_context(self.device, stream):
                args = (
                    int(route_output.data_ptr()),
                    int(topk_ids.data_ptr()),
                    int(topk_weights.data_ptr()),
                    int(down_svh.data_ptr()),
                    int(num_experts),
                    nv_addr,
                    token_limit,
                    self.max_tokens,
                    self.hidden_size,
                    int(layer_idx),
                    self._send_base,
                    self._ctrl_base,
                    self._slot_bytes,
                    int(self._gather_seq.data_ptr()),
                    self._gather_send_stage_ctr_ptr,
                    self._gather_send_failed_ptr,
                    self._poison_ptr,
                    self.spin_limit,
                    cfg.poll_backoff_ns,
                )
                gx = self._resolve_p8_fused_grid(token_limit, grid_x)
                if gx == 1:
                    fn = fused.peer_gather_p8_fp16_single if fp16_route_output else fused.peer_gather_p8_fp32_single
                    fn(*args)
                else:
                    base_launchers.send_wait(
                        self._ctrl_base,
                        int(self._gather_seq.data_ptr()),
                        self._gather_send_failed_ptr,
                        self._poison_ptr,
                        self.spin_limit,
                        cfg.poll_backoff_ns,
                    )
                    fn = fused.peer_gather_p8_fp16_multi if fp16_route_output else fused.peer_gather_p8_fp32_multi
                    fn(*args, grid_x=gx)
            return seq_handle

    def check_health(self) -> None:
        """Raise if the proxy failed, aborted, or a kernel wait timed out."""
        if self._closed:
            raise RuntimeError("RoceHubSpokeRuntime is closed")
        if self._proxy is not None and callable(getattr(self._proxy, "failed", None)):
            if self._proxy.failed():
                err_fn = getattr(self._proxy, "error", None)
                msg = err_fn() if callable(err_fn) else "unknown proxy error"
                raise RuntimeError(f"RoCE hub-and-spoke proxy failed: {msg}")
        abort_code = int(self._ctrl_u64_np[CTRL16_PROXY_ABORT // 8])
        if abort_code != 0:
            raise RuntimeError(
                f"RoCE hub-and-spoke proxy aborted (code={abort_code}) on rank {self.rank}"
            )
        failed_seq = int(self._ctrl_u64_np[CTRL15_ERROR // 8])
        if failed_seq != 0:
            peer = int(self._ctrl_u32_np[CTRL15_ERROR_PEER // 4])
            rail = int(self._ctrl_u32_np[CTRL15_ERROR_HCA // 4])
            kind = int(self._ctrl_u32_np[CTRL15_ERROR_KIND // 4])
            reason = "proxy abort" if kind == ERROR_KIND_PROXY_ABORT else "timeout"
            raise RuntimeError(
                f"RoCE hub-and-spoke {reason} on rank {self.rank} waiting for "
                f"peer {peer}, rail {rail} at sequence {failed_seq}"
            )

    def _assert_not_closed(self) -> None:
        if self._closed:
            raise RuntimeError("RoceHubSpokeRuntime is closed")

    def _validate_num_valid(self, num_valid_tokens: torch.Tensor | None) -> int:
        if num_valid_tokens is None:
            return 0
        if num_valid_tokens.dtype != torch.int32 or num_valid_tokens.numel() != 1:
            raise ValueError("num_valid_tokens must be a 1-element int32 tensor")
        if not num_valid_tokens.is_contiguous():
            raise ValueError("num_valid_tokens must be contiguous")
        return int(num_valid_tokens.data_ptr())

    @staticmethod
    def _normalize_copy_blocks_schedule(
        schedule: Sequence[tuple[int, int]] | None,
    ) -> tuple[tuple[int, int], ...] | None:
        if schedule is None:
            return None
        entries: list[tuple[int, int]] = []
        for item in schedule:
            if len(item) != 2:
                raise ValueError(f"copy_blocks_schedule entries must be (max_tokens, blocks), got {item!r}")
            thresh, blocks = int(item[0]), int(item[1])
            if thresh <= 0:
                raise ValueError(f"copy_blocks_schedule threshold must be positive, got {thresh}")
            if blocks not in COPY_BLOCKS_CANDIDATES:
                raise ValueError(
                    f"copy_blocks_schedule blocks must be in {COPY_BLOCKS_CANDIDATES}, got {blocks}"
                )
            entries.append((thresh, blocks))
        if not entries:
            raise ValueError("copy_blocks_schedule must be non-empty when provided")
        return tuple(sorted(entries, key=lambda pair: pair[0]))

    def _resolve_copy_blocks(self, bucket_tokens: int | None) -> int:
        if self.copy_blocks_schedule is None or bucket_tokens is None:
            return self.selected_config.copy_blocks
        tokens = int(bucket_tokens)
        for threshold, blocks in self.copy_blocks_schedule:
            if tokens <= threshold:
                return blocks
        return self.copy_blocks_schedule[-1][1]

    def _validate_scatter_inputs(
        self, hidden: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> None:
        if hidden.dim() != 2 or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous():
            raise ValueError("hidden must be a contiguous 2D bfloat16 tensor")
        if hidden.shape[0] > self.max_tokens or hidden.shape[1] != self.hidden_size:
            raise ValueError(
                f"hidden shape {tuple(hidden.shape)} incompatible with "
                f"(max_tokens={self.max_tokens}, hidden_size={self.hidden_size})"
            )
        if topk_ids.dim() != 2 or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be a contiguous 2D int32 tensor")
        if (
            topk_weights.dim() != 2
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
        ):
            raise ValueError("topk_weights must be a contiguous 2D float32 tensor")
        if topk_ids.shape != (hidden.shape[0], self.topk):
            raise ValueError(
                f"topk_ids shape {tuple(topk_ids.shape)} expected {(hidden.shape[0], self.topk)}"
            )
        if topk_weights.shape != (hidden.shape[0], self.topk):
            raise ValueError(
                f"topk_weights shape {tuple(topk_weights.shape)} expected {(hidden.shape[0], self.topk)}"
            )
        if int(hidden.data_ptr()) % PACK_BYTES != 0:
            raise ValueError("hidden must be 16-byte aligned")

    # -- public hub-and-spoke exchange API ------------------------------------

    def begin_scatter(
        self,
        hidden: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        layer_idx: int = 0,
        stream: object = None,
    ) -> int:
        """Hub-side scatter launch: pack live prefix and ring ``CTRL15_SEQ``."""
        with self._lock:
            self._assert_not_closed()
            if self.rank != self.hub_rank:
                raise RuntimeError(f"begin_scatter requires hub rank {self.hub_rank}, got {self.rank}")
            self._validate_scatter_inputs(hidden, topk_ids, topk_weights)
            nv_addr = self._validate_num_valid(num_valid_tokens)
            launchers = self._ensure_launchers()
            cfg = self.selected_config
            seq_handle = self._host_scatter_seq
            self._host_scatter_seq += 1

            with _device_context(self.device), _resolve_stream_context(self.device, stream):
                args = (
                    int(hidden.data_ptr()),
                    int(topk_ids.data_ptr()),
                    int(topk_weights.data_ptr()),
                    nv_addr,
                    int(hidden.shape[0]),
                    self.max_tokens,
                    self.hidden_size,
                    self.topk,
                    int(layer_idx),
                    self._send_base,
                    self._ctrl_base,
                    self._slot_bytes,
                    int(self._scatter_seq.data_ptr()),
                    self._scatter_stage_ctr_ptr,
                    self._scatter_failed_ptr,
                    self._poison_ptr,
                    self.spin_limit,
                    cfg.poll_backoff_ns,
                )
                cb = self._resolve_copy_blocks(int(hidden.shape[0]))
                if cb == 1:
                    launchers.hub_scatter_single(*args)
                else:
                    launchers.send_wait(
                        self._ctrl_base,
                        int(self._scatter_seq.data_ptr()),
                        self._scatter_failed_ptr,
                        self._poison_ptr,
                        self.spin_limit,
                        cfg.poll_backoff_ns,
                    )
                    launchers.hub_scatter_multi(*args, grid_x=cb)
            return seq_handle

    def finish_gather(
        self,
        out: torch.Tensor,
        *,
        addend: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        layer_idx: int = 0,
        bucket_tokens: int | None = None,
        stream: object = None,
    ) -> torch.Tensor:
        """Hub-side gather reduce: wait on peers, sum in FP32 (+optional addend) to BF16, zero-fill tail, post credit."""
        del layer_idx, num_valid_tokens  # authoritative t_live arrives in peer 1's packet header
        with self._lock:
            self._assert_not_closed()
            if self.rank != self.hub_rank:
                raise RuntimeError(f"finish_gather requires hub rank {self.hub_rank}, got {self.rank}")
            if out.dim() != 2 or out.dtype != torch.bfloat16 or not out.is_contiguous():
                raise ValueError("out must be a contiguous 2D bfloat16 tensor")
            if out.shape[1] != self.hidden_size:
                raise ValueError(f"out hidden_size {out.shape[1]} != {self.hidden_size}")
            if int(out.data_ptr()) % PACK_BYTES != 0:
                raise ValueError("out must be 16-byte aligned")
            addend_ptr = 0
            if addend is not None:
                if (
                    addend.dim() != 2
                    or addend.dtype != torch.bfloat16
                    or not addend.is_contiguous()
                    or addend.shape != out.shape
                    or addend.device != out.device
                ):
                    raise ValueError(
                        "addend must be a contiguous 2D bfloat16 tensor matching out shape and device"
                    )
                if int(addend.data_ptr()) % PACK_BYTES != 0:
                    raise ValueError("addend must be 16-byte aligned")
                addend_ptr = int(addend.data_ptr())
            bucket = int(out.shape[0]) if bucket_tokens is None else int(bucket_tokens)
            if bucket < 0 or bucket > int(out.shape[0]):
                raise ValueError(f"bucket_tokens {bucket} out of range for out rows {out.shape[0]}")

            launchers = self._ensure_launchers()
            cfg = self.selected_config
            self._host_gather_seq += 1

            with _device_context(self.device), _resolve_stream_context(self.device, stream):
                args = (
                    int(out.data_ptr()),
                    addend_ptr,
                    self.max_tokens,
                    bucket,
                    self.hidden_size,
                    self._recv_base,
                    self._flag_base,
                    self._ctrl_base,
                    self._slot_bytes,
                    int(self._gather_seq.data_ptr()),
                    self._gather_reduce_tail_ctr_ptr,
                    self._gather_reduce_failed_ptr,
                    self._gather_tlive_ptr,
                    self._poison_ptr,
                    self.spin_limit,
                    cfg.poll_backoff_ns,
                )
                cb = self._resolve_copy_blocks(bucket)
                if cb == 1:
                    launchers.hub_gather_single(*args)
                else:
                    launchers.hub_gather_wait(
                        self._recv_base,
                        self._flag_base,
                        self._ctrl_base,
                        self._slot_bytes,
                        int(self._gather_seq.data_ptr()),
                        self._gather_reduce_failed_ptr,
                        self._gather_tlive_ptr,
                        self._poison_ptr,
                        self.spin_limit,
                        cfg.poll_backoff_ns,
                    )
                    launchers.hub_gather_multi(*args, grid_x=cb)
            return out

    def scatter_gather(
        self,
        payload: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        scales: torch.Tensor | None = None,
        peer_group_size: int | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        event: Any = None,
        out: torch.Tensor | None = None,
        layer_idx: int = 0,
        bucket_tokens: int | None = None,
        stream: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Combined hub-side scatter followed by gather-reduce."""
        del scales, peer_group_size, kwargs
        self.begin_scatter(
            payload,
            topk_ids,
            topk_weights,
            num_valid_tokens=num_valid_tokens,
            layer_idx=layer_idx,
            stream=stream,
        )
        if event is not None and callable(getattr(event, "record", None)):
            if stream is not None:
                event.record(stream)
            else:
                event.record()
        target = torch.empty_like(payload) if out is None else out
        return self.finish_gather(
            target,
            num_valid_tokens=num_valid_tokens,
            layer_idx=layer_idx,
            bucket_tokens=bucket_tokens,
            stream=stream,
        )

    def peer_recv(
        self,
        hidden_out: torch.Tensor,
        topk_ids_out: torch.Tensor,
        topk_weights_out: torch.Tensor,
        num_valid_tokens_out: torch.Tensor | None = None,
        *,
        layer_idx: int = 0,
        max_tokens: int | None = None,
        stream: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Peer-side receive: wait on hub flags, unpack live prefix, post rank credit."""
        del layer_idx
        with self._lock:
            self._assert_not_closed()
            if self.rank == self.hub_rank:
                raise RuntimeError(f"peer_recv requires non-hub rank, got {self.rank}")
            self._validate_scatter_inputs(hidden_out, topk_ids_out, topk_weights_out)
            nv_out_addr = self._validate_num_valid(num_valid_tokens_out)
            token_limit = self.max_tokens if max_tokens is None else min(int(max_tokens), int(hidden_out.shape[0]))
            launchers = self._ensure_launchers()
            cfg = self.selected_config
            self._host_scatter_seq += 1

            with _device_context(self.device), _resolve_stream_context(self.device, stream):
                args = (
                    int(hidden_out.data_ptr()),
                    int(topk_ids_out.data_ptr()),
                    int(topk_weights_out.data_ptr()),
                    nv_out_addr,
                    token_limit,
                    self.hidden_size,
                    self.topk,
                    self._recv_base,
                    self._flag_base,
                    self._ctrl_base,
                    self._slot_bytes,
                    int(self._scatter_seq.data_ptr()),
                    self._recv_tail_ctr_ptr,
                    self._recv_failed_ptr,
                    self._recv_tlive_ptr,
                    self._poison_ptr,
                    self.spin_limit,
                    cfg.poll_backoff_ns,
                )
                cb = self._resolve_copy_blocks(token_limit)
                if cb == 1:
                    launchers.peer_recv_single(*args)
                else:
                    launchers.peer_recv_wait(
                        self._recv_base,
                        self._flag_base,
                        self._ctrl_base,
                        self._slot_bytes,
                        int(self._scatter_seq.data_ptr()),
                        self._recv_failed_ptr,
                        self._recv_tlive_ptr,
                        nv_out_addr,
                        self._poison_ptr,
                        self.spin_limit,
                        cfg.poll_backoff_ns,
                    )
                    launchers.peer_recv_multi(*args, grid_x=cb)
            return hidden_out, topk_ids_out, topk_weights_out, num_valid_tokens_out

    def peer_gather_send(
        self,
        partial_out: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        layer_idx: int = 0,
        stream: object = None,
    ) -> int:
        """Peer-side gather send: pack live partial output and ring ``CTRL15_SEQ``."""
        with self._lock:
            self._assert_not_closed()
            if self.rank == self.hub_rank:
                raise RuntimeError(f"peer_gather_send requires non-hub rank, got {self.rank}")
            if partial_out.dim() != 2 or partial_out.dtype != torch.bfloat16 or not partial_out.is_contiguous():
                raise ValueError("partial_out must be a contiguous 2D bfloat16 tensor")
            if partial_out.shape[0] > self.max_tokens or partial_out.shape[1] != self.hidden_size:
                raise ValueError(
                    f"partial_out shape {tuple(partial_out.shape)} incompatible with "
                    f"(max_tokens={self.max_tokens}, hidden_size={self.hidden_size})"
                )
            if int(partial_out.data_ptr()) % PACK_BYTES != 0:
                raise ValueError("partial_out must be 16-byte aligned")
            nv_addr = self._validate_num_valid(num_valid_tokens)
            launchers = self._ensure_launchers()
            cfg = self.selected_config
            seq_handle = self._host_gather_seq
            self._host_gather_seq += 1

            with _device_context(self.device), _resolve_stream_context(self.device, stream):
                args = (
                    int(partial_out.data_ptr()),
                    nv_addr,
                    int(partial_out.shape[0]),
                    self.max_tokens,
                    self.hidden_size,
                    int(layer_idx),
                    self._send_base,
                    self._ctrl_base,
                    self._slot_bytes,
                    int(self._gather_seq.data_ptr()),
                    self._gather_send_stage_ctr_ptr,
                    self._gather_send_failed_ptr,
                    self._poison_ptr,
                    self.spin_limit,
                    cfg.poll_backoff_ns,
                )
                cb = self._resolve_copy_blocks(int(partial_out.shape[0]))
                if cb == 1:
                    launchers.peer_gather_send_single(*args)
                else:
                    launchers.send_wait(
                        self._ctrl_base,
                        int(self._gather_seq.data_ptr()),
                        self._gather_send_failed_ptr,
                        self._poison_ptr,
                        self.spin_limit,
                        cfg.poll_backoff_ns,
                    )
                    launchers.peer_gather_send_multi(*args, grid_x=cb)
            return seq_handle

    # -- plan_hub_spoke surface -----------------------------------------------

    def _as_2d_hidden(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 2:
            return tensor
        if tensor.numel() % self.hidden_size != 0:
            raise ValueError(
                f"tensor numel ({tensor.numel()}) is not divisible by hidden_size ({self.hidden_size})"
            )
        return tensor.reshape(-1, self.hidden_size)

    def dispatch(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        config: RoceHubSpokeConfig | None = None,
    ) -> torch.Tensor:
        """Dispatch surface consumed by ``plan_hub_spoke``."""
        if config is not None and config != self.selected_config:
            self.prepare_hub_spoke(config)
        view_2d = self._as_2d_hidden(inp)
        tokens = int(view_2d.shape[0])
        target = torch.empty_like(inp) if out is None else out
        target_2d = self._as_2d_hidden(target)
        dummy_ids = torch.zeros((tokens, self.topk), dtype=torch.int32, device=inp.device)
        dummy_w = torch.zeros((tokens, self.topk), dtype=torch.float32, device=inp.device)
        if self.rank == self.hub_rank:
            self.begin_scatter(view_2d, dummy_ids, dummy_w)
            target.copy_(inp)
        else:
            self.peer_recv(target_2d, dummy_ids, dummy_w)
        return target

    def combine(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        config: RoceHubSpokeConfig | None = None,
    ) -> torch.Tensor:
        """Combine surface consumed by ``plan_hub_spoke``."""
        if config is not None and config != self.selected_config:
            self.prepare_hub_spoke(config)
        view_2d = self._as_2d_hidden(inp)
        target = torch.empty_like(inp) if out is None else out
        target_2d = self._as_2d_hidden(target)
        if self.rank == self.hub_rank:
            self.finish_gather(target_2d)
        else:
            self.peer_gather_send(view_2d)
            target.copy_(inp)
        return target

    # -- export / teardown ----------------------------------------------------

    def roce_spec(self) -> dict[str, Any]:
        """Native runtime description matching ``RoceOneshotAllReduce.native_description()``."""
        self._assert_not_closed()
        layout = self._layout
        return {
            "proxy_abi": self.abi_version,
            "abi_version": self.abi_version,
            "topology": self.topology,
            "star": True,
            "hub_rank": self.hub_rank,
            "world_size": self.world_size,
            "rank": self.rank,
            "region": {"address": self._region_ptr, "nbytes": layout.total_bytes},
            "counters": {
                "address": int(self._state_buf.data_ptr()),
                "nbytes": _STATE_BUF_BYTES,
            },
            "scatter_seq": {"address": int(self._scatter_seq.data_ptr()), "nbytes": 8},
            "gather_seq": {"address": int(self._gather_seq.data_ptr()), "nbytes": 8},
            "slot_bytes": self._slot_bytes,
            "recv_off": layout.recv_off,
            "flag_off": layout.flag_off,
            "send_off": layout.send_off,
            "ctrl_offset": layout.ctrl_off,
            "ctrl_bytes": layout.ctrl_bytes,
            "credit_off": layout.credit_off,
            "pipe_bytes": 0,
            "varlen_bytes": 0,
            "max_tokens": self.max_tokens,
            "hidden_size": self.hidden_size,
            "topk": self.topk,
            "wire_dtype": self.wire_dtype,
            "hca_names": list(self.hca_names),
            "gid_index": self.gid_index,
            "gid_indices": list(self.gid_indices),
            "traffic_class": self.traffic_class,
            "rails": self.rail_count,
            "lanes": self.lanes,
            "routes": [[list(link) for link in links] for links in self.routes],
            "peer_layouts": [dict(pl) for pl in self.peer_layouts],
            "config": asdict(self.selected_config),
            **(
                {"copy_blocks_schedule": [list(pair) for pair in self.copy_blocks_schedule]}
                if self.copy_blocks_schedule is not None
                else {}
            ),
        }

    def export_roce_spec(self) -> dict[str, Any]:
        """Alias of ``roce_spec()`` matching ``core_storage`` export callers."""
        return self.roce_spec()

    def native_description(self) -> dict[str, Any]:
        """Alias of ``roce_spec()`` matching ``RoceOneshotAllReduce``."""
        return self.roce_spec()

    @contextlib.contextmanager
    def capture(self, stream: Any = None):
        """CUDA-graph capture context hook (no-op; ABI-16 kernels read live GPU epochs)."""
        yield

    def stats(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "abi_version": self.abi_version,
            "topology": self.topology,
            "world_size": self.world_size,
            "rank": self.rank,
            "wire_dtype": self.wire_dtype,
            "slot_bytes": self._slot_bytes,
            "ctrl_seq": int(self._ctrl_u64_np[CTRL15_SEQ // 8]),
            "error_seq": int(self._ctrl_u64_np[CTRL15_ERROR // 8]),
            "proxy_abort": int(self._ctrl_u64_np[CTRL16_PROXY_ABORT // 8]),
            "host_scatter_seq": self._host_scatter_seq,
            "host_gather_seq": self._host_gather_seq,
            "rails": self.rail_count,
            "lanes": self.lanes,
            "traffic_class": self.traffic_class,
            "config": asdict(self.selected_config),
            **(
                {"copy_blocks_schedule": [list(pair) for pair in self.copy_blocks_schedule]}
                if self.copy_blocks_schedule is not None
                else {}
            ),
        }
        if self._proxy is not None and callable(getattr(self._proxy, "stats", None)):
            info.update(self._proxy.stats())
        return info

    def close(self) -> None:
        """Stop the proxy and release owned resources (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.device.type == "cuda" and torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize(self.device)
            proxy, self._proxy = self._proxy, None
            if proxy is not None and callable(getattr(proxy, "close", None)):
                proxy.close()

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        with contextlib.suppress(Exception):
            self.close()


__all__ = ["RoceHubSpokeRuntime"]
