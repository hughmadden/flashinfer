"""CuTe DSL Sender-Push SM-P2P AllGather kernel (zero ``cudaMemcpyAsync`` / zero ``Node::Copy``).

Each rank reads its rank-local ``src`` buffer (``Memory::Device``), issues
coalesced 128-bit posted PCIe writes (``st.global.v4.u32``) into every peer's
``Memory::Peer`` staging slot and directly into its own slice of ``out``,
synchronizes per-CTA via ``block_pair_barrier`` (system-scope release/acquire
fences + per-CTA flag handshake), and copies received remote shards from local
L2-coherent staging (``ld.global.cg.v4.u32``) into ``out[peer]``.

Because every call on a channel launches the same fixed, rank-invariant CTA
count ``grid_x`` and CTA ``bidx`` owns the exact same disjoint residue class of
16-byte vectors ``v ≡ bidx * threads + tidx (mod grid_x * threads)`` regardless
of ``shard_bytes``, an entry ``block_pair_barrier`` followed by a mid-kernel
``block_pair_barrier`` makes back-to-back calls of arbitrary chunk sizes and
CUDA graph replays race-free with a single ``(world_size - 1) * shard_capacity``
staging slab and zero ``Node::Copy(Memory::Peer)`` edges.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_nc_v4_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._dcp_cute_common import block_pair_barrier, pad_ptrs


_MAX_BLOCKS = 192
_MAX_PEERS = 16


class _SmP2PAllGatherLaunch:
    """CuTe DSL SM-P2P direct-destination AllGather kernel specialization."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int = 256,
    ) -> None:
        if world_size < 2 or world_size > _MAX_PEERS:
            raise ValueError(
                f"world_size must be in [2, {_MAX_PEERS}], got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [32, 512], got {threads}"
            )
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        shard_bytes: Int64,
        shard_capacity: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            src,
            dst,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            shard_bytes,
            shard_capacity,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        shard_bytes: Int64,
        shard_capacity: Int64,
    ) -> None:
        stagings = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int64(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)

        # Entry barrier: ensure every peer's matching CTA finished reading its
        # staging slot from any prior call before we overwrite peer staging.
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )

        num_vec16 = shard_bytes >> Int64(4)
        vec_start = bidx * Int64(self._threads) + tidx
        vec_stride = gdim * Int64(self._threads)
        src_base = Int64(src.toint())
        dst_base = Int64(dst.toint())
        own_dst_base = dst_base + Int64(self._rank) * shard_bytes

        # Phase 1: push local shard to every remote peer's staging slot via
        # posted 128-bit PCIe stores and directly copy our own shard into dst[rank].
        vec_idx = vec_start
        while vec_idx < num_vec16:
            byte_off = vec_idx << Int64(4)
            v0, v1, v2, v3 = ld_global_nc_v4_u32(src_base + byte_off)
            for step in cutlass.range_constexpr(1, self._world_size):
                peer = (self._rank + step) % self._world_size
                remote_slot = self._rank if self._rank < peer else (self._rank - 1)
                remote_base = (
                    Int64(stagings[peer].toint()) + Int64(remote_slot) * shard_capacity
                )
                st_global_v4_u32(remote_base + byte_off, v0, v1, v2, v3)
            st_global_v4_u32(own_dst_base + byte_off, v0, v1, v2, v3)
            vec_idx += vec_stride

        # Mid barrier: flush all posted PCIe writes to system scope and acquire
        # peer writes into our local Memory::Peer staging slab.
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )

        # Phase 2: copy every remote peer's received shard from local L2-coherent
        # staging (ld.global.cg bypasses L1) into dst[peer].
        my_stage_base = Int64(stagings[self._rank].toint())
        for step in cutlass.range_constexpr(1, self._world_size):
            peer = (self._rank + step) % self._world_size
            local_slot = peer if peer < self._rank else (peer - 1)
            peer_stage_base = my_stage_base + Int64(local_slot) * shard_capacity
            peer_dst_base = dst_base + Int64(peer) * shard_bytes
            vec_idx = vec_start
            while vec_idx < num_vec16:
                byte_off = vec_idx << Int64(4)
                v0, v1, v2, v3 = ld_global_cg_v4_u32(peer_stage_base + byte_off)
                st_global_v4_u32(peer_dst_base + byte_off, v0, v1, v2, v3)
                vec_idx += vec_stride


@program_cache
def _get_compiled_sm_p2p_all_gather(
    world_size: int,
    rank: int,
    threads: int = 256,
    device_index: int = 0,
) -> Callable:
    """Compile and retain one SM-P2P AllGather launcher specialization."""
    del device_index  # keep device-local program handles distinct in @program_cache
    launch = _SmP2PAllGatherLaunch(
        world_size=world_size,
        rank=rank,
        threads=threads,
    )
    key = (int(world_size), int(rank), int(threads))
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=key,
    )
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    raw = b12x_compile(
        launch,
        u8_ptr,
        u8_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        256,
        256,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.sm_p2p_all_gather",
            1,
            key,
            labels=("world_size", "rank", "threads"),
        ),
    )

    def run(
        src_ptr: int,
        dst_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        shard_bytes: int,
        shard_capacity: int,
        blocks: int,
    ) -> None:
        stagings = pad_ptrs(staging_ptrs, world_size, max_peers=_MAX_PEERS)
        signals = pad_ptrs(signal_ptrs, world_size, max_peers=_MAX_PEERS)
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            int(blocks),
            stream=launch_stream,
            owner="PCIe sm_p2p_all_gather",
        )
        raw(
            make_ptr(Uint8, int(src_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(dst_ptr), cute.AddressSpace.gmem, assumed_align=16),
            *(
                make_ptr(Uint8, ptr, cute.AddressSpace.gmem, assumed_align=16)
                for ptr in stagings
            ),
            *(
                make_ptr(Uint32, ptr, cute.AddressSpace.gmem, assumed_align=4)
                for ptr in signals
            ),
            int(shard_bytes),
            int(shard_capacity),
            int(blocks),
            launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "_MAX_BLOCKS",
    "_MAX_PEERS",
    "_SmP2PAllGatherLaunch",
    "_get_compiled_sm_p2p_all_gather",
]
