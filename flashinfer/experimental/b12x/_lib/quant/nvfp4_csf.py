"""Routed lossless NVFP4 scale expansion into native F8_128x4 storage.

One grid expands gate/up and down scales. Each CTA owns a 128-row output
region, writes its fixed stream, and applies its prepartitioned exceptions
after a barrier. Output scratch is caller-owned and may be shared only by
serialized layer execution on one CUDA stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Boolean, Int32, Int64, Uint32, Uint64, T, dsl_user_op
from cutlass._mlir.dialects import nvvm

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.quant.csf_routing import mapped_expert_id

_LAUNCH_PROGRAMS = {}
register_program_cache(_LAUNCH_PROGRAMS)


@dataclass(frozen=True)
class Nvfp4CsfBatch:
    fixed: torch.Tensor
    exceptions: torch.Tensor
    task_offsets: torch.Tensor
    rows: int
    columns: int
    codec: int = 0
    layout: int = 0
    value_lut: torch.Tensor | None = None
    # Planes whose rows are not a multiple of 128 or whose k-groups are not a
    # multiple of four are stored padded to the native F8_128x4 scale grid
    # (rows/columns above); these hold their unpadded geometry.
    logical_rows: int | None = None
    logical_columns: int | None = None

    @property
    def num_experts(self):
        return int(self.fixed.shape[0])

    @property
    def geometry(self):
        return self.rows, self.columns, self.codec, self.layout

    def validate(self):
        alignment = 4 if self.codec == 0 else 8
        if (
            self.rows <= 0
            or self.rows % 128
            or self.columns <= 0
            or self.columns % alignment
        ):
            raise ValueError("NVFP4-CSF requires 128-row and codec-column alignment")
        if self.rows * self.columns > (1 << (19 if self.codec == 2 else 24)):
            raise ValueError("NVFP4-CSF position field is too small for the matrix")
        if self.codec not in (0, 1, 2):
            raise ValueError("Unknown NVFP4-CSF scale codec")
        if self.layout not in (0, 1) or (self.layout and self.codec):
            raise ValueError("MMA-packed NVFP4-CSF requires the byte-window codec")
        if self.layout and (
            self.value_lut is None
            or self.value_lut.dtype != torch.uint8
            or self.value_lut.shape != (256,)
            or self.value_lut.device != self.fixed.device
            or not self.value_lut.is_contiguous()
        ):
            raise ValueError(
                "MMA-packed NVFP4-CSF requires a resident 256-byte conversion table"
            )
        slab = 128 if self.codec == 0 else 16
        expected = (self.num_experts, self.rows // slab, slab * (1 + self.columns // 2))
        if self.fixed.dtype != torch.uint8 or tuple(self.fixed.shape) != expected:
            raise ValueError("NVFP4-CSF fixed stream geometry or dtype mismatch")
        width = 3 if self.codec == 2 else 4
        if (
            self.exceptions.dtype != torch.uint8
            or self.exceptions.ndim != 1
            or self.exceptions.numel() % width
        ):
            raise ValueError("NVFP4-CSF exception stream extent or dtype mismatch")
        if self.task_offsets.dtype != torch.int64 or tuple(self.task_offsets.shape) != (
            self.num_experts,
            self.rows // 128 + 1,
        ):
            raise ValueError(
                "NVFP4-CSF requires expert-major 128-row exception partitions"
            )
        tensors = (self.fixed, self.exceptions, self.task_offsets)
        if self.fixed.device.type != "cuda" or any(
            t.device != self.fixed.device or not t.is_contiguous() for t in tensors
        ):
            raise ValueError(
                "NVFP4-CSF runtime tensors must be contiguous on one CUDA device"
            )


def make_nvfp4_csf_batch(
    fixed_planes,
    exception_planes,
    *,
    rows,
    columns,
    device,
    codec=0,
    layout=0,
    row_rotation=0,
    value_lut=None,
):
    """Upload checkpoint planes and convert their compressed layout on CUDA."""
    from ._nvfp4_csf_prepare import upload_and_convert

    return upload_and_convert(
        fixed_planes,
        exception_planes,
        rows=rows,
        columns=columns,
        device=device,
        codec=codec,
        layout=layout,
        row_rotation=row_rotation,
        value_lut=value_lut,
    )


def repack_nvfp4_csf_batch(batch, *, row_rotation, value_lut):
    """Permute resident compressed slabs for W4A16 entirely on CUDA."""
    from ._nvfp4_csf_prepare import convert_nvfp4_csf_storage

    if batch.codec or batch.layout:
        raise ValueError("MMA repacking requires native byte-window slabs")
    batch.validate()
    e, r, c = batch.num_experts, batch.rows, batch.columns
    native = batch.fixed
    bases = (
        native[:, :, :128]
        .reshape(e, r // 128, 32, 4)
        .transpose(2, 3)
        .reshape(e, r // 16, 16)
    )
    packed = native[:, :, 128:].reshape(e, r // 128, c // 4, 32, 4, 2)
    packed = packed.permute(0, 1, 4, 3, 2, 5).reshape(e, r // 16, -1)
    fixed = torch.cat((bases, packed), dim=2)
    starts = torch.cat((batch.task_offsets[:, 0], batch.task_offsets[-1:, -1]))
    return convert_nvfp4_csf_storage(
        fixed,
        batch.exceptions,
        starts,
        rows=r,
        columns=c,
        row_range=(0, batch.logical_rows or r),
        column_range=(0, batch.logical_columns or c),
        layout=1,
        row_rotation=row_rotation,
        value_lut=value_lut,
    )


class _Plane:
    def __init__(self, geometry):
        self.rows, self.columns, self.codec, self.layout = map(int, geometry)
        self.tasks = self.rows // 128
        self.tile_bytes = 16 * (1 + self.columns // 2)

    @cute.jit
    def tensors(
        self, fixed, exceptions, offsets, output, lut, experts, exception_bytes
    ):
        return (
            cute.make_tensor(
                fixed,
                cute.make_layout(
                    (Int64(experts) * Int64(self.rows // 16 * self.tile_bytes),)
                ),
            ),
            cute.make_tensor(exceptions, cute.make_layout((exception_bytes,))),
            cute.make_tensor(
                offsets, cute.make_layout((Int64(experts) * Int64(self.tasks + 1),))
            ),
            cute.make_tensor(
                output,
                cute.make_layout((Int64(experts) * Int64(self.rows * self.columns),)),
            ),
            cute.make_tensor(lut, cute.make_layout((256,))),
        )

    @cute.jit
    def output_offset(self, row, column):
        if cutlass.const_expr(self.layout == 1):
            within = (row % Int32(8)) * Int32(8) + (row % Int32(64)) // Int32(8)
            within = (
                (within & Int32(-4))
                | ((within & Int32(1)) << Int32(1))
                | ((within & Int32(2)) >> Int32(1))
            )
            return column * Int32(self.rows) + row // Int32(64) * Int32(64) + within
        return (
            (
                ((row // Int32(128)) * Int32(self.columns // 4) + column // Int32(4))
                * Int32(32)
                + row % Int32(32)
            )
            * Int32(16)
            + ((row % Int32(128)) // Int32(32)) * Int32(4)
            + column % Int32(4)
        )

    @cute.jit
    def decode(self, tensors, expert, task, tid):
        fixed, exceptions, offsets, output, lut = tensors
        fixed16 = cute.recast_tensor(fixed, cutlass.Uint16)
        output32 = cute.recast_tensor(output, cutlass.Uint32)
        if cutlass.const_expr(self.layout == 1):
            tile = (Int64(expert) * Int64(self.tasks) + Int64(task)) * Int64(
                128 * (1 + self.columns // 2)
            )
            fixed32 = cute.recast_tensor(fixed, cutlass.Uint32)
            fixed64 = cute.recast_tensor(fixed, cutlass.Uint64)
            output64 = cute.recast_tensor(output, cutlass.Uint64)
            bases64 = fixed64[(tile >> Int64(3)) + Int64(tid % Int32(16))]
            pair = tid
            while pair < Int32(128 * self.columns // 8):
                spread = fixed32[((tile + Int64(128)) >> Int64(2)) + Int64(pair)].to(
                    Uint64
                )
                spread = (spread | (spread << Uint64(16))) & Uint64(0x0000FFFF0000FFFF)
                spread = (spread | (spread << Uint64(8))) & Uint64(0x00FF00FF00FF00FF)
                spread = (spread | (spread << Uint64(4))) & Uint64(0x0F0F0F0F0F0F0F0F)
                source = spread + bases64
                converted = Uint64(0)
                for lane in cutlass.range_constexpr(8):
                    byte = (source >> Uint64(8 * lane)) & Uint64(255)
                    converted |= lut[Int64(byte)].to(Uint64) << Uint64(8 * lane)
                destination = (
                    Int64(expert) * Int64(self.rows * self.columns)
                    + Int64(pair // Int32(16)) * Int64(self.rows)
                    + Int64(task * 128 + (pair % Int32(16)) * 8)
                )
                output64[destination >> Int64(3)] = converted
                pair += Int32(256)
        elif cutlass.const_expr(self.codec == 0):
            tile = (Int64(expert) * Int64(self.tasks) + Int64(task)) * Int64(
                128 * (1 + self.columns // 2)
            )
            fixed32 = cute.recast_tensor(fixed, cutlass.Uint32)
            output64 = cute.recast_tensor(output, cutlass.Uint64)
            # Each thread writes two consecutive words. Their row bases repeat
            # every 128 output words, independent of the column-group iteration.
            bases = fixed16[(tile + Int64((tid * 2) % 128)) >> Int64(1)].to(Uint32)
            base0 = (bases & Uint32(255)) * Uint32(0x01010101)
            base1 = (bases >> Uint32(8)) * Uint32(0x01010101)
            output_start = (
                Int64(expert) * Int64(self.rows) + Int64(task) * Int64(128)
            ) * Int64(self.columns // 4)
            pair = tid
            while pair < Int32(128 * self.columns // 8):
                packed = fixed32[((tile + Int64(128)) >> Int64(2)) + Int64(pair)]
                low, high = packed & Uint32(65535), packed >> Uint32(16)
                low = (low | (low << Uint32(8))) & Uint32(0x00FF00FF)
                high = (high | (high << Uint32(8))) & Uint32(0x00FF00FF)
                low = (low | (low << Uint32(4))) & Uint32(0x0F0F0F0F)
                high = (high | (high << Uint32(4))) & Uint32(0x0F0F0F0F)
                value64 = (low + base0).to(Uint64) | (
                    (high + base1).to(Uint64) << Uint64(32)
                )
                output64[(output_start >> Int64(1)) + Int64(pair)] = value64
                pair += Int32(256)
        else:
            local = tid % Int32(128)
            row = task * Int32(128) + (local % Int32(4)) * Int32(32) + local // Int32(4)
            tile = (
                Int64(expert) * Int64(self.rows // 16) + Int64(row // Int32(16))
            ) * Int64(self.tile_bytes)
            rr = row % Int32(16)
            base = fixed[tile + Int64(rr)].to(Uint32)
            output_start = (
                Int64(expert) * Int64(self.rows) + Int64(task * 128)
            ) * Int64(self.columns // 4)
            word = tid
            while word < Int32(128 * self.columns // 4):
                column = (word // Int32(128)) * Int32(4)
                values = Uint32(0)
                if cutlass.const_expr(self.codec == 0):
                    address = tile + Int64(
                        16 + rr * Int32(self.columns // 2) + column // Int32(2)
                    )
                    packed = fixed16[address >> Int64(1)].to(Uint32)
                    # Spread four nibbles to bytes before adding the row base.
                    # base <= 240 prevents carries between the four byte lanes.
                    values = (packed | (packed << Uint32(8))) & Uint32(0x00FF00FF)
                    values = (values | (values << Uint32(4))) & Uint32(0x0F0F0F0F)
                    values += base * Uint32(0x01010101)
                else:
                    selector = fixed[
                        tile
                        + Int64(16 + rr * Int32(self.columns // 8) + column // Int32(8))
                    ].to(Uint32)
                    mantissa_address = tile + Int64(
                        16
                        + 16 * (self.columns // 8)
                        + rr * Int32(3 * self.columns // 8)
                        + (column // Int32(8)) * Int32(3)
                    )
                    mantissa = (
                        fixed[mantissa_address].to(Uint32)
                        | (fixed[mantissa_address + Int64(1)].to(Uint32) << Uint32(8))
                        | (fixed[mantissa_address + Int64(2)].to(Uint32) << Uint32(16))
                    )
                    for lane in cutlass.range_constexpr(4):
                        cc = Uint32(column % Int32(8) + Int32(lane))
                        high = base + ((selector >> cc) & Uint32(1))
                        value = (high << Uint32(3)) | (
                            (mantissa >> (cc * Uint32(3))) & Uint32(7)
                        )
                        values |= value << Uint32(8 * lane)
                output32[output_start + Int64(word)] = values
                word += Int32(256)
        cute.arch.sync_threads()
        partition = Int64(expert) * Int64(self.tasks + 1) + Int64(task)
        entry = offsets[partition] + Int64(tid)
        end = offsets[partition + Int64(1)]
        while entry < end:
            if cutlass.const_expr(self.codec == 2):
                exception_address = entry * Int64(3)
                exception_packed = (
                    exceptions[exception_address].to(Uint32)
                    | (exceptions[exception_address + Int64(1)].to(Uint32) << Uint32(8))
                    | (
                        exceptions[exception_address + Int64(2)].to(Uint32)
                        << Uint32(16)
                    )
                )
                position = exception_packed & Uint32((1 << 19) - 1)
                exception_value = exception_packed >> Uint32(19)
            else:
                words = cute.recast_tensor(exceptions, cutlass.Uint32)
                exception_packed = words[entry]
                position = exception_packed & Uint32(0xFFFFFF)
                exception_value = exception_packed >> Uint32(24)
            exception_row = Int32(position // Uint32(self.columns))
            exception_column = Int32(position % Uint32(self.columns))
            exception_destination = Int64(expert) * Int64(
                self.rows * self.columns
            ) + Int64(self.output_offset(exception_row, exception_column))
            if cutlass.const_expr(self.codec != 0):
                exception_value = (exception_value << Uint32(3)) | (
                    output[exception_destination].to(Uint32) & Uint32(7)
                )
            if cutlass.const_expr(self.layout == 1):
                output[exception_destination] = lut[exception_value.to(Int64)]
            else:
                output[exception_destination] = exception_value.to(cutlass.Uint8)
            entry += Int64(256)


@dsl_user_op
def _cta_any(predicate: Boolean, threads: int, *, loc=None, ip=None) -> Boolean:
    result = Int32(
        nvvm.barrier_cta_red(
            predicate.ir_value(loc=loc, ip=ip),
            Int32(0).ir_value(loc=loc, ip=ip),
            nvvm.BarrierReduxKind.OR,
            thread_count=Int32(threads).ir_value(loc=loc, ip=ip),
            aligned=True,
            results=[T.i32()],
            loc=loc,
            ip=ip,
        )
    )
    return result != Int32(0)


class _Pair:
    def __init__(
        self,
        first,
        second,
        indexed=False,
        fuse_tasks=False,
        packed_routes=None,
        mapped=False,
        has_slot_to_expert=False,
    ):
        self.fuse_tasks = fuse_tasks
        self.mapped = mapped
        self.has_slot_to_expert = bool(has_slot_to_expert)
        if mapped and packed_routes is not None:
            raise ValueError("Mapped CSF expansion uses standalone route packing")
        self.packed_routes = None
        if packed_routes is not None:
            from b12x._lib.quant.csf_route_pack import CsfRoutePack

            self.packed_routes = CsfRoutePack(packed_routes)
        plane = _Plane
        if indexed:
            from b12x._lib.quant.nvfp4_csf_indexed import IndexedNvfp4Plane

            plane = IndexedNvfp4Plane
        from b12x._lib.quant.nvfp4_csf_packed import PackedStoragePlane
        from b12x._lib.quant.csf_blocks import (
            CompactBlockStoragePlane,
            Nvfp4BlockStoragePlane,
        )

        readers = {
            2: PackedStoragePlane,
            3: Nvfp4BlockStoragePlane,
            4: CompactBlockStoragePlane,
            5: CompactBlockStoragePlane,
            6: CompactBlockStoragePlane,
            7: CompactBlockStoragePlane,
            8: CompactBlockStoragePlane,
            9: CompactBlockStoragePlane,
        }
        self.first = readers.get(first[3], plane)(first)
        self.second = readers.get(second[3], plane)(second)
        self.compact_pair = isinstance(
            self.first, CompactBlockStoragePlane
        ) and isinstance(self.second, CompactBlockStoragePlane)
        if self.has_slot_to_expert and not self.compact_pair:
            raise ValueError(
                "slot_to_expert CSF indirection requires compact block storage planes"
            )
        self.shared_words = 0
        if self.compact_pair:
            first_words = (
                (
                    self.first.warps
                    if self.first.uses_prefetched_group
                    else self.first.groups_per_task
                )
                * 128
                if self.first.shared_exceptions
                else 0
            )
            second_words = (
                (
                    self.second.warps
                    if self.second.uses_prefetched_group
                    else self.second.groups_per_task
                )
                * 128
                if self.second.shared_exceptions
                else 0
            )
            self.shared_words = max(
                first_words,
                second_words,
                2 * self.packed_routes.rounded if self.packed_routes is not None else 0,
            )
        self.threads = max(
            getattr(self.first, "threads", 256), getattr(self.second, "threads", 256)
        )
        if self.packed_routes is not None and self.packed_routes.rounded > 2 * self.threads:
            raise ValueError(
                "Packed CSF route capacity exceeds twice the decoder CTA thread count"
            )

    @cute.jit
    def __call__(
        self,
        f13: cute.Pointer,
        e13: cute.Pointer,
        p13: cute.Pointer,
        o13: cute.Pointer,
        lut13: cute.Pointer,
        f2: cute.Pointer,
        e2: cute.Pointer,
        p2: cute.Pointer,
        o2: cute.Pointer,
        lut2: cute.Pointer,
        ids_ptr: cute.Pointer,
        map_ptr: cute.Pointer,
        route_experts: Int32,
        experts: Int32,
        bytes13: Int64,
        bytes2: Int64,
        capacity: Int32,
        mode: Int32,
        barrier_count_ptr: cute.Pointer,
        barrier_epoch_ptr: cute.Pointer,
        barrier_slots: Int32,
        counts_ptr: cute.Pointer,
        task_expert_ptr: cute.Pointer,
        task_begin_ptr: cute.Pointer,
        task_slots: Int32,
        task_block_m: Int32,
        packed_indices_ptr: cute.Pointer,
        packed_experts_ptr: cute.Pointer,
        packed_count_ptr: cute.Pointer,
        slot_to_expert_ptr: cute.Pointer,
        src_experts: Int32,
        stream: cuda.CUstream,
    ):
        first = self.first.tensors(f13, e13, p13, o13, lut13, src_experts, bytes13)
        second = self.second.tensors(f2, e2, p2, o2, lut2, src_experts, bytes2)
        ids = cute.make_tensor(ids_ptr, cute.make_layout((capacity,)))
        barrier_count = cute.make_tensor(
            barrier_count_ptr, cute.make_layout((barrier_slots,))
        )
        barrier_epoch = cute.make_tensor(
            barrier_epoch_ptr, cute.make_layout((barrier_slots,))
        )
        self.kernel(
            first,
            second,
            ids,
            cute.make_tensor(map_ptr, cute.make_layout((route_experts,))),
            route_experts,
            experts,
            capacity,
            mode,
            barrier_count,
            barrier_epoch,
            barrier_slots,
            cute.make_tensor(counts_ptr, cute.make_layout((experts,))),
            cute.make_tensor(task_expert_ptr, cute.make_layout((task_slots,))),
            cute.make_tensor(task_begin_ptr, cute.make_layout((task_slots,))),
            task_block_m,
            packed_indices_ptr,
            packed_experts_ptr,
            packed_count_ptr,
            cute.make_tensor(slot_to_expert_ptr, cute.make_layout((experts,))),
            src_experts,
        ).launch(
            grid=(
                capacity * Int32(self.first.tasks + self.second.tasks)
                + Int32(self.packed_routes is not None),
                1,
                1,
            ),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        first,
        second,
        ids,
        mapping,
        route_experts: Int32,
        experts: Int32,
        capacity: Int32,
        mode: Int32,
        barrier_count,
        barrier_epoch,
        barrier_slots: Int32,
        counts,
        task_expert,
        task_begin,
        task_block_m: Int32,
        packed_indices_ptr: cute.Pointer,
        packed_experts_ptr: cute.Pointer,
        packed_count_ptr: cute.Pointer,
        slot_to_expert,
        src_experts: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        shared = None
        if cutlass.const_expr(self.shared_words > 0):
            smem = cutlass.utils.SmemAllocator()
            shared = smem.allocate_tensor(
                Uint32, cute.make_layout(self.shared_words), byte_alignment=16
            )
        scale_block = Int32(block)
        if cutlass.const_expr(self.packed_routes is not None):
            scale_block -= Int32(1)
            if block == 0:
                if capacity == Int32(0):
                    slot_to_reset = Int32(tid)
                    while slot_to_reset < barrier_slots:
                        barrier_count[slot_to_reset] = Int32(0)
                        barrier_epoch[slot_to_reset] = Int32(0)
                        slot_to_reset += Int32(self.threads)
                self.packed_routes.run(
                    ids,
                    cute.make_tensor(
                        packed_indices_ptr, cute.make_layout(self.packed_routes.slots)
                    ),
                    cute.make_tensor(
                        packed_experts_ptr, cute.make_layout(self.packed_routes.blocks)
                    ),
                    cute.make_tensor(packed_count_ptr, cute.make_layout(1)),
                    capacity,
                    experts,
                    Int32(tid),
                    self.threads,
                    shared,
                )
        if scale_block >= Int32(0):
            # The following MoE launch observes both resets through stream order.
            # This folds its two fill launches into the scale expansion.
            if scale_block == 0:
                slot_to_reset = Int32(tid)
                while slot_to_reset < barrier_slots:
                    barrier_count[slot_to_reset] = Int32(0)
                    barrier_epoch[slot_to_reset] = Int32(0)
                    slot_to_reset += Int32(self.threads)
            slot = scale_block // Int32(self.first.tasks + self.second.tasks)
            task = scale_block % Int32(self.first.tasks + self.second.tasks)
            expert = slot
            # mode 0: potentially repeated routes; mode 1: unique IDs;
            # mode 2: expert counts; mode 3: every expert, no route read.
            if mode != Int32(3):
                raw = ids[slot].to(Int64)
                if mode == Int32(2):
                    if raw <= Int64(0):
                        expert = Int32(-1)
                else:
                    if cutlass.const_expr(self.mapped):
                        raw = mapped_expert_id(raw, mapping, route_experts, experts)
                    expert = Int32(-1)
                    if raw >= Int64(0) and raw < Int64(experts):
                        expert = raw.to(Int32)
                    if (
                        expert >= Int32(0)
                        and (mode == Int32(0) or self.mapped)
                        and slot > Int32(0)
                    ):
                        # `slot` is CTA-uniform. When slot <= 64 (covers decode
                        # routes <= 64, e.g. M <= 10 at top_k=6), each warp
                        # scans at most 2 L1-hot elements and votes with
                        # `vote_any_sync`, avoiding a full-CTA `bar.red.or`.
                        if slot <= Int32(64) and cutlass.const_expr(not self.mapped):
                            duplicate = Boolean(False)
                            prior = Int32(tid) % Int32(32)
                            while prior < slot:
                                duplicate = duplicate | (ids[prior].to(Int64) == raw)
                                prior += Int32(32)
                            if cute.arch.vote_any_sync(duplicate):
                                expert = Int32(-1)
                        else:
                            duplicate = Boolean(False)
                            if cutlass.const_expr(self.packed_routes is not None):
                                # Fused route capacity fits in <= 2 passes of the CTA threads.
                                prior = Int32(tid)
                                while prior < slot:
                                    duplicate = duplicate | (ids[prior].to(Int64) == raw)
                                    prior += Int32(self.threads)
                            else:
                                prior = Int32(tid)
                                while prior < slot:
                                    previous = ids[prior].to(Int64)
                                    if cutlass.const_expr(self.mapped):
                                        previous = mapped_expert_id(
                                            previous, mapping, route_experts, experts
                                        )
                                    duplicate = duplicate | (previous == raw)
                                    prior += Int32(self.threads)
                            # Every thread participates when this slot maps to a local expert.
                            if _cta_any(duplicate, self.threads):
                                expert = Int32(-1)
            if expert >= Int32(0) and expert < experts:
                if cutlass.const_expr(self.fuse_tasks):
                    if task == Int32(0) and Int32(tid) < Int32(32):
                        previous = Int32(tid)
                        prefix = Int32(0)
                        while previous < expert:
                            count = counts[previous]
                            prefix += (count + task_block_m - Int32(1)) // task_block_m
                            previous += Int32(32)
                        prefix = cute.arch.warp_reduction_sum(prefix)
                        tiles = (
                            counts[expert] + task_block_m - Int32(1)
                        ) // task_block_m
                        tile = Int32(tid)
                        while tile < tiles:
                            task_expert[prefix + tile] = expert
                            task_begin[prefix + tile] = tile * task_block_m
                            tile += Int32(32)
                src_expert = expert
                if cutlass.const_expr(self.has_slot_to_expert):
                    src_expert = slot_to_expert[expert].to(Int32)
                if src_expert >= Int32(0) and src_expert < src_experts:
                    if cutlass.const_expr(self.compact_pair):
                        # Each CTA executes exactly one plane or route-metadata branch.
                        if task < Int32(self.first.tasks):
                            self.first.decode(
                                first, src_expert, task, Int32(tid), shared, expert
                            )
                        else:
                            self.second.decode(
                                second,
                                src_expert,
                                task - Int32(self.first.tasks),
                                Int32(tid),
                                shared,
                                expert,
                            )
                    else:
                        if task < Int32(self.first.tasks):
                            self.first.decode(first, src_expert, task, Int32(tid))
                        else:
                            self.second.decode(
                                second,
                                src_expert,
                                task - Int32(self.first.tasks),
                                Int32(tid),
                            )


@program_cache
def compile_nvfp4_csf_pair(
    first,
    second,
    ids64=False,
    indexed=False,
    fuse_tasks=False,
    packed_routes=None,
    mapped=False,
    has_slot_to_expert=False,
):
    launch = _Pair(
        first,
        second,
        indexed,
        fuse_tasks,
        packed_routes,
        mapped,
        has_slot_to_expert=has_slot_to_expert,
    )
    key = (
        first,
        second,
        bool(ids64),
        bool(indexed),
        bool(fuse_tasks),
        packed_routes,
        bool(mapped),
        bool(has_slot_to_expert),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    plane = (
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Int64, 8, cute.AddressSpace.gmem, assumed_align=8),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    return b12x_compile(
        launch,
        *plane,
        *plane,
        make_ptr(
            cutlass.Int64 if ids64 else cutlass.Int32,
            8 if ids64 else 4,
            cute.AddressSpace.gmem,
            assumed_align=8 if ids64 else 4,
        ),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        1,
        1,
        1,
        1,
        0,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        0,
        1,
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("quant.nvfp4_csf_pair", 14, key),
    )


def _matches_scale_output(plane, output, *, expected_experts=None):
    num_experts = (
        plane.num_experts if expected_experts is None else int(expected_experts)
    )
    if plane.geometry[3] in range(4, 10):
        return (
            output.dtype
            in (torch.uint8, torch.int32, torch.float8_e4m3fn, torch.float8_e8m0fnu)
            and output.ndim >= 1
            and output.shape[0] == num_experts
            and output.numel() * output.element_size()
            == num_experts * plane.rows * plane.columns
        )
    expected = (
        (num_experts, plane.columns, plane.rows)
        if plane.layout
        else (num_experts, plane.rows, plane.columns)
    )
    return (
        output.dtype in (torch.uint8, torch.float8_e4m3fn)
        and tuple(output.shape) == expected
    )


def decode_nvfp4_csf_pair(
    first,
    second,
    ids,
    out13,
    out2,
    *,
    mode=0,
    program=None,
    barriers=None,
    indexed_scales=None,
    task_metadata=None,
    task_block_m=0,
    packed_routes=None,
    expert_map=None,
    slot_to_expert=None,
):
    """Launch the precompiled pair into caller-owned native NVFP4 scale grids.

    Optional task metadata contains counts, expert indices, and row starts. The
    caller clears expert indices to -1 and provides capacity for the sum of
    ceil(count / task_block_m) across experts; inactive row starts are untouched.
    """
    if first.num_experts != second.num_experts or mode not in (0, 1, 2, 3):
        raise ValueError("NVFP4-CSF expert counts or routing mode disagree")
    if expert_map is not None and (
        expert_map.dtype != torch.int32
        or expert_map.device != first.fixed.device
        or expert_map.ndim != 1
        or not expert_map.is_contiguous()
        or packed_routes is not None
        or mode not in (0, 1)
    ):
        raise ValueError(
            "Mapped CSF expansion requires direct routes and a contiguous CUDA int32 map"
        )
    if slot_to_expert is not None and (
        slot_to_expert.dtype != torch.int32
        or slot_to_expert.device != first.fixed.device
        or slot_to_expert.ndim != 1
        or not slot_to_expert.is_contiguous()
        or packed_routes is not None
        or indexed_scales is not None
    ):
        raise ValueError(
            "slot_to_expert CSF indirection requires a contiguous CUDA int32 vector without packed_routes or indexed_scales"
        )
    if (
        ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
        or ids.device != first.fixed.device
    ):
        raise ValueError("NVFP4-CSF routes must be contiguous CUDA int32/int64")
    dst_experts = (
        first.num_experts if slot_to_expert is None else int(slot_to_expert.numel())
    )
    for batch, out in ((first, out13), (second, out2)):
        if (
            not _matches_scale_output(batch, out, expected_experts=dst_experts)
            or not out.is_contiguous()
            or out.device != batch.fixed.device
        ):
            raise ValueError("NVFP4-CSF output must match the native scale geometry")
    if first.fixed.device != second.fixed.device:
        raise ValueError("NVFP4-CSF projections must be on one CUDA device")
    if (
        out13.data_ptr() < out2.data_ptr() + out2.numel() * out2.element_size()
        and out2.data_ptr() < out13.data_ptr() + out13.numel() * out13.element_size()
    ):
        raise ValueError("NVFP4-CSF output buffers must not overlap")
    capacity = dst_experts if mode == 3 else ids.numel()
    if mode == 2 and capacity != dst_experts:
        raise ValueError("NVFP4-CSF count routing requires one count per expert")
    if not capacity and packed_routes is None:
        if barriers is not None or task_metadata is not None:
            raise ValueError("Fused decoder writes require a nonempty decoder grid")
        return
    if barriers is not None and (
        len(barriers) != 2
        or barriers[0].numel() != barriers[1].numel()
        or any(
            t.dtype != torch.int32
            or t.numel() == 0
            or t.device != first.fixed.device
            or not t.is_contiguous()
            for t in barriers
        )
    ):
        raise ValueError(
            "Fused barrier reset requires two equally sized CUDA int32 arrays"
        )
    if task_metadata is not None and (
        len(task_metadata) != 3
        or task_block_m <= 0
        or task_metadata[0].shape != (dst_experts,)
        or task_metadata[1].shape != task_metadata[2].shape
        or task_metadata[1].ndim != 1
        or any(
            t.dtype != torch.int32
            or not t.numel()
            or t.device != first.fixed.device
            or not t.is_contiguous()
            for t in task_metadata
        )
    ):
        raise ValueError(
            "Fused task metadata requires counts and two CUDA int32 vectors"
        )
    if packed_routes is not None and (
        mode != 0
        or program is None
        or len(packed_routes) != 3
        or packed_routes[2].numel() != 1
        or any(
            tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.device != first.fixed.device
            for tensor in packed_routes
        )
    ):
        raise ValueError(
            "Packed CSF routes require a prepared direct-route program and three CUDA int32 buffers"
        )
    if program is None:
        program = compile_nvfp4_csf_pair(
            first.geometry,
            second.geometry,
            ids.dtype == torch.int64,
            indexed_scales is not None,
            task_metadata is not None,
            mapped=expert_map is not None,
            has_slot_to_expert=slot_to_expert is not None,
        )

    sources = []
    for index, batch in enumerate((first, second)):
        sources.extend(
            (
                batch.fixed
                if indexed_scales is None
                else indexed_scales[index].storage,
                batch.exceptions,
                batch.task_offsets,
                batch.fixed if batch.value_lut is None else batch.value_lut,
            )
        )
    handle = id(program)
    _LAUNCH_PROGRAMS[handle] = program
    _decode_pair_op(
        sources,
        ids,
        expert_map,
        slot_to_expert,
        out13,
        out2,
        None if barriers is None else barriers[0],
        None if barriers is None else barriers[1],
        None if task_metadata is None else task_metadata[0],
        None if task_metadata is None else task_metadata[1],
        None if task_metadata is None else task_metadata[2],
        task_block_m,
        None if packed_routes is None else packed_routes[0],
        None if packed_routes is None else packed_routes[1],
        None if packed_routes is None else packed_routes[2],
        dst_experts,
        first.num_experts,
        capacity,
        mode,
        handle,
    )


@torch.library.custom_op(
    "b12x::nvfp4_csf_pair",
    mutates_args=(
        "out13",
        "out2",
        "barrier_count",
        "barrier_epoch",
        "task_expert",
        "task_begin",
        "packed_indices",
        "packed_experts",
        "packed_count",
    ),
)
def _decode_pair_op(
    sources: list[torch.Tensor],
    ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    slot_to_expert: torch.Tensor | None,
    out13: torch.Tensor,
    out2: torch.Tensor,
    barrier_count: torch.Tensor | None,
    barrier_epoch: torch.Tensor | None,
    counts: torch.Tensor | None,
    task_expert: torch.Tensor | None,
    task_begin: torch.Tensor | None,
    task_block_m: int,
    packed_indices: torch.Tensor | None,
    packed_experts: torch.Tensor | None,
    packed_count: torch.Tensor | None,
    num_experts: int,
    src_experts: int,
    capacity: int,
    routing_mode: int,
    program_handle: int,
) -> None:
    program = _LAUNCH_PROGRAMS[program_handle]

    def device_ptr(t, dtype, align):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    args = []
    for index, out in enumerate((out13, out2)):
        fixed, exceptions, task_offsets, value_lut = sources[
            index * 4 : (index + 1) * 4
        ]
        args.extend(
            (
                device_ptr(
                    fixed,
                    cutlass.Uint8,
                    16,
                ),
                device_ptr(exceptions, cutlass.Uint8, 16),
                device_ptr(task_offsets, cutlass.Int64, 8),
                device_ptr(out, cutlass.Uint8, 16),
                device_ptr(
                    value_lut,
                    cutlass.Uint8,
                    16,
                ),
            )
        )
    program(
        *args,
        device_ptr(
            ids,
            cutlass.Int64 if ids.dtype == torch.int64 else cutlass.Int32,
            8 if ids.dtype == torch.int64 else 4,
        ),
        device_ptr(sources[2] if expert_map is None else expert_map, cutlass.Int32, 4),
        0 if expert_map is None else expert_map.numel(),
        num_experts,
        sources[1].numel(),
        sources[5].numel(),
        capacity,
        routing_mode,
        device_ptr(
            sources[2] if barrier_count is None else barrier_count, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if barrier_epoch is None else barrier_epoch, cutlass.Int32, 4
        ),
        0 if barrier_count is None else barrier_count.numel(),
        device_ptr(sources[2] if counts is None else counts, cutlass.Int32, 4),
        device_ptr(
            sources[2] if task_expert is None else task_expert, cutlass.Int32, 4
        ),
        device_ptr(sources[2] if task_begin is None else task_begin, cutlass.Int32, 4),
        0 if task_expert is None else task_expert.numel(),
        task_block_m,
        device_ptr(
            sources[2] if packed_indices is None else packed_indices, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if packed_experts is None else packed_experts, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if packed_count is None else packed_count, cutlass.Int32, 4
        ),
        device_ptr(
            sources[2] if slot_to_expert is None else slot_to_expert, cutlass.Int32, 4
        ),
        src_experts,
        current_cuda_stream(),
    )


@_decode_pair_op.register_fake
def _decode_pair_fake(
    sources,
    ids,
    expert_map,
    slot_to_expert,
    out13,
    out2,
    barrier_count,
    barrier_epoch,
    counts,
    task_expert,
    task_begin,
    task_block_m,
    packed_indices,
    packed_experts,
    packed_count,
    num_experts,
    src_experts,
    capacity,
    routing_mode,
    program_handle,
) -> None:
    pass


@dataclass(frozen=True)
class Nvfp4CsfDecoder:
    """Compressed expert planes and retained int32/int64 routing programs."""

    first: Nvfp4CsfBatch
    second: Nvfp4CsfBatch
    programs: tuple
    routing_programs: tuple
    active: torch.Tensor
    indexed_scales: tuple | None = None
    indexed_programs: tuple | None = None
    bitmap_routes: bool = False
    direct_routes: bool = False
    packed_route_geometry: tuple | None = None
    packed_route_programs: tuple | None = None
    mapped_programs: tuple | None = None
    mapped_routing_programs: tuple | None = None
    mapped_indexed_programs: tuple | None = None
    slot_programs: tuple | None = None
    mapped_slot_programs: tuple | None = None

    @classmethod
    def prepare(
        cls,
        first,
        second,
        out13,
        out2,
        *,
        indexed_scales=None,
        allocate=None,
        slot_to_expert: bool = False,
    ):
        from b12x._lib.quant.csf_routing import compile_csf_active_experts

        expected_experts = int(out13.shape[0]) if slot_to_expert else None
        if slot_to_expert and (
            out13.ndim < 1
            or out2.ndim < 1
            or int(out13.shape[0]) != int(out2.shape[0])
            or int(out13.shape[0]) > first.num_experts
        ):
            raise ValueError(
                "NVFP4-CSF slot_to_expert scratch must have matching slot count <= num_experts"
            )
        for plane, output in ((first, out13), (second, out2)):
            plane.validate()
            if (
                not _matches_scale_output(
                    plane, output, expected_experts=expected_experts
                )
                or output.device != plane.fixed.device
                or not output.is_contiguous()
            ):
                raise ValueError(
                    "NVFP4-CSF scratch must match native E4M3 scale storage"
                )
        if first.num_experts != second.num_experts:
            raise ValueError("NVFP4-CSF projections must have equal expert counts")
        if first.fixed.device != second.fixed.device:
            raise ValueError("NVFP4-CSF projections must be on one CUDA device")
        if (
            out13.data_ptr() < out2.data_ptr() + out2.numel() * out2.element_size()
            and out2.data_ptr()
            < out13.data_ptr() + out13.numel() * out13.element_size()
        ):
            raise ValueError("NVFP4-CSF output buffers must not overlap")
        programs = tuple(
            compile_nvfp4_csf_pair(first.geometry, second.geometry, ids64)
            for ids64 in (False, True)
        )
        return cls(
            first,
            second,
            programs,
            tuple(
                compile_csf_active_experts(
                    ids64, first.num_experts if first.geometry[3] in range(4, 10) else 0
                )
                for ids64 in (False, True)
            ),
            (torch.empty if allocate is None else allocate)(
                (first.num_experts,), dtype=torch.int32, device=first.fixed.device
            ),
            indexed_scales=indexed_scales,
            bitmap_routes=first.geometry[3] in range(4, 10),
            indexed_programs=(
                tuple(
                    compile_nvfp4_csf_pair(first.geometry, second.geometry, ids64, True)
                    for ids64 in (False, True)
                )
                if indexed_scales is not None
                else None
            ),
            mapped_programs=tuple(
                compile_nvfp4_csf_pair(
                    first.geometry, second.geometry, ids64, mapped=True
                )
                for ids64 in (False, True)
            ),
            mapped_routing_programs=tuple(
                compile_csf_active_experts(
                    ids64,
                    first.num_experts if first.geometry[3] in range(4, 10) else 0,
                    mapped=True,
                )
                for ids64 in (False, True)
            ),
            mapped_indexed_programs=(
                tuple(
                    compile_nvfp4_csf_pair(
                        first.geometry, second.geometry, ids64, True, mapped=True
                    )
                    for ids64 in (False, True)
                )
                if indexed_scales is not None
                else None
            ),
            slot_programs=(
                tuple(
                    compile_nvfp4_csf_pair(
                        first.geometry,
                        second.geometry,
                        ids64,
                        has_slot_to_expert=True,
                    )
                    for ids64 in (False, True)
                )
                if slot_to_expert
                else None
            ),
            mapped_slot_programs=(
                tuple(
                    compile_nvfp4_csf_pair(
                        first.geometry,
                        second.geometry,
                        ids64,
                        mapped=True,
                        has_slot_to_expert=True,
                    )
                    for ids64 in (False, True)
                )
                if slot_to_expert
                else None
            ),
        )

    def decode_all(self, out13, out2, *, slot_to_expert=None):
        """Expand every expert (or every mapped slot) on the current stream."""
        program = (
            self.programs[0]
            if slot_to_expert is None
            else (None if self.slot_programs is None else self.slot_programs[0])
        )
        decode_nvfp4_csf_pair(
            self.first,
            self.second,
            self.active,
            out13,
            out2,
            mode=3,
            program=program,
            slot_to_expert=slot_to_expert,
        )

    def decode(
        self,
        ids,
        out13,
        out2,
        *,
        barriers=None,
        packed_routes=None,
        expert_map=None,
        slot_to_expert=None,
    ):
        from b12x._lib.quant.csf_routing import mark_active_experts

        if packed_routes is not None:
            geometry = self.packed_route_geometry
            if (
                geometry is None
                or self.packed_route_programs is None
                or ids.numel() > geometry[0]
                or len(packed_routes) != 3
                or packed_routes[0].numel() < geometry[2]
                or packed_routes[1].numel() < geometry[3]
                or expert_map is not None
                or slot_to_expert is not None
            ):
                raise ValueError("Packed CSF routes exceed their prepared geometry")
            decode_nvfp4_csf_pair(
                self.first,
                self.second,
                ids,
                out13,
                out2,
                program=self.packed_route_programs[int(ids.dtype == torch.int64)],
                barriers=barriers,
                packed_routes=packed_routes,
            )
            return
        # Build presence once for batch decode. Repeated token routes do not
        # imply that every expert is active. Long prefills bound the scan work
        # by expanding the complete, statically sized expert set instead.
        dst_experts = (
            self.first.num_experts
            if slot_to_expert is None
            else int(slot_to_expert.numel())
        )
        mode = 0
        if ids.numel() >= 16 * dst_experts:
            mode = 3
            expert_map = None
        elif ids.numel() >= 64 and not self.direct_routes:
            routing = (
                self.routing_programs
                if expert_map is None
                else self.mapped_routing_programs
            )
            if dst_experts > self.active.numel():
                raise ValueError(
                    "slot_to_expert length exceeds CSF decoder active scratch capacity"
                )
            active = (
                self.active if slot_to_expert is None else self.active[:dst_experts]
            )
            mark_active_experts(
                ids, active, routing[int(ids.dtype == torch.int64)], expert_map
            )
            ids, mode = active, 2
            expert_map = None
        # Short route lists retain direct duplicate checks. Equal-size spans
        # avoid assigning a large gate/up slab and a small down slab the same
        # CTA budget. Presence and full-expert expansion retain their slab grid.
        indexed = (
            self.indexed_programs is not None
            and mode == 0
            and slot_to_expert is None
        )
        if slot_to_expert is not None:
            slot_progs = (
                self.slot_programs
                if expert_map is None
                else self.mapped_slot_programs
            )
            program = (
                None
                if slot_progs is None
                else slot_progs[int(ids.dtype == torch.int64)]
            )
        else:
            if expert_map is None:
                programs = self.indexed_programs if indexed else self.programs
            else:
                programs = (
                    self.mapped_indexed_programs if indexed else self.mapped_programs
                )
            program = programs[int(ids.dtype == torch.int64)]
        decode_nvfp4_csf_pair(
            self.first,
            self.second,
            ids,
            out13,
            out2,
            mode=mode,
            program=program,
            barriers=barriers,
            indexed_scales=self.indexed_scales if indexed else None,
            expert_map=expert_map,
            slot_to_expert=slot_to_expert,
        )
