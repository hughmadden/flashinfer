"""ABI 15 layout, emitted PTX, and synthetic peer traffic across 32-bit boundaries."""

from __future__ import annotations

import ctypes
import inspect
from pathlib import Path
import re
import subprocess

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int64, Uint32, Uint64
import pytest
import torch

from b12x.comm.roce import (
    _allgather_cute,
    _oneshot_cute,
    _ring2_cute,
    _ring_scatter_gather_cute,
    _scatter_gather_cute,
    _twoshot_cute,
    _varlen_cute,
)
from b12x.comm.roce._cute_intrinsics import (
    ld_relaxed_sys_u32,
    ld_relaxed_sys_u64,
    spin_until_eq_acquire_sys_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
)
from b12x.comm.roce._proxy import ABI_VERSION, Layout, _compiler, load


MODES = (
    "oneshot",
    "twoshot",
    "allgather",
    "reduce_scatter",
    "gather_shards",
    "varlen",
    "ring2",
    "ring_rs",
    "ring_ag",
    "ring_rsag",
)
DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _launch(mode, dtype, world):
    name = str(dtype).removeprefix("torch.")
    common = (world, 0, 256, 2, 128, 2)
    pipe = (world, 0, 256, 128, 2, 64)
    if mode == "oneshot":
        return _oneshot_cute._RoceOneshotLaunch(name, *common)
    if mode == "allgather":
        return _allgather_cute._RoceAllGatherLaunch(*common)
    if mode == "twoshot":
        return _twoshot_cute._RoceTwoshotLaunch(name, *pipe)
    if mode == "varlen":
        return _varlen_cute._RoceVarlenLaunch(world, 0, 256, 128, 2, 512)
    if mode == "ring2":
        return _ring2_cute.RoceRing2AllReduceLaunch(name, *common)
    if mode.startswith("ring_"):
        return _ring_scatter_gather_cute._RoceRingScatterGatherLaunch(mode, name, *pipe)
    return _scatter_gather_cute._RoceScatterGatherLaunch(mode, name, *pipe)


def _arguments(launch, values=None):
    if values is not None:
        assert set(inspect.signature(launch.__call__).parameters) <= values.keys()
    values = values or {}
    result = []
    for name, parameter in inspect.signature(launch.__call__).parameters.items():
        if name in values:
            value = values[name]
        elif parameter.annotation == "cute.Pointer":
            value = _oneshot_cute._dummy(cutlass.Uint32, 16)
        elif name == "stream":
            value = cuda.CUstream(0)
        else:
            value = 16
        result.append(value)
    return result


def test_native_layout_and_warning_free_build(tmp_path):
    source = Path(_oneshot_cute.__file__).with_name("_roce_proxy.c")
    library = tmp_path / "proxy.so"
    subprocess.run(
        [
            _compiler(),
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-o",
            str(library),
            str(source),
            "-libverbs",
            "-lpthread",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert ctypes.CDLL(str(library)).roce_abi_version() == ABI_VERSION == 15
    assert load().roce_abi_version() == 15
    for world in (2, 4):
        layout = Layout(world, 4096, 256 << 10, 256 << 10)
        assert layout.pipe_send_off == layout.ctrl_off + 8192
        assert layout.flag_stride == 128 and layout.slots == 2


@pytest.mark.parametrize(
    "sequence,kind", [(1 << 31, 0), (1 << 32, 0), ((1 << 63) - 1, 1)]
)
def test_health_reads_unsigned_sequence_and_diagnostics(sequence, kind):
    from b12x.comm.roce.roce_oneshot import RoceOneshotAllReduce

    runtime = RoceOneshotAllReduce.__new__(RoceOneshotAllReduce)
    runtime._proxy = None
    runtime.rank = 0
    control = torch.zeros(64, dtype=torch.uint8)
    runtime._ctrl_u64 = control[:16].view(torch.uint64)
    runtime._ctrl_u32 = control.view(torch.uint32)
    runtime._ctrl_u64_np = runtime._ctrl_u64.numpy()
    runtime._ctrl_u32_np = runtime._ctrl_u32.numpy()
    assert not runtime.poisoned
    runtime._ctrl_u32[12:15] = torch.tensor([3, 1, kind], dtype=torch.uint32)
    runtime._ctrl_u64[1] = sequence
    assert runtime.poisoned
    with pytest.raises(RuntimeError, match=f"sequence {sequence}") as error:
        runtime.check_health()
    assert "rank 3" in str(error.value)
    assert ("unusable byte count" if kind else "HCA 1") in str(error.value)


def _inspect_control_ptx(ptx, launch):
    """Resolve scalar control stores from the PTX kernel parameter and address arithmetic."""
    parameters = list(inspect.signature(launch.kernel).parameters)
    ctrl_index = parameters.index("ctrl_base")
    registers = {}
    stores = []
    fences = []

    def value(operand):
        operand = operand.strip()
        if operand in registers:
            return registers[operand]
        try:
            return (0, {int(operand, 0)})
        except ValueError:
            return None

    for line_number, line in enumerate(ptx.splitlines()):
        match = re.search(r"ld\.param\.b64\s+(%rd\d+),\s*\[.*_param_(\d+)\]", line)
        if match and int(match[2]) == ctrl_index:
            registers[match[1]] = (1, {0})
        match = re.search(
            r"(add\.s64|shl\.b64|and\.b64|mov\.b64)\s+(%rd\d+),\s*([^;]+);", line
        )
        if match:
            op, dst, operands = match.groups()
            parts = operands.split(",")
            left = value(parts[0])
            right = value(parts[1]) if len(parts) == 2 else None
            result = None
            if op == "and.b64" and right in ((0, {1}), (0, {4})):
                result = (0, {0, next(iter(right[1]))})
            elif op == "mov.b64":
                result = left
            elif left is not None and right is not None:
                if op == "add.s64":
                    result = (
                        left[0] + right[0],
                        {a + b for a in left[1] for b in right[1]},
                    )
                elif op == "shl.b64" and left[0] == right[0] == 0:
                    result = (0, {a << b for a in left[1] for b in right[1]})
            registers.pop(dst, None)
            if result is not None:
                registers[dst] = result
        match = re.search(r"st\.relaxed\.sys\.global\.u(32|64)\s+\[(%rd\d+)\]", line)
        if match:
            address = registers.get(match[2])
            if match[1] == "32":
                assert address is not None and address[0] == 1, line
                # Bytes 0..15 belong exclusively to the u64 seq/error words.
                assert address[1] <= set(range(16, 60, 4)), (line, address)
            if address is not None and address[0] == 1:
                stores.append((line_number, int(match[1]), address[1]))
        if "fence.sc.sys;" in line:
            fences.append(line_number)
    errors = [line for line, width, offsets in stores if width == 64 and offsets == {8}]
    assert errors, "missing 64-bit CTRL_ERROR publication"
    for error in errors:
        fence = max(line for line in fences if line < error)
        for offset in (48, 52, 56):
            diagnostic = max(
                line
                for line, width, offsets in stores
                if line < error and width == 32 and offsets == {offset}
            )
            assert diagnostic < fence < error


COMPILE_CASES = [
    (mode, dtype, world)
    for mode in MODES
    for world in (2, 4)
    for dtype in (DTYPES if mode not in ("allgather", "varlen") else (torch.uint8,))
    if world == 4 or not mode.startswith("ring")
]


@pytest.mark.parametrize("arch", ["sm_121a", "sm_120a", "sm_103a"])
@pytest.mark.parametrize("mode,dtype,world", COMPILE_CASES)
def test_compile_and_ptx(mode, dtype, world, arch, tmp_path):
    launch = _launch(mode, dtype, world)
    compiled = cute.compile(
        launch,
        *_arguments(launch),
        options=f"--gpu-arch {arch} --keep-ptx --dump-dir {tmp_path}",
    )
    ptx = compiled.__ptx__
    assert ptx and f".target {arch}" in ptx
    for instruction in (
        "ld.relaxed.gpu.global.u64",
        "ld.acquire.sys.global.u64",
        "st.relaxed.sys.global.u64",
        "st.release.gpu.global.u64",
        "setp.ne.u64",
        "fence.sc.sys;",
        "atom.relaxed.gpu.global.add.u32",
    ):
        assert instruction in ptx, (mode, instruction)
    if mode == "ring2":
        assert "ld.acquire.gpu.global.u64" in ptx
    else:
        assert "ld.relaxed.sys.global.u64" in ptx
    _inspect_control_ptx(ptx, launch)


@pytest.fixture(scope="module")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("synthetic peer traffic requires a CUDA device")
    with torch.cuda.device(0):
        yield torch.device("cuda", 0)


@pytest.fixture(scope="module")
def compiled_gpu(gpu):
    cache = {}

    def get(mode, dtype, world):
        key = (mode, dtype, world)
        if key not in cache:
            launch = _launch(*key)
            cache[key] = (
                launch,
                cute.compile(launch, *_arguments(launch)),
            )
        return cache[key]

    return get


def _synthetic(mode, dtype, world, nbytes, grid, epoch, gpu):
    """Provide each receive row and flag without a NIC or transport runtime."""
    ring = mode.startswith("ring_")
    pipe = mode in ("twoshot", "reduce_scatter", "gather_shards") or ring
    slot_bytes = max(4096, nbytes)
    layout = Layout(world, slot_bytes, slot_bytes, slot_bytes)
    region = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=gpu)
    counters = torch.zeros(32 + 4 * 1025, dtype=torch.uint8, device=gpu)
    counters[:32].view(torch.uint64)[0] = epoch
    ctrl = region[layout.ctrl_off : layout.ctrl_off + 8192]
    seq = epoch + 1
    slot = seq & 1
    itemsize = torch.empty((), dtype=dtype).element_size()
    count = nbytes // itemsize
    # Small integer inputs keep hop-by-hop rounding exact for every reduction dtype.
    pattern = (torch.arange(count, device=gpu) % 7).to(dtype)
    sources = [pattern + rank + 1 for rank in range(world)]
    summed = torch.stack(sources).float().sum(0).to(dtype)
    source = sources[0]
    reference = summed
    chunk_packs = 1024
    chunks = (nbytes // world // (2 if ring else 1) + 16383) // 16384
    counts = torch.tensor(
        [nbytes - 16 * rank for rank in range(world)], device=gpu, dtype=torch.int64
    )

    def put(offset, tensor):
        raw = tensor.contiguous().view(torch.uint8)
        region[offset : offset + raw.numel()].copy_(raw)

    def flag(offset, sequence):
        region[offset : offset + 8].view(torch.uint64)[0] = sequence

    if mode in ("oneshot", "allgather", "ring2"):
        for rank in range(world):
            put(layout.recv_off + (rank * 2 + slot) * slot_bytes, sources[rank])
            for rail in range(2):
                flag(layout.flag_off + ((rank * 2 + slot) * 2 + rail) * 128, seq)
        if mode == "allgather":
            reference = torch.cat(sources)
        if mode == "ring2":
            slot2 = (seq + 1) & 1
            for rank in range(world):
                even = rank % 2 == 0
                lo_peer = (rank + (1 if even else -1)) % world
                hi_peer = (rank + (-1 if even else 1)) % world
                partial = torch.cat(
                    (
                        sources[rank][: count // 2] + sources[lo_peer][: count // 2],
                        sources[rank][count // 2 :] + sources[hi_peer][count // 2 :],
                    )
                )
                put(layout.recv_off + (rank * 2 + slot2) * slot_bytes, partial)
                for rail in range(2):
                    flag(
                        layout.flag_off + ((rank * 2 + slot2) * 2 + rail) * 128, seq + 1
                    )
    elif mode == "varlen":
        reference = torch.full((world * count,), -1, dtype=dtype, device=gpu)
        for rank in range(world):
            valid = (nbytes - 16 * rank) // itemsize
            reference[rank * count : rank * count + valid] = sources[rank][:valid]
            put(
                layout.varlen_recv_off + (slot * world + rank) * layout.varlen_bytes,
                sources[rank],
            )
            for chunk in range((nbytes + 16383) // 16384):
                for rail in range(2):
                    flag(
                        layout.varlen_flag_off
                        + (((slot * world + rank) * 512 + chunk) * 2 + rail) * 128,
                        seq,
                    )
    elif pipe:
        shard = count // world
        if mode in ("gather_shards", "ring_ag"):
            source = sources[0][:shard].contiguous()
            reference = torch.cat(
                [sources[r][r * shard : (r + 1) * shard] for r in range(world)]
            )
        if mode in ("reduce_scatter", "ring_rs"):
            reference = summed[:shard]
        if ring:
            half = shard // 2
            half_cap = layout.shard_cap // 2
            for direction in range(2):
                for step in range(world - 1):
                    shard_rank = ((-2 - step) if direction == 0 else (2 + step)) % world
                    start = shard_rank * shard + direction * half
                    ranks = [
                        ((-j) if direction == 0 else j) % world
                        for j in range(1, step + 2)
                    ]
                    partial = (
                        torch.stack([sources[r][start : start + half] for r in ranks])
                        .float()
                        .sum(0)
                        .to(dtype)
                    )
                    put(
                        layout.pipe_recv_off
                        + (direction * (world - 1) + step) * half_cap,
                        partial,
                    )
                    gather_rank = (
                        (-1 - step) if direction == 0 else (1 + step)
                    ) % world
                    start = gather_rank * shard + direction * half
                    gathered = sources[gather_rank] if mode == "ring_ag" else summed
                    put(
                        layout.pipe_recv_off
                        + ((2 + direction) * (world - 1) + step) * half_cap,
                        gathered[start : start + half],
                    )
        else:
            for rank in range(world):
                put(
                    layout.pipe_recv_off + rank * 2 * layout.shard_cap,
                    sources[rank][:shard],
                )
                gathered = sources[rank] if mode == "gather_shards" else summed
                put(
                    layout.pipe_recv_off + (rank * 2 + 1) * layout.shard_cap,
                    gathered[rank * shard : (rank + 1) * shard],
                )
        for row in range(2 * world):
            for chunk in range(chunks * (world - 1 if ring else 1)):
                for rail in range(2):
                    flag(
                        layout.pipe_flag_off + ((row * 64 + chunk) * 2 + rail) * 128,
                        seq,
                    )
        ctrl[128:136].view(torch.uint64)[0] = seq
    output = torch.full_like(reference, -1)
    base = region.data_ptr()
    counter = counters.data_ptr()
    ptr = lambda t: _oneshot_cute.make_ptr(
        cutlass.Uint32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )
    values = dict(
        input_ptr=ptr(source),
        addend_ptr=ptr(source),
        has_addend=0,
        source_ptr=ptr(source),
        output_ptr=ptr(output),
        addend_base=0,
        size_packs=nbytes // 16,
        nbytes=nbytes,
        shard_packs=nbytes // 16,
        row_packs=nbytes // 16,
        col_row_packs=0,
        chunk_packs=chunk_packs,
        chunks=chunks,
        shard_cap=layout.shard_cap,
        recv_base=base
        + (
            layout.pipe_recv_off
            if pipe
            else layout.varlen_recv_off
            if mode == "varlen"
            else layout.recv_off
        ),
        flag_base=base
        + (
            layout.pipe_flag_off
            if pipe
            else layout.varlen_flag_off
            if mode == "varlen"
            else layout.flag_off
        ),
        send_base=base + (layout.pipe_send_off if pipe else layout.send_off),
        ctrl_base=base + layout.ctrl_off,
        slot_bytes=slot_bytes,
        epoch_ptr=counter,
        poison_ptr=counter + 8,
        step1_ready_ptr=counter + 16,
        step2_ready_ptr=counter + 24,
        stage_counter_ptr=counter + 32,
        stage1_counter_ptr=counter + 32,
        stage2_counter_ptr=counter + 36,
        tail_counter_ptr=counter + 40,
        counter_base=counter + 32,
        gate_ptr=0,
        spin_limit=1_000_000,
        counts_base=counts.data_ptr(),
        limit_packs=nbytes // 16,
        row_bytes=layout.varlen_bytes,
        output_row_bytes=nbytes,
        copy_own=1,
        grid_x=grid,
        stream=cuda.CUstream(torch.cuda.current_stream(gpu).cuda_stream),
    )
    return values, output, reference, ctrl, counters, (region, source, counts)


GPU_CASES = [
    case for case in COMPILE_CASES if case[0] not in ("allgather", "varlen")
] + [
    (mode, dtype, world)
    for mode in ("allgather", "varlen")
    for dtype in (*DTYPES, torch.int32, torch.int64, torch.uint8)
    for world in (2, 4)
]


@pytest.mark.parametrize("mode,dtype,world", GPU_CASES)
@pytest.mark.parametrize("boundary", [0x7FFF_FFFF, 0xFFFF_FFFF])
@pytest.mark.parametrize("grid,nbytes", [(1, 256), (4, 4096), (4, 65536), (4, 262144)])
def test_synthetic_boundary_collectives(
    compiled_gpu, gpu, mode, dtype, world, boundary, grid, nbytes
):
    launch, compiled = compiled_gpu(mode, dtype, world)
    epoch = boundary - 1
    for _ in range(2):
        values, output, reference, ctrl, counters, keepalive = _synthetic(
            mode, dtype, world, nbytes, grid, epoch, gpu
        )
        compiled(*_arguments(launch, values))
        torch.cuda.synchronize(gpu)
        expected = epoch + (2 if mode == "ring2" else 1)
        assert counters[:32].view(torch.uint64).cpu().tolist()[:2] == [expected, 0]
        assert ctrl[:16].view(torch.uint64).cpu().tolist() == [expected, 0]
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        descriptors = ctrl[16:48].view(torch.uint32).cpu().tolist()
        slot = (epoch + 1) & 1
        expected_nbytes = [0, 0]
        expected_kinds = [0, 0]
        expected_chunks = [0, 0, 0, 0]
        if mode == "ring2":
            expected_nbytes = [nbytes, nbytes]
            expected_kinds[slot] = 5
            expected_kinds[slot ^ 1] = 6
        else:
            expected_nbytes[slot] = nbytes
            expected_kinds[slot] = {
                "oneshot": 0,
                "allgather": 0,
                "twoshot": 1,
                "varlen": 2,
                "reduce_scatter": 3,
                "gather_shards": 4,
                "ring_rs": 7,
                "ring_ag": 8,
                "ring_rsag": 9,
            }[mode]
            if mode not in ("oneshot", "allgather"):
                expected_chunks[slot] = values["chunk_packs"]
                expected_chunks[2 + slot] = (
                    (nbytes + 16383) // 16384 if mode == "varlen" else values["chunks"]
                )
        assert descriptors[:2] == expected_nbytes
        assert descriptors[2:4] == expected_kinds
        assert descriptors[4:] == expected_chunks
        ready_counts = {}
        if mode in ("twoshot", "reduce_scatter", "ring_rs", "ring_rsag"):
            ready_counts[0x100] = values["chunks"] * (
                world - 1 if mode.startswith("ring_") else 1
            )
        if mode in ("twoshot", "gather_shards", "ring_ag", "ring_rsag"):
            ready_counts[0x300] = values["chunks"]
        if mode == "varlen":
            ready_counts[0x500] = (nbytes + 16383) // 16384
        for offset, count in ready_counts.items():
            words = ctrl[offset : offset + 8 * (count + 1)].view(torch.uint64)
            assert words.cpu().tolist() == [epoch + 1] * count + [0]
        if mode == "ring2":
            # Single-block launches synchronize inside the CTA without publishing step-ready words.
            expected_ready = [epoch + 1, epoch + 2] if grid > 1 else [0, 0]
            assert counters[16:32].view(torch.uint64).cpu().tolist() == expected_ready
        epoch = expected
        del keepalive


class _ObserveError:
    @cute.jit
    def __call__(
        self, ctrl: Int64, result: Int64, expected: Uint64, stream: cuda.CUstream
    ):
        self.kernel(ctrl, result, expected).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ctrl: Int64, result: Int64, expected: Uint64):
        expired = spin_until_eq_acquire_sys_u64(
            ctrl + Int64(8), expected, Uint32(100_000_000)
        )
        st_relaxed_sys_u64(result, ld_relaxed_sys_u64(ctrl + Int64(8)))
        for index in cutlass.range_constexpr(3):
            diagnostic = ld_relaxed_sys_u32(ctrl + Int64(48 + 4 * index))
            st_relaxed_sys_u32(result + Int64(8 + 4 * index), diagnostic)
        st_relaxed_sys_u32(result + Int64(20), expired)


@pytest.fixture(scope="module")
def observer_gpu(gpu):
    observer = cute.compile(_ObserveError(), 16, 16, Uint64(1), cuda.CUstream(0))
    control = torch.zeros(64, dtype=torch.uint8, device=gpu)
    control[8:16].view(torch.uint64).fill_(1)
    result = torch.zeros(24, dtype=torch.uint8, device=gpu)
    observer(
        control.data_ptr(),
        result.data_ptr(),
        Uint64(1),
        cuda.CUstream(torch.cuda.current_stream(gpu).cuda_stream),
    )
    torch.cuda.synchronize(gpu)
    return observer


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("failure", ["peer", "release", "invalid_count"])
def test_error_publication_order(compiled_gpu, observer_gpu, gpu, mode, failure):
    if failure == "invalid_count" and mode != "varlen":
        pytest.skip("only variable-length gather validates device counts")
    if failure == "release" and mode in ("oneshot", "allgather", "varlen", "ring2"):
        pytest.skip("operation has no pipe_send release wait")
    launch, compiled = compiled_gpu(mode, torch.float32, 4)
    # Materialize the CUDA library before the observer begins polling.
    warmup = _synthetic(
        mode, torch.float32, 4, 4096 if mode == "varlen" else 256, 1, 1, gpu
    )
    compiled(*_arguments(launch, warmup[0]))
    torch.cuda.synchronize(gpu)
    del warmup
    values, output, reference, ctrl, counters, keepalive = _synthetic(
        mode, torch.float32, 4, 65536, 4, 0xFFFF_FFFF, gpu
    )
    region, source, counts = keepalive
    ctrl[48:60].view(torch.uint32).fill_(0xDEADBEEF)
    expected_peer, expected_rail, expected_kind = 1, 1, 0
    if failure == "invalid_count":
        counts[1] = 3
        expected_rail, expected_kind = 0, 1
    elif failure == "release":
        ctrl[128:136].zero_()
        expected_peer, expected_rail = 0, 0
    else:
        # One missing rail makes the reported peer/HCA deterministic.
        flag_index = (1 * 2 + 0) * 2 + 1
        if mode.startswith("ring_"):
            flag_index = (4 * 64 * 2 if mode == "ring_ag" else 0) + 1
            expected_peer = 3
        elif mode == "varlen":
            flag_index = 1 * 512 * 2 + 1
        elif mode in ("twoshot", "reduce_scatter", "gather_shards"):
            flag_index = ((4 if mode == "gather_shards" else 0) + 1) * 64 * 2 + 1
        offset = values["flag_base"] - region.data_ptr() + flag_index * 128
        region[offset : offset + 8].zero_()
    result = torch.zeros(24, dtype=torch.uint8, device=gpu)
    observing = torch.cuda.Stream(device=gpu)
    worker = torch.cuda.Stream(device=gpu)
    observing.wait_stream(torch.cuda.current_stream(gpu))
    worker.wait_stream(torch.cuda.current_stream(gpu))
    values["stream"] = cuda.CUstream(worker.cuda_stream)
    observer_gpu(
        ctrl.data_ptr(),
        result.data_ptr(),
        Uint64(0x1_0000_0000),
        cuda.CUstream(observing.cuda_stream),
    )
    compiled(*_arguments(launch, values))
    torch.cuda.synchronize(gpu)
    assert result[:8].view(torch.uint64).item() == 0x1_0000_0000
    assert result[8:].view(torch.uint32).cpu().tolist() == [
        expected_peer,
        expected_rail,
        expected_kind,
        0,
    ]
    assert counters[:16].view(torch.uint64).cpu().tolist() == [
        0xFFFF_FFFF,
        0x1_0000_0000,
    ]


def _run_ring_sg_launcher_synthetic(
    gpu: torch.device,
    mode: str,
    dtype: torch.dtype,
    nbytes: int,
    *,
    col_row_bytes: int = 0,
    use_addend: bool = False,
    epoch: int = 0xFFFF_FFFF,
) -> None:
    """Execute ``_ring_scatter_gather_cute.get_launcher`` on synthetic ABI-15 peer state."""
    world = 4
    rank = 0
    layout = Layout(world, 4096, max(nbytes, 65536), 0)
    max_chunks = layout.max_chunks
    region = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=gpu)
    counters = torch.zeros(32 + 4 * (2 * max_chunks + 4), dtype=torch.uint8, device=gpu)
    counters[:8].view(torch.uint64)[0] = epoch
    ctrl = region[layout.ctrl_off : layout.ctrl_off + 8192]
    seq = epoch + 1
    ctrl[128:136].view(torch.uint64)[0] = seq

    elem_bytes = torch.empty((), dtype=dtype).element_size()
    elems = nbytes // elem_bytes
    shard = elems // world
    half = shard // 2
    half_cap = layout.shard_cap // 2
    size_packs = nbytes // 16
    half_shard_packs = size_packs // (2 * world)
    chunk_packs = max(1, half_shard_packs // 4)
    chunks = (half_shard_packs + chunk_packs - 1) // chunk_packs

    sources = [
        ((torch.arange(elems, device=gpu, dtype=torch.int64) % 13) + r * 3 + 1).to(
            dtype
        )
        for r in range(world)
    ]
    addend = (
        ((torch.arange(elems, device=gpu, dtype=torch.int64) % 7) + 2).to(dtype)
        if use_addend
        else None
    )
    eff0 = (sources[0].float() + addend.float()).to(dtype) if use_addend else sources[0]
    eff_sources = [eff0, *sources[1:]]
    summed = torch.stack(eff_sources).float().sum(0).to(dtype)

    def put(offset: int, tensor: torch.Tensor) -> None:
        raw = tensor.contiguous().view(torch.uint8)
        region[offset : offset + raw.numel()].copy_(raw)

    for direction in range(2):
        for step in range(world - 1):
            shard_rank = ((-2 - step) if direction == 0 else (2 + step)) % world
            start = shard_rank * shard + direction * half
            ranks = [
                ((-j) if direction == 0 else j) % world for j in range(1, step + 2)
            ]
            partial = (
                torch.stack([eff_sources[r][start : start + half] for r in ranks])
                .float()
                .sum(0)
                .to(dtype)
            )
            put(
                layout.pipe_recv_off + (direction * (world - 1) + step) * half_cap,
                partial,
            )

            gather_rank = ((-1 - step) if direction == 0 else (1 + step)) % world
            start = gather_rank * shard + direction * half
            gathered = sources[gather_rank] if mode == "ring_ag" else summed
            put(
                layout.pipe_recv_off
                + ((2 + direction) * (world - 1) + step) * half_cap,
                gathered[start : start + half],
            )

    for row in range(2 * world):
        for ch in range(chunks * (world - 1)):
            for rail in range(2):
                off = layout.pipe_flag_off + ((row * max_chunks + ch) * 2 + rail) * 128
                region[off : off + 8].view(torch.uint64)[0] = seq

    if mode == "ring_ag":
        inp = sources[0][:shard].contiguous()
        flat_ref = torch.cat(
            [sources[r][r * shard : (r + 1) * shard] for r in range(world)]
        )
        if col_row_bytes > 0:
            col_elems = col_row_bytes // elem_bytes
            rows = shard // col_elems
            ref = (
                flat_ref.view(world, rows, col_elems)
                .transpose(0, 1)
                .contiguous()
                .view(-1)
            )
        else:
            ref = flat_ref
    elif mode == "ring_rs":
        inp = sources[0].contiguous()
        ref = summed[:shard]
    else:
        inp = sources[0].contiguous()
        ref = summed

    out = torch.full_like(ref, -99)
    launcher = _ring_scatter_gather_cute.get_launcher(
        mode, dtype, world, rank, 256, 128, 2, max_chunks, gpu.index or 0
    )
    base = region.data_ptr()
    cbase = counters.data_ptr()
    launcher(
        inp.data_ptr(),
        out.data_ptr(),
        size_packs,
        nbytes,
        chunk_packs,
        chunks,
        base + layout.pipe_send_off,
        base + layout.pipe_recv_off,
        base + layout.pipe_flag_off,
        layout.shard_cap,
        base + layout.ctrl_off,
        cbase,
        cbase + 32,
        cbase + 8,
        1_000_000,
        4,
        col_row_bytes // 16,
        addend.data_ptr() if use_addend else 0,
    )
    torch.cuda.synchronize(gpu)
    assert counters[:16].view(torch.uint64).cpu().tolist() == [seq, 0]
    assert torch.equal(out, ref)

    if use_addend and mode in ("ring_rs", "ring_rsag"):
        half_p_bytes = (size_packs // 2) * 16
        half_shard_bytes = half * elem_bytes
        # Verify step-0 staged CW/CCW shards include inp + addend.
        cw_sh0, ccw_sh0 = 3, 1
        sent_cw0 = region[
            layout.pipe_send_off + cw_sh0 * half_shard_bytes : layout.pipe_send_off
            + (cw_sh0 + 1) * half_shard_bytes
        ].view(dtype)
        sent_ccw0 = region[
            layout.pipe_send_off
            + half_p_bytes
            + ccw_sh0 * half_shard_bytes : layout.pipe_send_off
            + half_p_bytes
            + (ccw_sh0 + 1) * half_shard_bytes
        ].view(dtype)
        assert torch.equal(sent_cw0, eff0[cw_sh0 * shard : cw_sh0 * shard + half])
        assert torch.equal(
            sent_ccw0, eff0[ccw_sh0 * shard + half : (ccw_sh0 + 1) * shard]
        )

        # Verify step-1 intermediate CW/CCW reductions include inp + addend.
        cw_sh1, ccw_sh1 = 2, 2
        sent_cw1 = region[
            layout.pipe_send_off + cw_sh1 * half_shard_bytes : layout.pipe_send_off
            + (cw_sh1 + 1) * half_shard_bytes
        ].view(dtype)
        sent_ccw1 = region[
            layout.pipe_send_off
            + half_p_bytes
            + ccw_sh1 * half_shard_bytes : layout.pipe_send_off
            + half_p_bytes
            + (ccw_sh1 + 1) * half_shard_bytes
        ].view(dtype)
        exp_cw1 = (
            eff0[cw_sh1 * shard : cw_sh1 * shard + half].float()
            + eff_sources[3][cw_sh1 * shard : cw_sh1 * shard + half].float()
        ).to(dtype)
        exp_ccw1 = (
            eff0[ccw_sh1 * shard + half : (ccw_sh1 + 1) * shard].float()
            + eff_sources[1][ccw_sh1 * shard + half : (ccw_sh1 + 1) * shard].float()
        ).to(dtype)
        assert torch.equal(sent_cw1, exp_cw1)
        assert torch.equal(sent_ccw1, exp_ccw1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("rows", "col_row_bytes"),
    [
        # Even row count (half_shard % col_row_packs == 0).
        (16, 128),
        # Odd row counts (half_shard % col_row_packs != 0): middle row splits across CW/CCW halves.
        (3, 256),
        (17, 1024),
    ],
)
def test_ring_ag_2d_col_row_packs_gpu(gpu, dtype, rows, col_row_bytes):
    world = 4
    nbytes = world * rows * col_row_bytes
    half_shard_packs = (nbytes // 16) // (2 * world)
    col_row_packs = col_row_bytes // 16
    assert (rows % 2 == 1) == (half_shard_packs % col_row_packs != 0)
    _run_ring_sg_launcher_synthetic(
        gpu, "ring_ag", dtype, nbytes, col_row_bytes=col_row_bytes
    )


@pytest.mark.parametrize("mode", ["ring_rs", "ring_rsag"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nbytes", [4096, 65536, 262144])
def test_ring_rs_and_rsag_fused_addend_gpu(gpu, mode, dtype, nbytes):
    _run_ring_sg_launcher_synthetic(gpu, mode, dtype, nbytes, use_addend=True)
