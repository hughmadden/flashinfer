"""Prepare a dedicated staged TP8 BF16 channel for two sockets of four ranks."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch


# Measured crossover for staged traffic at 128 rows of 3584 BF16 values.
FLAT_MIN_PACKS = 57344
FLAT_MAX_PACKS = 524288
# Protocol-disjoint signal bank immediately past CuTe oneshot signals [0, 150_528).
SIGNAL_OFFSET_BYTES = 150_528
SIGNAL_WORD_OFFSET = SIGNAL_OFFSET_BYTES // 4
SIGNAL_BLOCK_STRIDE_WORDS = 64
SIGNAL_MAX_BLOCKS = 36
SIGNAL_BYTES = SIGNAL_OFFSET_BYTES + SIGNAL_MAX_BLOCKS * SIGNAL_BLOCK_STRIDE_WORDS * 4


def uses_flat(packs: int) -> bool:
    """Use eight owners only in the mid-bulk band below cross-socket paired saturation."""
    return FLAT_MIN_PACKS <= packs < FLAT_MAX_PACKS and packs % 8 == 0


def geometry(packs: int) -> tuple[int, int]:
    """Balance per-block system fences against outstanding PCIe writes on Ada."""
    if packs <= 0 or packs % 4:
        raise ValueError(
            "each rank group needs four complete quarters of 16-byte packs"
        )
    if uses_flat(packs):
        eighth = packs // 8
        if eighth <= 8192:
            return 4, 256
        if eighth <= 32768:
            return 8, 512
        if eighth <= 65536:
            return 16, 512
        return 16, 1024
    # On the small decode and prefill buckets, fewer independently
    # signalled stripes reduce the cost of the four phase barriers.
    stripe = packs // 4
    if stripe <= 256:
        return 1, 128 if stripe <= 128 else 256
    if stripe <= 512:
        return 2, 128
    if stripe <= 4096:
        return 4, 256
    if stripe <= 16384:
        return 16, 512
    if stripe <= 32768:
        return 24, 512
    # Sixteen full blocks reached the highest repeatable bandwidth
    # across three shuffled sweeps of the large staged payloads.
    return 16, 1024


def is_eligible(call, world, capacity) -> bool:
    """Return whether a plain call meets the TP8 staged BF16 socket-pair contract."""
    packs = int(call.get("size_packs", 0))
    return (
        world == 8
        and bool(call.get("stage_input"))
        and call.get("dtype") == "bfloat16"
        and not call.get("has_live_rows")
        and bool(capacity)
        and capacity % 64 == 0
        and packs > 0
        and packs % 4 == 0
        and packs * 16 <= capacity
    )


def check_call(call, world, capacity):
    if (
        world != 8
        or not call["stage_input"]
        or call["dtype"] != "bfloat16"
        or call.get("has_live_rows")
        or not capacity
        or capacity % 64
        or call["size_packs"] * 16 > capacity
    ):
        raise ValueError(
            "socket pairs require a dedicated TP8 staged BF16 channel with 64-byte alignment"
        )
    return geometry(call["size_packs"])


@lru_cache(maxsize=1)
def _cubin():
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("preparing the Ada socket-pair reduction requires nvcc")
    with TemporaryDirectory(prefix="b12x-pairs-") as tmp:
        path = Path(tmp) / "socket.cubin"
        subprocess.run(
            [
                nvcc,
                "-O3",
                "--cubin",
                "-arch=sm_89",
                "-std=c++17",
                str(Path(__file__).with_suffix(".cu")),
                "-o",
                str(path),
            ],
            check=True,
        )
        return path.read_bytes()


def _checked(result, operation):
    code, *values = result
    if int(code) != 0:
        raise RuntimeError(f"{operation} failed with {code}")
    return values[0] if values else None


@lru_cache(maxsize=None)
def _module(device):
    import cuda.bindings.driver as cu

    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare the socket-pair reduction before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 9):
            raise ValueError("socket-pair reduction requires SM89")
        module = _checked(
            cu.cuModuleLoadData(_cubin()), "loading socket-pair reduction"
        )
        return module, _checked(
            cu.cuModuleGetFunction(module, b"socket_pairs_bf16"),
            "loading socket-pair entry point",
        )


class SocketPairs:
    """Use the two fixed rank tables and the private signal slab of one channel."""

    def __init__(self, device, rank, shape):
        self.module, self.kernel = _module(device)
        self.device, self.rank = device, rank
        self.blocks, self.threads = shape

    def __call__(
        self, table, signals, source, addend, output, size, capacity, payload_offset=0
    ):
        import cuda.bindings.driver as cu

        args = [
            ctypes.c_void_p(ptr) for ptr in (table, signals, source, addend, output)
        ]
        args.extend(ctypes.c_int(i) for i in (self.rank, size, capacity))
        args.append(ctypes.c_longlong(int(payload_offset)))
        addresses = (ctypes.c_void_p * len(args))(*(ctypes.addressof(x) for x in args))
        stream = cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        _checked(
            cu.cuLaunchKernel(
                self.kernel,
                self.blocks,
                1,
                1,
                self.threads,
                1,
                1,
                0,
                stream,
                ctypes.addressof(addresses),
                0,
            ),
            "launching socket-pair reduction",
        )
