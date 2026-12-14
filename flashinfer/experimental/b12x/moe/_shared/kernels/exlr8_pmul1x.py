"""Packed PMUL1X-F16 block projections with a capture-safe SM89 launch path.

Gate and up bytes have order [expert, intermediate unit, hidden block, tile].
Down reverses the unit and hidden axes. Each tile block is 128 by 128 and
occupies 3,072 bytes at K1.5 or 4,096 at K2. The three projections share one
uint8 tensor, followed separately by their block and channel scales. No dense
expert matrix or activation-dependent workspace is materialized during replay.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cuda.bindings.driver as cu
import cuda.bindings.runtime as cudart
import torch

_SOURCE = Path(__file__).with_suffix(".cu")
_NAMES = (
    "pmul_groups",
    "pmul_input",
    "pmul_sum",
    "pmul_gate_merge",
    "pmul_tile_3",
    "pmul_tile_4",
    *(
        f"pmul_{layer}_{bits}_{rows}"
        for layer in ("gate", "split")
        for bits in (3, 4)
        for rows in (8, 16, 32)
    ),
    *(
        f"pmul_down_{bits}_{rows}"
        for bits in (3, 4)
        for rows in (8, 16, 32)
    ),
    "pmul_down_4_64",
    *(
        f"pmul_down2_{bits}_{rows}"
        for bits in (3, 4)
        for rows in (16, 32)
    ),
)


@dataclass(frozen=True)
class DownPass:
    """One output-block window pass for the down projection and optional sum."""

    first: int
    width: int
    kernel: str
    grid_x: int


@dataclass(frozen=True)
class Pmul1xLaunchPlan:
    """Pure geometry and kernel-selection plan for one PMUL1X invocation."""

    bits: int
    rows: int
    ng: int
    slices: int
    gate_kernel: str
    down_rows: int
    down_ng: int
    window: int
    down_passes: tuple[DownPass, ...]


@lru_cache(maxsize=1)
def compile_pmul1x() -> bytes:
    """Build position-independent device code before the first graph capture."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc must be available while preparing the SM89 PMUL1X kernels"
        )
    with TemporaryDirectory(prefix="b12x-pmul1x-") as tmp:
        path = Path(tmp) / "pmul1x.cubin"
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-arch=sm_89",
                "--cubin",
                str(_SOURCE),
                "-o",
                str(path),
            ],
            check=True,
        )
        return path.read_bytes()


def _check(result, label):
    status, *items = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with {status}")
    return items[0] if items else None


@lru_cache(maxsize=None)
def _functions(device_index: int):
    with torch.cuda.device(device_index):
        if torch.cuda.get_device_capability(device_index) != (8, 9):
            raise ValueError("this PMUL1X implementation targets SM89")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("call prepare_pmul1x before CUDA graph capture")
        # Selecting the default ordinal may leave its primary context lazy.
        (status,) = cudart.cudaFree(0)
        if status != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"initializing CUDA context for PMUL1X failed with {status}")
        module = _check(cu.cuModuleLoadData(compile_pmul1x()), "loading pmul1x")
        return module, {
            n: _check(cu.cuModuleGetFunction(module, n.encode()), n) for n in _NAMES
        }


def prepare_pmul1x(device: torch.device) -> None:
    """Load the cubin into the target primary context and resolve every entry point."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("expected a CUDA device")
    _functions(
        device.index if device.index is not None else torch.cuda.current_device()
    )


def _launch(name, grid_x, grid_y, threads, device, *args):
    _, fns = _functions(device.index)
    packed = [
        ctypes.c_int(a)
        if isinstance(a, int)
        else ctypes.c_void_p(a.data_ptr() if a is not None else 0)
        for a in args
    ]
    ptrs = (ctypes.c_void_p * len(packed))(*(ctypes.addressof(a) for a in packed))
    stream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    _check(
        cu.cuLaunchKernel(
            fns[name],
            grid_x,
            grid_y,
            1,
            threads,
            1,
            1,
            0,
            stream,
            ctypes.addressof(ptrs),
            0,
        ),
        name,
    )


def _expect(tensor, shape, dtype, device, name, alignment=1):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype != dtype
        or tensor.device != device
        or tensor.shape != shape
        or not tensor.is_contiguous()
        or tensor.data_ptr() % alignment
    ):
        raise ValueError(
            f"{name} must be contiguous {dtype} {shape} on {device} with alignment {alignment}"
        )


def unpack_pmul1x_tiles(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Decode raw integer pairs from consecutive 16x16 tiles for format validation."""
    if (
        bits not in (3, 4)
        or not codes.is_cuda
        or not codes.numel()
        or codes.numel() % (bits * 16)
    ):
        raise ValueError("expected complete PMUL1X-F16 K1.5 or K2 CUDA tiles")
    _expect(codes, codes.shape, torch.uint8, codes.device, "codes", 4)
    count = codes.numel() // (bits * 16)
    with torch.cuda.device(codes.device):
        dest = torch.empty((count, 16, 16), device=codes.device, dtype=torch.float16)
        _launch(f"pmul_tile_{bits}", count, 1, 32, codes.device, codes, dest)
        return dest


def _validate_geometry(tokens: int, experts: int, blocks: int, units: int, *, shared: bool) -> None:
    if not (
        0 < tokens <= 16384
        and 0 < experts <= 1024
        and 0 < blocks <= 56
        and 0 < units <= 48
    ):
        raise ValueError("invalid PMUL1X geometry")
    if shared and experts != 1:
        raise ValueError("K2 represents a single shared expert")


def _row_tile(tokens: int, experts: int, *, shared: bool) -> int:
    if shared:
        if tokens >= 1536:
            return 32
        return 16 if tokens >= 16 else 8
    pairs = tokens * 16
    if tokens > 16 and pairs >= 16 * experts:
        return 32
    return 16 if pairs >= 8 * experts else 8


def _down_row_tile(tokens: int, fc1_rows: int, *, shared: bool) -> int:
    # Shared projections compute row bounds directly from blockIdx.y without
    # pmul_groups, so fc2 can choose a larger row tile independently of fc1.
    if not shared:
        return fc1_rows
    if tokens >= 512:
        return 32
    return 16 if tokens >= 16 else 8


def _gate_slices(groups, units, blocks):
    # A shared projection has just six output tiles per group. Give each
    # partition an independent CTA when row parallelism leaves most SMs idle.
    tiles = groups * units
    if blocks < 8 or tiles >= 224:
        return 1
    return min(blocks, (384 + tiles - 1) // tiles)


_ROUTED_TOTAL_SCRATCH_BUDGET = 144 << 20


def _output_window(
    tokens: int,
    pairs: int,
    ng: int,
    blocks: int,
    units: int,
) -> int:
    # Keep routed FP32 partials bounded for Ada L2 locality while capping total
    # routed scratch at 144 MiB whenever >= 1 block fits (e.g., K3.1 serving up
    # to T=4096, blocks=28, units=3 at 136.28 MiB <= 144 MiB, and T=2048 keeps
    # window=4 at 116.15 MiB <= 128 MiB), while preserving upstream's minimum
    # 1-block fallback for extreme T > 4096 synthetic bounds.
    non_partial = (1 + 3 * ng + pairs + tokens * blocks * 128) * 4 + pairs * units * 128 * 2
    remaining = max(0, _ROUTED_TOTAL_SCRATCH_BUDGET - non_partial)
    budget = min((32 if pairs <= 512 * 16 else 64) << 20, remaining)
    return min(blocks, max(1, budget // (pairs * 128 * 4)))


def _down_kernel_spec(
    bits: int, rows: int, ng: int, width: int, *, tokens: int
) -> tuple[str, int]:
    # Fuse two consecutive 128-channel output blocks per CTA when SM parallelism
    # stays high (>= 256 CTAs) to halve intermediate reloads and launch overhead.
    # Keep small batches (T <= 16) on the BOut=1 down kernel regardless of experts.
    if tokens > 16 and rows >= 16 and width >= 2 and ng * (width // 2) >= 256:
        return f"pmul_down2_{bits}_{rows}", (width + 1) // 2
    return f"pmul_down_{bits}_{rows}", width


def _workspace_geometry(
    tokens: int, experts: int, blocks: int, units: int, *, shared: bool
) -> tuple[int, int, int, int, int]:
    _validate_geometry(tokens, experts, blocks, units, shared=shared)
    pairs = tokens if shared else tokens * 16
    rows = _row_tile(tokens, experts, shared=shared)
    limit = (pairs + rows - 1) // rows
    ng = limit if shared else min(pairs, experts + limit - 1)
    slices = _gate_slices(ng, units, blocks)
    return pairs, rows, ng, slices, (4 if shared else 3)


def plan_pmul1x_launches(
    tokens: int,
    experts: int,
    blocks: int,
    units: int,
    *,
    shared: bool = False,
) -> Pmul1xLaunchPlan:
    """Compute tile sizes, split-K slices, and down-projection passes on CPU."""
    pairs, rows, ng, slices, bits = _workspace_geometry(
        tokens, experts, blocks, units, shared=shared
    )
    entry = "split" if slices > 1 else "gate"
    gate_kernel = f"pmul_{entry}_{bits}_{rows}"

    down_rows = _down_row_tile(tokens, rows, shared=shared)
    down_ng = (tokens + down_rows - 1) // down_rows if shared else ng
    window = blocks if shared else _output_window(tokens, pairs, ng, blocks, units)
    down_passes = []
    for first in range(0, blocks, window):
        width = min(window, blocks - first)
        kernel, grid_x = _down_kernel_spec(bits, down_rows, down_ng, width, tokens=tokens)
        down_passes.append(DownPass(first=first, width=width, kernel=kernel, grid_x=grid_x))
    return Pmul1xLaunchPlan(
        bits=bits,
        rows=rows,
        ng=ng,
        slices=slices,
        gate_kernel=gate_kernel,
        down_rows=down_rows,
        down_ng=down_ng,
        window=window,
        down_passes=tuple(down_passes),
    )


def pmul1x_workspace(tokens, experts, blocks, units, *, shared=False):
    """Return typed scratch shapes for one invocation, independent of route values."""
    pairs, rows, groups, slices, _ = _workspace_geometry(
        tokens, experts, blocks, units, shared=shared
    )
    # The split reduction finishes before the down projection. Both can
    # occupy the same region, including in captured graphs.
    gate_partial = pairs * units * 2 * slices if slices > 1 else 0
    down_partial = (
        1 if shared else pairs * _output_window(tokens, pairs, groups, blocks, units)
    )
    return (
        rows,
        groups,
        (
            ((1 + 3 * groups if not shared else 1,), torch.int32),
            ((pairs if not shared else 1,), torch.int32),
            ((tokens, blocks * 128), torch.float32),
            ((pairs, units * 128), torch.float16),
            ((max(gate_partial, down_partial), 128), torch.float32),
        ),
    )


def pmul1x_moe_out(x, codes, outer, inner, signs, ids, weights, out, scratch):
    """Execute a shared K2 or top-16 K1.5 FFN with FP32 accumulation.

    For routed experts, ids outside [0, experts) are masked and retain their
    original slots in the fixed-order top-k sum. Each rank returns its local
    contribution before the caller's tensor-parallel reduction.
    """
    dev = x.device
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.shape[1] % 128
        or inner.ndim != 3
        or inner.shape[2] % 128
    ):
        raise ValueError("expected CUDA inputs aligned to whole 128-channel blocks")
    tokens, hidden = x.shape
    blocks, experts, units = hidden // 128, inner.shape[1], inner.shape[2] // 128
    shared = ids is None
    rows, ng, specs = pmul1x_workspace(tokens, experts, blocks, units, shared=shared)
    plan = plan_pmul1x_launches(tokens, experts, blocks, units, shared=shared)
    _expect(x, (tokens, hidden), torch.bfloat16, dev, "x")
    _expect(out, (tokens, hidden), torch.bfloat16, dev, "output")
    _expect(
        codes, (3, experts, units * blocks * plan.bits * 1024), torch.uint8, dev, "codes", 16
    )
    _expect(outer, (3, experts, blocks), torch.float16, dev, "block scales")
    _expect(inner, (3, experts, units * 128), torch.float16, dev, "channel scales")
    _expect(signs, (2, hidden), torch.int8, dev, "signs")
    if shared:
        if weights is not None:
            raise ValueError("shared projections take no route weights")
    else:
        _expect(ids, (tokens, 16), torch.int32, dev, "ids")
        _expect(weights, (tokens, 16), torch.float32, dev, "weights")
    for i, (buf, (shape, dtype)) in enumerate(zip(scratch, specs, strict=True)):
        _expect(buf, shape, dtype, dev, f"scratch[{i}]", 16)
    groups, slots, prepared, intermediate, partial = scratch
    with torch.cuda.device(dev):
        n = (tokens * blocks + 7) // 8
        if not shared:
            _launch(
                "pmul_groups",
                1,
                1,
                1024,
                dev,
                ids,
                groups,
                slots,
                tokens * 16,
                experts,
                rows,
            )
        _launch("pmul_input", n, 1, 256, dev, x, signs, prepared, tokens, blocks)
        _launch(
            plan.gate_kernel,
            units * plan.slices,
            ng,
            256,
            dev,
            prepared,
            codes,
            outer,
            inner,
            groups,
            slots,
            intermediate,
            tokens,
            experts,
            blocks,
            units,
            *((partial, plan.slices) if plan.slices > 1 else ()),
        )
        if plan.slices > 1:
            pairs = tokens if shared else tokens * 16
            _launch(
                "pmul_gate_merge",
                (pairs * units + 7) // 8,
                1,
                256,
                dev,
                partial,
                inner,
                ids,
                intermediate,
                pairs,
                units,
                experts,
                plan.slices,
            )
        for dp in plan.down_passes:
            _launch(
                dp.kernel,
                dp.grid_x,
                plan.down_ng,
                256,
                dev,
                intermediate,
                codes,
                outer,
                signs,
                groups,
                slots,
                partial,
                out,
                tokens,
                experts,
                blocks,
                units,
                dp.first,
                dp.width,
            )
            if not shared:
                _launch(
                    "pmul_sum",
                    (tokens * dp.width + 7) // 8,
                    1,
                    256,
                    dev,
                    partial,
                    signs,
                    ids,
                    weights,
                    out,
                    tokens,
                    experts,
                    blocks,
                    dp.first,
                    dp.width,
                )
    return out
