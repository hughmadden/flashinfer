"""Native SM89 (Ada Lovelace) 1-Pass uint4 Pigeonhole Sliced Top-K launcher.

Compiles ``sm89_pigeonhole_topk.cu`` into a cached ELF64 ``sm_89`` cubin via
``nvcc --cubin`` (strict IEEE-754 without ``--use_fast_math``), loads it per
CUDA device via ``cuModuleLoadData`` (captured automatically by heliopause
during CUDA graph export for ``CUDA_DISABLE_JIT=1`` serving), and launches
via ``cuLaunchKernel`` on the active PyTorch CUDA stream.

Exports:
  - ``sm89_pigeonhole_topk_out`` / ``sm89_pigeonhole_topk``: exact ``(values, indices)``
    top-k for ``1 <= k <= 64`` with deterministic lowest-index tie-breaking
    (0-bit parity with ``torch.topk``).
  - ``sm89_pigeonhole_topk_mask_logits_inplace`` / ``sm89_pigeonhole_topk_mask_logits_out``:
    exact threshold top-k logit masking retaining all boundary ties (``val >= pivot``),
    supporting dynamic per-row ``top_k`` device tensors inside CUDA graphs with
    zero host synchronization across all ``k`` (``k <= 0``/``>= V`` no-op,
    ``1 <= k <= 64`` 1-pass uint4 pigeonhole sliced path, ``64 < k < V`` exact
    on-GPU 4-pass radix-select fallback).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import cuda.bindings.driver as cu
import torch

from b12x._lib.compile_plan import planning
from b12x.attention.paged._sm89_paged_decode import (
    Sm89CubinProgram,
    target_sm89_capability,
)

_SOURCE = Path(__file__).with_name("sm89_pigeonhole_topk.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_ALIGN = 256
_PH_THREADS = 256
_PH_MAX_K = 64

_KERNELS = (
    "sm89_pigeonhole_topk_stage1_f32",
    "sm89_pigeonhole_topk_stage1_bf16",
    "sm89_pigeonhole_topk_stage2_select_f32",
    "sm89_pigeonhole_topk_stage2_select_bf16",
    "sm89_pigeonhole_topk_stage2_pivot_f32",
    "sm89_pigeonhole_topk_stage2_pivot_bf16",
    "sm89_pigeonhole_apply_mask_f32",
    "sm89_pigeonhole_apply_mask_bf16",
)


def _align_up(value: int, alignment: int = _ALIGN) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _check_cu(res, label: str) -> None:
    status = res[0] if isinstance(res, tuple) else res
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with CUresult={status}")


def _find_nvcc() -> str:
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / "nvcc")
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which))
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError("nvcc not found; required to compile sm89_pigeonhole_topk.cu")


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``sm89_pigeonhole_topk.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


def sm89_pigeonhole_topk_enabled() -> bool:
    """Return whether the SM89 pigeonhole top-k fast path is enabled (default True)."""
    raw = os.environ.get("B12X_SM89_PIGEONHOLE_TOPK", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def is_sm89_pigeonhole_topk_supported(device: object = None) -> bool:
    """Return True when ``device`` is SM89 (Ada Lovelace, compute capability 8.9)."""
    if not sm89_pigeonhole_topk_enabled():
        return False
    cc = getattr(device, "compute_capability", None)
    if cc is not None:
        return (int(cc[0]), int(cc[1])) == (8, 9)
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        if torch.cuda.is_available():
            ordinal = (
                torch.cuda.current_device()
                if device.index is None
                else int(device.index)
            )
            cap = torch.cuda.get_device_capability(ordinal)
            return (int(cap[0]), int(cap[1])) == (8, 9)
        return target_sm89_capability(device) == (8, 9)
    if isinstance(device, int) and not isinstance(device, bool):
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(int(device))
            return (int(cap[0]), int(cap[1])) == (8, 9)
        return target_sm89_capability(device) == (8, 9)
    return target_sm89_capability(device) == (8, 9)


def recommended_num_slices(rows: int, vocab_size: int) -> int:
    """Select slice CTA count across vocab_size tuned for SM89 (114 SMs)."""
    r = max(1, int(rows))
    v = max(1, int(vocab_size))
    if r <= 8:
        target = 31
    elif r <= 32:
        target = 16
    elif r <= 128:
        target = 8
    else:
        target = 4
    max_useful = max(1, _cdiv(v, 4096))
    return max(1, min(target, max_useful))


def recommended_slice_stride(vocab_size: int, num_slices: int) -> int:
    """Return 16-element aligned slice stride so every slice is 16-byte uint4 aligned."""
    return _align_up(_cdiv(max(1, int(vocab_size)), max(1, int(num_slices))), 16)


def sm89_pigeonhole_topk_workspace_bytes(
    rows: int,
    vocab_size: int,
    *,
    max_k: int = _PH_MAX_K,
) -> int:
    """Return monotonically non-decreasing caller-owned scratch bytes for up to ``rows`` x ``vocab_size``."""
    r = max(1, int(rows))
    v = max(1, int(vocab_size))
    k_cap = max(1, min(int(max_k), _PH_MAX_K))
    best = 0
    for cand_r in (min(r, 8), min(r, 32), min(r, 128), r):
        num_slices = recommended_num_slices(cand_r, v)
        slice_bytes = _align_up(cand_r * num_slices * k_cap * 8, _ALIGN)
        pivot_bytes = _align_up(cand_r * 4, _ALIGN)
        total = slice_bytes + pivot_bytes
        if total > best:
            best = total
    return best


def compile_sm89_pigeonhole_topk_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``sm89_pigeonhole_topk.cu``."""
    capability = (int(capability[0]), int(capability[1]))
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 pigeonhole top-k CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run(
        [nvcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    arch = f"sm_{capability[0]}{capability[1]}"
    digest = hashlib.sha256(
        arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes
    ).hexdigest()[:24]

    cache_root = Path(
        os.environ.get(
            "B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"
        )
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"pigeonhole_topk_{arch}_{digest}.cubin"
    if out_path.is_file():
        data = out_path.read_bytes()
        if data.startswith(b"\x7fELF"):
            _CUBIN_CACHE[capability] = data
            return data

    tmp_path = cache_root / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        try:
            subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "--cubin",
                    f"-arch={arch}",
                    "-o",
                    str(tmp_path),
                    str(_SOURCE),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"nvcc failed compiling {_SOURCE} for {arch}:\n{exc.stderr}\n{exc.stdout}"
            ) from exc
        data = tmp_path.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError("nvcc did not produce an ELF64 cubin")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    _CUBIN_CACHE[capability] = data
    return data


def prepare_sm89_pigeonhole_topk_program(
    device: object = None,
    *,
    name: str = "sm89_pigeonhole_topk",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe SM89 program carrier."""
    cap = target_sm89_capability(device)
    arch = f"sm_{cap[0]}{cap[1]}"
    if not planning():
        compile_sm89_pigeonhole_topk_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_sm89_pigeonhole_topk_functions(device: torch.device | int) -> dict[str, object]:
    """Load the SM89 pigeonhole top-k cubin into the device primary context."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_pigeonhole_topk_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(sm89_pigeonhole_topk)")
        fns = {}
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            fns[name] = fn
        _MODULES[ordinal] = (mod, fns)
        return fns


def _launch(
    fn,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    c_args: list,
) -> None:
    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
    res = cu.cuLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        0,
        cu.CUstream(int(stream_ptr)),
        ctypes.addressof(arr),
        0,
    )
    _check_cu(res, "cuLaunchKernel(sm89_pigeonhole_topk)")


def _validate_logits_and_workspace(
    logits: torch.Tensor,
    workspace: torch.Tensor,
    *,
    max_k: int = _PH_MAX_K,
) -> tuple[int, int, int, int, int, int]:
    if logits.device.type != "cuda":
        raise ValueError("logits must be a CUDA tensor")
    if logits.ndim != 2 or not logits.is_contiguous():
        raise ValueError(
            f"logits must be contiguous 2D [R, V], got shape={tuple(logits.shape)} contiguous={logits.is_contiguous()}"
        )
    if logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"unsupported logits dtype {logits.dtype}; expected float32 or bfloat16")
    rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if rows <= 0 or vocab_size <= 0:
        return rows, vocab_size, 0, 0, 0, 0

    k_cap = max(1, min(int(max_k), _PH_MAX_K))
    num_slices = recommended_num_slices(rows, vocab_size)
    slice_stride = recommended_slice_stride(vocab_size, num_slices)
    slice_bytes = _align_up(rows * num_slices * k_cap * 8, _ALIGN)
    needed = slice_bytes + _align_up(rows * 4, _ALIGN)
    arena = workspace.view(torch.uint8).reshape(-1)
    if arena.device != logits.device or int(arena.numel()) < needed:
        raise ValueError(
            f"workspace requires at least {needed} bytes on {logits.device}, "
            f"got {int(arena.numel())} bytes on {arena.device}"
        )
    base_ptr = int(arena.data_ptr())
    slice_ptr = base_ptr
    pivot_ptr = base_ptr + slice_bytes
    return rows, vocab_size, num_slices, slice_stride, slice_ptr, pivot_ptr


def _run_mask_logits(
    logits: torch.Tensor,
    masked_logits: torch.Tensor,
    top_k: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    if masked_logits.shape != logits.shape or masked_logits.dtype != logits.dtype or not masked_logits.is_contiguous():
        raise ValueError("masked_logits must match logits shape/dtype and be contiguous")
    if top_k.device != logits.device or top_k.dtype != torch.int32 or top_k.shape != (logits.shape[0],) or not top_k.is_contiguous():
        raise ValueError(f"top_k must be contiguous int32 [{logits.shape[0]}] on {logits.device}")

    rows, vocab_size, num_slices, slice_stride, slice_ptr, pivot_ptr = (
        _validate_logits_and_workspace(logits, workspace, max_k=_PH_MAX_K)
    )
    if rows == 0 or vocab_size == 0:
        return

    suffix = "f32" if logits.dtype == torch.float32 else "bf16"
    fns = load_sm89_pigeonhole_topk_functions(logits.device)
    with torch.cuda.device(logits.device):
        stream_ptr = int(torch.cuda.current_stream(logits.device).cuda_stream)
        _launch(
            fns[f"sm89_pigeonhole_topk_stage1_{suffix}"],
            (num_slices, rows, 1),
            (_PH_THREADS, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(logits.data_ptr()),
                ctypes.c_uint64(top_k.data_ptr()),
                ctypes.c_uint64(slice_ptr),
                ctypes.c_int32(0),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(num_slices),
                ctypes.c_int32(slice_stride),
                ctypes.c_int32(_PH_MAX_K),
                ctypes.c_int32(1),  # skip_if_full=1 for mask_logits
            ],
        )
        _launch(
            fns[f"sm89_pigeonhole_topk_stage2_pivot_{suffix}"],
            (rows, 1, 1),
            (_PH_THREADS, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(logits.data_ptr()),
                ctypes.c_uint64(top_k.data_ptr()),
                ctypes.c_uint64(slice_ptr),
                ctypes.c_uint64(pivot_ptr),
                ctypes.c_int32(0),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(num_slices),
                ctypes.c_int32(_PH_MAX_K),
            ],
        )
        _launch(
            fns[f"sm89_pigeonhole_apply_mask_{suffix}"],
            (num_slices, rows, 1),
            (_PH_THREADS, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(logits.data_ptr()),
                ctypes.c_uint64(masked_logits.data_ptr()),
                ctypes.c_uint64(top_k.data_ptr()),
                ctypes.c_uint64(pivot_ptr),
                ctypes.c_int32(0),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(slice_stride),
            ],
        )


@torch.library.custom_op(
    "b12x::sm89_pigeonhole_topk_mask_logits_inplace",
    mutates_args=("logits", "workspace"),
)
def sm89_pigeonhole_topk_mask_logits_inplace(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """In-place SM89 1-pass uint4 pigeonhole top-k logit masking (retains boundary ties)."""
    _run_mask_logits(logits, logits, top_k, workspace)


@sm89_pigeonhole_topk_mask_logits_inplace.register_fake
def _fake_mask_logits_inplace(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::sm89_pigeonhole_topk_mask_logits_out",
    mutates_args=("masked_logits", "workspace"),
)
def sm89_pigeonhole_topk_mask_logits_out(
    logits: torch.Tensor,
    masked_logits: torch.Tensor,
    top_k: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """Out-of-place (or aliased) SM89 1-pass uint4 pigeonhole top-k logit masking."""
    _run_mask_logits(logits, masked_logits, top_k, workspace)


@sm89_pigeonhole_topk_mask_logits_out.register_fake
def _fake_mask_logits_out(
    logits: torch.Tensor,
    masked_logits: torch.Tensor,
    top_k: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::sm89_pigeonhole_topk_out",
    mutates_args=("out_values", "out_indices", "workspace"),
)
def sm89_pigeonhole_topk_out(
    logits: torch.Tensor,
    out_values: torch.Tensor,
    out_indices: torch.Tensor,
    k: int,
    workspace: torch.Tensor,
) -> None:
    """Exact 1-pass uint4 pigeonhole top-k -> (out_values, out_indices) for 1 <= k <= 64."""
    k_int = int(k)
    if k_int <= 0 or k_int > _PH_MAX_K:
        raise ValueError(f"sm89_pigeonhole_topk_out requires 1 <= k <= {_PH_MAX_K}, got {k_int}")
    rows, vocab_size, num_slices, slice_stride, slice_ptr, _ = (
        _validate_logits_and_workspace(logits, workspace, max_k=k_int)
    )
    if k_int > vocab_size:
        raise ValueError(f"k={k_int} exceeds vocab_size={vocab_size}")
    if out_values.shape != (rows, k_int) or out_values.dtype != logits.dtype or not out_values.is_contiguous():
        raise ValueError(f"out_values must be contiguous {logits.dtype} [{rows}, {k_int}]")
    if out_indices.shape != (rows, k_int) or out_indices.dtype not in (torch.int64, torch.int32) or not out_indices.is_contiguous():
        raise ValueError(f"out_indices must be contiguous int32/int64 [{rows}, {k_int}]")
    if rows == 0:
        return

    suffix = "f32" if logits.dtype == torch.float32 else "bf16"
    idx_is_i64 = 1 if out_indices.dtype == torch.int64 else 0
    fns = load_sm89_pigeonhole_topk_functions(logits.device)
    with torch.cuda.device(logits.device):
        stream_ptr = int(torch.cuda.current_stream(logits.device).cuda_stream)
        _launch(
            fns[f"sm89_pigeonhole_topk_stage1_{suffix}"],
            (num_slices, rows, 1),
            (_PH_THREADS, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(logits.data_ptr()),
                ctypes.c_uint64(0),  # nullptr -> use scalar top_k_val
                ctypes.c_uint64(slice_ptr),
                ctypes.c_int32(k_int),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(num_slices),
                ctypes.c_int32(slice_stride),
                ctypes.c_int32(k_int),
                ctypes.c_int32(0),  # skip_if_full=0 so k == vocab_size works
            ],
        )
        _launch(
            fns[f"sm89_pigeonhole_topk_stage2_select_{suffix}"],
            (rows, 1, 1),
            (_PH_THREADS, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(logits.data_ptr()),
                ctypes.c_uint64(slice_ptr),
                ctypes.c_uint64(out_values.data_ptr()),
                ctypes.c_uint64(out_indices.data_ptr()),
                ctypes.c_int32(k_int),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(num_slices),
                ctypes.c_int32(k_int),
                ctypes.c_int32(idx_is_i64),
            ],
        )


@sm89_pigeonhole_topk_out.register_fake
def _fake_topk_out(
    logits: torch.Tensor,
    out_values: torch.Tensor,
    out_indices: torch.Tensor,
    k: int,
    workspace: torch.Tensor,
) -> None:
    return None


def sm89_pigeonhole_topk(
    logits: torch.Tensor,
    k: int,
    *,
    workspace: torch.Tensor | None = None,
    indices_dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning exact ``(values, indices)`` matching ``torch.topk``."""
    rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if workspace is None:
        workspace = torch.empty(
            sm89_pigeonhole_topk_workspace_bytes(rows, vocab_size, max_k=k),
            dtype=torch.uint8,
            device=logits.device,
        )
    out_values = torch.empty((rows, int(k)), dtype=logits.dtype, device=logits.device)
    out_indices = torch.empty((rows, int(k)), dtype=indices_dtype, device=logits.device)
    sm89_pigeonhole_topk_out(logits, out_values, out_indices, int(k), workspace)
    return out_values, out_indices


__all__ = [
    "Sm89CubinProgram",
    "compile_sm89_pigeonhole_topk_cubin",
    "is_sm89_pigeonhole_topk_supported",
    "load_sm89_pigeonhole_topk_functions",
    "prepare_sm89_pigeonhole_topk_program",
    "recommended_num_slices",
    "recommended_slice_stride",
    "sm89_pigeonhole_topk",
    "sm89_pigeonhole_topk_enabled",
    "sm89_pigeonhole_topk_mask_logits_inplace",
    "sm89_pigeonhole_topk_mask_logits_out",
    "sm89_pigeonhole_topk_out",
    "sm89_pigeonhole_topk_workspace_bytes",
    "source_digest",
]
