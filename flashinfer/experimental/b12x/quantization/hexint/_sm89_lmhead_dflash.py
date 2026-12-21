"""Native SM89 (Ada Lovelace) unrotated Plain8 (INT8, rot_in=1) CUDA launcher
and exact PyTorch references for ``lm_head``, fused ``lm_head -> top-16``
shortlist selection, and the 5-layer DFlash2 drafter.

Compiles ``hexint_lmhead_dflash_sm89.cu`` into a cached ELF64 ``sm_89`` cubin
via ``nvcc --cubin``, loads it per CUDA device with ``cuModuleLoadData``
(automatically captured by heliopause for ``CUDA_DISABLE_JIT=1`` serving), and
launches via ``cuLaunchKernel`` on the active PyTorch CUDA stream.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Callable

import cuda.bindings.driver as cu
import torch

from b12x._lib.compile_plan import planning
from b12x.quantization.hexint._sm89_cubin import (
    Sm89CubinProgram,
    _physical_sm_count_for,
    _sm_count_for,
    target_sm89_capability,
)

_SOURCE = Path(__file__).with_name("hexint_lmhead_dflash_sm89.cu")
PLAIN8_LMHEAD_DFLASH_CU_PATH = _SOURCE
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_ALIGN = 256
_DEFAULT_PLAIN8_W8A16_MAX_M = 8
_DEFAULT_PLAIN8_MID_MAX_M = 256
_FP16_MIN_SUBNORMAL = float(2.0**-24)
_FP16_MAX = 65504.0
_MSE_CLIP_RATIOS: tuple[float, ...] = (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)

_KERNELS = (
    "plain8_repack_sm89",
    "plain8_quantize_repack_bf16_sm89",
    "plain8_prep_f16_sm89",
    "plain8_prep_int8_sm89",
    "plain8_decode_tc_w8a16_sm89",
    "plain8_gemm_w8a8_m32n64_sm89",
    "plain8_gemm_w8a8_m64n64_sm89",
    "plain8_gemm_w8a8_m64n128_sm89",
    "hx_plain8_lmhead_topk16_w8a16_sm89",
    "hx_plain8_lmhead_topk16_w8a8_sm89",
    "hx_plain8_topk16_merge_sm89",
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
    raise RuntimeError("nvcc not found; required to compile hexint_lmhead_dflash_sm89.cu")


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``hexint_lmhead_dflash_sm89.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


def compile_sm89_lmhead_dflash_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``hexint_lmhead_dflash_sm89.cu``."""
    capability = (int(capability[0]), int(capability[1]))
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 plain8 lmhead/dflash CUDA source: {_SOURCE}")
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
    out_path = cache_root / f"hexint_lmhead_dflash_{arch}_{digest}.cubin"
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
                    "--use_fast_math",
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


def prepare_sm89_lmhead_dflash_program(
    device: object = None,
    *,
    name: str = "hexint_lmhead_dflash_sm89",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe SM89 program carrier."""
    cap = target_sm89_capability(device)
    arch = f"sm_{cap[0]}{cap[1]}"
    if not planning():
        compile_sm89_lmhead_dflash_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_sm89_lmhead_dflash_functions(device: torch.device | int) -> dict[str, object]:
    """Load the SM89 plain8 lmhead/dflash cubin via ``cuModuleLoadData``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_lmhead_dflash_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(hexint_lmhead_dflash_sm89)")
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
    _check_cu(res, "cuLaunchKernel(hexint_lmhead_dflash_sm89)")


def _alloc(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    allocate: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    if allocate is not None:
        return allocate(shape, dtype=dtype, device=device)
    return torch.empty(shape, dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# Pure-PyTorch Quantization, Repacking & Reference Forward Implementations
# ---------------------------------------------------------------------------


def normalize_plain8_group_size(group_size: int | str) -> int:
    """Normalize plain8 group size specification: ``128`` (block-128) or ``-1`` (per-row)."""
    if isinstance(group_size, str):
        key = group_size.strip().lower()
        if key in ("row", "per_row", "per-row", "-1"):
            return -1
        if key in ("128", "g128", "block128", "block-128"):
            return 128
        raise ValueError(f"unsupported plain8 group_size {group_size!r}; expected 128 or 'row'")
    if type(group_size) is not int or group_size not in (128, -1):
        raise ValueError(f"plain8 group_size must be 128 (block-128) or -1 (per-row); got {group_size!r}")
    return group_size


def quantize_plain8_torch(
    weight: torch.Tensor,
    *,
    group_size: int | str = 128,
    mse_grid: bool = False,
    ratios: tuple[float, ...] = _MSE_CLIP_RATIOS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unrotated (``rot_in=1``) symmetric INT8 quantization with FP16 scales.

    Returns ``(w_i8 [N, K], scale_f16 [N, scale_num_kb])`` where ``scale_num_kb``
    is ``K // 128`` for ``group_size=128`` or ``1`` for per-row (``group_size=-1``).
    """
    gs = normalize_plain8_group_size(group_size)
    if weight.ndim != 2:
        raise ValueError(f"quantize_plain8_torch expects a 2D weight matrix, got {tuple(weight.shape)}")
    n, k = map(int, weight.shape)
    if n <= 0 or (n % 16) != 0 or k <= 0 or (k % 128) != 0:
        raise ValueError(f"plain8 requires N % 16 == 0 and K % 128 == 0, got ({n}, {k})")
    eff_gs = k if gs == -1 else gs
    scale_cols = k // eff_gs
    xf = weight.to(torch.float32).contiguous()
    if not bool(torch.isfinite(xf).all().item()):
        raise ValueError("quantize_plain8_torch requires finite weight values")

    x_blk = xf.reshape(n * scale_cols, eff_gs)
    amax = x_blk.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0

    if not mse_grid:
        raw_s = (amax / 127.0).clamp(min=_FP16_MIN_SUBNORMAL, max=_FP16_MAX)
        s_f16 = torch.where(nz, raw_s.to(torch.float16), torch.zeros_like(raw_s, dtype=torch.float16))
        s_eff = torch.where(nz, s_f16.to(torch.float32), torch.ones_like(raw_s))
        q = torch.round(x_blk / s_eff).clamp(-127.0, 127.0)
        q = torch.where(nz, q, torch.zeros_like(q)).to(torch.int8)
        return q.reshape(n, k).contiguous(), s_f16.reshape(n, scale_cols).contiguous()

    # Exact 8-point mse_grid search (matching quantize_qwen4_hx6.py)
    ratios_t = torch.tensor(ratios, device=xf.device, dtype=torch.float32).view(-1, 1, 1)
    r_cnt = ratios_t.numel()
    chunk_bytes = 64 * 1024 * 1024
    chunk_blocks = max(1, chunk_bytes // max(1, r_cnt * eff_gs * 4))
    q_out = torch.empty((n * scale_cols, eff_gs), dtype=torch.int8, device=xf.device)
    s_out = torch.empty((n * scale_cols,), dtype=torch.float16, device=xf.device)
    for b0 in range(0, n * scale_cols, chunk_blocks):
        b1 = min(b0 + chunk_blocks, n * scale_cols)
        n_c = b1 - b0
        xb = x_blk[b0:b1]
        ab = amax[b0:b1]
        nz_b = nz[b0:b1]
        safe_ab = torch.where(nz_b, ab, torch.ones_like(ab))

        raw_s = (ab.unsqueeze(0) * ratios_t) / 127.0
        s_fp16 = raw_s.clamp(min=_FP16_MIN_SUBNORMAL, max=_FP16_MAX).to(torch.float16)
        s_r = torch.where(nz_b.unsqueeze(0), s_fp16.to(torch.float32), torch.ones_like(raw_s))
        q_r = torch.round(xb.unsqueeze(0) / s_r).clamp(-127.0, 127.0)
        err = q_r * (s_r / safe_ab.unsqueeze(0)) - (xb / safe_ab).unsqueeze(0)
        best = (err * err).mean(dim=-1).argmin(dim=0)
        row_idx = torch.arange(n_c, device=xf.device)
        q_best = torch.where(nz_b, q_r[best, row_idx], torch.zeros_like(xb)).to(torch.int8)
        s_best = torch.where(nz_b.squeeze(-1), s_fp16[best, row_idx, 0], torch.zeros(n_c, dtype=torch.float16, device=xf.device))
        q_out[b0:b1] = q_best
        s_out[b0:b1] = s_best
    return q_out.reshape(n, k).contiguous(), s_out.reshape(n, scale_cols).contiguous()


def dequantize_plain8_torch(w_i8: torch.Tensor, scale_f16: torch.Tensor) -> torch.Tensor:
    """Dequantize row-major Plain8 ``w_i8 [N, K]`` + ``scale_f16 [N, scale_cols]`` to FP32."""
    n, k = map(int, w_i8.shape)
    if scale_f16.ndim == 1:
        scale_f16 = scale_f16.unsqueeze(-1)
    scale_cols = int(scale_f16.shape[1])
    if scale_cols == 1:
        return w_i8.to(torch.float32) * scale_f16.to(torch.float32)
    if scale_cols != k // 128:
        raise ValueError(f"scale_f16 shape {tuple(scale_f16.shape)} incompatible with ({n}, {k})")
    return (
        w_i8.to(torch.float32).reshape(n, scale_cols, 128) * scale_f16.to(torch.float32).unsqueeze(-1)
    ).reshape(n, k)


def repack_plain8_reference(
    w_i8: torch.Tensor, scale_f16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching ``plain8_repack_sm89`` bit-for-bit."""
    n, k = map(int, w_i8.shape)
    if n <= 0 or (n % 16) != 0 or k <= 0 or (k % 128) != 0:
        raise ValueError(f"plain8 requires N % 16 == 0 and K % 128 == 0, got ({n}, {k})")
    if scale_f16.ndim == 1:
        scale_f16 = scale_f16.unsqueeze(-1)
    scale_cols = int(scale_f16.shape[1])
    if scale_f16.shape != (n, scale_cols) or scale_cols not in (1, k // 128):
        raise ValueError(
            f"scale_f16 must have shape ({n}, 1) or ({n}, {k // 128}), got {tuple(scale_f16.shape)}"
        )
    num_nt = n // 16
    num_kb = k // 128
    v = w_i8.view(torch.uint8).reshape(num_nt, 2, 8, num_kb, 4, 2, 4, 4)
    p = v.permute(0, 3, 4, 1, 5, 2, 6, 7).contiguous()
    p_u32 = (
        p[..., 0].to(torch.int64)
        | (p[..., 1].to(torch.int64) << 8)
        | (p[..., 2].to(torch.int64) << 16)
        | (p[..., 3].to(torch.int64) << 24)
    ).to(torch.uint32)
    w_packed = p_u32.reshape(num_nt, num_kb, 4, 4, 32).contiguous()
    s_packed = (
        scale_f16.reshape(num_nt, 16, scale_cols)
        .permute(0, 2, 1)
        .contiguous()
    )
    return w_packed, s_packed


def unpack_plain8_reference(
    w_packed: torch.Tensor, s_packed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact inverse of ``repack_plain8_reference`` for testing and inspection."""
    num_nt, num_kb = int(w_packed.shape[0]), int(w_packed.shape[1])
    n, k = num_nt * 16, num_kb * 128
    u = w_packed.to(torch.int64).reshape(num_nt, num_kb, 4, 2, 2, 8, 4)
    b0 = (u & 0xFF).to(torch.uint8)
    b1 = ((u >> 8) & 0xFF).to(torch.uint8)
    b2 = ((u >> 16) & 0xFF).to(torch.uint8)
    b3 = ((u >> 24) & 0xFF).to(torch.uint8)
    bytes_t = torch.stack((b0, b1, b2, b3), dim=-1)  # [nt, kb, k_sub, hi, k16, grp, t, byte]
    # Inverse permute of (0, 3, 4, 1, 5, 2, 6, 7): -> [nt, hi, grp, kb, k_sub, k16, t, byte]
    w_u8 = bytes_t.permute(0, 3, 5, 1, 2, 4, 6, 7).contiguous().reshape(n, k)
    w_i8 = w_u8.view(torch.int8).contiguous()
    scale_cols = int(s_packed.shape[1])
    scale_f16 = s_packed.permute(0, 2, 1).contiguous().reshape(n, scale_cols)
    return w_i8, scale_f16


def _quantize_act_int8_g128_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    k = int(orig_shape[-1])
    xb = x.to(torch.float32).reshape(-1, k // 128, 128)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-30, amax / 127.0, torch.zeros_like(amax))
    inv_scale = torch.where(amax > 1e-30, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(xb * inv_scale).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(orig_shape), scale.squeeze(-1).reshape(*orig_shape[:-1], k // 128)


def plain8_linear_reference(
    source: torch.Tensor,
    w_i8: torch.Tensor,
    scale_f16: torch.Tensor,
    *,
    quantize_activations: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact FP32 reference for unrotated Plain8 linear ``source @ W^T``."""
    xf = source.to(torch.float32)
    if quantize_activations:
        xq, xs = _quantize_act_int8_g128_torch(xf)
        x_eff = (
            xq.to(torch.float32).reshape(*xf.shape[:-1], -1, 128) * xs.unsqueeze(-1)
        ).reshape_as(xf)
    else:
        x_eff = xf
    w_eff = dequantize_plain8_torch(w_i8, scale_f16)
    out = x_eff.reshape(-1, x_eff.shape[-1]) @ w_eff.T
    return out.reshape(*source.shape[:-1], w_i8.shape[0]).to(out_dtype)


def plain8_lmhead_topk16_reference(
    source: torch.Tensor,
    w_i8: torch.Tensor,
    scale_f16: torch.Tensor,
    *,
    vocab_offset: int = 0,
    vocab_size: int | None = None,
    multiplier: float = 1.0,
    softcap: float | None = None,
    quantize_activations: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for ``hx_plain8_lmhead_topk16_sm89``."""
    if softcap is not None and float(softcap) <= 0.0:
        raise ValueError(f"softcap must be positive or None, got {softcap!r}")
    logits = plain8_linear_reference(
        source, w_i8, scale_f16, quantize_activations=quantize_activations, out_dtype=torch.float32
    ).reshape(-1, w_i8.shape[0])
    n_shard = int(w_i8.shape[0])
    v_total = vocab_offset + n_shard if vocab_size is None else int(vocab_size)
    scores = logits * float(multiplier)
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        scores = torch.tanh(scores / cap) * cap
    gids = torch.arange(n_shard, device=source.device, dtype=torch.int32) + int(vocab_offset)
    valid = (gids >= 0) & (gids < v_total)
    scores = torch.where(valid[None, :], scores, torch.full_like(scores, -float("inf")))

    # Deterministic tie-break: higher score wins, smaller token ID wins ties.
    vals_list, ids_list = [], []
    for row in range(scores.shape[0]):
        s_row = scores[row]
        # Replace NaN with -inf for deterministic ranking
        s_clean = torch.where(torch.isnan(s_row), torch.full_like(s_row, -float("inf")), s_row)
        # Sort by (-score, gid) using stable argsort
        order_id = torch.argsort(gids, stable=True)
        s_ordered = s_clean[order_id]
        g_ordered = gids[order_id]
        _, top_pos = torch.topk(s_ordered, 16, largest=True, sorted=True)
        # PyTorch topk is not guaranteed stable on ties, so re-sort the boundary ties explicitly
        # using lexsort on CPU if needed for tiny exact tie cases.
        v_top = s_ordered[top_pos]
        i_top = g_ordered[top_pos]
        if scores.shape[1] <= 4096 or bool((v_top[0] == v_top[-1]).item()):
            # Exact lexsort for small/tied cases
            pairs = sorted(
                zip(s_clean.tolist(), gids.tolist()),
                key=lambda item: (-item[0] if not math.isnan(item[0]) else float("inf"), item[1]),
            )[:16]
            v_top = torch.tensor([p[0] for p in pairs], dtype=torch.float32, device=source.device)
            i_top = torch.tensor([p[1] for p in pairs], dtype=torch.int32, device=source.device)
        vals_list.append(v_top)
        ids_list.append(i_top)
    return torch.stack(vals_list, dim=0), torch.stack(ids_list, dim=0)


# ---------------------------------------------------------------------------
# Weight Preparation (Offline Repack & Online BF16 -> Plain8 Quantize+Repack)
# ---------------------------------------------------------------------------


def prepare_plain8_linear_weight(
    w_i8: torch.Tensor,
    scale_f16: torch.Tensor,
    *,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack row-major Plain8 ``(w_i8, scale_f16)`` into MMA-aligned SoA buffers."""
    if w_i8.dtype != torch.int8 or w_i8.ndim != 2 or not w_i8.is_contiguous():
        raise ValueError(
            f"w_i8 must be contiguous int8 [N, K], got {w_i8.dtype} {tuple(w_i8.shape)}"
        )
    n, k = map(int, w_i8.shape)
    if n <= 0 or (n % 16) != 0 or k <= 0 or (k % 128) != 0:
        raise ValueError(f"Plain8 requires N % 16 == 0 and K % 128 == 0, got ({n}, {k})")
    if scale_f16.ndim == 1:
        scale_f16 = scale_f16.unsqueeze(-1).contiguous()
    if (
        scale_f16.device != w_i8.device
        or scale_f16.dtype != torch.float16
        or scale_f16.ndim != 2
        or scale_f16.shape[0] != n
        or scale_f16.shape[1] not in (1, k // 128)
        or not scale_f16.is_contiguous()
    ):
        raise ValueError(
            f"scale_f16 must be contiguous float16 [{n}, 1|{k // 128}] on {w_i8.device}, "
            f"got {scale_f16.dtype} {tuple(scale_f16.shape)}"
        )
    scale_num_kb = int(scale_f16.shape[1])

    if w_i8.device.type != "cuda":
        w_packed, s_packed = repack_plain8_reference(w_i8, scale_f16)
        if allocate is not None:
            wp = allocate(tuple(w_packed.shape), dtype=w_packed.dtype, device=w_i8.device)
            sp = allocate(tuple(s_packed.shape), dtype=s_packed.dtype, device=w_i8.device)
            wp.copy_(w_packed)
            sp.copy_(s_packed)
            return wp, sp
        return w_packed, s_packed

    n16 = n // 16
    num_kb = k // 128
    w_packed = _alloc((n16, num_kb, 4, 4, 32), torch.uint32, w_i8.device, allocate)
    s_packed = _alloc((n16, scale_num_kb, 16), torch.float16, w_i8.device, allocate)

    fns = load_sm89_lmhead_dflash_functions(w_i8.device)
    total_warps = n16 * num_kb * 4
    grid_x = _cdiv(total_warps, 4)
    with torch.cuda.device(w_i8.device):
        stream_ptr = int(torch.cuda.current_stream(w_i8.device).cuda_stream)
        _launch(
            fns["plain8_repack_sm89"],
            (grid_x, 1, 1),
            (128, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(w_i8.data_ptr()),
                ctypes.c_uint64(scale_f16.data_ptr()),
                ctypes.c_uint64(w_packed.data_ptr()),
                ctypes.c_uint64(s_packed.data_ptr()),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
                ctypes.c_int32(scale_num_kb),
            ],
        )
    return w_packed, s_packed


@torch.no_grad()
def quantize_bf16_to_plain8_weight(
    weight: torch.Tensor,
    *,
    group_size: int | str = 128,
    rows_per_chunk: int = 4096,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert contiguous BF16 ``[N, K]`` directly to MMA-aligned Plain8 ``(w_packed, s_packed)``.

    On SM89 CUDA, launches ``plain8_quantize_repack_bf16_sm89`` directly without
    allocating an intermediate ``[N, K]`` int8 staging buffer. On CPU (or non-SM89
    fallback), performs chunked PyTorch quantization + reference repack.
    """
    gs = normalize_plain8_group_size(group_size)
    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape[0] <= 0
        or (weight.shape[0] % 16) != 0
        or weight.shape[1] <= 0
        or (weight.shape[1] % 128) != 0
    ):
        raise ValueError(
            "Plain8 conversion requires contiguous BF16 [N, K] with N % 16 == 0 and K % 128 == 0; "
            f"got {weight.dtype} {tuple(weight.shape)}"
        )
    if rows_per_chunk < 16 or (rows_per_chunk % 16) != 0:
        rows_per_chunk = max(16, (int(rows_per_chunk) // 16) * 16)

    n, k = map(int, weight.shape)
    n16 = n // 16
    num_kb = k // 128
    scale_num_kb = 1 if gs == -1 else num_kb

    w_packed = _alloc((n16, num_kb, 4, 4, 32), torch.uint32, weight.device, allocate)
    s_packed = _alloc((n16, scale_num_kb, 16), torch.float16, weight.device, allocate)

    if weight.device.type == "cuda":
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(weight.device))
        if cap == (8, 9):
            fns = load_sm89_lmhead_dflash_functions(weight.device)
            with torch.cuda.device(weight.device):
                stream_ptr = int(torch.cuda.current_stream(weight.device).cuda_stream)
                _launch(
                    fns["plain8_quantize_repack_bf16_sm89"],
                    (n16, 1, 1),
                    (128, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(weight.data_ptr()),
                        ctypes.c_uint64(w_packed.data_ptr()),
                        ctypes.c_uint64(s_packed.data_ptr()),
                        ctypes.c_int32(n),
                        ctypes.c_int32(k),
                        ctypes.c_int32(scale_num_kb),
                    ],
                )
            return w_packed, s_packed

    for r0 in range(0, n, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, n)
        w_i8, s_f16 = quantize_plain8_torch(weight[r0:r1], group_size=gs, mse_grid=False)
        wp_chunk, sp_chunk = repack_plain8_reference(w_i8, s_f16)
        w_packed[r0 // 16 : r1 // 16].copy_(wp_chunk)
        s_packed[r0 // 16 : r1 // 16].copy_(sp_chunk)
    return w_packed, s_packed


# ---------------------------------------------------------------------------
# Plain8 Linear GEMM Heuristic Policies, Workspace Sizing & Dispatch
# ---------------------------------------------------------------------------


def _plain8_decode_split_k(
    m: int, k: int, n: int, *, sm_count: int | None = None
) -> int:
    n16 = n // 16
    num_kb = k // 128
    if num_kb <= 2 or n16 >= 64:
        return 1
    sm = max(1, int(_sm_count_for() if sm_count is None else sm_count))
    target = _cdiv(2 * sm, max(1, n16))
    sk = 1
    while sk * 2 <= min(16, num_kb) and sk < target:
        sk *= 2
    return sk


def _plain8_use_m32n64(m: int, n: int) -> bool:
    if m <= 64:
        return True
    if m <= _DEFAULT_PLAIN8_MID_MAX_M and (_cdiv(m, 64) * _cdiv(n, 64) < 32):
        return True
    return False


def _plain8_mid_split_k(
    m: int, k: int, n: int, *, sm_count: int | None = None
) -> int:
    num_kb = k // 128
    if num_kb <= 2:
        return 1
    sm = max(1, int(_sm_count_for() if sm_count is None else sm_count))
    tiles = _cdiv(m, 32) * _cdiv(n, 64)
    if tiles >= sm:
        return 1
    max_sk = 8
    if num_kb <= 16 and tiles > 16:
        max_sk = 4
    target = _cdiv(2 * sm, max(1, tiles))
    sk = 1
    while sk * 2 <= min(max_sk, num_kb) and sk < target:
        sk *= 2
    return sk


def _plain8_decode_bytes(
    m: int, k: int, n: int, *, sm_count: int | None = None
) -> int:
    x_f16 = _align_up(m * k * 2)
    x_s = _align_up(m * (k // 128) * 4)
    sk = _plain8_decode_split_k(m, k, n, sm_count=sm_count)
    n16 = n // 16
    partials = _align_up(n16 * sk * m * 16 * 4) if sk > 1 else 0
    flags = _align_up(n16 * 4) if sk > 1 else 0
    return x_f16 + x_s + partials + flags


def _plain8_mid_bytes(
    m: int, k: int, n: int, *, sm_count: int | None = None
) -> int:
    x_q = _align_up(m * k)
    x_s = _align_up(m * (k // 128) * 4)
    sk = _plain8_mid_split_k(m, k, n, sm_count=sm_count)
    tiles = _cdiv(m, 32) * _cdiv(n, 64)
    partials = _align_up(tiles * sk * 32 * 64 * 4) if sk > 1 else 0
    flags = _align_up(tiles * 4) if sk > 1 else 0
    return x_q + x_s + partials + flags


def _plain8_prefill_bytes(m: int, k: int, n: int) -> int:
    del n
    return _align_up(m * k) + _align_up(m * (k // 128) * 4)


def plain8_linear_workspace_bytes(
    max_tokens: int, in_features: int, out_features: int
) -> int:
    """Return monotonic caller-owned scratch bytes covering all ``1 <= M <= max_tokens``."""
    mt = max(1, int(max_tokens))
    k = int(in_features)
    n = int(out_features)
    if (k % 128) != 0 or (n % 16) != 0:
        raise ValueError(f"Plain8 requires K % 128 == 0 and N % 16 == 0, got K={k}, N={n}")
    sm = max(1, int(max(_sm_count_for(), _physical_sm_count_for())))
    m_dec = min(mt, _DEFAULT_PLAIN8_W8A16_MAX_M)
    req = _plain8_decode_bytes(m_dec, k, n, sm_count=sm)
    if mt > _DEFAULT_PLAIN8_W8A16_MAX_M:
        max_mid_gm = _cdiv(min(mt, _DEFAULT_PLAIN8_MID_MAX_M), 32)
        for gm in range(1, max_mid_gm + 1):
            cand_m = min(mt, gm * 32)
            if cand_m > _DEFAULT_PLAIN8_W8A16_MAX_M and _plain8_use_m32n64(cand_m, n):
                req = max(req, _plain8_mid_bytes(cand_m, k, n, sm_count=sm))
        req = max(req, _plain8_prefill_bytes(mt, k, n))
    return _align_up(max(req, _ALIGN))


def plain8_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """Execute native SM89 unrotated Plain8 linear ``output = source @ W^T`` in-place."""
    if source.ndim < 2:
        raise ValueError(f"source must have ndim >= 2, got {tuple(source.shape)}")
    k = int(source.shape[-1])
    m = int(source.numel() // k) if k > 0 else 0
    if m == 0:
        return
    n = int(w_packed.shape[0]) * 16
    num_kb = int(w_packed.shape[1])
    scale_num_kb = int(s_packed.shape[1])
    if num_kb * 128 != k:
        raise ValueError(f"source K={k} does not match w_packed K={num_kb * 128}")
    if scale_num_kb not in (1, num_kb):
        raise ValueError(f"s_packed dim 1 must be 1 or {num_kb}, got {scale_num_kb}")
    if int(output.shape[-1]) != n or int(output.numel() // n) != m:
        raise ValueError(f"output shape {tuple(output.shape)} does not match ({m}, {n})")
    if source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("plain8_linear_out requires bfloat16 source and output")
    if not source.is_contiguous() or not output.is_contiguous():
        raise ValueError("plain8_linear_out requires contiguous source and output")

    arena = workspace.view(torch.uint8).reshape(-1)
    arena_bytes = int(arena.numel())
    base_ptr = int(arena.data_ptr())
    off = 0

    def take(nbytes: int) -> int:
        nonlocal off
        off = _align_up(off)
        ptr = base_ptr + off
        off += nbytes
        if off > arena_bytes:
            raise RuntimeError(
                f"plain8_linear_out workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    fns = load_sm89_lmhead_dflash_functions(source.device)
    sm = _sm_count_for(source.device)
    n16 = n // 16

    with torch.cuda.device(source.device):
        stream_ptr = int(torch.cuda.current_stream(source.device).cuda_stream)

        # Regime 1: Decode / C=1 W8A16 Swap-AB FP16 Tensor-Core GEMV (M <= 8)
        if m <= _DEFAULT_PLAIN8_W8A16_MAX_M:
            sk = _plain8_decode_split_k(m, k, n, sm_count=sm)
            x_f16_ptr = take(m * k * 2)
            x_s_ptr = take(m * num_kb * 4)
            part_ptr = take(n16 * sk * m * 16 * 4) if sk > 1 else 0
            flags_ptr = take(n16 * 4) if sk > 1 else 0
            num_flags = n16 if sk > 1 else 0

            prep_blocks = _cdiv(m * num_kb, 2)
            _launch(
                fns["plain8_prep_f16_sm89"],
                (prep_blocks, 1, 1),
                (64, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(x_f16_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(num_flags),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                ],
            )
            _launch(
                fns["plain8_decode_tc_w8a16_sm89"],
                (n16, sk, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_f16_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(part_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(scale_num_kb),
                    ctypes.c_int32(sk),
                ],
            )
            return

        # Regime 2: Batched Decode / Mid-M W8A8 (BM=32, BN=64 + split_k)
        if _plain8_use_m32n64(m, n):
            x_q_ptr = take(m * k)
            x_s_ptr = take(m * num_kb * 4)
            sk = _plain8_mid_split_k(m, k, n, sm_count=sm)
            grid_n = _cdiv(n, 64)
            grid_m = _cdiv(m, 32)
            tiles = grid_m * grid_n
            part_ptr = take(tiles * sk * 32 * 64 * 4) if sk > 1 else 0
            flags_ptr = take(tiles * 4) if sk > 1 else 0
            num_flags = tiles if sk > 1 else 0

            prep_blocks = _cdiv(m * num_kb, 16)
            _launch(
                fns["plain8_prep_int8_sm89"],
                (prep_blocks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(num_flags),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                ],
            )
            _launch(
                fns["plain8_gemm_w8a8_m32n64_sm89"],
                (grid_n, grid_m, sk),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(part_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(scale_num_kb),
                    ctypes.c_int32(sk),
                ],
            )
            return

        # Regime 3: Large-M / Prefill W8A8 (BM=64, BN=64 or BN=128)
        x_q_ptr = take(m * k)
        x_s_ptr = take(m * num_kb * 4)
        prep_blocks = _cdiv(m * num_kb, 16)
        _launch(
            fns["plain8_prep_int8_sm89"],
            (prep_blocks, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(source.data_ptr()),
                ctypes.c_uint64(x_q_ptr),
                ctypes.c_uint64(x_s_ptr),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
            ],
        )
        grid_m = _cdiv(m, 64)
        grid_n128 = _cdiv(n, 128)
        if n < 128 or (grid_m * grid_n128 < 2 * sm):
            grid_n = _cdiv(n, 64)
            _launch(
                fns["plain8_gemm_w8a8_m64n64_sm89"],
                (grid_n, grid_m, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(scale_num_kb),
                ],
            )
        else:
            _launch(
                fns["plain8_gemm_w8a8_m64n128_sm89"],
                (grid_n128, grid_m, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(scale_num_kb),
                ],
            )


# ---------------------------------------------------------------------------
# Fused Register-Direct Plain8 lm_head -> Exact Top-16 Shortlist Dispatch
# ---------------------------------------------------------------------------


def _topk16_num_n_blocks(m: int, n: int, *, sm_count: int | None = None) -> int:
    sm = max(1, int(_sm_count_for() if sm_count is None else sm_count))
    if m <= _DEFAULT_PLAIN8_W8A16_MAX_M:
        # 2 waves of persistent N16 tiles across the active SM partition.
        return max(1, min(2 * sm, n // 16))
    grid_m = _cdiv(m, 32)
    grid_n = _cdiv(n, 64)
    # Target ~2 waves while bounding the partial buffer to ~1 MiB at M=128.
    target_n = max(1, _cdiv(2 * sm, max(1, grid_m)))
    return max(1, min(grid_n, target_n, 128))


def _topk16_bytes_for_m(
    m: int, k: int, n: int, *, sm_count: int | None = None
) -> int:
    num_kb = k // 128
    num_n_blocks = _topk16_num_n_blocks(m, n, sm_count=sm_count)
    if m <= _DEFAULT_PLAIN8_W8A16_MAX_M:
        act_bytes = _align_up(m * k * 2) + _align_up(m * num_kb * 4)
    else:
        act_bytes = _align_up(m * k) + _align_up(m * num_kb * 4)
    part_vals = _align_up(m * num_n_blocks * 16 * 4)
    part_ids = _align_up(m * num_n_blocks * 16 * 4)
    return act_bytes + part_vals + part_ids


def hx_plain8_lmhead_topk16_workspace_bytes(
    max_tokens: int, in_features: int, out_features: int
) -> int:
    """Return monotonic caller-owned scratch bytes covering all ``1 <= M <= max_tokens``."""
    mt = max(1, int(max_tokens))
    k = int(in_features)
    n = int(out_features)
    if (k % 128) != 0 or (n % 16) != 0:
        raise ValueError(f"Plain8 topk16 requires K % 128 == 0 and N % 16 == 0, got K={k}, N={n}")
    sm = max(1, int(max(_sm_count_for(), _physical_sm_count_for())))
    req = _topk16_bytes_for_m(
        min(mt, _DEFAULT_PLAIN8_W8A16_MAX_M), k, n, sm_count=sm
    )
    if mt > _DEFAULT_PLAIN8_W8A16_MAX_M:
        for gm in range(1, _cdiv(mt, 32) + 1):
            cand_m = min(mt, gm * 32)
            if cand_m > _DEFAULT_PLAIN8_W8A16_MAX_M:
                req = max(req, _topk16_bytes_for_m(cand_m, k, n, sm_count=sm))
        req = max(req, _topk16_bytes_for_m(mt, k, n, sm_count=sm))
    return _align_up(max(req, _ALIGN))


def hx_plain8_lmhead_topk16_sm89(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    vocab_offset: torch.Tensor | int | None,
    out_vals: torch.Tensor,
    out_ids: torch.Tensor,
    workspace: torch.Tensor,
    *,
    vocab_size: int,
    multiplier: float = 1.0,
    softcap: float | None = None,
) -> None:
    """Execute fused register-direct ``plain8 lm_head -> exact top-16`` on SM89.

    Eliminates materializing the full ``[M, N_shard]`` BF16 logit tensor in HBM.
    Writes exact rank-local top-16 ``(out_vals [M, 16] float32, out_ids [M, 16] int32)``
    in descending score order, ready for ``shortlist_gather_collective``.
    """
    if source.ndim < 2:
        raise ValueError(f"source must have ndim >= 2, got {tuple(source.shape)}")
    k = int(source.shape[-1])
    m = int(source.numel() // k) if k > 0 else 0
    if m == 0:
        return
    n = int(w_packed.shape[0]) * 16
    num_kb = int(w_packed.shape[1])
    scale_num_kb = int(s_packed.shape[1])
    if num_kb * 128 != k:
        raise ValueError(f"source K={k} does not match w_packed K={num_kb * 128}")
    if scale_num_kb not in (1, num_kb):
        raise ValueError(f"s_packed dim 1 must be 1 or {num_kb}, got {scale_num_kb}")
    if tuple(out_vals.shape) != (m, 16) or out_vals.dtype != torch.float32 or not out_vals.is_contiguous():
        raise ValueError(f"out_vals must be contiguous float32 ({m}, 16), got {out_vals.dtype} {tuple(out_vals.shape)}")
    if tuple(out_ids.shape) != (m, 16) or out_ids.dtype != torch.int32 or not out_ids.is_contiguous():
        raise ValueError(f"out_ids must be contiguous int32 ({m}, 16), got {out_ids.dtype} {tuple(out_ids.shape)}")
    if source.dtype != torch.bfloat16 or not source.is_contiguous():
        raise ValueError("hx_plain8_lmhead_topk16_sm89 requires contiguous bfloat16 source")

    if vocab_offset is None:
        vocab_offset_ptr = 0
    elif isinstance(vocab_offset, torch.Tensor):
        if vocab_offset.dtype != torch.int32 or vocab_offset.numel() != 1 or vocab_offset.device != source.device:
            raise ValueError("vocab_offset tensor must be a 1-element int32 tensor on source.device")
        vocab_offset_ptr = int(vocab_offset.data_ptr())
    else:
        raise TypeError("vocab_offset must be a 1-element device int32 tensor or None for CUDA graph safety")

    arena = workspace.view(torch.uint8).reshape(-1)
    arena_bytes = int(arena.numel())
    base_ptr = int(arena.data_ptr())
    off = 0

    def take(nbytes: int) -> int:
        nonlocal off
        off = _align_up(off)
        ptr = base_ptr + off
        off += nbytes
        if off > arena_bytes:
            raise RuntimeError(
                f"hx_plain8_lmhead_topk16_sm89 workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    if softcap is not None and float(softcap) <= 0.0:
        raise ValueError(f"softcap must be positive or None, got {softcap!r}")
    fns = load_sm89_lmhead_dflash_functions(source.device)
    num_n_blocks = _topk16_num_n_blocks(m, n, sm_count=_sm_count_for(source.device))
    cap_f32 = 0.0 if softcap is None else float(softcap)
    mult_f32 = float(multiplier)

    with torch.cuda.device(source.device):
        stream_ptr = int(torch.cuda.current_stream(source.device).cuda_stream)

        if m <= _DEFAULT_PLAIN8_W8A16_MAX_M:
            x_f16_ptr = take(m * k * 2)
            x_s_ptr = take(m * num_kb * 4)
            part_vals_ptr = take(m * num_n_blocks * 16 * 4)
            part_ids_ptr = take(m * num_n_blocks * 16 * 4)

            prep_blocks = _cdiv(m * num_kb, 2)
            _launch(
                fns["plain8_prep_f16_sm89"],
                (prep_blocks, 1, 1),
                (64, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(x_f16_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(0),
                    ctypes.c_int32(0),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                ],
            )
            _launch(
                fns["hx_plain8_lmhead_topk16_w8a16_sm89"],
                (num_n_blocks, 1, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_f16_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(vocab_offset_ptr),
                    ctypes.c_uint64(part_vals_ptr),
                    ctypes.c_uint64(part_ids_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(scale_num_kb),
                    ctypes.c_int32(vocab_size),
                    ctypes.c_float(mult_f32),
                    ctypes.c_float(cap_f32),
                ],
            )
        else:
            x_q_ptr = take(m * k)
            x_s_ptr = take(m * num_kb * 4)
            part_vals_ptr = take(m * num_n_blocks * 16 * 4)
            part_ids_ptr = take(m * num_n_blocks * 16 * 4)

            prep_blocks = _cdiv(m * num_kb, 16)
            _launch(
                fns["plain8_prep_int8_sm89"],
                (prep_blocks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(0),
                    ctypes.c_int32(0),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                ],
            )
            grid_m = _cdiv(m, 32)
            _launch(
                fns["hx_plain8_lmhead_topk16_w8a8_sm89"],
                (num_n_blocks, grid_m, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(vocab_offset_ptr),
                    ctypes.c_uint64(part_vals_ptr),
                    ctypes.c_uint64(part_ids_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(scale_num_kb),
                    ctypes.c_int32(vocab_size),
                    ctypes.c_float(mult_f32),
                    ctypes.c_float(cap_f32),
                ],
            )

        _launch(
            fns["hx_plain8_topk16_merge_sm89"],
            (m, 1, 1),
            (128, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(part_vals_ptr),
                ctypes.c_uint64(part_ids_ptr),
                ctypes.c_uint64(out_vals.data_ptr()),
                ctypes.c_uint64(out_ids.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(num_n_blocks),
                ctypes.c_int32(vocab_size),
                ctypes.c_float(mult_f32),
                ctypes.c_float(cap_f32),
            ],
        )


__all__ = [
    "Sm89CubinProgram",
    "compile_sm89_lmhead_dflash_cubin",
    "dequantize_plain8_torch",
    "hx_plain8_lmhead_topk16_sm89",
    "hx_plain8_lmhead_topk16_workspace_bytes",
    "load_sm89_lmhead_dflash_functions",
    "normalize_plain8_group_size",
    "plain8_linear_out",
    "plain8_linear_reference",
    "plain8_linear_workspace_bytes",
    "plain8_lmhead_topk16_reference",
    "prepare_plain8_linear_weight",
    "prepare_sm89_lmhead_dflash_program",
    "quantize_bf16_to_plain8_weight",
    "quantize_plain8_torch",
    "repack_plain8_reference",
    "source_digest",
    "unpack_plain8_reference",
]
