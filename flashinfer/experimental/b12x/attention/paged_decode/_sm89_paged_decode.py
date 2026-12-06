"""Native SM89 (Ada Lovelace) Split-KV Paged GQA Decode & Verify v2 cubin loader/launcher.

Compiles ``paged_decode_sm89_v2.cu`` into a cached ELF64 ``sm_89`` cubin via ``nvcc --cubin``,
loads it per CUDA device with ``cuModuleLoadData`` (captured automatically by heliopause
during CUDA graph export for ``CUDA_DISABLE_JIT=1`` serving), and launches via
``cuLaunchKernel`` on the active PyTorch CUDA stream.

v2 Dispatch:
  - Hot path (`paged_decode_sm89_tc_split`): packs up to 80 Q rows (e.g. W=1..10 x 8Q)
    into a single 5-warp (160-thread) CTA (`q_row_blocks = 1`), using coalesced 128-bit
    FP8 KV loads, native SM89 `cvt.rn.f16x2.e4m3x2`, bank-conflict-free swizzled SMEM,
    `ldmatrix.x4` / `ldmatrix.x4.trans`, and `mma.sync.aligned.m16n8k16` Tensor Cores.
  - Retunes `num_splits` toward `ceil(228 / (batch * kv_heads))` (2 CTAs/SM across
    114 RTX 4090 D SMs, capped by SWA window tiles when `window_left >= 0`).
  - General fallback (`paged_decode_sm89_{bf16,fp8}_d{128,256}`): 100% ABI & feature
    compatible for BF16 KV (DSpark 5L), head_dim != 128, rel_bias, tail_pages,
    non-power-of-2 page_size, unaligned strides, or `q_rows > 80`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cu
import torch

_SOURCE = Path(__file__).with_name("paged_decode_sm89_v2.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_TARGET_CTAS_SM89 = 228  # 2 CTAs/SM x 114 SMs on RTX 4090 D (AD102)
_MAX_TC_Q_ROWS = 80      # 5 warps x 16 Q-rows/warp (W=1..10 x 8Q)
_TC_TILE_KV = 32
_MAX_RETUNED_SPLITS = 128

_KERNELS = (
    "paged_decode_sm89_bf16_d128",
    "paged_decode_sm89_fp8_d128",
    "paged_decode_sm89_bf16_d256",
    "paged_decode_sm89_fp8_d256",
    "paged_decode_sm89_tc_split",
    "paged_decode_sm89_fp8_tc_tail_split",
    "paged_decode_sm89_bf16_tc_tail_split",
    "paged_decode_sm89_merge",
)


def _check_cu(res, label: str) -> None:
    if isinstance(res, tuple):
        status = res[0]
    else:
        status = res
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
    raise RuntimeError("nvcc not found; required to compile paged_decode_sm89_v2.cu")


def compile_sm89_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 paged decode v2 CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    arch = f"sm_{capability[0]}{capability[1]}"
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]

    cache_root = Path(os.environ.get("B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"))
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"paged_decode_v2_{arch}_{digest}.cubin"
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


def load_sm89_functions(device: torch.device | int) -> dict[str, object]:
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(paged_decode_sm89_v2)")
        fns = {}
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            fns[name] = fn
        _MODULES[ordinal] = (mod, fns)
        return fns


def _launch(fn, grid: tuple[int, int, int], block: tuple[int, int, int], stream_ptr: int, c_args: list) -> None:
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
    _check_cu(res, "cuLaunchKernel(paged_decode_sm89_v2)")


def _is_kv_16b_aligned(t: torch.Tensor) -> bool:
    if t.ndim != 4 or t.stride(3) != 1:
        return False
    if (t.data_ptr() & 15) != 0:
        return False
    elem_bytes = t.element_size()
    if (((t.stride(0) * elem_bytes) | (t.stride(1) * elem_bytes) | (t.stride(2) * elem_bytes)) & 15) != 0:
        return False
    return True


def is_tc_eligible(query, binding) -> bool:
    """Return True if the request matches the SM89 Tensor-Core FP8 or BF16 (incl. tail_pages) D=128 path."""
    if os.environ.get("B12X_SM89_DISABLE_TC") == "1":
        return False
    if query.kv_dtype not in ("float8_e4m3fn", "bfloat16"):
        return False
    if int(query.head_dim_qk) != 128 or int(query.head_dim_vo) != 128:
        return False
    num_q_heads = int(query.num_q_heads)
    num_kv_heads = int(query.num_kv_heads)
    if num_kv_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        return False
    group_size = num_q_heads // num_kv_heads
    q_rows = int(query.max_q_per_req) * group_size
    if q_rows <= 0 or q_rows > _MAX_TC_Q_ROWS:
        return False
    if bool(getattr(query, "has_relative_bias", False)):
        return False
    page_size = int(query.page_size)
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
        return False

    if not _is_kv_16b_aligned(binding.k_cache) or not _is_kv_16b_aligned(binding.v_cache):
        return False
    tail_pages = int(getattr(query, "tail_pages_per_request", 0))
    tail_k = getattr(binding, "tail_k_cache", None)
    tail_v = getattr(binding, "tail_v_cache", None)
    if tail_pages > 0:
        if tail_k is None or tail_v is None:
            return False
        if not _is_kv_16b_aligned(tail_k) or not _is_kv_16b_aligned(tail_v):
            return False
    return True


def recommended_num_splits(
    query,
    batch: int,
    *,
    use_tc: bool,
    max_splits_cap: int = _MAX_RETUNED_SPLITS,
) -> int:
    """Compute optimal Split-KV split count for RTX 4090 D (114 SMs, target ~228 CTAs)."""
    num_kv_heads = max(1, int(query.num_kv_heads))
    group_size = max(1, int(query.num_q_heads) // num_kv_heads)
    if use_tc:
        base_ctas = max(1, int(batch) * num_kv_heads)
        tile_kv = _TC_TILE_KV
    else:
        q_row_blocks = (int(query.max_q_per_req) * group_size + 7) // 8
        base_ctas = max(1, int(batch) * num_kv_heads * q_row_blocks)
        tile_kv = 16

    target = (_TARGET_CTAS_SM89 + base_ctas - 1) // base_ctas
    target = max(1, min(target, int(max_splits_cap)))

    window_left = int(query.window_left)
    if window_left >= 0:
        max_win_tokens = window_left + int(query.max_q_per_req)
        eff_kv_tiles = max(1, (max_win_tokens + tile_kv - 1) // tile_kv)
        if window_left >= 1024:
            target = min(target, eff_kv_tiles)
        elif window_left >= 256 and base_ctas <= 16:
            target = min(target, min(8, max(2, eff_kv_tiles // 2)))
        else:
            target = 1
    return max(1, target)


def run_sm89_paged_decode(query, config, binding, device: torch.device) -> torch.Tensor:
    fns = load_sm89_functions(device)
    kv_fp8 = query.kv_dtype == "float8_e4m3fn"
    use_tc = is_tc_eligible(query, binding)

    if use_tc:
        has_tail_q = int(getattr(query, "tail_pages_per_request", 0)) > 0 and binding.tail_k_cache is not None and binding.tail_v_cache is not None
        if kv_fp8:
            fwd_name = "paged_decode_sm89_fp8_tc_tail_split" if has_tail_q else "paged_decode_sm89_tc_split"
        else:
            fwd_name = "paged_decode_sm89_bf16_tc_tail_split"
    else:
        max_d = max(int(query.head_dim_qk), int(query.head_dim_vo))
        if max_d <= 128:
            fwd_name = "paged_decode_sm89_fp8_d128" if kv_fp8 else "paged_decode_sm89_bf16_d128"
        elif max_d <= 256:
            fwd_name = "paged_decode_sm89_fp8_d256" if kv_fp8 else "paged_decode_sm89_bf16_d256"
        else:
            raise ValueError(f"paged_decode_sm89 supports head_dim <= 256, got {max_d}")

    q = binding.q
    k_cache = binding.k_cache
    v_cache = binding.v_cache
    page_table = binding.page_table
    cache_seqlens = binding.cache_seqlens
    cu_seqlens_q = binding.cu_seqlens_q
    output = binding.output
    o_part = binding.o_part
    lse_part = binding.lse_part
    sinks = binding.sinks
    k_descale = binding.k_descale
    v_descale = binding.v_descale
    rel_bias = binding.relative_bias
    tail_k = binding.tail_k_cache
    tail_v = binding.tail_v_cache

    batch = int(cache_seqlens.shape[0])
    num_q_heads = int(query.num_q_heads)
    num_kv_heads = int(query.num_kv_heads)
    group_size = num_q_heads // num_kv_heads
    q_row_blocks = 1 if use_tc else ((int(query.max_q_per_req) * group_size + 7) // 8)

    split_kv = bool(config.split_kv)
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()

    with torch.cuda.device(device):
        if split_kv:
            alloc_splits = int(lse_part.shape[2])
            if use_tc:
                desired_splits = recommended_num_splits(
                    query, batch, use_tc=True, max_splits_cap=alloc_splits
                )
                num_splits = min(desired_splits, alloc_splits)
            else:
                num_splits = alloc_splits
            # Avoid a redundant 1-split merge roundtrip when retuned down to 1 split
            if num_splits <= 1:
                split_kv = False
                num_splits = 1
        else:
            num_splits = 1

        sink_mode = 0
        if bool(getattr(query, "has_sinks", False)) and sinks is not None:
            sink_mode = 2 if query.sink_layout == "row" else 1
        sink_ptr = int(sinks.data_ptr()) if sink_mode > 0 else 0
        sink_s0 = int(sinks.stride(0)) if sink_mode == 2 else 0

        descale_layout = getattr(query, "descale_layout", "tensor") or "tensor"
        descale_mode = {"tensor": 0, "request": 1, "head": 2}[descale_layout]
        kd_ptr = int(k_descale.data_ptr()) if (kv_fp8 and k_descale is not None) else 0
        vd_ptr = int(v_descale.data_ptr()) if (kv_fp8 and v_descale is not None) else 0
        kd_s0 = int(k_descale.stride(0)) if (kv_fp8 and k_descale is not None and descale_mode == 2) else 0
        vd_s0 = int(v_descale.stride(0)) if (kv_fp8 and v_descale is not None and descale_mode == 2) else 0

        has_rb = bool(getattr(query, "has_relative_bias", False)) and rel_bias is not None
        rb_ptr = int(rel_bias.data_ptr()) if has_rb else 0
        rb_s0 = int(rel_bias.stride(0)) if has_rb else 0
        rb_s1 = int(rel_bias.stride(1)) if has_rb else 0
        rb_extent = int(rel_bias.shape[2]) if has_rb else 0

        tail_pages = int(getattr(query, "tail_pages_per_request", 0))
        has_tail = tail_pages > 0 and tail_k is not None and tail_v is not None
        tk_ptr = int(tail_k.data_ptr()) if has_tail else 0
        tv_ptr = int(tail_v.data_ptr()) if has_tail else 0
        tk_s0 = int(tail_k.stride(0)) if has_tail else 0
        tk_s1 = int(tail_k.stride(1)) if has_tail else 0
        tk_s2 = int(tail_k.stride(2)) if has_tail else 0
        tv_s0 = int(tail_v.stride(0)) if has_tail else 0
        tv_s1 = int(tail_v.stride(1)) if has_tail else 0
        tv_s2 = int(tail_v.stride(2)) if has_tail else 0

        op_ptr = int(o_part.data_ptr()) if (split_kv and o_part is not None) else 0
        op_s0 = int(o_part.stride(0)) if (split_kv and o_part is not None) else 0
        op_s1 = int(o_part.stride(1)) if (split_kv and o_part is not None) else 0
        op_s2 = int(o_part.stride(2)) if (split_kv and o_part is not None) else 0
        lp_ptr = int(lse_part.data_ptr()) if (split_kv and lse_part is not None) else 0
        lp_s0 = int(lse_part.stride(0)) if (split_kv and lse_part is not None) else 0
        lp_s1 = int(lse_part.stride(1)) if (split_kv and lse_part is not None) else 0

        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        fwd_args = [
            ctypes.c_uint64(q.data_ptr()),
            ctypes.c_int64(q.stride(0)),
            ctypes.c_int64(q.stride(1)),
            ctypes.c_uint64(k_cache.data_ptr()),
            ctypes.c_int64(k_cache.stride(0)),
            ctypes.c_int64(k_cache.stride(1)),
            ctypes.c_int64(k_cache.stride(2)),
            ctypes.c_uint64(v_cache.data_ptr()),
            ctypes.c_int64(v_cache.stride(0)),
            ctypes.c_int64(v_cache.stride(1)),
            ctypes.c_int64(v_cache.stride(2)),
            ctypes.c_uint64(page_table.data_ptr()),
            ctypes.c_int64(page_table.stride(0)),
            ctypes.c_uint64(cache_seqlens.data_ptr()),
            ctypes.c_uint64(cu_seqlens_q.data_ptr()),
            ctypes.c_uint64(output.data_ptr()),
            ctypes.c_int64(output.stride(0)),
            ctypes.c_int64(output.stride(1)),
            ctypes.c_uint64(op_ptr),
            ctypes.c_int64(op_s0),
            ctypes.c_int64(op_s1),
            ctypes.c_int64(op_s2),
            ctypes.c_uint64(lp_ptr),
            ctypes.c_int64(lp_s0),
            ctypes.c_int64(lp_s1),
            ctypes.c_uint64(sink_ptr),
            ctypes.c_int64(sink_s0),
            ctypes.c_uint64(kd_ptr),
            ctypes.c_int64(kd_s0),
            ctypes.c_uint64(vd_ptr),
            ctypes.c_int64(vd_s0),
            ctypes.c_uint64(rb_ptr),
            ctypes.c_int64(rb_s0),
            ctypes.c_int64(rb_s1),
            ctypes.c_int32(rb_extent),
            ctypes.c_uint64(tk_ptr),
            ctypes.c_int64(tk_s0),
            ctypes.c_int64(tk_s1),
            ctypes.c_int64(tk_s2),
            ctypes.c_uint64(tv_ptr),
            ctypes.c_int64(tv_s0),
            ctypes.c_int64(tv_s1),
            ctypes.c_int64(tv_s2),
            ctypes.c_int32(num_q_heads),
            ctypes.c_int32(num_kv_heads),
            ctypes.c_int32(query.head_dim_qk),
            ctypes.c_int32(query.head_dim_vo),
            ctypes.c_int32(query.page_size),
            ctypes.c_int32(query.window_left),
            ctypes.c_int32(1 if query.causal else 0),
            ctypes.c_int32(1 if split_kv else 0),
            ctypes.c_int32(sink_mode),
            ctypes.c_int32(descale_mode),
            ctypes.c_int32(tail_pages if has_tail else 0),
            ctypes.c_int32(q_row_blocks),
            ctypes.c_float(float(binding.softmax_scale)),
        ]
        block_threads = 160 if use_tc else 256
        _launch(
            fns[fwd_name],
            (batch, num_kv_heads * q_row_blocks, num_splits),
            (block_threads, 1, 1),
            stream_ptr,
            fwd_args,
        )
        if split_kv:
            merge_args = [
                ctypes.c_uint64(op_ptr),
                ctypes.c_int64(op_s0),
                ctypes.c_int64(op_s1),
                ctypes.c_int64(op_s2),
                ctypes.c_uint64(lp_ptr),
                ctypes.c_int64(lp_s0),
                ctypes.c_int64(lp_s1),
                ctypes.c_uint64(cache_seqlens.data_ptr()),
                ctypes.c_uint64(cu_seqlens_q.data_ptr()),
                ctypes.c_uint64(output.data_ptr()),
                ctypes.c_int64(output.stride(0)),
                ctypes.c_int64(output.stride(1)),
                ctypes.c_uint64(sink_ptr),
                ctypes.c_int64(sink_s0),
                ctypes.c_int32(num_splits),
                ctypes.c_int32(query.head_dim_vo),
                ctypes.c_int32(sink_mode),
                ctypes.c_int32(query.window_left),
                ctypes.c_int32(_TC_TILE_KV if use_tc else 16),
            ]
            _launch(
                fns["paged_decode_sm89_merge"],
                (batch, int(query.max_q_per_req), num_q_heads),
                (128, 1, 1),
                stream_ptr,
                merge_args,
            )
    return output
