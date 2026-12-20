"""Native SM89 (Ada Lovelace) Split-KV Paged GQA Decode, Verify & Extend launcher.

Compiles ``paged_decode_sm89.cu`` into a cached ELF64 ``sm_89`` cubin via
``nvcc --cubin``, loads it per CUDA device with ``cuModuleLoadData`` (captured
automatically by heliopause during CUDA graph export for
``CUDA_DISABLE_JIT=1`` serving), and launches via ``cuLaunchKernel`` on the
active PyTorch CUDA stream.

Dispatch:
  - BF16 KV Tensor-Core hot path (``paged_decode_sm89_tc_bf16_split``): packs up
    to 80 Q rows (e.g. Qwen4 DFlash2 TP2 W=8 x 8Q = 64 rows) into one 5-warp
    (160-thread) CTA using native SM89
    ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``, coalesced 128-bit
    ``uint4`` loads, and bank-conflict-free Swizzle<3,3,3> SMEM.
  - FP8 E4M3FN KV Tensor-Core hot path (``paged_decode_sm89_tc_fp8_split``):
    same 5-warp 80-row CTA using native SM89 ``cvt.rn.f16x2.e4m3x2`` +
    ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32``.
  - General vectorized fallbacks (``paged_decode_sm89_{bf16,fp8}_d{128,256}``):
    full ``b12x.attention.{paged_decode,paged}`` feature parity (arbitrary
    ``head_dim <= 256``, FP16/BF16/FP8 KV, dense & factored relative bias,
    private tail pages, sinks, non-power-of-2 page sizes, unaligned strides,
    extend/prefill ``q_rows > 80``, optional base-2 LSE output).
  - Parallel split-KV merge (``paged_decode_sm89_merge``) and MSA block-sparse
    fallback (``paged_decode_sm89_msa``).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import cuda.bindings.driver as cu
import torch

from b12x._lib.compile_plan import planning
from b12x._lib.sm80_pipeline import target_arch_major_minor, target_is_pre_hopper

_SOURCE = Path(__file__).with_name("paged_decode_sm89.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_DEFAULT_SM_COUNT_SM89 = 114  # RTX 4090 D (AD102) fallback


def _sm_count_for(device: torch.device | int | None = None) -> int:
    if torch.cuda.is_available():
        try:
            if isinstance(device, torch.device):
                if device.type == "cuda":
                    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
                    return int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
            elif isinstance(device, int) and not isinstance(device, bool):
                return int(torch.cuda.get_device_properties(int(device)).multi_processor_count)
            else:
                return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
        except Exception:
            pass
    return _DEFAULT_SM_COUNT_SM89


_MAX_TC_Q_ROWS = 80           # 5 warps x 16 Q-rows/warp (W=1..10 x 8Q)
_TC_TILE_KV = 32
_FB_TILE_KV = 16
_MAX_RETUNED_SPLITS = 128

_KERNELS = (
    "paged_decode_sm89_tc_bf16_split",
    "paged_decode_sm89_tc_fp8_split",
    "paged_decode_sm89_bf16_d128",
    "paged_decode_sm89_fp8_d128",
    "paged_decode_sm89_bf16_d256",
    "paged_decode_sm89_fp8_d256",
    "paged_decode_sm89_merge",
    "paged_decode_sm89_msa",
)


@dataclass(frozen=True)
class Sm89CubinProgram:
    """Program carrier compatible with ``b12x._lib.compile_plan`` ownership."""

    name: str
    arch: str
    digest: str
    __b12x_programs__: tuple[object, ...] = ()
    __b12x_dependencies__: tuple[object, ...] = ()


def is_sm89_device(device: object = None) -> bool:
    """Return True when ``device`` (or active compile target) is pre-Hopper (< SM90)."""
    if device is None:
        return target_is_pre_hopper()
    cc = getattr(device, "compute_capability", None)
    if cc is not None:
        return int(cc[0]) < 9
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
            return int(torch.cuda.get_device_capability(ordinal)[0]) < 9
        return target_is_pre_hopper()
    if isinstance(device, int) and not isinstance(device, bool):
        if torch.cuda.is_available():
            return int(torch.cuda.get_device_capability(int(device))[0]) < 9
        return target_is_pre_hopper()
    return target_is_pre_hopper()


def target_sm89_capability(device: object = None) -> tuple[int, int]:
    """Resolve the (major, minor) SM capability to compile the cubin for."""
    cc = getattr(device, "compute_capability", None)
    if cc is not None:
        return int(cc[0]), int(cc[1])
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.type == "cuda":
        if torch.cuda.is_available():
            ordinal = (
                torch.cuda.current_device()
                if device.index is None
                else int(device.index)
            )
            cap = torch.cuda.get_device_capability(ordinal)
            return int(cap[0]), int(cap[1])
    elif isinstance(device, int) and not isinstance(device, bool):
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(int(device))
            return int(cap[0]), int(cap[1])
    major, minor = target_arch_major_minor()
    if major < 9:
        return int(major), int(minor)
    return 8, 9


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``paged_decode_sm89.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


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
    raise RuntimeError("nvcc not found; required to compile paged_decode_sm89.cu")


def compile_sm89_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``paged_decode_sm89.cu``."""
    capability = (int(capability[0]), int(capability[1]))
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 paged decode CUDA source: {_SOURCE}")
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
    out_path = cache_root / f"paged_decode_{arch}_{digest}.cubin"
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


def prepare_sm89_program(
    device: object = None,
    *,
    name: str = "paged_decode_sm89",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe SM89 program carrier."""
    cap = target_sm89_capability(device)
    arch = f"sm_{cap[0]}{cap[1]}"
    if not planning():
        compile_sm89_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_sm89_functions(device: torch.device | int) -> dict[str, object]:
    """Load the SM89 cubin into the device primary context via ``cuModuleLoadData``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        # Ensure primary CUDA context is initialized without allocating a tensor.
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(paged_decode_sm89)")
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
    _check_cu(res, "cuLaunchKernel(paged_decode_sm89)")


def is_tc_eligible_tensors(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_dtype: str,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    head_dim_vo: int,
    max_q_per_req: int,
    page_size: int,
    output: torch.Tensor | None = None,
    has_relative_bias: bool = False,
    tail_pages_per_request: int = 0,
) -> bool:
    """Return True if tensors match the SM89 Tensor-Core D=128 BF16/FP8 hot path."""
    if os.environ.get("B12X_SM89_DISABLE_TC") == "1":
        return False
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.stride(2) != 1:
        return False
    if output is not None and (
        output.dtype != torch.bfloat16 or output.ndim != 3 or output.stride(2) != 1
    ):
        return False
    if kv_dtype not in ("bfloat16", "float8_e4m3fn"):
        return False
    if int(head_dim_qk) != 128 or int(head_dim_vo) != 128:
        return False
    num_q_heads = int(num_q_heads)
    num_kv_heads = int(num_kv_heads)
    if num_kv_heads <= 0 or num_q_heads <= 0 or (num_q_heads % num_kv_heads) != 0:
        return False
    group_size = num_q_heads // num_kv_heads
    q_rows = int(max_q_per_req) * group_size
    if q_rows <= 0 or q_rows > _MAX_TC_Q_ROWS:
        return False
    if has_relative_bias or int(tail_pages_per_request) > 0:
        return False
    page_size = int(page_size)
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
        return False
    if k_cache.ndim != 4 or v_cache.ndim != 4:
        return False
    if k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        return False
    if (k_cache.data_ptr() & 15) != 0 or (v_cache.data_ptr() & 15) != 0:
        return False
    elem_bytes = 1 if kv_dtype == "float8_e4m3fn" else 2
    stride_elem_mask = (16 // elem_bytes) - 1  # 15 for FP8, 7 for BF16
    if ((k_cache.stride(0) | k_cache.stride(1) | k_cache.stride(2)) & stride_elem_mask) != 0:
        return False
    if ((v_cache.stride(0) | v_cache.stride(1) | v_cache.stride(2)) & stride_elem_mask) != 0:
        return False
    return True


def is_tc_eligible(query, binding) -> bool:
    """Return True if a ``paged_decode`` query/binding uses the SM89 TC hot path."""
    has_rb = (
        bool(getattr(query, "has_relative_bias", False))
        and getattr(binding, "relative_bias", None) is not None
    )
    tail_pages = int(getattr(query, "tail_pages_per_request", 0))
    return is_tc_eligible_tensors(
        q=binding.q,
        k_cache=binding.k_cache,
        v_cache=binding.v_cache,
        kv_dtype=str(query.kv_dtype),
        num_q_heads=int(query.num_q_heads),
        num_kv_heads=int(query.num_kv_heads),
        head_dim_qk=int(query.head_dim_qk),
        head_dim_vo=int(query.head_dim_vo),
        max_q_per_req=int(query.max_q_per_req),
        page_size=int(query.page_size),
        output=binding.output,
        has_relative_bias=has_rb,
        tail_pages_per_request=tail_pages,
    )


def recommended_num_splits(
    *,
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    max_q_per_req: int,
    window_left: int,
    use_tc: bool,
    sm_count: int | None = None,
    max_splits_cap: int = _MAX_RETUNED_SPLITS,
) -> int:
    """Compute optimal Split-KV split count targeting 2 CTAs/SM on SM89."""
    num_kv_heads = max(1, int(num_kv_heads))
    group_size = max(1, int(num_q_heads) // num_kv_heads)
    if use_tc:
        base_ctas = max(1, int(batch) * num_kv_heads)
        tile_kv = _TC_TILE_KV
    else:
        q_row_blocks = (int(max_q_per_req) * group_size + 7) // 8
        base_ctas = max(1, int(batch) * num_kv_heads * q_row_blocks)
        tile_kv = _FB_TILE_KV

    target_ctas = max(1, 2 * int(_sm_count_for() if sm_count is None else sm_count))
    target = (target_ctas + base_ctas - 1) // base_ctas
    target = max(1, min(target, int(max_splits_cap)))

    window_left = int(window_left)
    if window_left >= 0:
        if window_left < 256:
            return 1
        min_tokens_per_split = 2 * tile_kv  # >= 2 tiles per CTA (64 TC, 32 fallback)
        max_win_tokens = window_left + int(max_q_per_req)
        max_useful_splits = max(
            1,
            (max_win_tokens + min_tokens_per_split - 1) // min_tokens_per_split,
        )
        target = min(target, max_useful_splits)
    return max(1, target)


def _launch_dense_sm89(
    *,
    fns: dict[str, object],
    stream_ptr: int,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    output: torch.Tensor,
    lse_out: torch.Tensor | None,
    lse_out_s0: int,
    lse_out_s1: int,
    o_part: torch.Tensor | None,
    lse_part: torch.Tensor | None,
    sinks: torch.Tensor | None,
    sink_mode: int,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    descale_mode: int,
    rel_bias: torch.Tensor | None,
    rb_factors: torch.Tensor | None,
    rb_proj: torch.Tensor | None,
    tail_k: torch.Tensor | None,
    tail_v: torch.Tensor | None,
    tail_pages: int,
    kv_dtype: str,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    head_dim_vo: int,
    page_size: int,
    max_q_per_req: int,
    window_left: int,
    causal: bool,
    split_kv: bool,
    num_splits: int,
    softmax_scale: float,
    use_tc: bool,
) -> None:
    batch = int(cache_seqlens.shape[0])
    kv_fp8 = kv_dtype == "float8_e4m3fn"
    io_fp16 = 1 if q.dtype == torch.float16 else 0

    sink_ptr = int(sinks.data_ptr()) if (sink_mode > 0 and sinks is not None) else 0
    sink_s0 = int(sinks.stride(0)) if (sink_mode == 2 and sinks is not None) else 0

    kd_ptr = int(k_descale.data_ptr()) if (kv_fp8 and k_descale is not None) else 0
    vd_ptr = int(v_descale.data_ptr()) if (kv_fp8 and v_descale is not None) else 0
    kd_s0 = (
        int(k_descale.stride(0))
        if (kv_fp8 and k_descale is not None and descale_mode == 2)
        else 0
    )
    vd_s0 = (
        int(v_descale.stride(0))
        if (kv_fp8 and v_descale is not None and descale_mode == 2)
        else 0
    )

    lo_ptr = int(lse_out.data_ptr()) if lse_out is not None else 0
    lo_s0 = int(lse_out_s0) if lse_out is not None else 0
    lo_s1 = int(lse_out_s1) if lse_out is not None else 0

    op_ptr = int(o_part.data_ptr()) if (split_kv and o_part is not None) else 0
    op_s0 = int(o_part.stride(0)) if (split_kv and o_part is not None) else 0
    op_s1 = int(o_part.stride(1)) if (split_kv and o_part is not None) else 0
    op_s2 = int(o_part.stride(2)) if (split_kv and o_part is not None) else 0
    lp_ptr = int(lse_part.data_ptr()) if (split_kv and lse_part is not None) else 0
    lp_s0 = int(lse_part.stride(0)) if (split_kv and lse_part is not None) else 0
    lp_s1 = int(lse_part.stride(1)) if (split_kv and lse_part is not None) else 0

    if use_tc:
        fwd_name = (
            "paged_decode_sm89_tc_fp8_split"
            if kv_fp8
            else "paged_decode_sm89_tc_bf16_split"
        )
        tc_args = [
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
            ctypes.c_uint64(lo_ptr),
            ctypes.c_int64(lo_s0),
            ctypes.c_int64(lo_s1),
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
            ctypes.c_int32(num_q_heads),
            ctypes.c_int32(num_kv_heads),
            ctypes.c_int32(page_size),
            ctypes.c_int32(window_left),
            ctypes.c_int32(1 if causal else 0),
            ctypes.c_int32(1 if split_kv else 0),
            ctypes.c_int32(sink_mode),
            ctypes.c_int32(descale_mode),
            ctypes.c_float(float(softmax_scale)),
        ]
        _launch(
            fns[fwd_name],
            (batch, num_kv_heads, num_splits),
            (160, 1, 1),
            stream_ptr,
            tc_args,
        )
    else:
        max_d = max(int(head_dim_qk), int(head_dim_vo))
        if max_d <= 128:
            fwd_name = (
                "paged_decode_sm89_fp8_d128" if kv_fp8 else "paged_decode_sm89_bf16_d128"
            )
        elif max_d <= 256:
            fwd_name = (
                "paged_decode_sm89_fp8_d256" if kv_fp8 else "paged_decode_sm89_bf16_d256"
            )
        else:
            raise ValueError(f"paged_decode_sm89 supports head_dim <= 256, got {max_d}")

        group_size = num_q_heads // num_kv_heads
        q_row_blocks = max(1, (int(max_q_per_req) * group_size + 7) // 8)

        has_rb = rel_bias is not None
        rb_ptr = int(rel_bias.data_ptr()) if has_rb else 0
        rb_s0 = int(rel_bias.stride(0)) if has_rb else 0
        rb_s1 = int(rel_bias.stride(1)) if has_rb else 0
        rb_extent = int(rel_bias.shape[2]) if has_rb else 0

        has_rbf = rb_factors is not None and rb_proj is not None
        rbf_ptr = int(rb_factors.data_ptr()) if has_rbf else 0
        rbf_s0 = int(rb_factors.stride(0)) if has_rbf else 0
        rbf_s1 = int(rb_factors.stride(1)) if has_rbf else 0
        rbp_ptr = int(rb_proj.data_ptr()) if has_rbf else 0
        rbp_s0 = int(rb_proj.stride(0)) if has_rbf else 0
        rbp_extent = int(rb_proj.shape[0]) if has_rbf else 0

        has_tail = tail_pages > 0 and tail_k is not None and tail_v is not None
        tk_ptr = int(tail_k.data_ptr()) if has_tail else 0
        tv_ptr = int(tail_v.data_ptr()) if has_tail else 0
        tk_s0 = int(tail_k.stride(0)) if has_tail else 0
        tk_s1 = int(tail_k.stride(1)) if has_tail else 0
        tk_s2 = int(tail_k.stride(2)) if has_tail else 0
        tv_s0 = int(tail_v.stride(0)) if has_tail else 0
        tv_s1 = int(tail_v.stride(1)) if has_tail else 0
        tv_s2 = int(tail_v.stride(2)) if has_tail else 0

        fb_args = [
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
            ctypes.c_uint64(lo_ptr),
            ctypes.c_int64(lo_s0),
            ctypes.c_int64(lo_s1),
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
            ctypes.c_uint64(rbf_ptr),
            ctypes.c_int64(rbf_s0),
            ctypes.c_int64(rbf_s1),
            ctypes.c_uint64(rbp_ptr),
            ctypes.c_int64(rbp_s0),
            ctypes.c_int32(rbp_extent),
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
            ctypes.c_int32(head_dim_qk),
            ctypes.c_int32(head_dim_vo),
            ctypes.c_int32(page_size),
            ctypes.c_int32(window_left),
            ctypes.c_int32(1 if causal else 0),
            ctypes.c_int32(1 if split_kv else 0),
            ctypes.c_int32(sink_mode),
            ctypes.c_int32(descale_mode),
            ctypes.c_int32(tail_pages if has_tail else 0),
            ctypes.c_int32(q_row_blocks),
            ctypes.c_int32(io_fp16),
            ctypes.c_float(float(softmax_scale)),
        ]
        _launch(
            fns[fwd_name],
            (batch * q_row_blocks, num_kv_heads, num_splits),
            (256, 1, 1),
            stream_ptr,
            fb_args,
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
            ctypes.c_uint64(lo_ptr),
            ctypes.c_int64(lo_s0),
            ctypes.c_int64(lo_s1),
            ctypes.c_uint64(sink_ptr),
            ctypes.c_int64(sink_s0),
            ctypes.c_int32(max_q_per_req),
            ctypes.c_int32(num_splits),
            ctypes.c_int32(head_dim_vo),
            ctypes.c_int32(sink_mode),
            ctypes.c_int32(io_fp16),
        ]
        _launch(
            fns["paged_decode_sm89_merge"],
            (batch * max_q_per_req, num_q_heads, 1),
            (128, 1, 1),
            stream_ptr,
            merge_args,
        )


def run_sm89_paged_decode(query, config, binding, device: torch.device) -> torch.Tensor:
    """Execute ``b12x.attention.paged_decode`` via the native SM89 cubin."""
    fns = load_sm89_functions(device)
    use_tc = is_tc_eligible(query, binding)

    batch = int(binding.cache_seqlens.shape[0])
    num_q_heads = int(query.num_q_heads)
    num_kv_heads = int(query.num_kv_heads)
    max_q_per_req = int(query.max_q_per_req)
    q_sm = getattr(query, "sm_count", None)
    sm_count = int(_sm_count_for(device) if q_sm is None else q_sm)

    split_kv = bool(config.split_kv)
    if split_kv:
        alloc_splits = int(binding.lse_part.shape[2])
        if use_tc:
            desired_splits = recommended_num_splits(
                batch=batch,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                max_q_per_req=max_q_per_req,
                window_left=int(query.window_left),
                use_tc=True,
                sm_count=sm_count,
                max_splits_cap=alloc_splits,
            )
            num_splits = min(desired_splits, alloc_splits)
        else:
            num_splits = alloc_splits
        if num_splits <= 1:
            split_kv = False
            num_splits = 1
    else:
        num_splits = 1

    sink_mode = 0
    if bool(getattr(query, "has_sinks", False)) and binding.sinks is not None:
        sink_mode = 2 if query.sink_layout == "row" else 1

    descale_layout = getattr(query, "descale_layout", "tensor") or "tensor"
    descale_mode = {"tensor": 0, "request": 1, "head": 2}[descale_layout]

    has_rb = (
        bool(getattr(query, "has_relative_bias", False))
        and binding.relative_bias is not None
    )
    tail_pages = int(getattr(query, "tail_pages_per_request", 0))

    with torch.cuda.device(device):
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        _launch_dense_sm89(
            fns=fns,
            stream_ptr=stream_ptr,
            q=binding.q,
            k_cache=binding.k_cache,
            v_cache=binding.v_cache,
            page_table=binding.page_table,
            cache_seqlens=binding.cache_seqlens,
            cu_seqlens_q=binding.cu_seqlens_q,
            output=binding.output,
            lse_out=None,
            lse_out_s0=0,
            lse_out_s1=0,
            o_part=binding.o_part if split_kv else None,
            lse_part=binding.lse_part if split_kv else None,
            sinks=binding.sinks if sink_mode > 0 else None,
            sink_mode=sink_mode,
            k_descale=binding.k_descale,
            v_descale=binding.v_descale,
            descale_mode=descale_mode,
            rel_bias=binding.relative_bias if has_rb else None,
            rb_factors=None,
            rb_proj=None,
            tail_k=binding.tail_k_cache if tail_pages > 0 else None,
            tail_v=binding.tail_v_cache if tail_pages > 0 else None,
            tail_pages=tail_pages,
            kv_dtype=str(query.kv_dtype),
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=int(query.head_dim_qk),
            head_dim_vo=int(query.head_dim_vo),
            page_size=int(query.page_size),
            max_q_per_req=max_q_per_req,
            window_left=int(query.window_left),
            causal=bool(query.causal),
            split_kv=split_kv,
            num_splits=num_splits,
            softmax_scale=float(binding.softmax_scale),
            use_tc=use_tc,
        )
    return binding.output


def _infer_paged_descale_mode(
    descale: torch.Tensor | None,
) -> int:
    if descale is None:
        return 0
    if descale.ndim == 2:
        return 2
    if descale.numel() == 1 or descale.stride(0) == 0:
        return 0
    return 1


def run_sm89_paged_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    workspace: object,
    output: torch.Tensor,
    q2k_indices: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    attention_sink_bias: torch.Tensor | None,
    relative_attention_bias: torch.Tensor | None,
    relative_bias_factors: torch.Tensor | None,
    relative_bias_projection: torch.Tensor | None,
    capacity_prefill_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute ``b12x.attention.paged`` (decode, verify, extend, MSA) on SM89."""
    device = q.device
    fns = load_sm89_functions(device)
    plan = workspace.plan
    page_table = workspace.page_table
    cache_seqlens = workspace.cache_seqlens
    cu_seqlens_q = workspace.cu_seqlens_q
    if page_table.dtype != torch.int32:
        page_table = page_table.to(torch.int32)
    if cache_seqlens.dtype != torch.int32:
        cache_seqlens = cache_seqlens.to(torch.int32)
    if cu_seqlens_q.dtype != torch.int32:
        cu_seqlens_q = cu_seqlens_q.to(torch.int32)

    batch = int(cache_seqlens.shape[0])
    num_q_heads = int(plan.num_q_heads)
    num_kv_heads = int(plan.num_kv_heads)
    head_dim_qk = int(plan.head_dim_qk)
    head_dim_vo = int(plan.head_dim_vo)
    page_size = int(plan.page_size)
    window_left = int(plan.window_left)
    kv_dtype = str(plan.kv_dtype).removeprefix("torch.")
    kv_fp8 = kv_dtype == "float8_e4m3fn"
    softmax_scale = float(head_dim_qk) ** -0.5

    if batch <= 0 or int(q.shape[0]) <= 0:
        if capacity_prefill_graph:
            active_rows = min(int(q.shape[0]), int(plan.total_q))
            return (
                output.narrow(0, 0, active_rows),
                workspace.lse.narrow(1, 0, active_rows).transpose(0, 1),
            )
        return output.narrow(0, 0, plan.total_q), workspace.current_lse_view()

    group_size = max(1, num_q_heads // max(1, num_kv_heads))
    if plan.mode == "decode":
        max_q_per_req = 1
    elif (
        plan.mode == "verify"
        and plan.enable_cuda_graph
        and not bool(getattr(plan, "msa_block_sparse", False))
        and batch > 0
        and int(plan.total_q) % batch == 0
    ):
        max_q_per_req = max(1, int(plan.total_q) // batch)
    elif not plan.enable_cuda_graph and getattr(plan, "qo_tile_indices", None):
        max_q_tiles = max(plan.qo_tile_indices) + 1
        max_packed_rows = max_q_tiles * int(plan.cta_tile_q)
        max_q_per_req = max(
            1,
            min(
                int(q.shape[0]),
                (max_packed_rows + group_size - 1) // group_size,
            ),
        )
    else:
        max_q_per_req = max(1, int(q.shape[0]))

    # workspace.lse has shape [num_q_heads, max_total_q] (head-major).
    lse_buf = workspace.lse
    lse_s0 = int(lse_buf.stride(1))  # token stride
    lse_s1 = int(lse_buf.stride(0))  # head stride

    descale_mode = _infer_paged_descale_mode(k_descale)
    sink_mode = 0
    sinks_tensor = None
    if attention_sink_bias is not None and attention_sink_bias.numel() > 0:
        sink_mode = 2 if attention_sink_bias.ndim == 2 else 1
        sinks_tensor = attention_sink_bias

    with torch.cuda.device(device):
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        if bool(getattr(plan, "msa_block_sparse", False)):
            if q2k_indices is None:
                raise ValueError("MSA block-sparse paged attention requires q2k_indices")
            kd_ptr = int(k_descale.data_ptr()) if (kv_fp8 and k_descale is not None) else 0
            vd_ptr = int(v_descale.data_ptr()) if (kv_fp8 and v_descale is not None) else 0
            kd_s0 = (
                int(k_descale.stride(0))
                if (kv_fp8 and k_descale is not None and descale_mode == 2)
                else 0
            )
            vd_s0 = (
                int(v_descale.stride(0))
                if (kv_fp8 and v_descale is not None and descale_mode == 2)
                else 0
            )
            msa_args = [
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
                ctypes.c_uint64(q2k_indices.data_ptr()),
                ctypes.c_int64(q2k_indices.stride(0)),
                ctypes.c_int64(q2k_indices.stride(1)),
                ctypes.c_int32(int(q2k_indices.shape[2])),
                ctypes.c_uint64(output.data_ptr()),
                ctypes.c_int64(output.stride(0)),
                ctypes.c_int64(output.stride(1)),
                ctypes.c_uint64(lse_buf.data_ptr()),
                ctypes.c_int64(lse_s0),
                ctypes.c_int64(lse_s1),
                ctypes.c_uint64(kd_ptr),
                ctypes.c_int64(kd_s0),
                ctypes.c_uint64(vd_ptr),
                ctypes.c_int64(vd_s0),
                ctypes.c_int32(num_q_heads),
                ctypes.c_int32(num_kv_heads),
                ctypes.c_int32(head_dim_qk),
                ctypes.c_int32(head_dim_vo),
                ctypes.c_int32(page_size),
                ctypes.c_int32(max_q_per_req),
                ctypes.c_int32(1 if kv_fp8 else 0),
                ctypes.c_int32(descale_mode),
                ctypes.c_int32(1 if q.dtype == torch.float16 else 0),
                ctypes.c_float(softmax_scale),
            ]
            _launch(
                fns["paged_decode_sm89_msa"],
                (batch * max_q_per_req, num_q_heads, 1),
                (32, 1, 1),
                stream_ptr,
                msa_args,
            )
        else:
            has_rb = (
                relative_attention_bias is not None
                or relative_bias_factors is not None
            )
            use_tc = is_tc_eligible_tensors(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                kv_dtype=kv_dtype,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                max_q_per_req=max_q_per_req,
                page_size=page_size,
                output=output,
                has_relative_bias=has_rb,
                tail_pages_per_request=0,
            )

            # Reuse caller-owned workspace.tmp_output / tmp_lse in-place (zero
            # allocations, CUDA-graph safe) when split-KV fits >= 2 FP32 splits.
            split_kv = False
            num_splits = 1
            o_part = None
            lse_part = None
            total_q_rows = int(q.shape[0])
            if (
                plan.split_kv
                and plan.mode in ("decode", "verify")
                and workspace.tmp_output is not None
                and workspace.tmp_lse is not None
                and workspace.tmp_output.is_contiguous()
                and workspace.tmp_lse.is_contiguous()
                and (workspace.tmp_output.data_ptr() & 15) == 0
                and total_q_rows > 0
            ):
                o_bytes = workspace.tmp_output.numel() * workspace.tmp_output.element_size()
                max_s_o = o_bytes // (4 * total_q_rows * num_q_heads * head_dim_vo)
                max_s_l = workspace.tmp_lse.numel() // (total_q_rows * num_q_heads)
                alloc_splits = min(max_s_o, max_s_l, _MAX_RETUNED_SPLITS)
                if alloc_splits >= 2:
                    sm_count = int(
                        torch.cuda.get_device_properties(device).multi_processor_count
                    )
                    desired = recommended_num_splits(
                        batch=batch,
                        num_q_heads=num_q_heads,
                        num_kv_heads=num_kv_heads,
                        max_q_per_req=max_q_per_req,
                        window_left=window_left,
                        use_tc=use_tc,
                        sm_count=sm_count,
                        max_splits_cap=alloc_splits,
                    )
                    if desired >= 2:
                        split_kv = True
                        num_splits = desired
                        o_need = total_q_rows * num_q_heads * num_splits * head_dim_vo
                        l_need = total_q_rows * num_q_heads * num_splits
                        o_part = (
                            workspace.tmp_output.reshape(-1)
                            .view(torch.uint8)
                            .narrow(0, 0, o_need * 4)
                            .view(torch.float32)
                            .view(total_q_rows, num_q_heads, num_splits, head_dim_vo)
                        )
                        lse_part = (
                            workspace.tmp_lse.reshape(-1)
                            .narrow(0, 0, l_need)
                            .view(total_q_rows, num_q_heads, num_splits)
                        )

            _launch_dense_sm89(
                fns=fns,
                stream_ptr=stream_ptr,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                output=output,
                lse_out=lse_buf,
                lse_out_s0=lse_s0,
                lse_out_s1=lse_s1,
                o_part=o_part,
                lse_part=lse_part,
                sinks=sinks_tensor,
                sink_mode=sink_mode,
                k_descale=k_descale,
                v_descale=v_descale,
                descale_mode=descale_mode,
                rel_bias=relative_attention_bias,
                rb_factors=relative_bias_factors,
                rb_proj=relative_bias_projection,
                tail_k=None,
                tail_v=None,
                tail_pages=0,
                kv_dtype=kv_dtype,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                page_size=page_size,
                max_q_per_req=max_q_per_req,
                window_left=window_left,
                causal=True,
                split_kv=split_kv,
                num_splits=num_splits,
                softmax_scale=softmax_scale,
                use_tc=use_tc,
            )

    if capacity_prefill_graph:
        active_rows = min(int(q.shape[0]), int(plan.total_q))
        return (
            output.narrow(0, 0, active_rows),
            workspace.lse.narrow(1, 0, active_rows).transpose(0, 1),
        )
    return output.narrow(0, 0, plan.total_q), workspace.current_lse_view()


__all__ = [
    "Sm89CubinProgram",
    "compile_sm89_cubin",
    "is_sm89_device",
    "is_tc_eligible",
    "is_tc_eligible_tensors",
    "load_sm89_functions",
    "prepare_sm89_program",
    "recommended_num_splits",
    "run_sm89_paged_attention",
    "run_sm89_paged_decode",
    "source_digest",
    "target_sm89_capability",
]
