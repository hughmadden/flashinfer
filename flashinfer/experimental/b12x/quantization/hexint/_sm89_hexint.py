"""Native SM89 / SM12x (Ada & Blackwell) HexInt8 (HX8) & HexInt6 (HX6) CUDA kernel launcher.

Compiles ``hexint_sm89.cu`` into a cached ELF64 cubin (``sm_89`` on Ada,
``sm_120a`` / ``sm_121a`` on Blackwell) via ``nvcc --cubin``, loads it per CUDA
device with ``cuModuleLoadData`` (captured automatically by heliopause during
CUDA graph export for ``CUDA_DISABLE_JIT=1`` serving), and launches via
``cuLaunchKernel`` on the active PyTorch CUDA stream.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Callable

import cuda.bindings.driver as cu
import torch

from b12x._lib.compile_plan import planning
from b12x._lib.sm80_pipeline import target_arch_major_minor
from b12x.attention.paged._sm89_paged_decode import Sm89CubinProgram

_SOURCE = Path(__file__).with_name("hexint_sm89.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}

_ALIGN = 256
_DEFAULT_SM_COUNT_SM89 = 114  # RTX 4090 D (AD102)
_DEFAULT_SM_COUNT_SM120 = 188  # RTX PRO 6000 Blackwell (GB202)
_DEFAULT_SM_COUNT_SM121 = 48  # NVIDIA GB10 (DGX Spark)
_MAX_MOE_EXPERTS = 1024
_DEFAULT_MOE_PREFILL_THRESHOLD = 128
_DEFAULT_MOE_PREFILL_THRESHOLD_I128 = 256
_DEFAULT_MOE_W6A8_VERIFY_MIN_M = 64
_DEFAULT_MOE_W6A8_VERIFY_MIN_M_I128 = 96
_DEFAULT_HX8_W8A16_MAX_M = 8
_DEFAULT_HX8_MID_MAX_M = 256

_KERNELS = (
    "hx8_repack_sm89",
    "hx6_repack_sm89",
    "hx_prep_rht128_bf16_sm89",
    "hx_prep_rht128_f16_sm89",
    "hx_prep_rht128_int8_sm89",
    "hx8_swiglu_rht128_int8_sm89",
    "hx8_gated_rmsnorm_rht128_int8_sm89",
    "hx8_qsa_gate_rht128_int8_sm89",
    "hx_zero_f32_sm89",
    "hx8_decode_tc_m1_fused_sm89",
    "hx8_decode_tc_m8_fused_sm89",
    "hx8_decode_tc_w8a16_sm89",
    "hx8_decode_tc_w8a16_m16_sm89",
    "hx8_unrht_bf16_sm89",
    "hx8_gemm_bf16_n32_sm89",
    "hx8_gemm_w8a8_m32n64_sm89",
    "hx8_gemm_w8a8_m64n128_sm89",
    "hx8_gemm_w8a8_m64n64_sm89",
    "hx8_gemm_w8a8_m128n128_sm89",
    "hx8_gemm_w8a8_m128n64_sm89",
    "hx6_prep_and_route_small_sm89",
    "hx6_route_group_sm89",
    "hx6_route_hist_multi_sm89",
    "hx6_route_scatter_multi_sm89",
    "hx6_moe_decode_fc1_ks1_sm89",
    "hx6_moe_decode_fc1_ks2_sm89",
    "hx6_moe_decode_fc1_ks4_sm89",
    "hx6_moe_decode_fc1_ks8_sm89",
    "hx6_moe_decode_fc2_bn64_fr_sm89",
    "hx6_moe_decode_fc2_bn128_fr_sm89",
    "hx6_moe_decode_fc2_bn128_nf_sm89",
    "hx6_topk_reduce_sm89",
    "hx6_moe_verify_fc1_bm16_sm89",
    "hx6_moe_verify_fc2_bm16_sm89",
    "hx6_moe_prefill_fc1_sm89",
    "hx6_moe_prefill_fc1_bm128_sm89",
    "hx6_moe_prefill_fc2_sm89",
    "hx6_moe_prefill_fc2_n512_nofinal_sm89",
    "hx6_moe_prefill_fc2_n512_i128_nofinal_sm89",
    "hx6_moe_prefill_fc2_n512_i512_nofinal_sm89",
    "hx6_moe_prefill_fc2_bm128_sm89",
    "hx6_accum_to_bf16_sm89",
)


def _moe_prefill_threshold(intermediate_size: int | None = None) -> int:
    """Shared threshold helper so workspace sizing and dispatch stay strictly aligned."""
    raw = os.environ.get("B12X_HX6_MOE_PREFILL_THRESHOLD", "").strip().lower()
    if raw and raw != "auto":
        val = int(raw)
        if val < 0:
            raise ValueError(f"B12X_HX6_MOE_PREFILL_THRESHOLD must be >= 0, got {val}")
        return val
    if intermediate_size is not None and int(intermediate_size) <= 128:
        return _DEFAULT_MOE_PREFILL_THRESHOLD_I128
    return _DEFAULT_MOE_PREFILL_THRESHOLD


def _moe_w6a8_verify_min_m(intermediate_size: int | None = None) -> int | None:
    """Inclusive minimum ``M`` for the mid-batch ``W6A8`` (``BM=16``, ``mma.m16n8k32``) MoE verify path.

    Controlled by ``B12X_HX6_MOE_W6A8_VERIFY_MIN_M``:
      - unset / ``auto``: ``64`` when ``intermediate_size > 128`` (TP2 ``I=256``) and
        ``96`` when ``intermediate_size <= 128`` (TP4 ``I=128``), keeping smaller
        verify batches on exact ``W6A16`` decode where W6A16 stays faster
      - ``off`` / ``none`` / ``disabled`` / ``false``: disable mid-batch ``W6A8`` verify
      - integer >= 1: inclusive minimum ``M`` (subject to ``M <= _moe_prefill_threshold(I)`` and ``I <= 512``)
    """
    raw = os.environ.get("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", "").strip().lower()
    if not raw or raw == "auto":
        if intermediate_size is not None and int(intermediate_size) <= 128:
            return _DEFAULT_MOE_W6A8_VERIFY_MIN_M_I128
        if intermediate_size is not None and int(intermediate_size) >= 512:
            # TP=1 GB10 (I=512, 273 GB/s UMA): bandwidth-bound through M<=128 (2.25ms at M=64, 1.00x);
            # keep exact deterministic W6A16 decode across C=1..16 unless explicitly overridden.
            return None
        return _DEFAULT_MOE_W6A8_VERIFY_MIN_M
    if raw in ("off", "none", "disabled", "false"):
        return None
    val = int(raw)
    if val < 1:
        raise ValueError(
            f"B12X_HX6_MOE_W6A8_VERIFY_MIN_M must be >= 1 or 'auto'/'off', got {val}"
        )
    return val


def _hx6_moe_regime(num_tokens: int, intermediate_size: int) -> str:
    """Return active SM89 HX6 MoE execution regime: ``'prefill'``, ``'verify_w6a8'``, or ``'decode'``."""
    t_int = int(num_tokens)
    i_int = int(intermediate_size)
    if t_int > _moe_prefill_threshold(i_int):
        return "prefill"
    verify_min = _moe_w6a8_verify_min_m(i_int)
    if verify_min is not None and t_int >= verify_min and (i_int // 128) <= 4:
        return "verify_w6a8"
    return "decode"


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
    raise RuntimeError("nvcc not found; required to compile hexint_sm89.cu")


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``hexint_sm89.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


def _offline_compile_active() -> bool:
    if os.environ.get("B12X_OFFLINE_COMPILE_DEVICE_ORDINAL"):
        return True
    compiler = sys.modules.get("b12x._lib.compiler")
    return bool(
        compiler is not None
        and getattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None) is not None
    )


def _cubin_arch(capability: tuple[int, int]) -> str:
    """Format the nvcc ``-arch`` target string for a ``(major, minor)`` capability."""
    major, minor = int(capability[0]), int(capability[1])
    if major >= 9:
        return f"sm_{major}{minor}a"
    return f"sm_{major}{minor}"


_cubin_arch_for_capability = _cubin_arch


def _parse_arch_capability(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    m = re.fullmatch(r"(?:sm_|compute_)?(\d+)(\d)[a-z]?", raw.strip().lower())
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def _target_hexint_capability(device: object = None) -> tuple[int, int]:
    """Resolve ``(major, minor)`` capability safely in both runtime and planning modes."""
    for obj in (device, getattr(device, "identity", None)):
        cc = getattr(obj, "compute_capability", None)
        if cc is not None:
            return int(cc[0]), int(cc[1])

    env_cap = _parse_arch_capability(os.environ.get("CUTE_DSL_ARCH"))
    offline = _offline_compile_active()
    can_query_cuda = (
        torch.cuda.is_available()
        and (offline or not planning() or torch.cuda.is_initialized())
    )

    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.type == "cuda":
        if can_query_cuda:
            ordinal = (
                torch.cuda.current_device()
                if device.index is None
                else int(device.index)
            )
            cap = torch.cuda.get_device_capability(ordinal)
            return int(cap[0]), int(cap[1])
    elif isinstance(device, int) and not isinstance(device, bool):
        if can_query_cuda:
            cap = torch.cuda.get_device_capability(int(device))
            return int(cap[0]), int(cap[1])
    elif device is None:
        if env_cap is not None:
            return env_cap
        if can_query_cuda:
            cap = torch.cuda.get_device_capability(torch.cuda.current_device())
            return int(cap[0]), int(cap[1])

    if env_cap is not None:
        return env_cap
    major, minor = target_arch_major_minor()
    return int(major), int(minor)


def _device_sm_count(device: object = None) -> int:
    """Return the multiprocessor count for ``device`` (cached per CUDA ordinal)."""
    for obj in (device, getattr(device, "identity", None)):
        for attr in ("multi_processor_count", "sm_count"):
            val = getattr(obj, attr, None)
            if val is not None:
                return max(1, int(val))

    offline = _offline_compile_active()
    can_query_cuda = (
        torch.cuda.is_available()
        and (offline or not planning() or torch.cuda.is_initialized())
    )

    if isinstance(device, str):
        device = torch.device(device)

    ordinal: int | None = None
    if isinstance(device, torch.device):
        if device.type == "cuda" and can_query_cuda:
            ordinal = (
                torch.cuda.current_device()
                if device.index is None
                else int(device.index)
            )
    elif isinstance(device, int) and not isinstance(device, bool):
        if can_query_cuda:
            ordinal = int(device)
    elif device is None and can_query_cuda and not os.environ.get("CUTE_DSL_ARCH"):
        ordinal = int(torch.cuda.current_device())

    if ordinal is not None:
        if not offline:
            cached = _SM_COUNT_CACHE.get(ordinal)
            if cached is not None:
                return cached
        sm_count = max(
            1, int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
        )
        if not offline:
            _SM_COUNT_CACHE[ordinal] = sm_count
        return sm_count

    cap = _target_hexint_capability(device)
    if cap == (12, 1):
        return _DEFAULT_SM_COUNT_SM121
    if cap == (12, 0):
        return _DEFAULT_SM_COUNT_SM120
    return _DEFAULT_SM_COUNT_SM89


_sm_count_for = _device_sm_count


def compile_sm89_hexint_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``hexint_sm89.cu``."""
    capability = (int(capability[0]), int(capability[1]))
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 hexint CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run(
        [nvcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    arch = _cubin_arch(capability)
    digest = hashlib.sha256(
        arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes
    ).hexdigest()[:24]

    cache_root = Path(
        os.environ.get(
            "B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"
        )
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"hexint_{arch}_{digest}.cubin"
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


def prepare_sm89_hexint_program(
    device: object = None,
    *,
    name: str = "hexint_sm89",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe cubin program carrier."""
    cap = _target_hexint_capability(device)
    arch = _cubin_arch(cap)
    if not planning():
        compile_sm89_hexint_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_sm89_hexint_functions(device: torch.device | int) -> dict[str, object]:
    """Load the SM89 hexint cubin into the device primary context via ``cuModuleLoadData``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_hexint_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(hexint_sm89)")
        fns = {}
        _carveout_100 = frozenset({
            "hx8_gemm_w8a8_m128n64_sm89",
            "hx6_moe_prefill_fc1_sm89",
            "hx6_moe_prefill_fc2_sm89",
            "hx6_moe_prefill_fc2_n512_nofinal_sm89",
            "hx6_moe_prefill_fc2_n512_i128_nofinal_sm89",
        })
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            if name in _carveout_100:
                r3 = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )
                _check_cu(r3, f"cuFuncSetAttribute(CARVEOUT=100, {name})")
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
    _check_cu(res, "cuLaunchKernel(hexint_sm89)")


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
# Weight Preparation (Unified MMA-Aligned SoA Buffers)
# ---------------------------------------------------------------------------


def prepare_hx8_linear_weight(
    w_i8: torch.Tensor,
    scale_f16: torch.Tensor,
    sign_bits: torch.Tensor,
    *,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack row-major ``HX8`` linear weights into one unified MMA-aligned SoA buffer."""
    if w_i8.device.type != "cuda":
        raise ValueError("w_i8 must be a CUDA tensor")
    if w_i8.dtype != torch.int8 or w_i8.ndim != 2 or not w_i8.is_contiguous():
        raise ValueError(
            f"w_i8 must be contiguous int8 [N, K], got {w_i8.dtype} {tuple(w_i8.shape)}"
        )
    n, k = map(int, w_i8.shape)
    if n <= 0 or (n % 16) != 0 or k <= 0 or (k % 128) != 0:
        raise ValueError(f"HX8 requires N % 16 == 0 and K % 128 == 0, got ({n}, {k})")
    if (
        scale_f16.device != w_i8.device
        or scale_f16.dtype != torch.float16
        or tuple(scale_f16.shape) != (n, k // 128)
        or not scale_f16.is_contiguous()
    ):
        raise ValueError(
            f"scale_f16 must be contiguous float16 [{n}, {k // 128}] on {w_i8.device}"
        )
    if (
        sign_bits.device != w_i8.device
        or sign_bits.dtype != torch.uint32
        or tuple(sign_bits.shape) != (k // 32,)
        or not sign_bits.is_contiguous()
    ):
        raise ValueError(
            f"sign_bits must be contiguous uint32 [{k // 32}] on {w_i8.device}"
        )

    n16 = n // 16
    num_kb = k // 128
    w_packed = _alloc((n16, num_kb, 4, 4, 32), torch.uint32, w_i8.device, allocate)
    s_packed = _alloc((n16, num_kb, 16), torch.float16, w_i8.device, allocate)

    fns = load_sm89_hexint_functions(w_i8.device)
    total_warps = n16 * num_kb * 4
    grid_x = _cdiv(total_warps, 4)
    with torch.cuda.device(w_i8.device):
        stream_ptr = int(torch.cuda.current_stream(w_i8.device).cuda_stream)
        _launch(
            fns["hx8_repack_sm89"],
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
            ],
        )
    return w_packed, s_packed, sign_bits


def _repack_hx6_3d(
    w_u32: torch.Tensor,
    scale_f16: torch.Tensor,
    *,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if w_u32.device.type != "cuda":
        raise ValueError("w_u32 must be a CUDA tensor")
    if w_u32.dtype != torch.uint32 or w_u32.ndim != 3 or not w_u32.is_contiguous():
        raise ValueError(
            f"w_u32 must be contiguous uint32 [E, N, K//16*3], got {w_u32.dtype} {tuple(w_u32.shape)}"
        )
    e, n, w3 = map(int, w_u32.shape)
    if e <= 0 or n <= 0 or (n % 16) != 0 or w3 <= 0 or (w3 % 3) != 0:
        raise ValueError(f"invalid HX6 weight shape {tuple(w_u32.shape)}")
    k = (w3 // 3) * 16
    if (k % 128) != 0:
        raise ValueError(f"HX6 K must be divisible by 128, got {k}")
    if (
        scale_f16.device != w_u32.device
        or scale_f16.dtype != torch.float16
        or tuple(scale_f16.shape) != (e, n, k // 128)
        or not scale_f16.is_contiguous()
    ):
        raise ValueError(
            f"scale_f16 must be contiguous float16 [{e}, {n}, {k // 128}] on {w_u32.device}"
        )

    n16 = n // 16
    num_kb = k // 128
    w_packed = _alloc((e, n16, num_kb, 4, 3, 32), torch.uint32, w_u32.device, allocate)
    s_packed = _alloc((e, n16, num_kb, 16), torch.float16, w_u32.device, allocate)

    fns = load_sm89_hexint_functions(w_u32.device)
    total_warps = e * n16 * num_kb * 4
    grid_x = _cdiv(total_warps, 4)
    with torch.cuda.device(w_u32.device):
        stream_ptr = int(torch.cuda.current_stream(w_u32.device).cuda_stream)
        _launch(
            fns["hx6_repack_sm89"],
            (grid_x, 1, 1),
            (128, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(w_u32.data_ptr()),
                ctypes.c_uint64(scale_f16.data_ptr()),
                ctypes.c_uint64(w_packed.data_ptr()),
                ctypes.c_uint64(s_packed.data_ptr()),
                ctypes.c_int32(e),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
            ],
        )
    return w_packed, s_packed


def prepare_hx6_moe_weights(
    w13_u32: torch.Tensor,
    s13_f16: torch.Tensor,
    w2_u32: torch.Tensor,
    s2_f16: torch.Tensor,
    sign_gu: torch.Tensor,
    sign_dn: torch.Tensor,
    *,
    allocate: Callable[..., torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Repack row-major ``HX6`` MoE ``w13`` and ``w2`` into unified MMA-aligned SoA buffers."""
    e = int(w13_u32.shape[0])
    if e <= 0 or e > _MAX_MOE_EXPERTS:
        raise ValueError(
            f"HX6 MoE supports 1 <= num_experts <= {_MAX_MOE_EXPERTS}, got {e}"
        )
    two_i = int(w13_u32.shape[1])
    if (two_i % 2) != 0:
        raise ValueError(f"w13_u32 dim 1 must be even (2*I), got {two_i}")
    i_size = two_i // 2
    h_size = (int(w13_u32.shape[2]) // 3) * 16
    if int(w2_u32.shape[0]) != e or int(w2_u32.shape[1]) != h_size:
        raise ValueError(
            f"w2_u32 shape {tuple(w2_u32.shape)} incompatible with w13 E={e}, H={h_size}"
        )
    i_from_w2 = (int(w2_u32.shape[2]) // 3) * 16
    if i_from_w2 != i_size:
        raise ValueError(
            f"w2_u32 I={i_from_w2} does not match w13 I={i_size}"
        )
    if (
        sign_gu.device != w13_u32.device
        or sign_gu.dtype != torch.uint32
        or tuple(sign_gu.shape) != (h_size // 32,)
        or not sign_gu.is_contiguous()
    ):
        raise ValueError(f"sign_gu must be contiguous uint32 [{h_size // 32}]")
    if (
        sign_dn.device != w13_u32.device
        or sign_dn.dtype != torch.uint32
        or tuple(sign_dn.shape) != (i_size // 32,)
        or not sign_dn.is_contiguous()
    ):
        raise ValueError(f"sign_dn must be contiguous uint32 [{i_size // 32}]")

    w13_packed, s13_packed = _repack_hx6_3d(w13_u32, s13_f16, allocate=allocate)
    w2_packed, s2_packed = _repack_hx6_3d(w2_u32, s2_f16, allocate=allocate)
    return w13_packed, s13_packed, w2_packed, s2_packed, sign_gu, sign_dn


# ---------------------------------------------------------------------------
# Dense HX8 Heuristic Policies, Workspace Sizing & Dispatch
# ---------------------------------------------------------------------------


def _hx8_w8a16_max_m(sm_count: int = _DEFAULT_SM_COUNT_SM89) -> int:
    # On GB10 (48 SMs, 273 GB/s), the 16-row Swap-AB W8A16 TC-GEMV beats W8A8 m32n64
    # across all Qwen4 TP1 shapes for 9 <= M <= 16 while preserving exact W8A16 fidelity.
    return 16 if sm_count <= 64 else _DEFAULT_HX8_W8A16_MAX_M


def _hx8_use_fused_m1(
    k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> bool:
    if os.environ.get("B12X_HX8_DISABLE_M1_FUSED") == "1":
        return False
    if sm_count <= 64:
        # On GB10, cooperative SMEM RHT-128 hx8_decode_tc_m8_fused beats m1_fused even at M=1.
        return False
    num_kb = k // 128
    # For small K (e.g., shared_expert.down_proj 2048x256, num_kb=2), single-launch
    # zero-sync M=1 fused saves the 3.1 us prep launch; for large K, 1x prep + TC GEMV wins.
    return num_kb <= 4


def _hx8_use_fused_m8(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> bool:
    if m > 8 or os.environ.get("B12X_HX8_DISABLE_M8_FUSED") == "1":
        return False
    num_kb = k // 128
    if sm_count <= 64:
        # On GB10 (48 SMs, 273 GB/s), the generalized arbitrary-K single-launch fused RHT-128
        # kernel eliminates standalone hx_prep_rht128_f16 launch overhead for small K (<= 512),
        # wide N (>= 8192 for M<=8), medium-wide N (>= 2048 for M<=4), and N>=1024 at M==1.
        return (
            num_kb <= 4
            or n >= 8192
            or (n >= 2048 and m <= 4)
            or (n >= 1024 and m == 1)
        )
    # Single-launch 16-row/CTA cooperative SMEM RHT-128 + Swap-AB FP16 TC-GEMV for small K <= 512
    # (eliminates prep launch + 2-wave stragglers on shared_expert.down_proj 2048x256!).
    return num_kb <= 4


def _hx8_decode_split_k(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    n16 = n // 16
    num_kb = k // 128
    if num_kb <= 2 or n16 >= 32:
        return 1
    target = _cdiv(2 * sm_count, max(1, n16))
    sk = 1
    while sk * 2 <= min(16, num_kb) and sk < target:
        sk *= 2
    return sk


def _hx8_bf16_n32_split_k(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    num_kt = k // 64
    if num_kt <= 2:
        return 1
    tiles = _cdiv(m, 32) * _cdiv(n, 32)
    if tiles >= 2 * sm_count:
        return 1
    target = _cdiv(2 * sm_count, max(1, tiles))
    sk = 1
    while sk * 2 <= min(16, num_kt) and sk < target:
        sk *= 2
    return sk


def _hx8_prefill_bm128_enabled() -> bool:
    """Toggle for Wave 4 P1 BM=128 dense HX8 prefill on AD102 (default off: BM=64 beats BM=128 by 11-19%)."""
    raw = os.environ.get("B12X_HX8_PREFILL_BM128", "").strip().lower()
    if not raw:
        return False
    return raw not in ("0", "false", "off", "no")


def hx8_swiglu_fusion_enabled() -> bool:
    """Toggle for Wave 4 P1b fused SwiGLU+RHT-128+INT8 -> HX8 down transition (default on: 1.95-2.00x faster)."""
    raw = os.environ.get("B12X_HX8_SWIGLU_FUSION", "").strip().lower()
    if not raw:
        return True
    return raw not in ("0", "false", "off", "no")


def hx8_epilogue_fusion_enabled() -> bool:
    """Toggle for SM121/SM89 fused GatedRMSNorm+RHT-128+INT8 & QSA-gate+RHT-128+INT8 -> HX8 (default on)."""
    raw = os.environ.get("B12X_HX8_EPILOGUE_FUSION", "").strip().lower()
    if not raw:
        return True
    return raw not in ("0", "false", "off", "no")


def _hx8_prefill_kernel_spec(
    m: int,
    n: int,
    *,
    k: int = 2048,
    sm_count: int = _DEFAULT_SM_COUNT_SM89,
    allow_bm128: bool | None = None,
) -> tuple[str, int, int, int]:
    """Return ``(kernel_name, bm, bn, threads)`` for Regime 4 W8A8 HX8 prefill.

    On GB10 (``sm_count <= 64``, 48 SMs), silicon microbenchmarks prove:
      - Hoisted-scale 3-stage ``hx8_gemm_w8a8_m64n128_sm89`` (256 threads, 2 CTAs/SM,
        118 regs, 105.6 TF) beats 2-stage ``m128n128`` (87.0 TF) on wide-N prefill
        (``N >= 2048, M > 256, K > 512``).
      - 2-stage ``hx8_gemm_w8a8_m128n64_sm89`` (256 threads, 2 CTAs/SM) wins on
        narrow-N shapes (``N < 2048, M >= 256``) unless ``B12X_HX8_PREFILL_BM128=0``.

    On SM89 (``sm_count > 64``), ``B12X_HX8_PREFILL_BM128`` defaults to off (BM=64 wins
    on AD102); setting ``B12X_HX8_PREFILL_BM128=1`` selects ``m128n128`` / ``m128n64``.
    """
    m_int, n_int, k_int = int(m), int(n), int(k)
    sm = max(1, int(sm_count))
    if sm <= 64:
        raw_bm128 = os.environ.get("B12X_HX8_PREFILL_BM128", "").strip().lower()
        use_gb10_m128n64 = (
            (raw_bm128 not in ("0", "false", "off", "no"))
            if allow_bm128 is None
            else bool(allow_bm128)
        )
        grid_m = _cdiv(m_int, 64)
        grid_n128 = _cdiv(n_int, 128)
        if use_gb10_m128n64 and m_int >= 256 and n_int < 2048 and (_cdiv(m_int, 128) * _cdiv(n_int, 64) >= sm):
            return "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
        if n_int < 2048 or k_int <= 512 or m_int <= 256 or (grid_m * grid_n128 < 2 * sm):
            return "hx8_gemm_w8a8_m64n64_sm89", 64, 64, 128
        return "hx8_gemm_w8a8_m64n128_sm89", 64, 128, 256

    use_bm128 = _hx8_prefill_bm128_enabled() if allow_bm128 is None else bool(allow_bm128)

    if use_bm128 and m_int >= 256:
        grid_m128 = _cdiv(m_int, 128)
        grid_n128 = _cdiv(n_int, 128)
        grid_n64 = _cdiv(n_int, 64)
        if n_int >= 128 and (
            (grid_m128 * grid_n128 >= 2 * sm)
            or (n_int > 1024 and grid_m128 * grid_n128 >= sm)
        ):
            return "hx8_gemm_w8a8_m128n128_sm89", 128, 128, 512
        if grid_m128 * grid_n64 >= sm:
            return "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
        if n_int >= 128 and grid_m128 * grid_n128 >= max(1, sm // 2):
            return "hx8_gemm_w8a8_m128n128_sm89", 128, 128, 512
        if grid_m128 * grid_n64 >= max(1, sm // 2):
            return "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
    grid_m = _cdiv(m_int, 64)
    grid_n128 = _cdiv(n_int, 128)
    if n_int < 128 or (grid_m * grid_n128 < 2 * sm):
        return "hx8_gemm_w8a8_m64n64_sm89", 64, 64, 128
    return "hx8_gemm_w8a8_m64n128_sm89", 64, 128, 256


def _hx8_use_m32n64(
    m: int,
    k_or_n: int,
    n: int | None = None,
    sm_count: int = _DEFAULT_SM_COUNT_SM89,
) -> bool:
    if n is None:
        k_val, n_val = 2048, int(k_or_n)
    else:
        k_val, n_val = int(k_or_n), int(n)
    if sm_count <= 64:
        # On GB10 (48 SMs), m64n64 beats m32n64 at M=64 (1x vs 2x weight reads) and for
        # small-K or already-saturated tiles at M<=32; use m32n64 split-K only when under-occupied.
        if k_val <= 512:
            return False
        if m <= 32:
            return (_cdiv(m, 32) * _cdiv(n_val, 64)) < sm_count
        if m <= _DEFAULT_HX8_MID_MAX_M and (_cdiv(m, 64) * _cdiv(n_val, 64) < 16):
            return True
        return False
    if m <= 64:
        return True
    if m <= _DEFAULT_HX8_MID_MAX_M and (_cdiv(m, 64) * _cdiv(n_val, 64) <= 32):
        return True
    return False


def _hx8_mid_split_k(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    num_kb = k // 128
    if num_kb <= 2 or (sm_count <= 64 and num_kb <= 4):
        return 1
    tiles = _cdiv(m, 32) * _cdiv(n, 64)
    if tiles >= sm_count:
        return 1
    max_sk = 8
    if num_kb <= 16 and tiles > 16:
        max_sk = int(os.environ.get("B12X_HX8_M32N64_MAX_SK", "4"))
    target = _cdiv(2 * sm_count, max(1, tiles))
    sk = 1
    while sk * 2 <= min(max_sk, num_kb) and sk < target:
        sk *= 2
    return sk


def _hx8_decode_bytes(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    x_rot = _align_up(m * k * 2)
    x_s = _align_up(m * (k // 128) * 4)
    sk = _hx8_decode_split_k(m, k, n, sm_count)
    n16 = n // 16
    partials = _align_up(n16 * sk * m * 16 * 4) if sk > 1 else 0
    flags = _align_up(n16 * 4) if sk > 1 else 0
    return x_rot + x_s + partials + flags


def _hx8_bf16_n32_bytes(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    w_bf16 = _align_up(n * k * 2)
    sk = _hx8_bf16_n32_split_k(m, k, n, sm_count)
    if sk <= 1:
        return w_bf16
    tiles = _cdiv(m, 32) * _cdiv(n, 32)
    partials = _align_up(tiles * sk * 32 * 32 * 4)
    flags = _align_up(tiles * 4)
    return w_bf16 + partials + flags


def _hx8_mid_bytes(
    m: int, k: int, n: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    x_q = _align_up(m * k)
    x_s = _align_up(m * (k // 128) * 4)
    sk = _hx8_mid_split_k(m, k, n, sm_count)
    tiles = _cdiv(m, 32) * _cdiv(n, 64)
    partials = _align_up(tiles * sk * 32 * 64 * 4) if sk > 1 else 0
    flags = _align_up(tiles * 4) if sk > 1 else 0
    return x_q + x_s + partials + flags


def _hx8_prefill_bytes(m: int, k: int, n: int) -> int:
    x_q = _align_up(m * k)
    x_s = _align_up(m * (k // 128) * 4)
    return x_q + x_s


def hx8_linear_workspace_bytes(
    max_tokens: int,
    in_features: int,
    out_features: int,
    *,
    device: object = None,
) -> int:
    """Return monotonic caller-owned scratch bytes covering all ``1 <= M <= max_tokens``."""
    mt = max(1, int(max_tokens))
    k = int(in_features)
    n = int(out_features)
    if (k % 128) != 0 or (n % 16) != 0:
        raise ValueError(f"HX8 requires K % 128 == 0 and N % 16 == 0, got K={k}, N={n}")

    sm_count = _device_sm_count(device)
    w8a16_max_m = _hx8_w8a16_max_m(sm_count)
    # Monotonic max over all regimes reachable for 1 <= M <= max_tokens.
    m_dec = min(mt, w8a16_max_m)
    req = _hx8_decode_bytes(m_dec, k, n, sm_count)
    if mt > w8a16_max_m:
        if n <= 64:
            max_gm = min(2 * sm_count, _cdiv(mt, 32))
            for gm in range(1, max_gm + 1):
                cand_m = min(mt, gm * 32)
                if cand_m > w8a16_max_m:
                    req = max(req, _hx8_bf16_n32_bytes(cand_m, k, n, sm_count))
            req = max(req, _hx8_bf16_n32_bytes(mt, k, n, sm_count))
        else:
            max_mid_gm = _cdiv(min(mt, _DEFAULT_HX8_MID_MAX_M), 32)
            for gm in range(1, max_mid_gm + 1):
                cand_m = min(mt, gm * 32)
                if cand_m > w8a16_max_m and _hx8_use_m32n64(cand_m, k, n, sm_count):
                    req = max(req, _hx8_mid_bytes(cand_m, k, n, sm_count))
            req = max(req, _hx8_prefill_bytes(mt, k, n))
    return _align_up(max(req, _ALIGN))


def hx8_linear_out(
    source: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """Execute native SM89 ``HX8`` dense linear ``output = source @ W^T`` in-place."""
    if source.ndim < 2:
        raise ValueError(f"source must have ndim >= 2, got {tuple(source.shape)}")
    k = int(source.shape[-1])
    m = int(source.numel() // k) if k > 0 else 0
    if m == 0:
        return
    n = int(w_packed.shape[0]) * 16
    num_kb = int(w_packed.shape[1])
    if num_kb * 128 != k:
        raise ValueError(f"source K={k} does not match w_packed K={num_kb * 128}")
    if int(output.shape[-1]) != n or int(output.numel() // n) != m:
        raise ValueError(
            f"output shape {tuple(output.shape)} does not match ({m}, {n})"
        )
    if source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("hx8_linear_out requires bfloat16 source and output")
    if not source.is_contiguous() or not output.is_contiguous():
        raise ValueError("hx8_linear_out requires contiguous source and output")

    arena = (
        workspace
        if (workspace.dtype == torch.uint8 and workspace.ndim == 1)
        else workspace.view(torch.uint8).reshape(-1)
    )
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
                f"hx8_linear_out workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    fns = load_sm89_hexint_functions(source.device)
    sm_count = _device_sm_count(source.device)
    w8a16_max_m = _hx8_w8a16_max_m(sm_count)
    n16 = n // 16

    with torch.cuda.device(source.device):
        stream_ptr = int(torch.cuda.current_stream(source.device).cuda_stream)

        # Regime 1: Decode W8A16 Swap-AB FP16 Tensor-Core GEMV (M <= 8 on SM89, M <= 16 on GB10)
        if m <= w8a16_max_m:
            if m == 1 and _hx8_use_fused_m1(k, n, sm_count):
                _launch(
                    fns["hx8_decode_tc_m1_fused_sm89"],
                    (_cdiv(n16, 2), 1, 1),
                    (128, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(source.data_ptr()),
                        ctypes.c_uint64(sign_bits.data_ptr()),
                        ctypes.c_uint64(w_packed.data_ptr()),
                        ctypes.c_uint64(s_packed.data_ptr()),
                        ctypes.c_uint64(output.data_ptr()),
                        ctypes.c_int32(n),
                        ctypes.c_int32(k),
                    ],
                )
                return

            if _hx8_use_fused_m8(m, k, n, sm_count):
                _launch(
                    fns["hx8_decode_tc_m8_fused_sm89"],
                    (n16, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(source.data_ptr()),
                        ctypes.c_uint64(sign_bits.data_ptr()),
                        ctypes.c_uint64(w_packed.data_ptr()),
                        ctypes.c_uint64(s_packed.data_ptr()),
                        ctypes.c_uint64(output.data_ptr()),
                        ctypes.c_int32(m),
                        ctypes.c_int32(n),
                        ctypes.c_int32(k),
                    ],
                )
                return

            sk = _hx8_decode_split_k(m, k, n, sm_count)
            x_rot_ptr = take(m * k * 2)
            x_s_ptr = take(m * num_kb * 4)
            part_ptr = take(n16 * sk * m * 16 * 4) if sk > 1 else 0
            flags_ptr = take(n16 * 4) if sk > 1 else 0
            num_flags = n16 if sk > 1 else 0

            prep_blocks = _cdiv(m * num_kb, 2)
            _launch(
                fns["hx_prep_rht128_f16_sm89"],
                (prep_blocks, 1, 1),
                (64, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(sign_bits.data_ptr()),
                    ctypes.c_uint64(x_rot_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(num_flags),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                ],
            )
            dec_kernel = (
                "hx8_decode_tc_w8a16_sm89"
                if m <= 8
                else "hx8_decode_tc_w8a16_m16_sm89"
            )
            _launch(
                fns[dec_kernel],
                (n16, sk, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_rot_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(part_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(sk),
                ],
            )
            return

        # Regime 2: Narrow-N <= 64 Dual-Side Inverse-RHT + Native BF16 TC GEMM (exact W8A16!)
        # Un-rotates tiny W [N, K] ONCE (128x less FWHT work than rotating X [4096, K]!)
        if n <= 64:
            sk = _hx8_bf16_n32_split_k(m, k, n, sm_count)
            grid_m = _cdiv(m, 32)
            grid_n = _cdiv(n, 32)
            tiles = grid_m * grid_n
            w_bf16_ptr = take(n * k * 2)
            part_ptr = take(tiles * sk * 32 * 32 * 4) if sk > 1 else 0
            flags_ptr = take(tiles * 4) if sk > 1 else 0
            num_flags = tiles if sk > 1 else 0

            _launch(
                fns["hx8_unrht_bf16_sm89"],
                (n16, num_kb, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(sign_bits.data_ptr()),
                    ctypes.c_uint64(w_bf16_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(num_flags),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                ],
            )
            _launch(
                fns["hx8_gemm_bf16_n32_sm89"],
                (grid_m, grid_n, sk),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(w_bf16_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(part_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(sk),
                ],
            )
            return

        # Regime 3: Batched Decode / Low-CTA Mid-M W8A8 (BM=32, BN=64 + split_k)
        if _hx8_use_m32n64(m, k, n, sm_count):
            x_q_ptr = take(m * k)
            x_s_ptr = take(m * num_kb * 4)
            sk = _hx8_mid_split_k(m, k, n, sm_count)
            grid_n = _cdiv(n, 64)
            grid_m = _cdiv(m, 32)
            tiles = grid_m * grid_n
            part_ptr = take(tiles * sk * 32 * 64 * 4) if sk > 1 else 0
            flags_ptr = take(tiles * 4) if sk > 1 else 0
            num_flags = tiles if sk > 1 else 0

            prep_blocks = _cdiv(m * num_kb, 16)
            _launch(
                fns["hx_prep_rht128_int8_sm89"],
                (prep_blocks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(sign_bits.data_ptr()),
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(0),
                    ctypes.c_int32(0),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(num_flags),
                    ctypes.c_uint64(0),
                    ctypes.c_int64(0),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                ],
            )
            _launch(
                fns["hx8_gemm_w8a8_m32n64_sm89"],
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
                    ctypes.c_int32(sk),
                ],
            )
            return

        # Regime 4: Prefill W8A8 (BM=128 2-stage for M >= 256 when enabled, else BM=64 3-stage)
        x_q_ptr = take(m * k)
        x_s_ptr = take(m * num_kb * 4)
        prep_blocks = _cdiv(m * num_kb, 16)
        _launch(
            fns["hx_prep_rht128_int8_sm89"],
            (prep_blocks, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(source.data_ptr()),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q_ptr),
                ctypes.c_uint64(x_s_ptr),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_uint64(0),
                ctypes.c_int64(0),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
            ],
        )
        kname, bm_tile, bn_tile, threads = _hx8_prefill_kernel_spec(
            m, n, k=k, sm_count=sm_count
        )
        _launch(
            fns[kname],
            (_cdiv(n, bn_tile), _cdiv(m, bm_tile), 1),
            (threads, 1, 1),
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
            ],
        )


def hx8_prep_rht128_int8_out(
    source: torch.Tensor,
    sign_bits: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
) -> None:
    """Shared per-block RHT-128 + dynamic INT8 pre-quantization into caller-owned ``(x_q, x_s)``."""
    if source.ndim < 2 or source.dtype != torch.bfloat16 or not source.is_contiguous():
        raise ValueError("source must be contiguous BF16 [..., K]")
    k = int(source.shape[-1])
    if k <= 0 or (k % 128) != 0:
        raise ValueError(f"hx8_prep_rht128_int8_out requires K % 128 == 0, got K={k}")
    m = int(source.numel() // k)
    num_kb = k // 128
    if x_q.dtype != torch.int8 or not x_q.is_contiguous() or int(x_q.numel()) != m * k:
        raise ValueError(f"x_q must be contiguous int8 with {m * k} elements")
    if x_s.dtype != torch.float32 or not x_s.is_contiguous() or int(x_s.numel()) != m * num_kb:
        raise ValueError(f"x_s must be contiguous float32 with {m * num_kb} elements")
    if (
        sign_bits.dtype != torch.uint32
        or not sign_bits.is_contiguous()
        or tuple(sign_bits.shape) != (k // 32,)
    ):
        raise ValueError(f"sign_bits must be contiguous uint32 [{k // 32}]")
    if m == 0:
        return
    fns = load_sm89_hexint_functions(source.device)
    with torch.cuda.device(source.device):
        stream_ptr = int(torch.cuda.current_stream(source.device).cuda_stream)
        _launch(
            fns["hx_prep_rht128_int8_sm89"],
            (_cdiv(m * num_kb, 16), 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(source.data_ptr()),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_uint64(0),
                ctypes.c_int64(0),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
            ],
        )


def hx8_swiglu_rht128_int8_out(
    gate_up: torch.Tensor,
    sign_bits: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    *,
    round_silu: bool = True,
) -> None:
    """Fused ``SwiGLU(gate_up) -> RHT-128 -> INT8 + FP32 scale`` transition kernel."""
    if gate_up.ndim < 2 or gate_up.dtype != torch.bfloat16 or not gate_up.is_contiguous():
        raise ValueError("gate_up must be contiguous BF16 [..., 2*K]")
    two_k = int(gate_up.shape[-1])
    if two_k <= 0 or (two_k % 256) != 0:
        raise ValueError(f"hx8_swiglu_rht128_int8_out requires 2*K divisible by 256, got {two_k}")
    k = two_k // 2
    m = int(gate_up.numel() // two_k)
    num_kb = k // 128
    if x_q.dtype != torch.int8 or not x_q.is_contiguous() or int(x_q.numel()) != m * k:
        raise ValueError(f"x_q must be contiguous int8 with {m * k} elements")
    if x_s.dtype != torch.float32 or not x_s.is_contiguous() or int(x_s.numel()) != m * num_kb:
        raise ValueError(f"x_s must be contiguous float32 with {m * num_kb} elements")
    if (
        sign_bits.dtype != torch.uint32
        or not sign_bits.is_contiguous()
        or tuple(sign_bits.shape) != (k // 32,)
    ):
        raise ValueError(f"sign_bits must be contiguous uint32 [{k // 32}]")
    if m == 0:
        return
    fns = load_sm89_hexint_functions(gate_up.device)
    with torch.cuda.device(gate_up.device):
        stream_ptr = int(torch.cuda.current_stream(gate_up.device).cuda_stream)
        _launch(
            fns["hx8_swiglu_rht128_int8_sm89"],
            (_cdiv(m * num_kb, 16), 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(gate_up.data_ptr()),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
                ctypes.c_int32(1 if round_silu else 0),
            ],
        )


def hx8_linear_prequant_out(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """Execute W8A8 ``HX8`` GEMM directly from pre-quantized ``(x_q, x_s)`` without re-running RHT-128."""
    if x_q.ndim < 2 or x_q.dtype != torch.int8 or not x_q.is_contiguous():
        raise ValueError("x_q must be contiguous int8 [..., K]")
    k = int(x_q.shape[-1])
    m = int(x_q.numel() // k) if k > 0 else 0
    if m == 0:
        return
    n = int(w_packed.shape[0]) * 16
    num_kb = int(w_packed.shape[1])
    if num_kb * 128 != k:
        raise ValueError(f"x_q K={k} does not match w_packed K={num_kb * 128}")
    if x_s.dtype != torch.float32 or not x_s.is_contiguous() or int(x_s.numel()) != m * num_kb:
        raise ValueError(f"x_s must be contiguous float32 with {m * num_kb} elements")
    if int(output.shape[-1]) != n or int(output.numel() // n) != m:
        raise ValueError(f"output shape {tuple(output.shape)} does not match ({m}, {n})")
    if output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError("hx8_linear_prequant_out requires contiguous bfloat16 output")
    if n <= 64:
        raise ValueError(f"hx8_linear_prequant_out requires N > 64 (W8A8 regime), got N={n}")

    sm_count = _device_sm_count(x_q.device)
    fns = load_sm89_hexint_functions(x_q.device)
    with torch.cuda.device(x_q.device):
        stream_ptr = int(torch.cuda.current_stream(x_q.device).cuda_stream)
        if _hx8_use_m32n64(m, k, n, sm_count=sm_count):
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
                        f"hx8_linear_prequant_out workspace overflow: needed {off} bytes, got {arena_bytes}"
                    )
                return ptr

            sk = _hx8_mid_split_k(m, k, n, sm_count=sm_count)
            grid_n = _cdiv(n, 64)
            grid_m = _cdiv(m, 32)
            tiles = grid_m * grid_n
            part_ptr = take(tiles * sk * 32 * 64 * 4) if sk > 1 else 0
            flags_ptr = take(tiles * 4) if sk > 1 else 0
            if sk > 1:
                _launch(
                    fns["hx_zero_f32_sm89"],
                    (max(1, _cdiv(tiles, 256)), 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    [ctypes.c_uint64(flags_ptr), ctypes.c_int64(tiles)],
                )
            _launch(
                fns["hx8_gemm_w8a8_m32n64_sm89"],
                (grid_n, grid_m, sk),
                (128, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q.data_ptr()),
                    ctypes.c_uint64(x_s.data_ptr()),
                    ctypes.c_uint64(w_packed.data_ptr()),
                    ctypes.c_uint64(s_packed.data_ptr()),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(part_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n),
                    ctypes.c_int32(k),
                    ctypes.c_int32(sk),
                ],
            )
            return

        kname, bm_tile, bn_tile, threads = _hx8_prefill_kernel_spec(
            m, n, k=k, sm_count=sm_count
        )
        _launch(
            fns[kname],
            (_cdiv(n, bn_tile), _cdiv(m, bm_tile), 1),
            (threads, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(x_q.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(w_packed.data_ptr()),
                ctypes.c_uint64(s_packed.data_ptr()),
                ctypes.c_uint64(output.data_ptr()),
                ctypes.c_int32(m),
                ctypes.c_int32(n),
                ctypes.c_int32(k),
            ],
        )


def hx8_swiglu_down_out(
    gate_up: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    *,
    round_silu: bool = True,
) -> None:
    """Execute fused ``SwiGLU + RHT-128 + INT8 -> HX8 W8A8 down`` directly into ``output``."""
    if gate_up.ndim < 2 or gate_up.dtype != torch.bfloat16 or not gate_up.is_contiguous():
        raise ValueError("gate_up must be contiguous BF16 [..., 2*K]")
    two_k = int(gate_up.shape[-1])
    if two_k <= 0 or (two_k % 256) != 0:
        raise ValueError(f"hx8_swiglu_down_out requires 2*K divisible by 256, got {two_k}")
    k = two_k // 2
    m = int(gate_up.numel() // two_k)
    if m == 0:
        return
    n = int(w_packed.shape[0]) * 16
    num_kb = int(w_packed.shape[1])
    if num_kb * 128 != k:
        raise ValueError(f"gate_up K={k} does not match w_packed K={num_kb * 128}")
    if int(output.shape[-1]) != n or int(output.numel() // n) != m:
        raise ValueError(f"output shape {tuple(output.shape)} does not match ({m}, {n})")
    if output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError("hx8_swiglu_down_out requires contiguous bfloat16 output")
    if n <= 64:
        raise ValueError(f"hx8_swiglu_down_out requires N > 64 (W8A8 regime), got N={n}")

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
                f"hx8_swiglu_down_out workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    sm_count = _device_sm_count(gate_up.device)
    fns = load_sm89_hexint_functions(gate_up.device)
    x_q_ptr = take(m * k)
    x_s_ptr = take(m * num_kb * 4)
    prep_blocks = _cdiv(m * num_kb, 16)

    with torch.cuda.device(gate_up.device):
        stream_ptr = int(torch.cuda.current_stream(gate_up.device).cuda_stream)
        if _hx8_use_m32n64(m, k, n, sm_count=sm_count):
            sk = _hx8_mid_split_k(m, k, n, sm_count=sm_count)
            grid_n = _cdiv(n, 64)
            grid_m = _cdiv(m, 32)
            tiles = grid_m * grid_n
            part_ptr = take(tiles * sk * 32 * 64 * 4) if sk > 1 else 0
            flags_ptr = take(tiles * 4) if sk > 1 else 0
            num_flags = tiles if sk > 1 else 0
            _launch(
                fns["hx8_swiglu_rht128_int8_sm89"],
                (prep_blocks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(gate_up.data_ptr()),
                    ctypes.c_uint64(sign_bits.data_ptr()),
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(flags_ptr),
                    ctypes.c_int32(num_flags),
                    ctypes.c_int32(m),
                    ctypes.c_int32(k),
                    ctypes.c_int32(1 if round_silu else 0),
                ],
            )
            _launch(
                fns["hx8_gemm_w8a8_m32n64_sm89"],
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
                    ctypes.c_int32(sk),
                ],
            )
            return

        _launch(
            fns["hx8_swiglu_rht128_int8_sm89"],
            (prep_blocks, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(gate_up.data_ptr()),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q_ptr),
                ctypes.c_uint64(x_s_ptr),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
                ctypes.c_int32(1 if round_silu else 0),
            ],
        )
        kname, bm_tile, bn_tile, threads = _hx8_prefill_kernel_spec(
            m, n, k=k, sm_count=sm_count
        )
        _launch(
            fns[kname],
            (_cdiv(n, bn_tile), _cdiv(m, bm_tile), 1),
            (threads, 1, 1),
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
            ],
        )


def _launch_hx8_prequant_gemm(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    x_q_ptr: int,
    x_s_ptr: int,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    output: torch.Tensor,
    m: int,
    n: int,
    k: int,
    sm_count: int,
    use_m32n64: bool,
    sk: int,
    part_ptr: int,
    flags_ptr: int,
) -> None:
    if use_m32n64:
        _launch(
            fns["hx8_gemm_w8a8_m32n64_sm89"],
            (_cdiv(n, 64), _cdiv(m, 32), sk),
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
                ctypes.c_int32(sk),
            ],
        )
        return
    kname, bm_tile, bn_tile, threads = _hx8_prefill_kernel_spec(
        m, n, k=k, sm_count=sm_count
    )
    _launch(
        fns[kname],
        (_cdiv(n, bn_tile), _cdiv(m, bm_tile), 1),
        (threads, 1, 1),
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
        ],
    )


def hx8_gated_rmsnorm_rht128_int8_out(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    live: torch.Tensor | None,
    sign_bits: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    *,
    eps: float = 1e-6,
    round_normalized: bool = True,
    activation: str = "silu",
    norm_before_gate: bool = True,
) -> None:
    """Fused GDN ``GatedRMSNorm -> RHT-128 -> INT8 + FP32 scale`` (head_dim=128)."""
    if hidden.ndim != 3 or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous() or (hidden.data_ptr() % 16) != 0:
        raise ValueError("hidden must be 16-byte aligned contiguous BF16 [M, H, 128]")
    m, heads, dim = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
    if dim != 128:
        raise ValueError(f"hx8_gated_rmsnorm_rht128_int8_out requires head_dim=128, got {dim}")
    k = heads * 128
    if (
        gate.shape != hidden.shape
        or gate.dtype != torch.bfloat16
        or gate.stride()[1:] != (128, 1)
        or (int(gate.stride(0)) % 8) != 0
        or (gate.data_ptr() % 16) != 0
    ):
        raise ValueError("gate must be 16-byte aligned BF16 [M, H, 128] with 8-aligned row stride and contiguous heads")
    if weight.shape not in ((128,), (heads, 128)) or not weight.is_contiguous() or weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("weight must be contiguous BF16/FP32 [128] or [H, 128]")
    if activation not in ("silu", "sigmoid"):
        raise ValueError(f"unsupported activation: {activation!r}")
    if x_q.dtype != torch.int8 or not x_q.is_contiguous() or int(x_q.numel()) != m * k:
        raise ValueError(f"x_q must be contiguous int8 with {m * k} elements")
    if x_s.dtype != torch.float32 or not x_s.is_contiguous() or int(x_s.numel()) != m * heads:
        raise ValueError(f"x_s must be contiguous float32 with {m * heads} elements")
    if sign_bits.dtype != torch.uint32 or not sign_bits.is_contiguous() or tuple(sign_bits.shape) != (k // 32,):
        raise ValueError(f"sign_bits must be contiguous uint32 [{k // 32}]")
    if live is not None and (live.numel() != 1 or live.dtype not in (torch.int32, torch.int64)):
        raise ValueError("live must be a 1-element int32 or int64 tensor")
    if m == 0:
        return
    flags = (
        (1 if round_normalized else 0)
        | (2 if weight.dtype == torch.bfloat16 else 0)
        | (4 if activation == "silu" else 0)
        | (8 if norm_before_gate else 0)
        | (16 if weight.ndim == 2 else 0)
        | (32 if live is not None else 0)
        | (64 if (live is not None and live.dtype == torch.int64) else 0)
    )
    fns = load_sm89_hexint_functions(hidden.device)
    with torch.cuda.device(hidden.device):
        stream_ptr = int(torch.cuda.current_stream(hidden.device).cuda_stream)
        _launch(
            fns["hx8_gated_rmsnorm_rht128_int8_sm89"],
            (_cdiv(m * heads, 16), 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(hidden.data_ptr()),
                ctypes.c_uint64(gate.data_ptr()),
                ctypes.c_uint64(weight.data_ptr()),
                ctypes.c_uint64(0 if live is None else live.data_ptr()),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_int32(m),
                ctypes.c_int32(heads),
                ctypes.c_int64(int(gate.stride(0))),
                ctypes.c_float(float(eps)),
                ctypes.c_int32(flags),
            ],
        )


def hx8_gated_rmsnorm_down_out(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    live: torch.Tensor | None,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    *,
    eps: float = 1e-6,
    round_normalized: bool = True,
    activation: str = "silu",
    norm_before_gate: bool = True,
) -> None:
    """Execute fused ``GatedRMSNorm + RHT-128 + INT8 -> HX8 W8A8 out_proj`` directly into ``output``."""
    if hidden.ndim != 3 or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous() or (hidden.data_ptr() % 16) != 0:
        raise ValueError("hidden must be 16-byte aligned contiguous BF16 [M, H, 128]")
    m, heads, dim = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
    if dim != 128:
        raise ValueError(f"hx8_gated_rmsnorm_down_out requires head_dim=128, got {dim}")
    if m == 0:
        return
    k = heads * 128
    n = int(w_packed.shape[0]) * 16
    num_kb = int(w_packed.shape[1])
    if num_kb != heads:
        raise ValueError(f"hidden K={k} does not match w_packed K={num_kb * 128}")
    if (
        gate.shape != hidden.shape
        or gate.dtype != torch.bfloat16
        or gate.stride()[1:] != (128, 1)
        or (int(gate.stride(0)) % 8) != 0
        or (gate.data_ptr() % 16) != 0
    ):
        raise ValueError("gate must be 16-byte aligned BF16 [M, H, 128] with 8-aligned row stride and contiguous heads")
    if weight.shape not in ((128,), (heads, 128)) or not weight.is_contiguous() or weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("weight must be contiguous BF16/FP32 [128] or [H, 128]")
    if activation not in ("silu", "sigmoid"):
        raise ValueError(f"unsupported activation: {activation!r}")
    if int(output.shape[-1]) != n or int(output.numel() // n) != m or output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError(f"output must be contiguous BF16 ({m}, {n})")
    if n <= 64:
        raise ValueError(f"hx8_gated_rmsnorm_down_out requires N > 64 (W8A8 regime), got N={n}")
    if live is not None and (live.numel() != 1 or live.dtype not in (torch.int32, torch.int64)):
        raise ValueError("live must be a 1-element int32 or int64 tensor")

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
                f"hx8_gated_rmsnorm_down_out workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    sm_count = _device_sm_count(hidden.device)
    fns = load_sm89_hexint_functions(hidden.device)
    x_q_ptr = take(m * k)
    x_s_ptr = take(m * heads * 4)
    use_m32n64 = _hx8_use_m32n64(m, k, n, sm_count=sm_count)
    sk = _hx8_mid_split_k(m, k, n, sm_count=sm_count) if use_m32n64 else 1
    tiles = _cdiv(m, 32) * _cdiv(n, 64) if use_m32n64 else 0
    part_ptr = take(tiles * sk * 32 * 64 * 4) if (use_m32n64 and sk > 1) else 0
    flags_ptr = take(tiles * 4) if (use_m32n64 and sk > 1) else 0
    num_flags = tiles if (use_m32n64 and sk > 1) else 0

    flags = (
        (1 if round_normalized else 0)
        | (2 if weight.dtype == torch.bfloat16 else 0)
        | (4 if activation == "silu" else 0)
        | (8 if norm_before_gate else 0)
        | (16 if weight.ndim == 2 else 0)
        | (32 if live is not None else 0)
        | (64 if (live is not None and live.dtype == torch.int64) else 0)
    )
    with torch.cuda.device(hidden.device):
        stream_ptr = int(torch.cuda.current_stream(hidden.device).cuda_stream)
        _launch(
            fns["hx8_gated_rmsnorm_rht128_int8_sm89"],
            (_cdiv(m * heads, 16), 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(hidden.data_ptr()),
                ctypes.c_uint64(gate.data_ptr()),
                ctypes.c_uint64(weight.data_ptr()),
                ctypes.c_uint64(0 if live is None else live.data_ptr()),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q_ptr),
                ctypes.c_uint64(x_s_ptr),
                ctypes.c_uint64(flags_ptr),
                ctypes.c_int32(num_flags),
                ctypes.c_int32(m),
                ctypes.c_int32(heads),
                ctypes.c_int64(int(gate.stride(0))),
                ctypes.c_float(float(eps)),
                ctypes.c_int32(flags),
            ],
        )
        _launch_hx8_prequant_gemm(
            fns,
            stream_ptr,
            x_q_ptr=x_q_ptr,
            x_s_ptr=x_s_ptr,
            w_packed=w_packed,
            s_packed=s_packed,
            output=output,
            m=m,
            n=n,
            k=k,
            sm_count=sm_count,
            use_m32n64=use_m32n64,
            sk=sk,
            part_ptr=part_ptr,
            flags_ptr=flags_ptr,
        )


def hx8_qsa_gate_rht128_int8_out(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    sign_bits: torch.Tensor,
    x_q: torch.Tensor,
    x_s: torch.Tensor,
) -> None:
    """Fused QSA ``attended * sigmoid(gate)`` + inactive-row zeroing + RHT-128 + INT8."""
    if attended.ndim != 3 or attended.dtype != torch.bfloat16 or int(attended.shape[2]) != 256:
        raise ValueError("attended must be BF16 [M, q_heads, 256]")
    m, q_heads = int(attended.shape[0]), int(attended.shape[1])
    k = q_heads * 256
    num_kb = q_heads * 2
    if (
        attended.stride(2) != 1
        or (int(attended.stride(0)) % 8) != 0
        or (int(attended.stride(1)) % 8) != 0
        or (attended.data_ptr() % 16) != 0
        or projected_qkv.ndim != 2
        or projected_qkv.dtype != torch.bfloat16
        or int(projected_qkv.shape[0]) != m
        or int(projected_qkv.shape[1]) < q_heads * 512
        or projected_qkv.stride(1) != 1
        or (int(projected_qkv.stride(0)) % 8) != 0
        or (projected_qkv.data_ptr() % 16) != 0
    ):
        raise ValueError("attended and projected_qkv must be 16-byte aligned BF16 with 8-aligned strides")
    if request_ids.ndim != 1 or int(request_ids.shape[0]) != m or not request_ids.is_contiguous() or request_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("request_ids must be contiguous int32/int64 [M]")
    if x_q.dtype != torch.int8 or not x_q.is_contiguous() or int(x_q.numel()) != m * k:
        raise ValueError(f"x_q must be contiguous int8 with {m * k} elements")
    if x_s.dtype != torch.float32 or not x_s.is_contiguous() or int(x_s.numel()) != m * num_kb:
        raise ValueError(f"x_s must be contiguous float32 with {m * num_kb} elements")
    if sign_bits.dtype != torch.uint32 or not sign_bits.is_contiguous() or tuple(sign_bits.shape) != (k // 32,):
        raise ValueError(f"sign_bits must be contiguous uint32 [{k // 32}]")
    if m == 0:
        return
    fns = load_sm89_hexint_functions(attended.device)
    with torch.cuda.device(attended.device):
        stream_ptr = int(torch.cuda.current_stream(attended.device).cuda_stream)
        _launch(
            fns["hx8_qsa_gate_rht128_int8_sm89"],
            (_cdiv(m * num_kb, 16), 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(attended.data_ptr()),
                ctypes.c_uint64(projected_qkv.data_ptr()),
                ctypes.c_uint64(request_ids.data_ptr()),
                ctypes.c_int32(1 if request_ids.dtype == torch.int64 else 0),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q.data_ptr()),
                ctypes.c_uint64(x_s.data_ptr()),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_int32(m),
                ctypes.c_int32(q_heads),
                ctypes.c_int64(int(attended.stride(0))),
                ctypes.c_int64(int(attended.stride(1))),
                ctypes.c_int64(int(projected_qkv.stride(0))),
            ],
        )


def hx8_qsa_gate_o_proj_out(
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    request_ids: torch.Tensor,
    w_packed: torch.Tensor,
    s_packed: torch.Tensor,
    sign_bits: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    """Execute fused QSA ``gate_mask + RHT-128 + INT8 -> HX8 W8A8 o_proj`` directly into ``output``."""
    if attended.ndim != 3 or attended.dtype != torch.bfloat16 or int(attended.shape[2]) != 256:
        raise ValueError("attended must be BF16 [M, q_heads, 256]")
    m, q_heads = int(attended.shape[0]), int(attended.shape[1])
    if m == 0:
        return
    k = q_heads * 256
    num_kb = q_heads * 2
    n = int(w_packed.shape[0]) * 16
    if int(w_packed.shape[1]) != num_kb:
        raise ValueError(f"attended K={k} does not match w_packed K={int(w_packed.shape[1]) * 128}")
    if (
        attended.stride(2) != 1
        or (int(attended.stride(0)) % 8) != 0
        or (int(attended.stride(1)) % 8) != 0
        or (attended.data_ptr() % 16) != 0
        or projected_qkv.ndim != 2
        or projected_qkv.dtype != torch.bfloat16
        or int(projected_qkv.shape[0]) != m
        or int(projected_qkv.shape[1]) < q_heads * 512
        or projected_qkv.stride(1) != 1
        or (int(projected_qkv.stride(0)) % 8) != 0
        or (projected_qkv.data_ptr() % 16) != 0
    ):
        raise ValueError("attended and projected_qkv must be 16-byte aligned BF16 with 8-aligned strides")
    if request_ids.ndim != 1 or int(request_ids.shape[0]) != m or not request_ids.is_contiguous() or request_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("request_ids must be contiguous int32/int64 [M]")
    if int(output.shape[-1]) != n or int(output.numel() // n) != m or output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError(f"output must be contiguous BF16 ({m}, {n})")
    if n <= 64:
        raise ValueError(f"hx8_qsa_gate_o_proj_out requires N > 64 (W8A8 regime), got N={n}")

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
                f"hx8_qsa_gate_o_proj_out workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    sm_count = _device_sm_count(attended.device)
    fns = load_sm89_hexint_functions(attended.device)
    x_q_ptr = take(m * k)
    x_s_ptr = take(m * num_kb * 4)
    use_m32n64 = _hx8_use_m32n64(m, k, n, sm_count=sm_count)
    sk = _hx8_mid_split_k(m, k, n, sm_count=sm_count) if use_m32n64 else 1
    tiles = _cdiv(m, 32) * _cdiv(n, 64) if use_m32n64 else 0
    part_ptr = take(tiles * sk * 32 * 64 * 4) if (use_m32n64 and sk > 1) else 0
    flags_ptr = take(tiles * 4) if (use_m32n64 and sk > 1) else 0
    num_flags = tiles if (use_m32n64 and sk > 1) else 0

    with torch.cuda.device(attended.device):
        stream_ptr = int(torch.cuda.current_stream(attended.device).cuda_stream)
        _launch(
            fns["hx8_qsa_gate_rht128_int8_sm89"],
            (_cdiv(m * num_kb, 16), 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(attended.data_ptr()),
                ctypes.c_uint64(projected_qkv.data_ptr()),
                ctypes.c_uint64(request_ids.data_ptr()),
                ctypes.c_int32(1 if request_ids.dtype == torch.int64 else 0),
                ctypes.c_uint64(sign_bits.data_ptr()),
                ctypes.c_uint64(x_q_ptr),
                ctypes.c_uint64(x_s_ptr),
                ctypes.c_uint64(flags_ptr),
                ctypes.c_int32(num_flags),
                ctypes.c_int32(m),
                ctypes.c_int32(q_heads),
                ctypes.c_int64(int(attended.stride(0))),
                ctypes.c_int64(int(attended.stride(1))),
                ctypes.c_int64(int(projected_qkv.stride(0))),
            ],
        )
        _launch_hx8_prequant_gemm(
            fns,
            stream_ptr,
            x_q_ptr=x_q_ptr,
            x_s_ptr=x_s_ptr,
            w_packed=w_packed,
            s_packed=s_packed,
            output=output,
            m=m,
            n=n,
            k=k,
            sm_count=sm_count,
            use_m32n64=use_m32n64,
            sk=sk,
            part_ptr=part_ptr,
            flags_ptr=flags_ptr,
        )


# ---------------------------------------------------------------------------
# HX6 MoE Heuristic Policies, Workspace Sizing & Dispatch
# ---------------------------------------------------------------------------


def _hx6_max_groups(num_tokens: int, top_k: int, num_experts: int, group_m: int) -> int:
    routes = max(1, int(num_tokens) * int(top_k))
    k_nonempty = min(int(num_experts), routes)
    return max(1, k_nonempty + (routes - k_nonempty) // int(group_m))


def _hx6_decode_fc1_ksplit(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    sm_count: int = _DEFAULT_SM_COUNT_SM89,
) -> int:
    num_kb = int(hidden_size) // 128
    blocks_i128 = int(intermediate_size) // 128
    e_int = int(num_experts)
    t_int = int(num_tokens)
    tk_int = int(top_k)
    if tk_int < e_int and t_int > 1:
        est_groups = max(1, int(e_int * (1.0 - ((e_int - tk_int) / e_int) ** t_int)))
    else:
        est_groups = min(e_int, max(1, t_int * tk_int))
    base_ctas = est_groups * blocks_i128
    if sm_count <= 64:
        # On GB10 (48 SMs, 273 GB/s), 32 CTAs already saturate LPDDR5X bandwidth;
        # avoid atomic split-K overhead unless base_ctas is well below 2/3 of SM count.
        if base_ctas >= max(1, (sm_count * 2) // 3):
            return 1
        if base_ctas <= max(8, sm_count // 4) and num_kb >= 4:
            return 4
        if num_kb >= 2:
            return 2
        return 1
    if base_ctas >= sm_count:
        return 1
    if base_ctas <= max(16, (sm_count * 32) // 114) and num_kb >= 8:
        return 8
    if base_ctas <= max(32, (sm_count * 72) // 114) and num_kb >= 4:
        return 4
    if num_kb >= 2:
        return 2
    return 1


def _hx6_decode_fc2_config(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    sm_count: int = _DEFAULT_SM_COUNT_SM89,
) -> tuple[int, bool]:
    # Returns (bn, fused_reduce)
    est_groups = min(int(num_experts), max(1, int(num_tokens) * int(top_k)))
    if sm_count <= 64:
        # On GB10 (48 SMs), bn=128 saturates the GPU even at T=1 (8*16=128 CTAs),
        # halving mid_rot reads vs bn=64. Separate topk_reduce beats .gpu-fence fused
        # reduce at T<=4 (L2-hot fc2_part) and T>=32 (parallel T*16 CTAs vs 16 CTAs).
        if est_groups * (hidden_size // 128) >= sm_count:
            return 128, (8 <= int(num_tokens) <= 16)
        return 64, True
    bn = 128 if (est_groups * (hidden_size // 128) >= 4 * sm_count) else 64
    fused_reduce = int(num_tokens) <= 32
    if not fused_reduce:
        bn = 128
    return bn, fused_reduce


def _hx6_decode_workspace_for_t(
    t: int, h: int, i: int, e: int, top_k: int, sm_count: int = _DEFAULT_SM_COUNT_SM89
) -> int:
    routes = t * top_k
    max_g = _hx6_max_groups(t, top_k, e, 8)
    ks = _hx6_decode_fc1_ksplit(t, h, i, e, top_k, sm_count)
    bn, _ = _hx6_decode_fc2_config(t, h, e, top_k, sm_count)

    total = 0
    total += _align_up(t * h * 2)                          # x_rot_bf16
    total += _align_up(t * (h // 128) * 4)                 # x_bias
    total += _align_up(max_g * 16)                         # group_meta
    total += _align_up(routes * 4)                         # sorted_slots
    total += _align_up(routes * 4)                         # valid_slot
    total += _align_up(16)                                 # active_out
    total += _align_up(routes * i * 2)                     # mid_rot_bf16
    total += _align_up(routes * (i // 128) * 4)            # mid_bias
    total += _align_up(routes * h * 4)                     # fc2_part
    if ks > 1:
        num_pairs = max_g * (i // 128)
        total += _align_up(num_pairs * ks * 2048 * 4)      # fc1_split_scratch
        total += _align_up(num_pairs * 4)                  # fc1_split_flags
    total += _align_up((h // bn) * 4)                      # aux_flags
    return total


def _hx6_verify_w6a8_workspace_for_t(
    t: int, h: int, i: int, e: int, top_k: int
) -> int:
    routes = t * top_k
    max_g = _hx6_max_groups(t, top_k, e, 16)
    use_multi_route = routes > 1024
    total = 0
    total += _align_up(t * h)                              # x_q8
    total += _align_up(t * (h // 128) * 4)                 # x_s
    total += _align_up(max_g * 16)                         # group_meta
    total += _align_up(routes * 4)                         # sorted_slots
    total += _align_up((max(routes, 32 * e) if use_multi_route else routes) * 4)  # valid_slot / cta_hist
    total += _align_up(16)                                 # active_out
    total += _align_up(routes * i)                         # mid_q8 (fused SwiGLU+RHT-128+INT8)
    total += _align_up(routes * (i // 128) * 4)            # mid_s
    total += _align_up(t * h * 4)                          # accum_f32
    return total


def _hx6_prefill_workspace_for_t(
    t: int, h: int, i: int, e: int, top_k: int
) -> int:
    routes = t * top_k
    max_g = _hx6_max_groups(t, top_k, e, 64)
    total = 0
    total += _align_up(t * h)                              # x_q8
    total += _align_up(t * (h // 128) * 4)                 # x_s
    total += _align_up(max_g * 16)                         # group_meta
    total += _align_up(routes * 4)                         # sorted_slots
    total += _align_up(max(routes, 32 * e) * 4)            # valid_slot / multi-CTA cta_hist
    total += _align_up(16)                                 # active_out
    total += _align_up(routes * i * 2)                     # mid_bf16
    total += _align_up(routes * i)                         # mid_q8
    total += _align_up(routes * (i // 128) * 4)            # mid_s
    total += _align_up(t * h * 4)                          # accum_f32
    total += _align_up((h // 64) * 4)                      # aux_flags (covers both BM=64 & BM=128)
    return total


def hx6_moe_workspace_bytes(
    max_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    *,
    device: object = None,
) -> int:
    """Return monotonic caller-owned scratch bytes covering all ``1 <= T <= max_tokens``."""
    mt = max(1, int(max_tokens))
    h = int(hidden_size)
    i = int(intermediate_size)
    e = int(num_experts)
    tk = int(top_k)
    if (h % 128) != 0 or (i % 128) != 0:
        raise ValueError(
            f"HX6 MoE requires H % 128 == 0 and I % 128 == 0, got H={h}, I={i}"
        )
    if e <= 0 or e > _MAX_MOE_EXPERTS:
        raise ValueError(
            f"HX6 MoE supports 1 <= num_experts <= {_MAX_MOE_EXPERTS}, got {e}"
        )

    sm_count = _device_sm_count(device)
    prefill_thresh = _moe_prefill_threshold(i)
    verify_min = _moe_w6a8_verify_min_m(i)
    verify_capable = (verify_min is not None) and ((i // 128) <= 4)

    t_dec = min(mt, prefill_thresh, verify_min - 1) if verify_capable else min(mt, prefill_thresh)
    req = 0
    if t_dec > 0:
        scan_hi = min(t_dec, 512)
        for cand in range(1, scan_hi + 1):
            req = max(req, _hx6_decode_workspace_for_t(cand, h, i, e, tk, sm_count))
        if t_dec > scan_hi:
            req = max(req, _hx6_decode_workspace_for_t(t_dec, h, i, e, tk, sm_count))
    if verify_capable:
        t_ver_hi = min(mt, prefill_thresh)
        if t_ver_hi >= verify_min:
            req = max(req, _hx6_verify_w6a8_workspace_for_t(t_ver_hi, h, i, e, tk))
    if mt > prefill_thresh:
        req = max(req, _hx6_prefill_workspace_for_t(mt, h, i, e, tk))
    return _align_up(max(req, _ALIGN))


def hx6_moe_out(
    source: torch.Tensor,
    w13_packed: torch.Tensor,
    s13_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    s2_packed: torch.Tensor,
    sign_gu: torch.Tensor,
    sign_dn: torch.Tensor,
    router_ids: torch.Tensor,
    router_weights: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    num_valid_tokens: torch.Tensor | None = None,
) -> None:
    """Execute native SM89 ``HX6`` routed MoE (Decode W6A16 + Prefill W6A8) in-place."""
    if source.ndim != 2 or output.ndim != 2:
        raise ValueError(
            f"source and output must be 2D [T, H], got {tuple(source.shape)} / {tuple(output.shape)}"
        )
    t_tok, h = map(int, source.shape)
    if t_tok == 0:
        return
    e = int(w13_packed.shape[0])
    if e <= 0 or e > _MAX_MOE_EXPERTS:
        raise ValueError(
            f"HX6 MoE supports 1 <= num_experts <= {_MAX_MOE_EXPERTS}, got {e}"
        )
    i_size = (int(w13_packed.shape[1]) * 16) // 2
    top_k = int(router_ids.shape[1])
    if int(router_ids.shape[0]) != t_tok or tuple(router_weights.shape) != (t_tok, top_k):
        raise ValueError(
            f"router_ids/weights shape mismatch for T={t_tok}, top_k={top_k}"
        )
    if tuple(output.shape) != (t_tok, h):
        raise ValueError(f"output shape {tuple(output.shape)} != ({t_tok}, {h})")
    if source.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise ValueError("hx6_moe_out requires bfloat16 source and output")
    if router_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"router_ids must be int32 or int64, got {router_ids.dtype}")
    if router_weights.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"router_weights must be float32 or bfloat16, got {router_weights.dtype}"
        )
    if not (
        source.is_contiguous()
        and output.is_contiguous()
        and router_ids.is_contiguous()
        and router_weights.is_contiguous()
    ):
        raise ValueError("hx6_moe_out requires contiguous source, output, router_ids, router_weights")

    nvt_ptr = 0
    nvt_is_i64 = 0
    if num_valid_tokens is not None:
        if num_valid_tokens.device != source.device:
            raise ValueError("num_valid_tokens must be on the same CUDA device")
        if num_valid_tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"num_valid_tokens must be int32 or int64, got {num_valid_tokens.dtype}"
            )
        nvt_ptr = int(num_valid_tokens.data_ptr())
        nvt_is_i64 = 1 if num_valid_tokens.dtype == torch.int64 else 0

    ids_is_i64 = 1 if router_ids.dtype == torch.int64 else 0
    rw_is_bf16 = 1 if router_weights.dtype == torch.bfloat16 else 0

    arena = (
        workspace
        if (workspace.dtype == torch.uint8 and workspace.ndim == 1)
        else workspace.view(torch.uint8).reshape(-1)
    )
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
                f"hx6_moe_out workspace overflow: needed {off} bytes, got {arena_bytes}"
            )
        return ptr

    fns = load_sm89_hexint_functions(source.device)
    sm_count = _device_sm_count(source.device)
    routes = t_tok * top_k
    num_kb_h = h // 128
    num_kb_i = i_size // 128

    regime = _hx6_moe_regime(t_tok, i_size)

    with torch.cuda.device(source.device):
        stream_ptr = int(torch.cuda.current_stream(source.device).cuda_stream)

        if regime == "decode":
            # ---------------------- DECODE (W6A16) ----------------------
            group_m = 8
            max_g = _hx6_max_groups(t_tok, top_k, e, group_m)
            ks = _hx6_decode_fc1_ksplit(t_tok, h, i_size, e, top_k, sm_count)
            bn, fused_reduce = _hx6_decode_fc2_config(t_tok, h, e, top_k, sm_count)

            x_rot_ptr = take(t_tok * h * 2)
            x_bias_ptr = take(t_tok * num_kb_h * 4)
            meta_ptr = take(max_g * 16)
            sorted_ptr = take(routes * 4)
            valid_ptr = take(routes * 4)
            active_ptr = take(16)
            mid_rot_ptr = take(routes * i_size * 2)
            mid_bias_ptr = take(routes * num_kb_i * 4)
            fc2_part_ptr = take(routes * h * 4)

            if ks > 1:
                num_fc1_pairs = max_g * num_kb_i
                fc1_split_ptr = take(num_fc1_pairs * ks * 2048 * 4)
                fc1_flags_ptr = take(num_fc1_pairs * 4)
                num_fc1_flags = num_fc1_pairs
            else:
                fc1_split_ptr = 0
                fc1_flags_ptr = 0
                num_fc1_flags = 0

            num_aux_flags = h // bn
            aux_flags_ptr = take(num_aux_flags * 4)

            # 1+2. For T <= 8 (routes <= 128): single-launch fused RHT-128 + bitonic route grouping!
            if t_tok <= 8 and routes <= 128:
                fused_grid_x = 1 + _cdiv(t_tok * num_kb_h, 4)
                _launch(
                    fns["hx6_prep_and_route_small_sm89"],
                    (fused_grid_x, 1, 1),
                    (128, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(source.data_ptr()),
                        ctypes.c_uint64(sign_gu.data_ptr()),
                        ctypes.c_uint64(x_rot_ptr),
                        ctypes.c_uint64(x_bias_ptr),
                        ctypes.c_uint64(router_ids.data_ptr()),
                        ctypes.c_int32(ids_is_i64),
                        ctypes.c_uint64(nvt_ptr),
                        ctypes.c_int32(nvt_is_i64),
                        ctypes.c_uint64(meta_ptr),
                        ctypes.c_uint64(sorted_ptr),
                        ctypes.c_uint64(valid_ptr),
                        ctypes.c_uint64(active_ptr),
                        ctypes.c_uint64(fc1_flags_ptr),
                        ctypes.c_int32(num_fc1_flags),
                        ctypes.c_uint64(aux_flags_ptr),
                        ctypes.c_int32(num_aux_flags),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(h),
                        ctypes.c_int32(top_k),
                        ctypes.c_int32(e),
                        ctypes.c_int32(group_m),
                    ],
                )
            else:
                # 1. RHT-128(sign_gu) -> BF16 + -160*sum
                prep_blocks = _cdiv(t_tok * num_kb_h, 2)
                _launch(
                    fns["hx_prep_rht128_bf16_sm89"],
                    (prep_blocks, 1, 1),
                    (64, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(source.data_ptr()),
                        ctypes.c_uint64(sign_gu.data_ptr()),
                        ctypes.c_uint64(x_rot_ptr),
                        ctypes.c_uint64(x_bias_ptr),
                        ctypes.c_uint64(nvt_ptr),
                        ctypes.c_int32(nvt_is_i64),
                        ctypes.c_uint64(0),
                        ctypes.c_int32(0),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(h),
                    ],
                )

                # 2. Single-pass 512-thread route grouping + in-band flag zeroing
                _launch(
                    fns["hx6_route_group_sm89"],
                    (1, 1, 1),
                    (512, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(router_ids.data_ptr()),
                        ctypes.c_int32(ids_is_i64),
                        ctypes.c_uint64(nvt_ptr),
                        ctypes.c_int32(nvt_is_i64),
                        ctypes.c_uint64(meta_ptr),
                        ctypes.c_uint64(sorted_ptr),
                        ctypes.c_uint64(valid_ptr),
                        ctypes.c_uint64(active_ptr),
                        ctypes.c_uint64(fc1_flags_ptr),
                        ctypes.c_int32(num_fc1_flags),
                        ctypes.c_uint64(aux_flags_ptr),
                        ctypes.c_int32(num_aux_flags),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(top_k),
                        ctypes.c_int32(e),
                        ctypes.c_int32(group_m),
                    ],
                )

            # 3. Grouped FC1 W6A16 + fused SwiGLU + fused RHT-128(sign_dn) + mid_bias
            fc1_name = f"hx6_moe_decode_fc1_ks{ks}_sm89"
            _launch(
                fns[fc1_name],
                (num_kb_i, max_g, ks),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_rot_ptr),
                    ctypes.c_uint64(x_bias_ptr),
                    ctypes.c_uint64(w13_packed.data_ptr()),
                    ctypes.c_uint64(s13_packed.data_ptr()),
                    ctypes.c_uint64(sign_dn.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(mid_rot_ptr),
                    ctypes.c_uint64(mid_bias_ptr),
                    ctypes.c_uint64(fc1_split_ptr),
                    ctypes.c_uint64(fc1_flags_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )

            # 4. Grouped FC2 W6A16 (+ fused deterministic TopK reduce when T <= 32)
            if fused_reduce:
                fc2_name = (
                    "hx6_moe_decode_fc2_bn64_fr_sm89"
                    if bn == 64
                    else "hx6_moe_decode_fc2_bn128_fr_sm89"
                )
                fc2_threads = 128 if bn == 64 else 256
            else:
                fc2_name = "hx6_moe_decode_fc2_bn128_nf_sm89"
                fc2_threads = 256

            _launch(
                fns[fc2_name],
                (h // bn, max_g, 1),
                (fc2_threads, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(mid_rot_ptr),
                    ctypes.c_uint64(mid_bias_ptr),
                    ctypes.c_uint64(w2_packed.data_ptr()),
                    ctypes.c_uint64(s2_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(valid_ptr),
                    ctypes.c_uint64(router_weights.data_ptr()),
                    ctypes.c_int32(rw_is_bf16),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(fc2_part_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(aux_flags_ptr),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )

            if not fused_reduce:
                _launch(
                    fns["hx6_topk_reduce_sm89"],
                    (_cdiv(h // 2, 128), t_tok, 1),
                    (128, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(fc2_part_ptr),
                        ctypes.c_uint64(router_weights.data_ptr()),
                        ctypes.c_int32(rw_is_bf16),
                        ctypes.c_uint64(valid_ptr),
                        ctypes.c_uint64(output.data_ptr()),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(h),
                        ctypes.c_int32(top_k),
                    ],
                )
            return

        if regime == "verify_w6a8":
            # ---------------------- MID-BATCH VERIFY (W6A8 BM=16 m16n8k32) ----------------------
            group_m = 16
            max_g = _hx6_max_groups(t_tok, top_k, e, group_m)
            use_multi_route = routes > 1024
            fuse_zero_in_prep = t_tok < 1024

            x_q_ptr = take(t_tok * h)
            x_s_ptr = take(t_tok * num_kb_h * 4)
            meta_ptr = take(max_g * 16)
            sorted_ptr = take(routes * 4)
            route_scratch_ptr = take(
                (max(routes, 32 * e) if use_multi_route else routes) * 4
            )
            active_ptr = take(16)
            mid_q8_ptr = take(routes * i_size)
            mid_s_ptr = take(routes * num_kb_i * 4)
            accum_ptr = take(t_tok * h * 4)

            # 1. RHT-128(sign_gu) -> INT8 + FP32 scale (fuses accum_f32 zeroing!)
            total_f32 = t_tok * h
            prep1_blocks = _cdiv(t_tok * num_kb_h, 16)
            _launch(
                fns["hx_prep_rht128_int8_sm89"],
                (prep1_blocks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(source.data_ptr()),
                    ctypes.c_uint64(sign_gu.data_ptr()),
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(nvt_ptr),
                    ctypes.c_int32(nvt_is_i64),
                    ctypes.c_uint64(0),
                    ctypes.c_int32(0),
                    ctypes.c_uint64(accum_ptr if fuse_zero_in_prep else 0),
                    ctypes.c_int64(total_f32 if fuse_zero_in_prep else 0),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(h),
                ],
            )

            # 2. Route grouping with group_m=16 (32-CTA parallel when routes > 1024)
            if use_multi_route:
                _launch(
                    fns["hx6_route_hist_multi_sm89"],
                    (32, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(router_ids.data_ptr()),
                        ctypes.c_int32(ids_is_i64),
                        ctypes.c_uint64(nvt_ptr),
                        ctypes.c_int32(nvt_is_i64),
                        ctypes.c_uint64(route_scratch_ptr),
                        ctypes.c_uint64(0),
                        ctypes.c_int32(0),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(top_k),
                        ctypes.c_int32(e),
                    ],
                )
                _launch(
                    fns["hx6_route_scatter_multi_sm89"],
                    (32, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(router_ids.data_ptr()),
                        ctypes.c_int32(ids_is_i64),
                        ctypes.c_uint64(nvt_ptr),
                        ctypes.c_int32(nvt_is_i64),
                        ctypes.c_uint64(route_scratch_ptr),
                        ctypes.c_uint64(meta_ptr),
                        ctypes.c_uint64(sorted_ptr),
                        ctypes.c_uint64(active_ptr),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(top_k),
                        ctypes.c_int32(e),
                        ctypes.c_int32(group_m),
                    ],
                )
            else:
                _launch(
                    fns["hx6_route_group_sm89"],
                    (1, 1, 1),
                    (512, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(router_ids.data_ptr()),
                        ctypes.c_int32(ids_is_i64),
                        ctypes.c_uint64(nvt_ptr),
                        ctypes.c_int32(nvt_is_i64),
                        ctypes.c_uint64(meta_ptr),
                        ctypes.c_uint64(sorted_ptr),
                        ctypes.c_uint64(route_scratch_ptr),
                        ctypes.c_uint64(active_ptr),
                        ctypes.c_uint64(0),
                        ctypes.c_int32(0),
                        ctypes.c_uint64(0),
                        ctypes.c_int32(0),
                        ctypes.c_int32(t_tok),
                        ctypes.c_int32(top_k),
                        ctypes.c_int32(e),
                        ctypes.c_int32(group_m),
                    ],
                )

            if not fuse_zero_in_prep:
                zero_blocks = min(4096, _cdiv(total_f32 // 4, 256))
                _launch(
                    fns["hx_zero_f32_sm89"],
                    (max(1, zero_blocks), 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(accum_ptr),
                        ctypes.c_int64(total_f32),
                    ],
                )

            # 3. Grouped FC1 W6A8 (BM=16) + fused FP32 SwiGLU + RHT-128(sign_dn) + INT8 quant!
            _launch(
                fns["hx6_moe_verify_fc1_bm16_sm89"],
                (num_kb_i, max_g, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w13_packed.data_ptr()),
                    ctypes.c_uint64(s13_packed.data_ptr()),
                    ctypes.c_uint64(sign_dn.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(mid_q8_ptr),
                    ctypes.c_uint64(mid_s_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )

            # 4. Pinned-SMEM multi-N-tile FC2 W6A8 (BM=16) + coalesced FP32 atomicAdd
            sub_tiles = 4 if (h % 512) == 0 else (2 if (h % 256) == 0 else 1)
            _launch(
                fns["hx6_moe_verify_fc2_bm16_sm89"],
                (h // (128 * sub_tiles), max_g, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(mid_q8_ptr),
                    ctypes.c_uint64(mid_s_ptr),
                    ctypes.c_uint64(w2_packed.data_ptr()),
                    ctypes.c_uint64(s2_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(router_weights.data_ptr()),
                    ctypes.c_int32(rw_is_bf16),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                    ctypes.c_int32(sub_tiles),
                ],
            )

            # 5. Full-GPU FP32 -> BF16 cast (also writes exact zeros when active_groups == 0)
            conv_blocks = _cdiv(total_f32 // 4, 256)
            _launch(
                fns["hx6_accum_to_bf16_sm89"],
                (max(1, conv_blocks), 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_int64(total_f32),
                ],
            )
            return

        # ---------------------- PREFILL (W6A8 m16n8k32) ----------------------
        bm_override = os.environ.get("B12X_HX6_MOE_PREFILL_BM")
        if bm_override == "128":
            use_bm128 = True
        elif bm_override == "64":
            use_bm128 = False
        else:
            # BM=64 (2 CTAs/SM) wins through T=4096 on E=256 due to Poisson tail-group waste
            # at mean=128; switch to BM=128 only at very high routes/expert (>= 256).
            use_bm128 = (routes // max(1, e)) >= 256
        group_m = 128 if use_bm128 else 64
        max_g = _hx6_max_groups(t_tok, top_k, e, group_m)

        use_multi_route = routes > 1024
        n512_env = os.environ.get("B12X_HX6_MOE_FC2_N512")
        n512_i128_256_ok = (not use_bm128) and (i_size in (128, 256)) and ((h % 512) == 0)
        n512_i512_ok = (not use_bm128) and (i_size == 512) and ((h % 512) == 0)
        if n512_env == "0":
            use_fc2_n512_i128_256 = False
            use_fc2_n512_i512 = False
        elif n512_env == "1":
            use_fc2_n512_i128_256 = n512_i128_256_ok
            use_fc2_n512_i512 = n512_i512_ok
        else:
            n512_min_t = 64 if i_size == 128 else 1025
            use_fc2_n512_i128_256 = n512_i128_256_ok and (t_tok >= n512_min_t)
            use_fc2_n512_i512 = n512_i512_ok and (sm_count <= 64 or t_tok > 1024)
        use_fc2_n512 = use_fc2_n512_i128_256 or use_fc2_n512_i512
        fuse_zero_in_prep = t_tok < 1024

        x_q_ptr = take(t_tok * h)
        x_s_ptr = take(t_tok * num_kb_h * 4)
        meta_ptr = take(max_g * 16)
        sorted_ptr = take(routes * 4)
        route_scratch_ptr = take(max(routes, 32 * e) * 4)
        active_ptr = take(16)
        mid_bf16_ptr = take(routes * i_size * 2)
        mid_q8_ptr = take(routes * i_size)
        mid_s_ptr = take(routes * num_kb_i * 4)
        accum_ptr = take(t_tok * h * 4)
        num_aux_flags = 0 if use_fc2_n512 else (h // 128)
        aux_flags_ptr = take(max(1, num_aux_flags) * 4) if num_aux_flags > 0 else 0

        # 1. RHT-128(sign_gu) -> INT8 + FP32 scale (fuses accum_f32 zero for L2-resident T < 1024)
        total_f32 = t_tok * h
        prep1_blocks = _cdiv(t_tok * num_kb_h, 16)
        _launch(
            fns["hx_prep_rht128_int8_sm89"],
            (prep1_blocks, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(source.data_ptr()),
                ctypes.c_uint64(sign_gu.data_ptr()),
                ctypes.c_uint64(x_q_ptr),
                ctypes.c_uint64(x_s_ptr),
                ctypes.c_uint64(nvt_ptr),
                ctypes.c_int32(nvt_is_i64),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_uint64(accum_ptr if fuse_zero_in_prep else 0),
                ctypes.c_int64(total_f32 if fuse_zero_in_prep else 0),
                ctypes.c_int32(t_tok),
                ctypes.c_int32(h),
            ],
        )

        # 2. Route grouping (+ clear aux_flags in-band): 32-CTA parallel for routes > 1024!
        if use_multi_route:
            _launch(
                fns["hx6_route_hist_multi_sm89"],
                (32, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(router_ids.data_ptr()),
                    ctypes.c_int32(ids_is_i64),
                    ctypes.c_uint64(nvt_ptr),
                    ctypes.c_int32(nvt_is_i64),
                    ctypes.c_uint64(route_scratch_ptr),
                    ctypes.c_uint64(aux_flags_ptr),
                    ctypes.c_int32(num_aux_flags),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(top_k),
                    ctypes.c_int32(e),
                ],
            )
            _launch(
                fns["hx6_route_scatter_multi_sm89"],
                (32, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(router_ids.data_ptr()),
                    ctypes.c_int32(ids_is_i64),
                    ctypes.c_uint64(nvt_ptr),
                    ctypes.c_int32(nvt_is_i64),
                    ctypes.c_uint64(route_scratch_ptr),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(top_k),
                    ctypes.c_int32(e),
                    ctypes.c_int32(group_m),
                ],
            )
        else:
            _launch(
                fns["hx6_route_group_sm89"],
                (1, 1, 1),
                (512, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(router_ids.data_ptr()),
                    ctypes.c_int32(ids_is_i64),
                    ctypes.c_uint64(nvt_ptr),
                    ctypes.c_int32(nvt_is_i64),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(route_scratch_ptr),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(0),
                    ctypes.c_int32(0),
                    ctypes.c_uint64(aux_flags_ptr),
                    ctypes.c_int32(num_aux_flags),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(top_k),
                    ctypes.c_int32(e),
                    ctypes.c_int32(group_m),
                ],
            )

        if not fuse_zero_in_prep:
            # Dedicated sequential float4 zero avoids DRAM row-buffer thrashing at T >= 1024
            zero_blocks = min(4096, _cdiv(total_f32 // 4, 256))
            _launch(
                fns["hx_zero_f32_sm89"],
                (max(1, zero_blocks), 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_int64(total_f32),
                ],
            )

        # 3. Grouped FC1 W6A8 + register SwiGLU -> contiguous mid_bf16[slot, I]
        if use_bm128:
            _launch(
                fns["hx6_moe_prefill_fc1_bm128_sm89"],
                (i_size // 64, max_g, 1),
                (512, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w13_packed.data_ptr()),
                    ctypes.c_uint64(s13_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(mid_bf16_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )
        else:
            _launch(
                fns["hx6_moe_prefill_fc1_sm89"],
                (i_size // 64, max_g, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(x_q_ptr),
                    ctypes.c_uint64(x_s_ptr),
                    ctypes.c_uint64(w13_packed.data_ptr()),
                    ctypes.c_uint64(s13_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(mid_bf16_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )

        # 4. L2-hot RHT-128(sign_dn) -> INT8 + FP32 scale over active_out[1] compact slots
        prep2_blocks = _cdiv(routes * num_kb_i, 16)
        _launch(
            fns["hx_prep_rht128_int8_sm89"],
            (prep2_blocks, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(mid_bf16_ptr),
                ctypes.c_uint64(sign_dn.data_ptr()),
                ctypes.c_uint64(mid_q8_ptr),
                ctypes.c_uint64(mid_s_ptr),
                ctypes.c_uint64(active_ptr + 4),  # active_out[1] = total_valid_slots
                ctypes.c_int32(0),
                ctypes.c_uint64(0),
                ctypes.c_int32(0),
                ctypes.c_uint64(0),
                ctypes.c_int64(0),
                ctypes.c_int32(routes),
                ctypes.c_int32(i_size),
            ],
        )

        # 5. Grouped FC2 W6A8 + weighted FP32 atomicAdd (+ all-SM FP32->BF16 cast!)
        if use_fc2_n512_i128_256:
            _launch(
                fns["hx6_moe_prefill_fc2_n512_i128_nofinal_sm89" if i_size == 128 else "hx6_moe_prefill_fc2_n512_nofinal_sm89"],
                (h // 512, max_g, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(mid_q8_ptr),
                    ctypes.c_uint64(mid_s_ptr),
                    ctypes.c_uint64(w2_packed.data_ptr()),
                    ctypes.c_uint64(s2_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(router_weights.data_ptr()),
                    ctypes.c_int32(rw_is_bf16),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )
            conv_blocks = _cdiv(total_f32 // 4, 256)
            _launch(
                fns["hx6_accum_to_bf16_sm89"],
                (max(1, conv_blocks), 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_int64(total_f32),
                ],
            )
        elif use_fc2_n512_i512:
            # Pin 32 KiB mid_q8 in SMEM across 4x128=512 output cols (2 CTAs/SM <= 48 KiB SMEM);
            # flipped grid (max_g, h//512) keeps the 512-col accum_f32 slab L2-hot on GB10 24 MiB L2.
            sub_tiles = 4
            flip_grid = 1
            _launch(
                fns["hx6_moe_prefill_fc2_n512_i512_nofinal_sm89"],
                (max_g, h // (128 * sub_tiles), 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(mid_q8_ptr),
                    ctypes.c_uint64(mid_s_ptr),
                    ctypes.c_uint64(w2_packed.data_ptr()),
                    ctypes.c_uint64(s2_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(router_weights.data_ptr()),
                    ctypes.c_int32(rw_is_bf16),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                    ctypes.c_int32(sub_tiles),
                    ctypes.c_int32(flip_grid),
                ],
            )
            conv_blocks = _cdiv(total_f32 // 4, 256)
            _launch(
                fns["hx6_accum_to_bf16_sm89"],
                (max(1, conv_blocks), 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_int64(total_f32),
                ],
            )
        elif use_bm128:
            _launch(
                fns["hx6_moe_prefill_fc2_bm128_sm89"],
                (max_g, h // 128, 1),
                (512, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(mid_q8_ptr),
                    ctypes.c_uint64(mid_s_ptr),
                    ctypes.c_uint64(w2_packed.data_ptr()),
                    ctypes.c_uint64(s2_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(router_weights.data_ptr()),
                    ctypes.c_int32(rw_is_bf16),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(aux_flags_ptr),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                ],
            )
        else:
            flip_fc2 = 0
            fc2_grid = (max_g, h // 128, 1) if flip_fc2 else (h // 128, max_g, 1)
            _launch(
                fns["hx6_moe_prefill_fc2_sm89"],
                fc2_grid,
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(mid_q8_ptr),
                    ctypes.c_uint64(mid_s_ptr),
                    ctypes.c_uint64(w2_packed.data_ptr()),
                    ctypes.c_uint64(s2_packed.data_ptr()),
                    ctypes.c_uint64(meta_ptr),
                    ctypes.c_uint64(sorted_ptr),
                    ctypes.c_uint64(router_weights.data_ptr()),
                    ctypes.c_int32(rw_is_bf16),
                    ctypes.c_uint64(active_ptr),
                    ctypes.c_uint64(accum_ptr),
                    ctypes.c_uint64(output.data_ptr()),
                    ctypes.c_uint64(aux_flags_ptr),
                    ctypes.c_int32(t_tok),
                    ctypes.c_int32(h),
                    ctypes.c_int32(i_size),
                    ctypes.c_int32(top_k),
                    ctypes.c_int32(flip_fc2),
                ],
            )
