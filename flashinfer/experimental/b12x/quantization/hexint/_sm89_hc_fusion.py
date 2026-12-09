"""Native SM89 (Ada Lovelace) HyperConnection Fusion CUDA kernel launcher.

Compiles ``hexint_hc_fusion_sm89.cu`` into a cached ELF64 ``sm_89`` cubin via
``nvcc --cubin``, loads it per CUDA device with ``cuModuleLoadData`` (captured
automatically by heliopause during CUDA graph export for
``CUDA_DISABLE_JIT=1`` serving), and launches via ``cuLaunchKernel`` on the
active PyTorch CUDA stream.

Kernels:
  - ``hx_moe_mix_hc_writeback_norm_sm89``: Fuses MoE routed + gated shared
    branch sum (or post-AllReduce block output), 4-stream HC residual writeback,
    and next-boundary grouped RMSNorm (-40 launches/round).
  - ``hx_moe_topk_f32_mix_hc_writeback_norm_sm89``: Fuses FP32 top-K routed
    expert partial reduction + optional gated shared branch + HC residual
    writeback + next-boundary grouped RMSNorm.
  - ``hx_hc_down_act_regtc_m{8,16,32}_sm89``: Direct-register zero-SMEM-K-loop
    Swap-AB BF16 Tensor Core ``hc.down`` GEMM with fused ``ScaledSiLU(x / S)``
    and contiguous injection-logit split for M=1..64 across TP1 (lowrank=256),
    TP2 (lowrank=128), and TP4 (lowrank=64) (-80+ launches/round).
  - ``hx_hc_down_act_prefill_bf16_sm89`` & ``hx_hc_norm_down_act_prefill_bf16_sm89``:
    Wave 4 Upgrade P3 tiled BM=32 BF16 Tensor Core ``hc.down + ScaledSiLU``
    (+ optional fused ``grouped_rmsnorm`` input) for M > 64 prefill (strictly
    BF16 weights, ZERO ``HC_FP8``, single read of ``[M, 8192]`` across all
    ``N_active <= 264`` cols, self-clearing CUDA-graph-safe split-K barrier).
    Attribution: split-K fused Hyper-Connection prefill pipeline inspired by
    MiaAI-Lab / TensorFold (``flashnext_hcn.cuh``).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from typing import Optional

import cuda.bindings.driver as cu
import torch
import torch.nn.functional as F

from b12x._lib.compile_plan import planning
from b12x.attention.paged._sm89_paged_decode import (
    Sm89CubinProgram,
    target_sm89_capability,
)

_SOURCE = Path(__file__).with_name("hexint_hc_fusion_sm89.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}
_FALLBACK_FLAGS: dict[tuple[int, int], torch.Tensor] = {}

_DEFAULT_SM_COUNT_SM89 = 114  # RTX 4090 D (AD102)
_MAX_REGTC_TOKENS = 64
_MAX_PREFILL_TOKENS = 16384
_MAX_COMBINE_HIDDEN = 4096

_KERNELS = (
    "hx_moe_mix_hc_writeback_norm_sm89",
    "hx_moe_topk_f32_mix_hc_writeback_norm_sm89",
    "hx_hc_down_act_regtc_m8_sm89",
    "hx_hc_down_act_regtc_m16_sm89",
    "hx_hc_down_act_regtc_m32_sm89",
    "hx_hc_down_act_prefill_bf16_sm89",
    "hx_hc_norm_down_act_prefill_bf16_sm89",
)


def _cubin_arch_for_capability(capability: tuple[int, int]) -> str:
    major, minor = int(capability[0]), int(capability[1])
    if major >= 10:
        return f"sm_{major}{minor}a"
    return f"sm_{major}{minor}"


def hc_prefill_fusion_enabled() -> bool:
    """Toggle for Wave 4 Upgrade P3 large-M (M > 64) BF16 HC prefill fusion (default off on AD102: cuBLAS beats hc_down_act on pre-normalized blocks)."""
    raw = os.environ.get("FLARE_HC_PREFILL_FUSION", "").strip().lower()
    if not raw:
        return False
    return raw not in ("0", "false", "off", "no")


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _align_up(value: int, alignment: int = 256) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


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
    raise RuntimeError("nvcc not found; required to compile hexint_hc_fusion_sm89.cu")


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``hexint_hc_fusion_sm89.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


def compile_sm89_hc_fusion_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``hexint_hc_fusion_sm89.cu``."""
    capability = (int(capability[0]), int(capability[1]))
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 HC fusion CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run(
        [nvcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    arch = _cubin_arch_for_capability(capability)
    digest = hashlib.sha256(
        arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes
    ).hexdigest()[:24]

    cache_root = Path(
        os.environ.get(
            "B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"
        )
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"hexint_hc_fusion_{arch}_{digest}.cubin"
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


def prepare_sm89_hc_fusion_program(
    device: object = None,
    *,
    name: str = "hexint_hc_fusion_sm89",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe SM89/SM121 program carrier."""
    cap = target_sm89_capability(device)
    arch = _cubin_arch_for_capability(cap)
    if not planning():
        compile_sm89_hc_fusion_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_sm89_hc_fusion_functions(device: torch.device | int) -> dict[str, object]:
    """Load the SM89 HC fusion cubin into the device primary context via ``cuModuleLoadData``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_hc_fusion_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(hexint_hc_fusion_sm89)")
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
    _check_cu(res, "cuLaunchKernel(hexint_hc_fusion_sm89)")


# ---------------------------------------------------------------------------
# Eligibility, Split-K Sizing & Workspace Helpers
# ---------------------------------------------------------------------------


def _is_sm89_cuda_device(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
    if cap == (8, 9):
        return True
    if cap == (12, 1):
        raw = os.environ.get("FLARE_SM121_HC_FUSION", "").strip().lower()
        return raw in ("1", "true", "on", "yes")
    return False


def _sm_count_for(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
        return int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
    return _DEFAULT_SM_COUNT_SM89


def supports_sm89_combine_norm(
    tokens: int,
    hidden_size: int,
    device: torch.device,
    *,
    streams: int = 4,
) -> bool:
    """True when ``hx_moe_mix_hc_writeback_norm_sm89`` supports the geometry on SM89/SM121."""
    return (
        _is_sm89_cuda_device(device)
        and int(tokens) >= 1
        and int(streams) >= 1
        and 8 <= int(hidden_size) <= _MAX_COMBINE_HIDDEN
        and int(hidden_size) % 8 == 0
    )


def supports_sm89_hc_down_act(
    tokens: int,
    residual_width: int,
    lowrank: int,
    weight: torch.Tensor,
    device: torch.device,
    *,
    has_injection: bool = True,
    streams: int = 4,
    allow_prefill: bool | None = None,
) -> bool:
    """True when tiered SM89/SM121 fused ``hc.down + ScaledSiLU`` supports the mixer.

    - ``1 <= tokens <= 64``: direct-register ``hx_hc_down_act_regtc_m{8,16,32}_sm89``
    - ``65 <= tokens <= _MAX_PREFILL_TOKENS``: tiled BF16 Tensor-Core
      ``hx_hc_down_act_prefill_bf16_sm89`` (gated by ``FLARE_HC_PREFILL_FUSION``)
    """
    m = int(tokens)
    prefill_ok = hc_prefill_fusion_enabled() if allow_prefill is None else bool(allow_prefill)
    max_tokens = _MAX_PREFILL_TOKENS if prefill_ok else _MAX_REGTC_TOKENS
    n_active = int(lowrank) + (4 if has_injection else 0)
    return (
        _is_sm89_cuda_device(device)
        and 1 <= m <= max_tokens
        and int(streams) >= 1
        and int(residual_width) >= 32
        and int(residual_width) % 32 == 0
        and int(lowrank) >= 16
        and int(lowrank) % 16 == 0
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.is_contiguous()
        and int(weight.shape[1]) == int(residual_width)
        and int(weight.shape[0]) >= n_active
    )


def supports_sm89_hc_norm_down_act(
    tokens: int,
    residual_width: int,
    lowrank: int,
    weight: torch.Tensor,
    device: torch.device,
    *,
    has_injection: bool = True,
    streams: int = 4,
    allow_prefill: bool | None = None,
) -> bool:
    """True when fused ``grouped_rmsnorm + hc.down + ScaledSiLU`` prefill kernel is eligible."""
    m = int(tokens)
    k = int(residual_width)
    s = int(streams)
    prefill_ok = hc_prefill_fusion_enabled() if allow_prefill is None else bool(allow_prefill)
    return (
        prefill_ok
        and m > _MAX_REGTC_TOKENS
        and s >= 1
        and k % s == 0
        and (k // s) >= 32
        and (k // s) % 32 == 0
        and supports_sm89_hc_down_act(
            m,
            k,
            lowrank,
            weight,
            device,
            has_injection=has_injection,
            streams=s,
            allow_prefill=True,
        )
    )


def _prefill_bn_stride(lowrank: int, *, has_injection: bool = True) -> int:
    n_active = int(lowrank) + (4 if has_injection else 0)
    bn_cta_max = 264 if n_active <= 264 else 256
    return ((min(n_active, bn_cta_max) + 7) // 8) * 8


def hc_down_act_kernel_spec(
    m: int,
    k: int,
    lowrank: int,
    *,
    has_injection: bool = True,
    sm_count: int = _DEFAULT_SM_COUNT_SM89,
    split_k_override: int | None = None,
    fuse_norm: bool = False,
    streams: int = 4,
) -> tuple[str, int, int, int, int]:
    """Return ``(kernel_name, bm, n_tiles, m_tiles, split_k)`` for tiered ``hx_hc_down_act_sm89``."""
    m = int(m)
    k = int(k)
    lowrank = int(lowrank)
    streams = int(streams)
    if not 1 <= m <= _MAX_PREFILL_TOKENS:
        raise ValueError(f"hx_hc_down_act_sm89 supports M in [1, {_MAX_PREFILL_TOKENS}], got {m}")
    if k < 32 or k % 32 != 0:
        raise ValueError(f"hx_hc_down_act_sm89 requires K >= 32 divisible by 32, got {k}")
    if lowrank < 16 or lowrank % 16 != 0:
        raise ValueError(f"hx_hc_down_act_sm89 requires lowrank >= 16 divisible by 16, got {lowrank}")
    if streams < 1:
        raise ValueError(f"streams must be >= 1, got {streams}")

    n_active = lowrank + (4 if has_injection else 0)
    total_k32 = k // 32

    if m <= _MAX_REGTC_TOKENS and not fuse_norm:
        if m <= 8:
            kernel_name, bm = "hx_hc_down_act_regtc_m8_sm89", 8
        elif m <= 16:
            kernel_name, bm = "hx_hc_down_act_regtc_m16_sm89", 16
        else:
            kernel_name, bm = "hx_hc_down_act_regtc_m32_sm89", 32

        n_tiles = _cdiv(n_active, 16)
        m_tiles = _cdiv(m, bm)
        if split_k_override is not None:
            sk = int(split_k_override)
            if sk < 1 or sk > total_k32:
                raise ValueError(f"split_k must be in [1, {total_k32}], got {sk}")
        else:
            max_k_splits = max(1, total_k32 // 8)
            base_ctas = n_tiles * m_tiles
            sk = 1
            while sk * 2 <= max_k_splits and base_ctas * sk < int(sm_count) and sk < 32:
                sk *= 2
        return kernel_name, bm, n_tiles, m_tiles, sk

    # Large-M (M > 64) or fused grouped_rmsnorm tiled BF16 Tensor-Core prefill kernel
    if fuse_norm and (k % streams != 0 or (k // streams) % 32 != 0):
        raise ValueError(
            f"hx_hc_norm_down_act_prefill_bf16_sm89 requires K divisible by 32 * streams, got K={k}, streams={streams}"
        )
    kernel_name = (
        "hx_hc_norm_down_act_prefill_bf16_sm89"
        if fuse_norm
        else "hx_hc_down_act_prefill_bf16_sm89"
    )
    bm = 32
    n_tiles = 1 if n_active <= 264 else _cdiv(n_active, 256)
    m_tiles = _cdiv(m, bm)
    base_ctas = n_tiles * m_tiles

    if split_k_override is not None:
        sk = int(split_k_override)
        if fuse_norm:
            if sk < 1 or sk > streams or (streams % sk) != 0:
                raise ValueError(
                    f"fused norm split_k must divide streams={streams}, got {sk}"
                )
        elif sk < 1 or sk > total_k32:
            raise ValueError(f"split_k must be in [1, {total_k32}], got {sk}")
    elif fuse_norm:
        sk = 1
        while (
            sk * 2 <= streams
            and (streams % (sk * 2)) == 0
            and base_ctas * sk < int(sm_count)
        ):
            sk *= 2
    else:
        max_k_splits = min(16, max(1, total_k32 // 16))
        sk = 1
        while sk * 2 <= max_k_splits and base_ctas * sk < int(sm_count):
            sk *= 2
    return kernel_name, bm, n_tiles, m_tiles, sk


def hx_hc_down_act_workspace_bytes(
    m: int,
    k: int,
    lowrank: int,
    *,
    has_injection: bool = True,
    sm_count: int = _DEFAULT_SM_COUNT_SM89,
    split_k_override: int | None = None,
    fuse_norm: bool = False,
    streams: int = 4,
) -> int:
    """Return workspace byte size required for ``hx_hc_down_act_sm89`` FP32 split-K partials."""
    _, bm, n_tiles, m_tiles, sk = hc_down_act_kernel_spec(
        m,
        k,
        lowrank,
        has_injection=has_injection,
        sm_count=sm_count,
        split_k_override=split_k_override,
        fuse_norm=fuse_norm,
        streams=streams,
    )
    if sk <= 1:
        return 0
    if int(m) <= _MAX_REGTC_TOKENS and not fuse_norm:
        return _align_up(n_tiles * m_tiles * sk * bm * 16 * 4, 256)
    bn_stride = _prefill_bn_stride(lowrank, has_injection=has_injection)
    return _align_up(n_tiles * m_tiles * sk * bm * bn_stride * 4, 256)


def hx_hc_down_act_flags_count(
    m: int,
    lowrank: int,
    *,
    has_injection: bool = True,
    fuse_norm: bool = False,
) -> int:
    """Return number of zero-initialized ``int32`` arrival flags needed for ``hx_hc_down_act_sm89``."""
    m_int = int(m)
    n_active = int(lowrank) + (4 if has_injection else 0)
    if m_int <= _MAX_REGTC_TOKENS and not fuse_norm:
        bm = 8 if m_int <= 8 else (16 if m_int <= 16 else 32)
        return max(1, _cdiv(n_active, 16) * _cdiv(m_int, bm))
    n_tiles = 1 if n_active <= 264 else _cdiv(n_active, 256)
    return max(1, n_tiles * _cdiv(m_int, 32))


def _get_fallback_flags(device: torch.device, count: int) -> torch.Tensor:
    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
    key = (ordinal, int(count))
    buf = _FALLBACK_FLAGS.get(key)
    if buf is None:
        buf = torch.zeros((int(count),), dtype=torch.int32, device=device)
        _FALLBACK_FLAGS[key] = buf
    return buf


# ---------------------------------------------------------------------------
# Direct CUDA Kernel Launchers
# ---------------------------------------------------------------------------


def hx_moe_mix_hc_writeback_norm_sm89(
    state: torch.Tensor,
    routed: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: Optional[torch.Tensor],
    combined_out: torch.Tensor,
    norm_out: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    streams: int = 4,
    shared_projected: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
    evict_res: Optional[bool] = None,
) -> None:
    """Launch ``hx_moe_mix_hc_writeback_norm_sm89`` on the active CUDA stream."""
    if state.ndim != 2 or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError(f"state must be contiguous BF16 [M, S*H], got {tuple(state.shape)} {state.dtype}")
    m, width = int(state.shape[0]), int(state.shape[1])
    streams = int(streams)
    if streams <= 0 or width % streams != 0:
        raise ValueError(f"state width {width} must be divisible by streams={streams}")
    h = width // streams
    if h % 8 != 0 or not 8 <= h <= _MAX_COMBINE_HIDDEN:
        raise ValueError(f"hidden_size must be a multiple of 8 in [8, {_MAX_COMBINE_HIDDEN}], got {h}")
    if routed.shape != (m, h) or routed.dtype != torch.bfloat16 or not routed.is_contiguous():
        raise ValueError(f"routed must be contiguous BF16 [{m}, {h}], got {tuple(routed.shape)} {routed.dtype}")
    if (
        injection_logits.ndim != 2
        or tuple(injection_logits.shape) != (m, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(
            f"injection_logits must be row-contiguous BF16 [{m}, {streams}], "
            f"got {tuple(injection_logits.shape)} {injection_logits.dtype} stride={injection_logits.stride()}"
        )
    if combined_out.shape != state.shape or combined_out.dtype != torch.bfloat16 or not combined_out.is_contiguous():
        raise ValueError("combined_out must be contiguous BF16 matching state shape")
    if norm_out is not None:
        if norm_gain is None:
            raise ValueError("norm_gain is required when norm_out is provided")
        if norm_gain.shape != (width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
            raise ValueError(f"norm_gain must be contiguous FP32 [{width}], got {tuple(norm_gain.shape)} {norm_gain.dtype}")
        if norm_out.shape != state.shape or norm_out.dtype != torch.bfloat16 or not norm_out.is_contiguous():
            raise ValueError("norm_out must be contiguous BF16 matching state shape")
    if shared_projected is not None:
        if shared_projected.shape != (m, h) or shared_projected.dtype != torch.bfloat16 or not shared_projected.is_contiguous():
            raise ValueError(f"shared_projected must be contiguous BF16 [{m}, {h}]")
    shared_gate_stride = 1
    if shared_gate is not None:
        if shared_projected is None:
            raise ValueError("shared_gate requires shared_projected")
        if shared_gate.dtype != torch.bfloat16 or shared_gate.shape[0] != m:
            raise ValueError(f"shared_gate must be BF16 [{m}, 1] or [{m}]")
        if shared_gate.ndim == 2:
            if shared_gate.shape[1] != 1:
                raise ValueError("2D shared_gate must have shape [M, 1]")
            shared_gate_stride = int(shared_gate.stride(0))
        elif shared_gate.ndim == 1:
            shared_gate_stride = int(shared_gate.stride(0))
        else:
            raise ValueError("shared_gate must be 1D or 2D")

    if m == 0:
        return

    fns = load_sm89_hc_fusion_functions(state.device)
    stream_ptr = int(torch.cuda.current_stream(state.device).cuda_stream)
    threads = _cdiv(h // 8, 32) * 32
    evict_flag = (2048 < m <= 4096) if evict_res is None else bool(evict_res)

    _launch(
        fns["hx_moe_mix_hc_writeback_norm_sm89"],
        (m * streams, 1, 1),
        (threads, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(state.data_ptr()),
            ctypes.c_uint64(routed.data_ptr()),
            ctypes.c_uint64(0 if shared_projected is None else shared_projected.data_ptr()),
            ctypes.c_uint64(0 if shared_gate is None else shared_gate.data_ptr()),
            ctypes.c_uint64(injection_logits.data_ptr()),
            ctypes.c_uint64(0 if norm_gain is None else norm_gain.data_ptr()),
            ctypes.c_uint64(combined_out.data_ptr()),
            ctypes.c_uint64(0 if norm_out is None else norm_out.data_ptr()),
            ctypes.c_float(float(eps)),
            ctypes.c_int64(int(injection_logits.stride(0))),
            ctypes.c_int64(int(shared_gate_stride)),
            ctypes.c_int32(m),
            ctypes.c_int32(h),
            ctypes.c_int32(streams),
            ctypes.c_int32(1 if evict_flag else 0),
        ],
    )


def hx_moe_topk_f32_mix_hc_writeback_norm_sm89(
    state: torch.Tensor,
    expert_partials: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: Optional[torch.Tensor],
    combined_out: torch.Tensor,
    norm_out: Optional[torch.Tensor] = None,
    *,
    router_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    streams: int = 4,
    shared_projected: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
) -> None:
    """Launch ``hx_moe_topk_f32_mix_hc_writeback_norm_sm89`` on the active CUDA stream."""
    if state.ndim != 2 or state.dtype != torch.bfloat16 or not state.is_contiguous():
        raise ValueError("state must be contiguous BF16 [M, S*H]")
    m, width = int(state.shape[0]), int(state.shape[1])
    streams = int(streams)
    if streams <= 0 or width % streams != 0:
        raise ValueError(f"state width {width} must be divisible by streams={streams}")
    h = width // streams
    if h % 8 != 0 or not 8 <= h <= _MAX_COMBINE_HIDDEN:
        raise ValueError(f"hidden_size must be a multiple of 8 in [8, {_MAX_COMBINE_HIDDEN}], got {h}")
    if expert_partials.ndim != 3 or expert_partials.dtype != torch.float32 or not expert_partials.is_contiguous():
        raise ValueError("expert_partials must be contiguous FP32 [M, K_top, H]")
    if int(expert_partials.shape[0]) != m or int(expert_partials.shape[2]) != h or int(expert_partials.shape[1]) <= 0:
        raise ValueError(f"expert_partials must have shape [{m}, K_top>0, {h}], got {tuple(expert_partials.shape)}")
    k_top = int(expert_partials.shape[1])
    if router_weights is not None:
        if router_weights.shape != (m, k_top) or router_weights.dtype != torch.float32 or not router_weights.is_contiguous():
            raise ValueError(f"router_weights must be contiguous FP32 [{m}, {k_top}]")
    if (
        injection_logits.ndim != 2
        or tuple(injection_logits.shape) != (m, streams)
        or injection_logits.dtype != torch.bfloat16
        or injection_logits.stride(1) != 1
    ):
        raise ValueError(f"injection_logits must be row-contiguous BF16 [{m}, {streams}]")
    if combined_out.shape != state.shape or combined_out.dtype != torch.bfloat16 or not combined_out.is_contiguous():
        raise ValueError("combined_out must be contiguous BF16 matching state shape")
    if norm_out is not None:
        if norm_gain is None:
            raise ValueError("norm_gain is required when norm_out is provided")
        if norm_gain.shape != (width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
            raise ValueError(f"norm_gain must be contiguous FP32 [{width}]")
        if norm_out.shape != state.shape or norm_out.dtype != torch.bfloat16 or not norm_out.is_contiguous():
            raise ValueError("norm_out must be contiguous BF16 matching state shape")
    shared_gate_stride = 1
    if shared_projected is not None:
        if shared_projected.shape != (m, h) or shared_projected.dtype != torch.bfloat16 or not shared_projected.is_contiguous():
            raise ValueError(f"shared_projected must be contiguous BF16 [{m}, {h}]")
    if shared_gate is not None:
        if shared_projected is None:
            raise ValueError("shared_gate requires shared_projected")
        if shared_gate.dtype != torch.bfloat16 or shared_gate.shape[0] != m:
            raise ValueError(f"shared_gate must be BF16 [{m}, 1] or [{m}]")
        shared_gate_stride = int(shared_gate.stride(0))

    if m == 0:
        return

    fns = load_sm89_hc_fusion_functions(state.device)
    stream_ptr = int(torch.cuda.current_stream(state.device).cuda_stream)
    threads = _cdiv(h // 8, 32) * 32

    _launch(
        fns["hx_moe_topk_f32_mix_hc_writeback_norm_sm89"],
        (m * streams, 1, 1),
        (threads, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(state.data_ptr()),
            ctypes.c_uint64(expert_partials.data_ptr()),
            ctypes.c_uint64(0 if router_weights is None else router_weights.data_ptr()),
            ctypes.c_uint64(0 if shared_projected is None else shared_projected.data_ptr()),
            ctypes.c_uint64(0 if shared_gate is None else shared_gate.data_ptr()),
            ctypes.c_uint64(injection_logits.data_ptr()),
            ctypes.c_uint64(0 if norm_gain is None else norm_gain.data_ptr()),
            ctypes.c_uint64(combined_out.data_ptr()),
            ctypes.c_uint64(0 if norm_out is None else norm_out.data_ptr()),
            ctypes.c_float(float(eps)),
            ctypes.c_int64(int(injection_logits.stride(0))),
            ctypes.c_int64(int(shared_gate_stride)),
            ctypes.c_int32(m),
            ctypes.c_int32(k_top),
            ctypes.c_int32(h),
            ctypes.c_int32(streams),
        ],
    )


def hx_hc_down_act_sm89(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bottleneck_out: torch.Tensor,
    injection_out: Optional[torch.Tensor] = None,
    *,
    streams: int = 4,
    workspace: Optional[torch.Tensor] = None,
    flags: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
) -> None:
    """Launch direct-register zero-SMEM ``hx_hc_down_act_regtc_m{8,16,32}_sm89``."""
    if normalized.ndim != 2 or normalized.dtype != torch.bfloat16 or not normalized.is_contiguous():
        raise ValueError("normalized must be contiguous BF16 [M, K]")
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("weight must be contiguous BF16 [N_packed, K]")
    if bottleneck_out.ndim != 2 or bottleneck_out.dtype != torch.bfloat16 or not bottleneck_out.is_contiguous():
        raise ValueError("bottleneck_out must be contiguous BF16 [M, lowrank]")

    m, k = int(normalized.shape[0]), int(normalized.shape[1])
    lowrank = int(bottleneck_out.shape[1])
    has_injection = injection_out is not None
    n_active = lowrank + (4 if has_injection else 0)

    if int(bottleneck_out.shape[0]) != m:
        raise ValueError("bottleneck_out rows must match normalized rows")
    if int(weight.shape[1]) != k or int(weight.shape[0]) < n_active:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} incompatible with K={k}, N_active={n_active}"
        )
    if injection_out is not None:
        if injection_out.shape != (m, 4) or injection_out.dtype != torch.bfloat16 or not injection_out.is_contiguous():
            raise ValueError(f"injection_out must be contiguous BF16 [{m}, 4]")

    if m == 0:
        return

    sm_count = _sm_count_for(normalized.device)
    kernel_name, bm, n_tiles, m_tiles, sk = hc_down_act_kernel_spec(
        m,
        k,
        lowrank,
        has_injection=has_injection,
        sm_count=sm_count,
        split_k_override=split_k,
        fuse_norm=False,
        streams=streams,
    )
    is_prefill_kernel = kernel_name == "hx_hc_down_act_prefill_bf16_sm89"

    ws_ptr = 0
    flags_ptr = 0
    if sk > 1:
        bn_stride = _prefill_bn_stride(lowrank, has_injection=has_injection) if is_prefill_kernel else 16
        need_bytes = _align_up(n_tiles * m_tiles * sk * bm * bn_stride * 4, 256)
        need_flags = n_tiles * m_tiles
        if workspace is None:
            workspace = torch.empty((need_bytes,), dtype=torch.uint8, device=normalized.device)
        elif workspace.nbytes < need_bytes or not workspace.is_contiguous():
            raise ValueError(
                f"workspace requires at least {need_bytes} contiguous bytes, got {workspace.nbytes}"
            )
        if flags is None:
            flags = _get_fallback_flags(normalized.device, need_flags)
        elif flags.dtype != torch.int32 or flags.numel() < need_flags or not flags.is_contiguous():
            raise ValueError(
                f"flags requires contiguous int32 tensor with >= {need_flags} elements"
            )
        ws_ptr = workspace.data_ptr()
        flags_ptr = flags.data_ptr()

    fns = load_sm89_hc_fusion_functions(normalized.device)
    stream_ptr = int(torch.cuda.current_stream(normalized.device).cuda_stream)
    threads = 256 if is_prefill_kernel else 128

    _launch(
        fns[kernel_name],
        (n_tiles, m_tiles, sk),
        (threads, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(normalized.data_ptr()),
            ctypes.c_uint64(weight.data_ptr()),
            ctypes.c_uint64(bottleneck_out.data_ptr()),
            ctypes.c_uint64(0 if injection_out is None else injection_out.data_ptr()),
            ctypes.c_uint64(ws_ptr),
            ctypes.c_uint64(flags_ptr),
            ctypes.c_int32(m),
            ctypes.c_int32(k),
            ctypes.c_int32(lowrank),
            ctypes.c_int32(1 if has_injection else 0),
            ctypes.c_int32(int(streams)),
            ctypes.c_int32(sk),
        ],
    )


def hx_hc_norm_down_act_sm89(
    residual: torch.Tensor,
    norm_gain: torch.Tensor,
    weight: torch.Tensor,
    norm_out: Optional[torch.Tensor],
    bottleneck_out: torch.Tensor,
    injection_out: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    streams: int = 4,
    workspace: Optional[torch.Tensor] = None,
    flags: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
) -> None:
    """Launch fused ``grouped_rmsnorm + hc.down + ScaledSiLU`` prefill BF16 Tensor-Core kernel."""
    if residual.ndim != 2 or residual.dtype != torch.bfloat16 or not residual.is_contiguous():
        raise ValueError("residual must be contiguous BF16 [M, K]")
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("weight must be contiguous BF16 [N_packed, K]")
    if bottleneck_out.ndim != 2 or bottleneck_out.dtype != torch.bfloat16 or not bottleneck_out.is_contiguous():
        raise ValueError("bottleneck_out must be contiguous BF16 [M, lowrank]")

    m, k = int(residual.shape[0]), int(residual.shape[1])
    streams = int(streams)
    lowrank = int(bottleneck_out.shape[1])
    has_injection = injection_out is not None
    n_active = lowrank + (4 if has_injection else 0)

    if norm_gain.shape != (k,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(f"norm_gain must be contiguous FP32 [{k}]")
    if norm_out is not None:
        if norm_out.shape != (m, k) or norm_out.dtype != torch.bfloat16 or not norm_out.is_contiguous():
            raise ValueError(f"norm_out must be contiguous BF16 [{m}, {k}]")
    if int(bottleneck_out.shape[0]) != m:
        raise ValueError("bottleneck_out rows must match residual rows")
    if int(weight.shape[1]) != k or int(weight.shape[0]) < n_active:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} incompatible with K={k}, N_active={n_active}"
        )
    if injection_out is not None:
        if injection_out.shape != (m, 4) or injection_out.dtype != torch.bfloat16 or not injection_out.is_contiguous():
            raise ValueError(f"injection_out must be contiguous BF16 [{m}, 4]")

    if m == 0:
        return

    sm_count = _sm_count_for(residual.device)
    kernel_name, bm, n_tiles, m_tiles, sk = hc_down_act_kernel_spec(
        m,
        k,
        lowrank,
        has_injection=has_injection,
        sm_count=sm_count,
        split_k_override=split_k,
        fuse_norm=True,
        streams=streams,
    )

    ws_ptr = 0
    flags_ptr = 0
    if sk > 1:
        bn_stride = _prefill_bn_stride(lowrank, has_injection=has_injection)
        need_bytes = _align_up(n_tiles * m_tiles * sk * bm * bn_stride * 4, 256)
        need_flags = n_tiles * m_tiles
        if workspace is None:
            workspace = torch.empty((need_bytes,), dtype=torch.uint8, device=residual.device)
        elif workspace.nbytes < need_bytes or not workspace.is_contiguous():
            raise ValueError(
                f"workspace requires at least {need_bytes} contiguous bytes, got {workspace.nbytes}"
            )
        if flags is None:
            flags = _get_fallback_flags(residual.device, need_flags)
        elif flags.dtype != torch.int32 or flags.numel() < need_flags or not flags.is_contiguous():
            raise ValueError(
                f"flags requires contiguous int32 tensor with >= {need_flags} elements"
            )
        ws_ptr = workspace.data_ptr()
        flags_ptr = flags.data_ptr()

    fns = load_sm89_hc_fusion_functions(residual.device)
    stream_ptr = int(torch.cuda.current_stream(residual.device).cuda_stream)

    _launch(
        fns[kernel_name],
        (n_tiles, m_tiles, sk),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(residual.data_ptr()),
            ctypes.c_uint64(norm_gain.data_ptr()),
            ctypes.c_uint64(weight.data_ptr()),
            ctypes.c_uint64(0 if norm_out is None else norm_out.data_ptr()),
            ctypes.c_uint64(bottleneck_out.data_ptr()),
            ctypes.c_uint64(0 if injection_out is None else injection_out.data_ptr()),
            ctypes.c_uint64(ws_ptr),
            ctypes.c_uint64(flags_ptr),
            ctypes.c_float(float(eps)),
            ctypes.c_int32(m),
            ctypes.c_int32(k),
            ctypes.c_int32(lowrank),
            ctypes.c_int32(1 if has_injection else 0),
            ctypes.c_int32(streams),
            ctypes.c_int32(sk),
        ],
    )


# ---------------------------------------------------------------------------
# torch.library Custom Ops (100% torch.compile / aot_forward / CUDAGraph safe)
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "b12x::sm89_moe_mix_hc_writeback_norm",
    mutates_args=("combined_out", "norm_out"),
)
def _sm89_moe_mix_hc_writeback_norm_op(
    state: torch.Tensor,
    routed: torch.Tensor,
    shared_projected: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor],
    injection_logits: torch.Tensor,
    norm_gain: torch.Tensor,
    combined_out: torch.Tensor,
    norm_out: torch.Tensor,
    eps: float,
    streams: int,
) -> None:
    hx_moe_mix_hc_writeback_norm_sm89(
        state,
        routed,
        injection_logits,
        norm_gain,
        combined_out,
        norm_out,
        eps=eps,
        streams=streams,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
    )


@_sm89_moe_mix_hc_writeback_norm_op.register_fake
def _fake_sm89_moe_mix_hc_writeback_norm_op(
    state,
    routed,
    shared_projected,
    shared_gate,
    injection_logits,
    norm_gain,
    combined_out,
    norm_out,
    eps,
    streams,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::sm89_moe_mix_hc_writeback",
    mutates_args=("combined_out",),
)
def _sm89_moe_mix_hc_writeback_op(
    state: torch.Tensor,
    routed: torch.Tensor,
    shared_projected: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor],
    injection_logits: torch.Tensor,
    combined_out: torch.Tensor,
    streams: int,
) -> None:
    hx_moe_mix_hc_writeback_norm_sm89(
        state,
        routed,
        injection_logits,
        None,
        combined_out,
        None,
        streams=streams,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
    )


@_sm89_moe_mix_hc_writeback_op.register_fake
def _fake_sm89_moe_mix_hc_writeback_op(
    state,
    routed,
    shared_projected,
    shared_gate,
    injection_logits,
    combined_out,
    streams,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::sm89_hc_down_act",
    mutates_args=("bottleneck_out", "workspace", "flags"),
)
def _sm89_hc_down_act_op(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bottleneck_out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    streams: int,
) -> None:
    hx_hc_down_act_sm89(
        normalized,
        weight,
        bottleneck_out,
        None,
        streams=streams,
        workspace=workspace,
        flags=flags,
    )


@_sm89_hc_down_act_op.register_fake
def _fake_sm89_hc_down_act_op(
    normalized,
    weight,
    bottleneck_out,
    workspace,
    flags,
    streams,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::sm89_hc_down_act_inject",
    mutates_args=("bottleneck_out", "injection_out", "workspace", "flags"),
)
def _sm89_hc_down_act_inject_op(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bottleneck_out: torch.Tensor,
    injection_out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    streams: int,
) -> None:
    hx_hc_down_act_sm89(
        normalized,
        weight,
        bottleneck_out,
        injection_out,
        streams=streams,
        workspace=workspace,
        flags=flags,
    )


@_sm89_hc_down_act_inject_op.register_fake
def _fake_sm89_hc_down_act_inject_op(
    normalized,
    weight,
    bottleneck_out,
    injection_out,
    workspace,
    flags,
    streams,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::sm89_hc_norm_down_act",
    mutates_args=("norm_out", "bottleneck_out", "workspace", "flags"),
)
def _sm89_hc_norm_down_act_op(
    residual: torch.Tensor,
    norm_gain: torch.Tensor,
    weight: torch.Tensor,
    norm_out: torch.Tensor,
    bottleneck_out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    eps: float,
    streams: int,
) -> None:
    hx_hc_norm_down_act_sm89(
        residual,
        norm_gain,
        weight,
        norm_out,
        bottleneck_out,
        None,
        eps=eps,
        streams=streams,
        workspace=workspace,
        flags=flags,
    )


@_sm89_hc_norm_down_act_op.register_fake
def _fake_sm89_hc_norm_down_act_op(
    residual,
    norm_gain,
    weight,
    norm_out,
    bottleneck_out,
    workspace,
    flags,
    eps,
    streams,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::sm89_hc_norm_down_act_inject",
    mutates_args=("norm_out", "bottleneck_out", "injection_out", "workspace", "flags"),
)
def _sm89_hc_norm_down_act_inject_op(
    residual: torch.Tensor,
    norm_gain: torch.Tensor,
    weight: torch.Tensor,
    norm_out: torch.Tensor,
    bottleneck_out: torch.Tensor,
    injection_out: torch.Tensor,
    workspace: torch.Tensor,
    flags: torch.Tensor,
    eps: float,
    streams: int,
) -> None:
    hx_hc_norm_down_act_sm89(
        residual,
        norm_gain,
        weight,
        norm_out,
        bottleneck_out,
        injection_out,
        eps=eps,
        streams=streams,
        workspace=workspace,
        flags=flags,
    )


@_sm89_hc_norm_down_act_inject_op.register_fake
def _fake_sm89_hc_norm_down_act_inject_op(
    residual,
    norm_gain,
    weight,
    norm_out,
    bottleneck_out,
    injection_out,
    workspace,
    flags,
    eps,
    streams,
) -> None:
    pass


# ---------------------------------------------------------------------------
# Functional Runtime Helpers for PreparedHyperconnection
# ---------------------------------------------------------------------------


def launch_sm89_moe_mix_hc_writeback_norm(
    state: torch.Tensor,
    routed: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: Optional[torch.Tensor],
    *,
    eps: float = 1e-6,
    streams: int = 4,
    shared_projected: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Functional runtime entry point for fused MoE mix + HC writeback (+ RMSNorm)."""
    combined = torch.empty_like(state)
    if norm_gain is None:
        torch.ops.b12x.sm89_moe_mix_hc_writeback(
            state,
            routed,
            shared_projected,
            shared_gate,
            injection_logits,
            combined,
            int(streams),
        )
        return combined
    normalized = torch.empty_like(state)
    torch.ops.b12x.sm89_moe_mix_hc_writeback_norm(
        state,
        routed,
        shared_projected,
        shared_gate,
        injection_logits,
        norm_gain,
        combined,
        normalized,
        float(eps),
        int(streams),
    )
    return combined, normalized


def launch_sm89_hc_down_act(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    flags: torch.Tensor,
    *,
    lowrank: int,
    has_injection: bool = True,
    streams: int = 4,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Functional runtime entry point for fused direct-register ``hc.down`` + ``ScaledSiLU``."""
    m, k = int(normalized.shape[0]), int(normalized.shape[1])
    ws_bytes = hx_hc_down_act_workspace_bytes(
        m,
        k,
        int(lowrank),
        has_injection=has_injection,
        sm_count=_sm_count_for(normalized.device),
    )
    workspace = torch.empty((max(16, ws_bytes),), dtype=torch.uint8, device=normalized.device)
    bottleneck = torch.empty((m, int(lowrank)), dtype=torch.bfloat16, device=normalized.device)
    if has_injection:
        injection = torch.empty((m, 4), dtype=torch.bfloat16, device=normalized.device)
        torch.ops.b12x.sm89_hc_down_act_inject(
            normalized,
            weight,
            bottleneck,
            injection,
            workspace,
            flags,
            int(streams),
        )
        return bottleneck, injection
    torch.ops.b12x.sm89_hc_down_act(
        normalized,
        weight,
        bottleneck,
        workspace,
        flags,
        int(streams),
    )
    return bottleneck, None


def launch_sm89_hc_norm_down_act(
    residual: torch.Tensor,
    norm_gain: torch.Tensor,
    weight: torch.Tensor,
    flags: torch.Tensor,
    *,
    eps: float = 1e-6,
    lowrank: int,
    has_injection: bool = True,
    streams: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Functional runtime entry point for fused ``grouped_rmsnorm + hc.down + ScaledSiLU``."""
    m, k = int(residual.shape[0]), int(residual.shape[1])
    ws_bytes = hx_hc_down_act_workspace_bytes(
        m,
        k,
        int(lowrank),
        has_injection=has_injection,
        sm_count=_sm_count_for(residual.device),
        fuse_norm=True,
        streams=streams,
    )
    workspace = torch.empty((max(16, ws_bytes),), dtype=torch.uint8, device=residual.device)
    normalized = torch.empty((m, k), dtype=torch.bfloat16, device=residual.device)
    bottleneck = torch.empty((m, int(lowrank)), dtype=torch.bfloat16, device=residual.device)
    if has_injection:
        injection = torch.empty((m, 4), dtype=torch.bfloat16, device=residual.device)
        torch.ops.b12x.sm89_hc_norm_down_act_inject(
            residual,
            norm_gain,
            weight,
            normalized,
            bottleneck,
            injection,
            workspace,
            flags,
            float(eps),
            int(streams),
        )
        return normalized, bottleneck, injection
    torch.ops.b12x.sm89_hc_norm_down_act(
        residual,
        norm_gain,
        weight,
        normalized,
        bottleneck,
        workspace,
        flags,
        float(eps),
        int(streams),
    )
    return normalized, bottleneck, None


# ---------------------------------------------------------------------------
# Pure-PyTorch Reference Oracles (CPU & CUDA)
# ---------------------------------------------------------------------------


def moe_mix_hc_writeback_norm_reference(
    state: torch.Tensor,
    routed: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    streams: int = 4,
    shared_projected: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Bit-accurate PyTorch oracle matching ``hx_moe_mix_hc_writeback_norm_sm89``."""
    if shared_projected is not None:
        if shared_gate is not None:
            gate = shared_gate.unsqueeze(1) if shared_gate.ndim == 1 else shared_gate
            sg = torch.sigmoid(gate.float()).to(torch.bfloat16)
            shared = (shared_projected.float() * sg.float()).to(torch.bfloat16)
        else:
            shared = shared_projected
        branch = (routed.float() + shared.float()).to(torch.bfloat16)
    else:
        branch = routed

    m, width = state.shape
    h = width // streams
    logical = state.view(m, streams, h).float()
    scale = 2.0 * torch.sigmoid(injection_logits.float() / float(streams))
    combined = (logical + branch.float().unsqueeze(1) * scale.unsqueeze(-1)).view(m, width).to(torch.bfloat16)
    if norm_gain is None:
        return combined
    c_logical = combined.view(m, streams, h).float()
    inv_rms = torch.rsqrt(c_logical.square().mean(dim=-1, keepdim=True) + float(eps))
    normalized = (c_logical * inv_rms).view(m, width) * norm_gain.float()
    return combined, normalized.to(torch.bfloat16)


def moe_topk_f32_mix_hc_writeback_norm_reference(
    state: torch.Tensor,
    expert_partials: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_gain: Optional[torch.Tensor] = None,
    *,
    router_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    streams: int = 4,
    shared_projected: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Bit-accurate PyTorch oracle matching ``hx_moe_topk_f32_mix_hc_writeback_norm_sm89``."""
    ep = expert_partials.float()
    if router_weights is not None:
        branch_f32 = (ep * router_weights.float().unsqueeze(-1)).sum(dim=1)
    else:
        branch_f32 = ep.sum(dim=1)
    if shared_projected is not None:
        if shared_gate is not None:
            gate = shared_gate.unsqueeze(1) if shared_gate.ndim == 1 else shared_gate
            sg = torch.sigmoid(gate.float()).to(torch.bfloat16)
            shared = (shared_projected.float() * sg.float()).to(torch.bfloat16)
        else:
            shared = shared_projected
        branch_f32 = branch_f32 + shared.float()

    m, width = state.shape
    h = width // streams
    logical = state.view(m, streams, h).float()
    scale = 2.0 * torch.sigmoid(injection_logits.float() / float(streams))
    combined = (logical + branch_f32.unsqueeze(1) * scale.unsqueeze(-1)).view(m, width).to(torch.bfloat16)
    if norm_gain is None:
        return combined
    c_logical = combined.view(m, streams, h).float()
    inv_rms = torch.rsqrt(c_logical.square().mean(dim=-1, keepdim=True) + float(eps))
    normalized = (c_logical * inv_rms).view(m, width) * norm_gain.float()
    return combined, normalized.to(torch.bfloat16)


def hc_down_act_reference(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    *,
    lowrank: int,
    has_injection: bool = True,
    streams: int = 4,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Bit-accurate PyTorch oracle matching ``hx_hc_down_act_sm89``."""
    n_active = int(lowrank) + (4 if has_injection else 0)
    proj = (normalized.float() @ weight[:n_active].float().t()).to(torch.bfloat16)
    down = proj[:, :lowrank]
    scaled = (down.float() / float(streams)).to(torch.bfloat16).float()
    bottleneck = (scaled * torch.sigmoid(scaled)).to(torch.bfloat16)
    injection = proj[:, lowrank : lowrank + 4].contiguous() if has_injection else None
    return bottleneck, injection


def hc_norm_down_act_reference(
    residual: torch.Tensor,
    norm_gain: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    lowrank: int,
    has_injection: bool = True,
    streams: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Bit-accurate PyTorch oracle matching ``hx_hc_norm_down_act_sm89``."""
    m, width = residual.shape
    h = width // int(streams)
    logical = residual.view(m, int(streams), h).float()
    inv_rms = torch.rsqrt(logical.square().mean(dim=-1, keepdim=True) + float(eps))
    normalized = ((logical * inv_rms).view(m, width) * norm_gain.float()).to(torch.bfloat16)
    bottleneck, injection = hc_down_act_reference(
        normalized,
        weight,
        lowrank=lowrank,
        has_injection=has_injection,
        streams=streams,
    )
    return normalized, bottleneck, injection


__all__ = [
    "Sm89CubinProgram",
    "compile_sm89_hc_fusion_cubin",
    "hc_down_act_kernel_spec",
    "hc_down_act_reference",
    "hc_norm_down_act_reference",
    "hc_prefill_fusion_enabled",
    "hx_hc_down_act_flags_count",
    "hx_hc_down_act_sm89",
    "hx_hc_down_act_workspace_bytes",
    "hx_hc_norm_down_act_sm89",
    "hx_moe_mix_hc_writeback_norm_sm89",
    "hx_moe_topk_f32_mix_hc_writeback_norm_sm89",
    "launch_sm89_hc_down_act",
    "launch_sm89_hc_norm_down_act",
    "launch_sm89_moe_mix_hc_writeback_norm",
    "load_sm89_hc_fusion_functions",
    "moe_mix_hc_writeback_norm_reference",
    "moe_topk_f32_mix_hc_writeback_norm_reference",
    "prepare_sm89_hc_fusion_program",
    "source_digest",
    "supports_sm89_combine_norm",
    "supports_sm89_hc_down_act",
    "supports_sm89_hc_norm_down_act",
]
