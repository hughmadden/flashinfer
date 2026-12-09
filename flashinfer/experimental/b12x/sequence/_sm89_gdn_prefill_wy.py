"""Native SM89 (Ada Lovelace) & SM121 (GB10 Blackwell) CS=32 Chunked WY GDN Prefill.

Compiles ``sm89_gdn_prefill_wy.cu`` into a cached ELF64 ``sm_89`` or ``sm_121a``
cubin via ``nvcc --cubin`` WITHOUT ``--use_fast_math`` (strict IEEE FP32 for
decay math, blocked 2x16x16 unit-lower-triangular WY inversion, and recurrent
state updates), loads it per CUDA device with ``cuModuleLoadData`` (captured
automatically by heliopause during CUDA graph export for ``CUDA_DISABLE_JIT=1``
serving), and launches via ``cuLaunchKernel`` on the active PyTorch CUDA stream.

Attribution:
  - Chunked WY Gated Delta Net formulation: FlashLinearAttention (FLA) and
    FlashInfer / Hyperflare ``b12x`` delta-prefill contract.
  - Single-kernel CS=32 Tensor-Core WY schedule inspired by MiaAI-Lab /
    Morrowmake's ``TensorFold`` (``flashnext_gdn_wy.cuh``).

Drop-in SM89 & SM121 fast-path replacement for ``b12x.sequence.gdn_prefill``
``sequential_k1`` fallback with full Helios contract parity:
  - Packed multi-sequence ``cu_seqlens`` (arbitrary non-multiples of 32,
    partial trailing chunks, empty sequences, zero-sequence batches).
  - ``initial_state_indices``, ``final_state_indices`` (arbitrary positive
    stride), and ``null_state_index = 0``.
  - ``checkpoint_export=True`` (``checkpoint_state_indices``,
    ``checkpoint_offsets`` at multiples of 16, 32, Helios page boundaries, or
    any offset ``1 <= offset <= L``).
  - Exact FP32 ``qk_l2norm`` (optional), ``scale = 1/sqrt(128)``, strict IEEE
    FP32 ``g`` decay and BF16-rounded ``beta`` gate, ``state_dtype = float32``,
    and GQA head ratios across TP1 (32/16), TP2 (16/8), and TP4 (8/4).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess

import cuda.bindings.driver as cu
import torch

from b12x._lib.compile_plan import planning
from b12x._lib.sm80_pipeline import target_arch_major_minor
from b12x.attention.paged._sm89_paged_decode import Sm89CubinProgram
from b12x.preparation.types import plan_from_handle, require_prepared

_SOURCE = Path(__file__).with_name("sm89_gdn_prefill_wy.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_SUPPORTED_CAPABILITIES = frozenset({(8, 9), (12, 1)})
_CHUNK_SIZE = 32
_HEAD_DIM = 128

_KERNELS = (
    "sm89_gdn_prefill_wy_cs32_split",
    "sm89_gdn_prefill_wy_cs32_bf16",
)

# Bit-flag constants matching sm89_gdn_prefill_wy.cu
_FLAG_ALOG_F32 = 1 << 0
_FLAG_DTBIAS_F32 = 1 << 1
_FLAG_IDX_I64 = 1 << 2
_FLAG_QK_L2NORM = 1 << 3
_FLAG_CHECKPOINT_EXPORT = 1 << 4

_SM89_GDN_PREFILL_WY_CONTRACT = None


def gdn_prefill_wy_cs32_enabled() -> bool:
    """Return True unless ``B12X_GDN_PREFILL_WY_CS32`` explicitly disables the fast path."""
    raw = os.environ.get("B12X_GDN_PREFILL_WY_CS32", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def gdn_prefill_wy_use_two_part_bf16() -> bool:
    """Return True (default ~15-bit 2-part BF16 residual split) unless ``B12X_GDN_PREFILL_WY_BF16_1P=1``."""
    raw = os.environ.get("B12X_GDN_PREFILL_WY_BF16_1P", "0").strip().lower()
    return raw not in ("1", "true", "on", "yes")


def target_wy_capability(device: object = None) -> tuple[int, int] | None:
    """Resolve the (major, minor) SM capability for ``device``, or ``None`` for non-CUDA."""
    if device is None:
        maj, minor = target_arch_major_minor()
        return int(maj), int(minor)
    cc = getattr(device, "compute_capability", None)
    if cc is not None:
        return int(cc[0]), int(cc[1])
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        if torch.cuda.is_available():
            ordinal = (
                torch.cuda.current_device()
                if device.index is None
                else int(device.index)
            )
            cap = torch.cuda.get_device_capability(ordinal)
            return int(cap[0]), int(cap[1])
        maj, minor = target_arch_major_minor()
        return int(maj), int(minor)
    if isinstance(device, int) and not isinstance(device, bool):
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(int(device))
            return int(cap[0]), int(cap[1])
        maj, minor = target_arch_major_minor()
        return int(maj), int(minor)
    return None


def arch_for_capability(capability: tuple[int, int]) -> str:
    """Return the nvcc ``-arch`` string (``sm_89`` on Ada, ``sm_121a`` on GB10)."""
    major, minor = int(capability[0]), int(capability[1])
    if (major, minor) not in _SUPPORTED_CAPABILITIES:
        raise ValueError(
            f"CS=32 WY GDN prefill supports SM89 and SM121, got ({major}, {minor})"
        )
    return "sm_121a" if (major, minor) == (12, 1) else "sm_89"


def is_sm89_or_sm121_device(device: object = None) -> bool:
    """Return True iff ``device`` targets SM89 (Ada) or SM121 (GB10)."""
    return target_wy_capability(device) in _SUPPORTED_CAPABILITIES


def is_supported(
    device: object = None,
    *,
    key_heads: int,
    value_heads: int,
    head_dim: int = _HEAD_DIM,
    model_dtype: str | torch.dtype = "bfloat16",
    state_dtype: str | torch.dtype = "float32",
    state_stride: int | None = None,
    state_ptr: int | None = None,
) -> bool:
    """Return True iff the CS=32 WY Tensor-Core GDN prefill kernel supports this geometry."""
    if not gdn_prefill_wy_cs32_enabled():
        return False
    cap = target_wy_capability(device)
    if cap not in _SUPPORTED_CAPABILITIES:
        return False
    # On SM121 (GB10, 48 SMs), a num_seqs x V launch serializes all chunks on 32/48 SMs
    # (5.74 ms/L at M=4096 vs 1.62 ms/L b12x sequential_k1 and 0.505 ms/L FlashInfer SM121
    # CuTe-DSL chunk_gated_delta_rule). Require explicit 'force' on SM121 so GB10 routes to
    # the 11.3x faster SM121 CuTe-DSL chunked GDN prefill path.
    if cap == (12, 1) and os.environ.get("B12X_GDN_PREFILL_WY_CS32", "").strip().lower() != "force":
        return False
    if int(head_dim) != _HEAD_DIM:
        return False
    if (
        int(key_heads) <= 0
        or int(value_heads) <= 0
        or (int(value_heads) % int(key_heads)) != 0
    ):
        return False
    md = str(model_dtype).removeprefix("torch.")
    sd = str(state_dtype).removeprefix("torch.")
    if md != "bfloat16" or sd != "float32":
        return False
    if state_stride is not None and (int(state_stride) % 4) != 0:
        return False
    if state_ptr is not None and (int(state_ptr) % 16) != 0:
        return False
    return True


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
    raise RuntimeError("nvcc not found; required to compile sm89_gdn_prefill_wy.cu")


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``sm89_gdn_prefill_wy.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


def compile_gdn_prefill_wy_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``sm89_gdn_prefill_wy.cu``.

    Compiled strictly IEEE FP32 (WITHOUT ``--use_fast_math``) to preserve exact
    decay/beta arithmetic and numerical stability of the 32x32 WY triangular solve.
    """
    capability = (int(capability[0]), int(capability[1]))
    arch = arch_for_capability(capability)
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing CS=32 WY GDN prefill CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run(
        [nvcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    digest = hashlib.sha256(
        arch.encode() + b"\0strict_ieee\0" + ver.encode() + b"\0" + src_bytes
    ).hexdigest()[:24]

    cache_root = Path(
        os.environ.get(
            "B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"
        )
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"gdn_prefill_wy_{arch}_{digest}.cubin"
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


def prepare_gdn_prefill_wy_program(
    device: object = None,
    *,
    name: str = "sm89_gdn_prefill_wy",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe ELF cubin program carrier."""
    cap = target_wy_capability(device)
    if cap not in _SUPPORTED_CAPABILITIES:
        raise ValueError(f"CS=32 WY GDN prefill requires SM89 or SM121, got {cap!r}")
    arch = arch_for_capability(cap)
    if not planning():
        compile_gdn_prefill_wy_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_gdn_prefill_wy_functions(device: torch.device | int) -> dict[str, object]:
    """Load the CS=32 WY GDN prefill cubin into the device primary context via ``cuModuleLoadData``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_gdn_prefill_wy_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(sm89_gdn_prefill_wy)")
        fns = {}
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            # Prefer 100 KiB SMEM carveout so 2 x 46 KiB CTAs/SM stay resident on SM89 & SM121.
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
    _check_cu(res, "cuLaunchKernel(sm89_gdn_prefill_wy)")


# ---------------------------------------------------------------------------
# First-Class PreparationSession Plan, Binding & Custom Op
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sm89GdnPrefillWyQuery:
    """Declarative geometry of a native SM89/SM121 CS=32 WY GDN prefill plan."""

    key_heads: int
    value_heads: int
    max_tokens: int
    max_seqs: int
    max_state_slots: int
    qk_l2norm: bool
    checkpoint_export: bool
    null_state_index: int | None
    a_log_dtype: str
    dt_bias_dtype: str
    state_indices_dtype: str
    two_part_bf16: bool = True


@dataclass(frozen=True)
class _PreparedSm89GdnPrefillWyState:
    """Picklable prepared state (retains zero unpicklable CUfunction handles)."""

    query: Sm89GdnPrefillWyQuery
    program: Sm89CubinProgram
    device: torch.device


@dataclass(frozen=True)
class Sm89GdnPrefillWyBinding:
    """Caller-owned tensors bound to a prepared CS=32 WY GDN prefill plan."""

    plan: object
    query: Sm89GdnPrefillWyQuery
    device: torch.device
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    recurrent_state: torch.Tensor
    cu_seqlens: torch.Tensor
    initial_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    checkpoint_state_indices: torch.Tensor
    checkpoint_offsets: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor
    output: torch.Tensor
    implementation: str = "sm89_gdn_prefill_wy_cs32"


def _sm89_gdn_prefill_wy_contract():
    global _SM89_GDN_PREFILL_WY_CONTRACT
    if _SM89_GDN_PREFILL_WY_CONTRACT is None:
        from b12x.preparation import make_fixed_contract

        _SM89_GDN_PREFILL_WY_CONTRACT = make_fixed_contract(
            component_id="sequence.sm89_gdn_prefill_wy",
            query_type=Sm89GdnPrefillWyQuery,
            backend="sm89_cubin",
        )
    return _SM89_GDN_PREFILL_WY_CONTRACT


def _dtype_name(dtype: str | torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def plan_sm89_gdn_prefill_wy(
    *,
    device: torch.device | str,
    max_tokens: int,
    max_seqs: int,
    max_state_slots: int,
    key_heads: int,
    value_heads: int,
    qk_l2norm: bool = True,
    checkpoint_export: bool = False,
    null_state_index: int | None = 0,
    a_log_dtype: str | torch.dtype = "float32",
    dt_bias_dtype: str | torch.dtype = "float32",
    state_indices_dtype: str | torch.dtype = "int64",
    two_part_bf16: bool | None = None,
    dependencies: tuple[str, ...] = (),
):
    """Declare a first-class ``PreparationSession`` Plan for SM89/SM121 CS=32 WY GDN prefill."""
    from b12x._lib.compile_plan import attach_programs
    from b12x.preparation import MemoryRequirements
    from b12x.preparation.types import custom_plan

    kh, vh = int(key_heads), int(value_heads)
    mt, ms, mslots = int(max_tokens), int(max_seqs), int(max_state_slots)
    if kh <= 0 or vh <= 0 or vh % kh != 0:
        raise ValueError(
            "CS=32 WY GDN prefill requires positive key/value heads with value_heads divisible by key_heads"
        )
    if mt <= 0 or ms <= 0 or mslots <= 0:
        raise ValueError(
            "CS=32 WY GDN prefill requires positive max_tokens, max_seqs, and max_state_slots"
        )
    if null_state_index is not None:
        null_idx = int(null_state_index)
        if null_idx < 0 or null_idx >= mslots:
            raise ValueError("null_state_index must be a valid state slot index")
    else:
        null_idx = None

    al_dt = _dtype_name(a_log_dtype)
    dt_dt = _dtype_name(dt_bias_dtype)
    idx_dt = _dtype_name(state_indices_dtype)
    if al_dt not in ("bfloat16", "float32") or dt_dt not in ("bfloat16", "float32"):
        raise TypeError(
            f"CS=32 WY GDN prefill A_log/dt_bias must be bfloat16 or float32, got {al_dt}/{dt_dt}"
        )
    if idx_dt not in ("int32", "int64"):
        raise TypeError(
            f"CS=32 WY GDN prefill state indices must be int32 or int64, got {idx_dt}"
        )

    use_two_part = (
        gdn_prefill_wy_use_two_part_bf16()
        if two_part_bf16 is None
        else bool(two_part_bf16)
    )
    query = Sm89GdnPrefillWyQuery(
        key_heads=kh,
        value_heads=vh,
        max_tokens=mt,
        max_seqs=ms,
        max_state_slots=mslots,
        qk_l2norm=bool(qk_l2norm),
        checkpoint_export=bool(checkpoint_export),
        null_state_index=null_idx,
        a_log_dtype=al_dt,
        dt_bias_dtype=dt_dt,
        state_indices_dtype=idx_dt,
        two_part_bf16=use_two_part,
    )
    contract = _sm89_gdn_prefill_wy_contract()
    dev = torch.device(device)

    def compile_jobs(_config, _detected_device):
        # nvcc cubin compilation is synchronous and disk-cached inside materialize();
        # Sm89CubinProgram is a raw ELF carrier rather than a b12x __b12x_programs__
        # CompilePool carrier.
        return ()

    def materialize(_selection, detected_device):
        mat_dev = torch.device("cuda", detected_device.ordinal)
        program = prepare_gdn_prefill_wy_program(mat_dev)
        # Pre-load CUmodule outside CUDA graph capture without storing CUfunction on state.
        load_gdn_prefill_wy_functions(mat_dev)
        state = _PreparedSm89GdnPrefillWyState(query=query, program=program, device=mat_dev)
        return attach_programs(state, program)

    return custom_plan(
        contract=contract,
        query=query,
        device=dev,
        dependencies=tuple(dependencies),
        compile_jobs=compile_jobs,
        memory_requirements=lambda _config, _device: MemoryRequirements(),
        materialize=materialize,
    )


def _validate_scalars(scale: float | None, eps: float) -> tuple[float, float]:
    s = float(_HEAD_DIM**-0.5 if scale is None else scale)
    e = float(eps)
    if not (math.isfinite(s) and s > 0.0 and math.isfinite(e) and e > 0.0):
        raise ValueError("CS=32 WY GDN prefill requires finite positive scale and eps")
    return s, e


def _is_meta_or_fake(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_meta or getattr(tensor, "fake_mode", None) is not None)


def _validate_operands(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    query: Sm89GdnPrefillWyQuery | None = None,
) -> tuple[int, int, int, int]:
    dev = output.device
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or output.ndim != 3:
        raise ValueError("q, k, v, and output must be 3D [tokens, heads, 128]")
    token_capacity = int(q.shape[0])
    kh = int(q.shape[1])
    vh = int(v.shape[1])
    if token_capacity <= 0 or kh <= 0 or vh <= 0 or vh % kh != 0:
        raise ValueError("invalid token capacity or key/value head ratio")
    if (
        tuple(q.shape) != (token_capacity, kh, _HEAD_DIM)
        or tuple(k.shape) != (token_capacity, kh, _HEAD_DIM)
        or tuple(v.shape) != (token_capacity, vh, _HEAD_DIM)
        or tuple(output.shape) != (token_capacity, vh, _HEAD_DIM)
    ):
        raise ValueError("q, k, v, and output shapes disagree")
    for name, tensor, heads in (("q", q, kh), ("k", k, kh), ("v", v, vh), ("output", output, vh)):
        if (
            tensor.dtype != torch.bfloat16
            or tensor.stride(2) != 1
            or (heads > 1 and tensor.stride(1) != _HEAD_DIM)
            or tensor.stride(0) < heads * _HEAD_DIM
        ):
            raise ValueError(f"CS=32 WY GDN prefill {name} has incompatible dtype or strides")

    for name, tensor in (("a", a), ("b", b)):
        if (
            tensor.dtype != torch.bfloat16
            or tuple(tensor.shape) != (token_capacity, vh)
            or tensor.stride(0) <= 0
            or tensor.stride(1) <= 0
        ):
            raise ValueError(f"CS=32 WY GDN prefill {name} must be BF16 [{token_capacity}, {vh}] with positive strides")

    for name, tensor in (("A_log", A_log), ("dt_bias", dt_bias)):
        if (
            tensor.dtype not in (torch.bfloat16, torch.float32)
            or tuple(tensor.shape) != (vh,)
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"CS=32 WY GDN prefill {name} must be contiguous BF16/FP32 [{vh}]")

    if (
        recurrent_state.dtype != torch.float32
        or recurrent_state.ndim != 4
        or tuple(recurrent_state.shape[1:]) != (vh, _HEAD_DIM, _HEAD_DIM)
        or recurrent_state.stride()[1:] != (_HEAD_DIM * _HEAD_DIM, _HEAD_DIM, 1)
        or (recurrent_state.stride(0) % 4) != 0
    ):
        raise ValueError(
            "CS=32 WY GDN prefill recurrent_state must be FP32 [slots, vh, 128, 128] with 16B-aligned slot stride"
        )
    if not _is_meta_or_fake(recurrent_state) and (recurrent_state.data_ptr() % 16) != 0:
        raise ValueError("CS=32 WY GDN prefill recurrent_state must be 16-byte aligned")

    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be contiguous 1D int32")
    seq_capacity = int(cu_seqlens.numel()) - 1
    if seq_capacity <= 0:
        raise ValueError("cu_seqlens must have at least 2 elements")

    idx_dtype = initial_state_indices.dtype
    if idx_dtype not in (torch.int32, torch.int64):
        raise TypeError("state index tensors must be int32 or int64")
    for name, tensor in (
        ("initial_state_indices", initial_state_indices),
        ("checkpoint_state_indices", checkpoint_state_indices),
    ):
        if (
            tensor.dtype != idx_dtype
            or tuple(tensor.shape) != (seq_capacity,)
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous [{seq_capacity}] {idx_dtype}")
    if (
        final_state_indices.dtype != idx_dtype
        or tuple(final_state_indices.shape) != (seq_capacity,)
        or final_state_indices.stride(0) <= 0
    ):
        raise ValueError(
            f"final_state_indices must be [{seq_capacity}] {idx_dtype} with positive stride"
        )
    if (
        checkpoint_offsets.dtype != torch.int32
        or tuple(checkpoint_offsets.shape) != (seq_capacity,)
        or not checkpoint_offsets.is_contiguous()
    ):
        raise ValueError(f"checkpoint_offsets must be contiguous [{seq_capacity}] int32")
    for name, tensor in (("num_seqs", num_seqs), ("num_tokens", num_tokens)):
        if tensor.dtype != torch.int32 or tuple(tensor.shape) != (1,):
            raise ValueError(f"{name} must be [1] int32")

    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("a", a),
        ("b", b),
        ("A_log", A_log),
        ("dt_bias", dt_bias),
        ("recurrent_state", recurrent_state),
        ("cu_seqlens", cu_seqlens),
        ("initial_state_indices", initial_state_indices),
        ("final_state_indices", final_state_indices),
        ("checkpoint_state_indices", checkpoint_state_indices),
        ("checkpoint_offsets", checkpoint_offsets),
        ("num_seqs", num_seqs),
        ("num_tokens", num_tokens),
    ):
        if tensor.device != dev:
            raise ValueError(f"CS=32 WY GDN prefill {name} must reside on {dev}")

    if query is not None:
        if kh != query.key_heads or vh != query.value_heads:
            raise ValueError("bound head counts differ from planned query")
        if token_capacity > query.max_tokens:
            raise ValueError(
                f"token capacity {token_capacity} exceeds planned {query.max_tokens}"
            )
        if seq_capacity > query.max_seqs:
            raise ValueError(
                f"sequence capacity {seq_capacity} exceeds planned {query.max_seqs}"
            )
        if int(recurrent_state.shape[0]) != query.max_state_slots:
            raise ValueError(
                f"recurrent_state slots {recurrent_state.shape[0]} differ from planned {query.max_state_slots}"
            )

    return kh, vh, token_capacity, seq_capacity


def launch_sm89_gdn_prefill_wy(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    qk_l2norm: bool = True,
    checkpoint_export: bool = False,
    null_state_index: int | None = 0,
    scale: float | None = None,
    eps: float = 1e-6,
    two_part_bf16: bool | None = None,
    query: Sm89GdnPrefillWyQuery | None = None,
) -> torch.Tensor:
    """Launch the native SM89/SM121 CS=32 WY GDN prefill kernel on the active CUDA stream.

    CUDA-graph-capture safe: performs zero host-device synchronization and zero
    tensor allocations.
    """
    scale_f, eps_f = _validate_scalars(scale, eps)
    kh, vh, token_capacity, seq_capacity = _validate_operands(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        query=query,
    )
    use_two_part = (
        gdn_prefill_wy_use_two_part_bf16()
        if two_part_bf16 is None
        else bool(two_part_bf16)
    )
    flags = 0
    if A_log.dtype == torch.float32:
        flags |= _FLAG_ALOG_F32
    if dt_bias.dtype == torch.float32:
        flags |= _FLAG_DTBIAS_F32
    if initial_state_indices.dtype == torch.int64:
        flags |= _FLAG_IDX_I64
    if qk_l2norm:
        flags |= _FLAG_QK_L2NORM
    if checkpoint_export:
        flags |= _FLAG_CHECKPOINT_EXPORT

    null_idx = -1 if null_state_index is None else int(null_state_index)
    kernel_name = (
        "sm89_gdn_prefill_wy_cs32_split"
        if use_two_part
        else "sm89_gdn_prefill_wy_cs32_bf16"
    )
    dev = output.device
    fns = load_gdn_prefill_wy_functions(dev)
    with torch.cuda.device(dev):
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        _launch(
            fns[kernel_name],
            (vh * 4, seq_capacity, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(q.data_ptr()),
                ctypes.c_uint64(k.data_ptr()),
                ctypes.c_uint64(v.data_ptr()),
                ctypes.c_uint64(a.data_ptr()),
                ctypes.c_uint64(b.data_ptr()),
                ctypes.c_uint64(A_log.data_ptr()),
                ctypes.c_uint64(dt_bias.data_ptr()),
                ctypes.c_uint64(recurrent_state.data_ptr()),
                ctypes.c_uint64(cu_seqlens.data_ptr()),
                ctypes.c_uint64(initial_state_indices.data_ptr()),
                ctypes.c_uint64(final_state_indices.data_ptr()),
                ctypes.c_uint64(checkpoint_state_indices.data_ptr()),
                ctypes.c_uint64(checkpoint_offsets.data_ptr()),
                ctypes.c_uint64(num_seqs.data_ptr()),
                ctypes.c_uint64(num_tokens.data_ptr()),
                ctypes.c_uint64(output.data_ptr()),
                ctypes.c_int64(q.stride(0)),
                ctypes.c_int64(k.stride(0)),
                ctypes.c_int64(v.stride(0)),
                ctypes.c_int64(a.stride(0)),
                ctypes.c_int64(a.stride(1)),
                ctypes.c_int64(b.stride(0)),
                ctypes.c_int64(b.stride(1)),
                ctypes.c_int64(recurrent_state.stride(0)),
                ctypes.c_int64(output.stride(0)),
                ctypes.c_int64(final_state_indices.stride(0)),
                ctypes.c_int32(kh),
                ctypes.c_int32(vh),
                ctypes.c_int32(token_capacity),
                ctypes.c_int32(seq_capacity),
                ctypes.c_int64(null_idx),
                ctypes.c_float(scale_f),
                ctypes.c_float(eps_f),
                ctypes.c_uint32(flags),
            ],
        )
    return output


@torch.library.custom_op(
    "b12x::sm89_gdn_prefill_wy",
    mutates_args=("recurrent_state", "output"),
)
def sm89_gdn_prefill_wy_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    scale: float,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.sm89_gdn_prefill_wy", q.device)
    query = state.query
    launch_sm89_gdn_prefill_wy(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        qk_l2norm=query.qk_l2norm,
        checkpoint_export=query.checkpoint_export,
        null_state_index=query.null_state_index,
        scale=scale,
        eps=eps,
        two_part_bf16=query.two_part_bf16,
        query=query,
    )


@sm89_gdn_prefill_wy_out.register_fake
def _fake_sm89_gdn_prefill_wy_out(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    recurrent_state,
    cu_seqlens,
    initial_state_indices,
    final_state_indices,
    checkpoint_state_indices,
    checkpoint_offsets,
    num_seqs,
    num_tokens,
    output,
    plan_handle,
    scale,
    eps,
) -> None:
    pass


def bind(
    plan,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    scratch: torch.Tensor | None = None,
) -> Sm89GdnPrefillWyBinding:
    """Bind caller-owned tensors to a prepared CS=32 WY GDN prefill plan."""
    del scratch
    state = require_prepared(plan, "sequence.sm89_gdn_prefill_wy", output.device)
    _validate_operands(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        query=state.query,
    )
    if output.device.type == "cuda":
        load_gdn_prefill_wy_functions(output.device)
    return Sm89GdnPrefillWyBinding(
        plan=plan,
        query=state.query,
        device=output.device,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
    )


def run(
    binding: Sm89GdnPrefillWyBinding,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Execute a bound CS=32 WY GDN prefill plan through the ``torch.compile``-safe custom op."""
    if not isinstance(binding, Sm89GdnPrefillWyBinding):
        raise TypeError("binding must be Sm89GdnPrefillWyBinding")
    scale_f, eps_f = _validate_scalars(scale, eps)
    sm89_gdn_prefill_wy_out(
        binding.q,
        binding.k,
        binding.v,
        binding.a,
        binding.b,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.cu_seqlens,
        binding.initial_state_indices,
        binding.final_state_indices,
        binding.checkpoint_state_indices,
        binding.checkpoint_offsets,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        binding.plan.handle,
        scale_f,
        eps_f,
    )
    return binding.output


# ---------------------------------------------------------------------------
# Pure-PyTorch Mathematical Mirror of the CS=32 Chunked WY Algorithm (CPU/CUDA)
# ---------------------------------------------------------------------------


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(x.dtype)


def _mm_mode(A: torch.Tensor, B: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in ("fp64", "fp32"):
        return A @ B
    if mode == "bf16_1p":
        return _bf16_round(A) @ _bf16_round(B)
    if mode == "split_bf16":
        ah = _bf16_round(A)
        al = _bf16_round(A - ah)
        bh = _bf16_round(B)
        bl = _bf16_round(B - bh)
        return ah @ bh + ah @ bl + al @ bh
    raise ValueError(f"unknown WY reference mode {mode!r}")


def _invert_unit_lower_blocked_32(L: torch.Tensor) -> torch.Tensor:
    """Exact blocked 2x16x16 inverse of ``(I + L)`` mirroring ``sm89_gdn_prefill_wy.cu``."""
    # L has shape [vh, 32, 32], strictly lower-triangular
    vh = L.shape[0]
    dtype = L.dtype
    device = L.device
    T = torch.zeros((vh, 32, 32), dtype=dtype, device=device)

    for base in (0, 16):
        for c_loc in range(16):
            c = base + c_loc
            T[:, c, c] = 1.0
            for r_loc in range(c_loc + 1, 16):
                r = base + r_loc
                T[:, r, c] = -(
                    L[:, r, base + c_loc : r] * T[:, base + c_loc : r, c]
                ).sum(dim=-1)

    # T10 = -T11 @ (L10 @ T00)
    tmp16 = L[:, 16:32, 0:16] @ T[:, 0:16, 0:16]
    T[:, 16:32, 0:16] = -(T[:, 16:32, 16:32] @ tmp16)
    return T


def gdn_prefill_wy_cs32_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    checkpoint_export: bool = False,
    null_state_index: int | None = 0,
    mode: str = "fp32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation of the CS=32 chunked WY GDN prefill algorithm.

    Mirrors ``sm89_gdn_prefill_wy.cu`` step-for-step (including chunk-splitting
    at arbitrary checkpoint offsets, blocked 2x16x16 triangular inversion,
    cancellation-free Gamma, empty sequences, null state indices, and trailing
    padded-token zero-fill).

    Args:
        mode: ``"fp64"`` or ``"fp32"`` (exact algebraic WY equivalence oracle),
            ``"split_bf16"`` (mirrors ``sm89_gdn_prefill_wy_cs32_split``), or
            ``"bf16_1p"`` (mirrors ``sm89_gdn_prefill_wy_cs32_bf16``).
    """
    scale_f, eps_f = _validate_scalars(scale, eps)
    work_dtype = torch.float64 if mode == "fp64" else torch.float32
    token_capacity, kh, _ = q.shape
    vh = v.shape[1]
    ratio = vh // kh
    head_map = torch.arange(vh, device=q.device) // ratio

    state_out = recurrent_state.float().clone()
    output = torch.zeros((token_capacity, vh, _HEAD_DIM), dtype=torch.bfloat16, device=q.device)

    seq_cap = int(cu_seqlens.numel()) - 1
    live_seqs = max(0, min(int(num_seqs.item()), seq_cap))
    rate = torch.exp(A_log.to(work_dtype))
    dt_b = dt_bias.to(work_dtype)

    for seq in range(live_seqs):
        start = int(cu_seqlens[seq].item())
        end = int(cu_seqlens[seq + 1].item())
        init_slot = int(initial_state_indices[seq].item())
        final_slot = int(final_state_indices[seq].item())
        ckpt_off = int(checkpoint_offsets[seq].item()) if checkpoint_export else 0
        ckpt_slot = int(checkpoint_state_indices[seq].item()) if (checkpoint_export and ckpt_off > 0) else -1
        has_ckpt = (
            checkpoint_export
            and ckpt_off > 0
            and ckpt_slot >= 0
            and (null_state_index is None or ckpt_slot != null_state_index)
        )
        ckpt_abs = start + ckpt_off

        if init_slot < 0 or (null_state_index is not None and init_slot == null_state_index):
            S = torch.zeros((vh, _HEAD_DIM, _HEAD_DIM), dtype=work_dtype, device=q.device)
        else:
            S = state_out[init_slot].to(work_dtype).clone()

        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + _CHUNK_SIZE, end)
            if has_ckpt and ckpt_abs > chunk_start and ckpt_abs < chunk_end:
                chunk_end = ckpt_abs
            C = chunk_end - chunk_start

            # Pad chunk to CS=32 (matches kernel padded zero-identity semantics)
            Qc = torch.zeros((vh, 32, _HEAD_DIM), dtype=work_dtype, device=q.device)
            Kc = torch.zeros((vh, 32, _HEAD_DIM), dtype=work_dtype, device=q.device)
            Vc = torch.zeros((vh, 32, _HEAD_DIM), dtype=work_dtype, device=q.device)
            gc = torch.zeros((vh, 32), dtype=work_dtype, device=q.device)
            bc = torch.zeros((vh, 32), dtype=work_dtype, device=q.device)

            q_raw = q[chunk_start:chunk_end].to(work_dtype)
            k_raw = k[chunk_start:chunk_end].to(work_dtype)
            if qk_l2norm:
                q_n = q_raw * torch.rsqrt(q_raw.square().sum(dim=-1, keepdim=True) + eps_f)
                k_n = k_raw * torch.rsqrt(k_raw.square().sum(dim=-1, keepdim=True) + eps_f)
            else:
                q_n, k_n = q_raw, k_raw
            Qc[:, :C] = (q_n[:, head_map] * scale_f).transpose(0, 1)
            Kc[:, :C] = k_n[:, head_map].transpose(0, 1)
            Vc[:, :C] = v[chunk_start:chunk_end].to(work_dtype).transpose(0, 1)

            a_in = a[chunk_start:chunk_end].to(work_dtype) + dt_b
            sp = torch.where(a_in <= 20.0, torch.log1p(torch.exp(a_in.clamp(max=20.0))), a_in)
            gc[:, :C] = (-rate * sp).transpose(0, 1)
            b_sig = torch.sigmoid(b[chunk_start:chunk_end].to(work_dtype))
            bc[:, :C] = b_sig.to(torch.bfloat16).to(work_dtype).transpose(0, 1)

            G = torch.cumsum(gc, dim=-1)
            lam = torch.exp(G)

            suffix = torch.zeros((vh, 32), dtype=work_dtype, device=q.device)
            acc = torch.zeros(vh, dtype=work_dtype, device=q.device)
            for i in range(31, -1, -1):
                suffix[:, i] = acc
                acc = acc + gc[:, i]
            gamma_end = torch.exp(suffix)
            gamma_chunk = lam[:, 31]

            Gqk = _mm_mode(Qc, Kc.transpose(-1, -2), mode)
            Gkk = _mm_mode(Kc, Kc.transpose(-1, -2), mode)

            Gamma = torch.zeros((vh, 32, 32), dtype=work_dtype, device=q.device)
            for j in range(32):
                acc_g = torch.zeros(vh, dtype=work_dtype, device=q.device)
                Gamma[:, j, j] = 1.0
                for i in range(j + 1, 32):
                    acc_g = acc_g + gc[:, i]
                    Gamma[:, i, j] = torch.exp(acc_g)

            Lmat = torch.tril(bc[:, :, None] * Gamma * Gkk, diagonal=-1)
            Mqk = torch.tril(Gamma * Gqk, diagonal=0)
            Tmat = _invert_unit_lower_blocked_32(Lmat)

            Pq = lam[:, :, None] * _mm_mode(Qc, S.transpose(-1, -2), mode)
            Pk = lam[:, :, None] * _mm_mode(Kc, S.transpose(-1, -2), mode)
            Vp = bc[:, :, None] * (Vc - Pk)
            Delta = Tmat @ Vp
            Oc = Pq + Mqk @ Delta
            output[chunk_start:chunk_end] = Oc[:, :C].transpose(0, 1).to(torch.bfloat16)

            Delta_end = Delta * gamma_end[:, :, None]
            dS = _mm_mode(Delta_end.transpose(-1, -2), Kc, mode)
            S = S * gamma_chunk[:, None, None] + dS

            if has_ckpt and chunk_end == ckpt_abs:
                state_out[ckpt_slot].copy_(S.float())
            chunk_start = chunk_end

        if final_slot >= 0 and (null_state_index is None or final_slot != null_state_index):
            state_out[final_slot].copy_(S.float())

    return output, state_out


__all__ = [
    "Sm89GdnPrefillWyBinding",
    "Sm89GdnPrefillWyQuery",
    "arch_for_capability",
    "bind",
    "compile_gdn_prefill_wy_cubin",
    "gdn_prefill_wy_cs32_enabled",
    "gdn_prefill_wy_cs32_reference",
    "gdn_prefill_wy_use_two_part_bf16",
    "is_sm89_or_sm121_device",
    "is_supported",
    "launch_sm89_gdn_prefill_wy",
    "load_gdn_prefill_wy_functions",
    "plan_sm89_gdn_prefill_wy",
    "prepare_gdn_prefill_wy_program",
    "run",
    "sm89_gdn_prefill_wy_out",
    "source_digest",
    "target_wy_capability",
]
