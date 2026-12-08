"""Native SM89 (Ada Lovelace) 512-thread preloaded-state multi-row GDN verify launcher.

Compiles ``sm89_gdn_preload.cu`` into a cached ELF64 ``sm_89`` cubin via
``nvcc --cubin``, loads it per CUDA device with ``cuModuleLoadData`` (captured
automatically by heliopause during CUDA graph export for ``CUDA_DISABLE_JIT=1``
serving), and launches via ``cuLaunchKernel`` on the active PyTorch CUDA stream.

Drop-in SM89 fast-path replacement for ``b12x.sequence.gdn_decode`` scalar-GDN
fused speculative verification (``K_dim = V_dim = 128``, ``W = 1..8``), with:
  - Line-1 hoisted ``ld.global.cs.v4.f32`` preload of FP32 ``S_0`` across 512
    threads (``8 wm x 2 wk``) overlapping DRAM latency behind conv/norm/WY setup.
  - 2-part BF16 residual-split ``mma.sync.aligned.m16n8k16`` with intra-CTA
    XOR-swizzled ``ksplit`` reduction in SMEM (zero global ``ys_buf``, zero
    global atomics, zero PTX register spills).
  - Full TP2 (``value_heads=16, key_heads=8``) and TP4 (``value_heads=8,
    key_heads=4``) support, ``B = 1..64+``, ``W = 1..8``, and exact ``b12x``
    ``state_indices`` / ``accepted_tokens`` / ``is_prefilling`` / padding
    (``slot == -1`` or ``null_state_index``) semantics.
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
from b12x.attention.paged._sm89_paged_decode import (
    Sm89CubinProgram,
    is_sm89_device,
    target_sm89_capability,
)

_SOURCE = Path(__file__).with_name("sm89_gdn_preload.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_KERNELS = (
    "sm89_gdn_preload_verify_sm89",
    "sm89_gdn_qk_conv_state_commit_sm89",
)

# Bit-flag constants matching sm89_gdn_preload.cu
_FLAG_CONV_W_F32 = 1 << 0
_FLAG_ALOG_F32 = 1 << 1
_FLAG_DTBIAS_F32 = 1 << 2
_FLAG_NORMW_F32 = 1 << 3
_FLAG_IDX_I64 = 1 << 4
_FLAG_SILU_GATE = 1 << 5
_FLAG_ROUND_NORM = 1 << 6
_FLAG_ACCEPTED_SCOL = 1 << 7
_FLAG_COMMIT_QK_CONV = 1 << 8

_SM89_GDN_PRELOAD_CONTRACT = None


def sm89_gdn_preload_enabled() -> bool:
    """Return True unless ``B12X_SM89_GDN_PRELOAD`` explicitly disables the fast path."""
    raw = os.environ.get("B12X_SM89_GDN_PRELOAD", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def is_supported(
    device: object = None,
    *,
    key_heads: int,
    value_heads: int,
    columns: int,
    record_width: int,
    speculative_tokens: int,
    gate_activation: str = "silu",
    state_dtype: str | torch.dtype = "float32",
    state_stride: int | None = None,
    state_ptr: int | None = None,
) -> bool:
    """Return True iff the SM89 512-thread preloaded-state GDN verify kernel supports this geometry."""
    if not sm89_gdn_preload_enabled():
        return False
    if not is_sm89_device(device):
        return False
    cap = target_sm89_capability(device)
    if cap != (8, 9):
        return False
    if (
        int(key_heads) <= 0
        or int(value_heads) <= 0
        or (int(value_heads) % int(key_heads)) != 0
    ):
        return False
    if not 1 <= int(columns) <= 8:
        return False
    if not int(columns) <= int(record_width) <= 16:
        return False
    if not 1 <= int(speculative_tokens) <= 15:
        return False
    if int(speculative_tokens) + 1 < int(columns):
        return False
    if gate_activation not in ("silu", "sigmoid"):
        return False
    sd = str(state_dtype).removeprefix("torch.")
    if sd != "float32":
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
    raise RuntimeError("nvcc not found; required to compile sm89_gdn_preload.cu")


def source_digest() -> str:
    """Return a stable short SHA-256 digest of ``sm89_gdn_preload.cu``."""
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:24]


def compile_sm89_gdn_preload_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    """Compile (or load from disk cache) an ELF64 cubin for ``sm89_gdn_preload.cu``."""
    capability = (int(capability[0]), int(capability[1]))
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing SM89 GDN preload CUDA source: {_SOURCE}")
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
    out_path = cache_root / f"gdn_preload_{arch}_{digest}.cubin"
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


def prepare_sm89_gdn_preload_program(
    device: object = None,
    *,
    name: str = "sm89_gdn_preload",
) -> Sm89CubinProgram:
    """Compile (unless planning) and return an ownership-safe SM89 program carrier."""
    cap = target_sm89_capability(device)
    arch = f"sm_{cap[0]}{cap[1]}"
    if not planning():
        compile_sm89_gdn_preload_cubin(cap)
    return Sm89CubinProgram(name=name, arch=arch, digest=source_digest())


def load_sm89_gdn_preload_functions(device: torch.device | int) -> dict[str, object]:
    """Load the SM89 GDN preload cubin into the device primary context via ``cuModuleLoadData``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        _ = torch.cuda.current_stream(ordinal)
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_sm89_gdn_preload_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(sm89_gdn_preload)")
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
    _check_cu(res, "cuLaunchKernel(sm89_gdn_preload)")


# ---------------------------------------------------------------------------
# First-Class PreparationSession Plan & Dynamic Binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sm89GdnPreloadQuery:
    """Declarative geometry of a native SM89 preloaded-state scalar-GDN verify plan."""

    key_heads: int
    value_heads: int
    window: int
    record_width: int
    max_speculative_tokens: int
    max_seqs: int
    max_tokens: int
    null_state_index: int | None
    gate_activation: str
    round_normalized: bool
    input_row_stride: int
    conv_strides: tuple[int, int]
    weight_dtype: str
    norm_dtype: str
    a_log_dtype: str
    dt_bias_dtype: str
    state_indices_dtype: str


@dataclass(frozen=True)
class _PreparedSm89GdnPreloadState:
    """Picklable prepared state (retains zero unpicklable CUfunction handles)."""

    query: Sm89GdnPreloadQuery
    program: Sm89CubinProgram
    device: torch.device


def _sm89_gdn_preload_contract():
    global _SM89_GDN_PRELOAD_CONTRACT
    if _SM89_GDN_PRELOAD_CONTRACT is None:
        from b12x.preparation import make_fixed_contract

        _SM89_GDN_PRELOAD_CONTRACT = make_fixed_contract(
            component_id="sequence.sm89_gdn_preload",
            query_type=Sm89GdnPreloadQuery,
            backend="sm89_cubin",
        )
    return _SM89_GDN_PRELOAD_CONTRACT


def _compile_sm89_gdn_preload(device_ordinal: int) -> Sm89CubinProgram:
    """Importable compile factory for ``plan_sm89_gdn_preload`` (runs in CompilePool)."""
    return prepare_sm89_gdn_preload_program(int(device_ordinal))


def plan_sm89_gdn_preload(
    gdn_query,
    conv_plan,
    *,
    conv_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    conv_state: torch.Tensor,
    round_normalized: bool = True,
    record_width: int | None = None,
    dependencies: tuple[str, ...] = (),
):
    """Declare a first-class ``PreparationSession`` Plan for SM89 preloaded-state GDN verify."""
    from b12x._lib.compile_plan import attach_programs
    from b12x._lib.compile_pool import CompileJob
    from b12x.preparation import MemoryRequirements
    from b12x.preparation.types import custom_plan

    cq = conv_plan.query
    eff_record_width = (
        int(gdn_query.state_index_columns) if record_width is None else int(record_width)
    )
    if (
        gdn_query.value_heads <= 0
        or gdn_query.key_heads <= 0
        or gdn_query.value_heads % gdn_query.key_heads != 0
        or gdn_query.state_dtype != "float32"
        or not gdn_query.qk_l2norm
        or gdn_query.gate_activation not in ("sigmoid", "silu")
    ):
        raise ValueError(
            "SM89 preloaded-state GDN verify requires divisible heads, FP32 state, Q/K norm, and sigmoid/silu gate"
        )
    expected_channels = (2 * gdn_query.key_heads + gdn_query.value_heads) * 128
    if (
        cq.mode != "decode"
        or cq.max_speculative_tokens < 1
        or cq.max_speculative_tokens > 15
        or cq.kernel_size != 4
        or cq.dilation != 1
        or cq.channels != expected_channels
        or not cq.round_before_silu
    ):
        raise ValueError(
            f"SM89 preloaded-state GDN verify requires decode conv k=4, d=1, {expected_channels} channels, BF16 rounding"
        )
    if not 1 <= int(gdn_query.state_index_columns) <= 8:
        raise ValueError("SM89 preloaded-state GDN verify requires window in [1, 8]")
    if not int(gdn_query.state_index_columns) <= eff_record_width <= 16:
        raise ValueError("SM89 preloaded-state GDN verify requires record_width in [window, 16]")
    if cq.max_speculative_tokens + 1 < int(gdn_query.state_index_columns):
        raise ValueError("SM89 preloaded-state GDN verify requires conv window covering verify window")
    if conv_weight.stride() != (4, 1) or norm_weight.stride() != (1,):
        raise ValueError("SM89 preloaded-state GDN verify requires contiguous conv and norm weights")
    for label, dt in (
        ("conv_weight", conv_weight.dtype),
        ("norm_weight", norm_weight.dtype),
    ):
        if dt not in (torch.bfloat16, torch.float32):
            raise TypeError(f"SM89 GDN preload {label} must be bfloat16 or float32, got {dt}")
    for label, dt_name in (
        ("A_log", gdn_query.a_log_dtype),
        ("dt_bias", gdn_query.dt_bias_dtype),
    ):
        if dt_name not in ("bfloat16", "float32"):
            raise TypeError(f"SM89 GDN preload {label} must be bfloat16 or float32, got {dt_name}")
    if gdn_query.state_indices_dtype not in ("int32", "int64"):
        raise TypeError(
            f"SM89 GDN preload state_indices must be int32 or int64, got {gdn_query.state_indices_dtype}"
        )

    conv_strides = (int(conv_state.stride(1)), int(conv_state.stride(2)))
    query = Sm89GdnPreloadQuery(
        key_heads=int(gdn_query.key_heads),
        value_heads=int(gdn_query.value_heads),
        window=int(gdn_query.state_index_columns),
        record_width=eff_record_width,
        max_speculative_tokens=int(cq.max_speculative_tokens),
        max_seqs=int(gdn_query.max_seqs),
        max_tokens=int(gdn_query.max_tokens),
        null_state_index=gdn_query.null_state_index,
        gate_activation=str(gdn_query.gate_activation),
        round_normalized=bool(round_normalized),
        input_row_stride=int(cq.input_row_stride),
        conv_strides=conv_strides,
        weight_dtype=str(conv_weight.dtype).removeprefix("torch."),
        norm_dtype=str(norm_weight.dtype).removeprefix("torch."),
        a_log_dtype=str(gdn_query.a_log_dtype),
        dt_bias_dtype=str(gdn_query.dt_bias_dtype),
        state_indices_dtype=str(gdn_query.state_indices_dtype),
    )
    contract = _sm89_gdn_preload_contract()
    device = conv_state.device

    def compile_jobs(_config, _detected_device):
        # nvcc cubin compilation is synchronous and disk-cached inside materialize();
        # Sm89CubinProgram is a raw ELF carrier rather than a b12x __b12x_programs__
        # CompilePool carrier.
        return ()

    def materialize(_selection, detected_device):
        dev = torch.device("cuda", detected_device.ordinal)
        program = prepare_sm89_gdn_preload_program(dev)
        # Pre-load CUmodule outside CUDA graph capture without storing CUfunction on state.
        load_sm89_gdn_preload_functions(dev)
        state = _PreparedSm89GdnPreloadState(query=query, program=program, device=dev)
        return attach_programs(state, program)

    return custom_plan(
        contract=contract,
        query=query,
        device=device,
        dependencies=tuple(dependencies),
        compile_jobs=compile_jobs,
        memory_requirements=lambda _config, _device: MemoryRequirements(),
        materialize=materialize,
    )


def _validate_scalars(scale: float | None, eps: float) -> tuple[float, float]:
    s = float(128**-0.5 if scale is None else scale)
    e = float(eps)
    if not (math.isfinite(s) and s > 0.0 and math.isfinite(e) and e > 0.0):
        raise ValueError("SM89 preloaded-state GDN verify requires finite positive scale and eps")
    return s, e


def _validate_shared_metadata(binding, conv) -> None:
    for name in ("query_start_loc", "num_accepted_tokens", "num_seqs", "num_tokens"):
        left, right = getattr(binding, name), getattr(conv, name)
        if (
            left.data_ptr() != right.data_ptr()
            or left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
            or left.stride() != right.stride()
        ):
            raise ValueError(
                f"SM89 GDN preload requires shared convolution/recovery {name}"
            )


def _validate_runtime_operands(binding, conv, query: Sm89GdnPreloadQuery) -> None:
    if getattr(conv, "conv_bias", None) is not None:
        raise ValueError("SM89 preloaded-state GDN verify does not support convolution bias")
    _validate_shared_metadata(binding, conv)
    dev = binding.output.device
    kh, vh = query.key_heads, query.value_heads
    conv_dim = (2 * kh + vh) * 128
    if conv.x.dtype != torch.bfloat16 or conv.x.ndim != 2 or conv.x.shape[1] != conv_dim or conv.x.stride(1) != 1:
        raise ValueError("SM89 GDN preload x must be BF16 [max_tokens, conv_dim] with unit inner stride")
    if conv.conv_weight.shape != (conv_dim, 4) or conv.conv_weight.stride() != (4, 1):
        raise ValueError("SM89 GDN preload conv_weight must be contiguous [conv_dim, 4]")
    if conv.conv_weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("SM89 GDN preload conv_weight must be bfloat16 or float32")
    if conv.conv_state.dtype != torch.bfloat16 or conv.conv_state.ndim != 3 or conv.conv_state.shape[1] != conv_dim:
        raise ValueError("SM89 GDN preload conv_state must be BF16 [slots, conv_dim, 3 + max_spec]")
    if conv.conv_state.shape[2] != 3 + query.max_speculative_tokens:
        raise ValueError("SM89 GDN preload conv_state depth differs from planned max_speculative_tokens")
    if conv.state_slot_ids.dtype != torch.int64 or conv.state_slot_ids.ndim != 1:
        raise ValueError("SM89 GDN preload state_slot_ids must be 1D int64")
    if conv.state_is_fresh.dtype not in (torch.bool, torch.uint8) or conv.state_is_fresh.ndim != 1:
        raise ValueError("SM89 GDN preload state_is_fresh must be 1D bool or uint8")
    if binding.num_accepted_tokens.dtype != torch.int32 or binding.query_start_loc.dtype != torch.int32:
        raise ValueError("SM89 GDN preload query_start_loc and num_accepted_tokens must be int32")
    if binding.num_seqs.dtype != torch.int32 or binding.num_tokens.dtype != torch.int32:
        raise ValueError("SM89 GDN preload num_seqs and num_tokens must be int32")
    if binding.state_indices.dtype not in (torch.int32, torch.int64) or binding.state_indices.ndim != 2:
        raise ValueError("SM89 GDN preload state_indices must be 2D int32 or int64")
    if binding.state_indices.stride(1) != 1 or binding.state_indices.shape[1] != query.window:
        raise ValueError("SM89 GDN preload state_indices must have unit inner stride and planned window")
    if binding.a.dtype != torch.bfloat16 or binding.b.dtype != torch.bfloat16:
        raise TypeError("SM89 GDN preload a and b must be bfloat16")
    if binding.A_log.dtype not in (torch.bfloat16, torch.float32) or not binding.A_log.is_contiguous():
        raise ValueError("SM89 GDN preload A_log must be contiguous bfloat16 or float32")
    if binding.dt_bias.dtype not in (torch.bfloat16, torch.float32) or not binding.dt_bias.is_contiguous():
        raise ValueError("SM89 GDN preload dt_bias must be contiguous bfloat16 or float32")
    if binding.norm_weight.dtype not in (torch.bfloat16, torch.float32) or binding.norm_weight.stride() != (1,):
        raise ValueError("SM89 GDN preload norm_weight must be contiguous bfloat16 or float32")
    if (
        binding.recurrent_state.dtype != torch.float32
        or binding.recurrent_state.ndim != 4
        or tuple(binding.recurrent_state.shape[1:]) != (vh, 128, 128)
        or binding.recurrent_state.stride()[1:] != (128 * 128, 128, 1)
    ):
        raise ValueError("SM89 GDN preload recurrent_state must be FP32 [slots, vh, 128, 128] with contiguous inner dims")
    if (binding.recurrent_state.stride(0) % 4) != 0 or (binding.recurrent_state.data_ptr() % 16) != 0:
        raise ValueError("SM89 GDN preload requires 16-byte aligned recurrent_state for ld.global.cs.v4")
    if (
        binding.output.dtype != torch.bfloat16
        or binding.output.ndim != 3
        or tuple(binding.output.shape[1:]) != (vh, 128)
        or binding.output.stride() != (vh * 128, 128, 1)
    ):
        raise ValueError("SM89 GDN preload output must be contiguous BF16 [max_tokens, vh, 128]")
    if binding.z.dtype != torch.bfloat16 or binding.z.ndim != 3 or tuple(binding.z.shape[1:]) != (vh, 128) or binding.z.stride(2) != 1:
        raise ValueError("SM89 GDN preload z must be BF16 [max_tokens, vh, 128] with unit inner stride")

    rw = query.record_width
    if binding.delta_cache is not None:
        if (
            binding.delta_cache.dtype != torch.float32
            or tuple(binding.delta_cache.shape[1:]) != (vh, rw, 128)
            or binding.delta_cache.stride()[1:] != (rw * 128, 128, 1)
        ):
            raise ValueError("SM89 GDN preload delta_cache has incompatible shape, dtype, or strides")
    if binding.keys_cache is not None:
        if (
            binding.keys_cache.dtype != torch.float32
            or tuple(binding.keys_cache.shape[1:]) != (kh, rw, 128)
            or binding.keys_cache.stride()[1:] != (rw * 128, 128, 1)
        ):
            raise ValueError("SM89 GDN preload keys_cache has incompatible shape, dtype, or strides")
    if binding.decay_cache is not None:
        if (
            binding.decay_cache.dtype != torch.float32
            or tuple(binding.decay_cache.shape[1:]) != (vh, rw)
            or binding.decay_cache.stride()[1:] != (rw, 1)
        ):
            raise ValueError("SM89 GDN preload decay_cache has incompatible shape, dtype, or strides")
    for name, tensor in (
        ("x", conv.x),
        ("conv_weight", conv.conv_weight),
        ("conv_state", conv.conv_state),
        ("a", binding.a),
        ("b", binding.b),
        ("recurrent_state", binding.recurrent_state),
        ("z", binding.z),
    ):
        if tensor.device != dev:
            raise ValueError(f"SM89 GDN preload {name} must reside on {dev}")


class Sm89GdnPreloadBinding:
    """Prepared SM89 512-thread preloaded-state scalar-GDN verify binding.

    Exposes the exact ``run`` / ``run_dynamic`` interface of ``FusedVerifyBinding``
    so ``PreparedGDN`` can dispatch seamlessly with zero graph-capture overhead.
    """

    def __init__(
        self,
        query: Sm89GdnPreloadQuery,
        device: torch.device,
        *,
        binding=None,
        conv=None,
    ) -> None:
        self.query = query
        self.device = device
        self.binding = binding
        self.conv = conv
        self.decay_mode = "scalar_gdn"
        self.implementation = "sm89_gdn_preload"

    def run(
        self,
        *,
        scale: float | None = None,
        lower_bound: float = -5.0,
        eps: float = 1e-6,
        is_prefilling: torch.Tensor | None = None,
        use_accepted_state_col: bool = False,
    ) -> torch.Tensor:
        if self.binding is None or self.conv is None:
            raise ValueError(
                "this SM89 GDN preload binding retains no preparation examples; use run_dynamic"
            )
        return self.run_dynamic(
            self.binding,
            self.conv,
            scale=scale,
            lower_bound=lower_bound,
            eps=eps,
            is_prefilling=is_prefilling,
            use_accepted_state_col=use_accepted_state_col,
        )

    def run_dynamic(
        self,
        binding,
        conv,
        *,
        scale: float | None = None,
        lower_bound: float = -5.0,
        eps: float = 1e-6,
        is_prefilling: torch.Tensor | None = None,
        use_accepted_state_col: bool = False,
    ) -> torch.Tensor:
        del lower_bound
        scale_f, eps_f = _validate_scalars(scale, eps)
        _validate_runtime_operands(binding, conv, self.query)

        capacity = int(binding.state_indices.shape[0])
        token_capacity = int(binding.output.shape[0])
        if capacity <= 0:
            return binding.output

        q = self.query
        group_size = q.value_heads // q.key_heads
        flags = 0
        if conv.conv_weight.dtype == torch.float32:
            flags |= _FLAG_CONV_W_F32
        if binding.A_log.dtype == torch.float32:
            flags |= _FLAG_ALOG_F32
        if binding.dt_bias.dtype == torch.float32:
            flags |= _FLAG_DTBIAS_F32
        if binding.norm_weight.dtype == torch.float32:
            flags |= _FLAG_NORMW_F32
        if binding.state_indices.dtype == torch.int64:
            flags |= _FLAG_IDX_I64
        if q.gate_activation == "silu":
            flags |= _FLAG_SILU_GATE
        if q.round_normalized:
            flags |= _FLAG_ROUND_NORM
        if use_accepted_state_col:
            flags |= _FLAG_ACCEPTED_SCOL
        if group_size == 1:
            flags |= _FLAG_COMMIT_QK_CONV

        pref_ptr = 0
        if is_prefilling is not None:
            if is_prefilling.dtype not in (torch.bool, torch.uint8) or is_prefilling.device != binding.output.device:
                raise ValueError("is_prefilling must be bool/uint8 on the operand device")
            pref_ptr = int(is_prefilling.data_ptr())

        delta_ptr = 0 if binding.delta_cache is None else int(binding.delta_cache.data_ptr())
        keys_ptr = 0 if binding.keys_cache is None else int(binding.keys_cache.data_ptr())
        decay_ptr = 0 if binding.decay_cache is None else int(binding.decay_cache.data_ptr())
        delta_stride = 0 if binding.delta_cache is None else int(binding.delta_cache.stride(0))
        keys_stride = 0 if binding.keys_cache is None else int(binding.keys_cache.stride(0))
        decay_stride = 0 if binding.decay_cache is None else int(binding.decay_cache.stride(0))
        null_idx = -1 if q.null_state_index is None else int(q.null_state_index)
        fresh_u8 = conv.state_is_fresh.view(torch.uint8)

        fns = load_sm89_gdn_preload_functions(self.device)
        with torch.cuda.device(self.device):
            stream_ptr = int(torch.cuda.current_stream(self.device).cuda_stream)
            _launch(
                fns["sm89_gdn_preload_verify_sm89"],
                (q.value_heads, capacity, 1),
                (512, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(conv.x.data_ptr()),
                    ctypes.c_uint64(conv.conv_weight.data_ptr()),
                    ctypes.c_uint64(conv.state_slot_ids.data_ptr()),
                    ctypes.c_uint64(fresh_u8.data_ptr()),
                    ctypes.c_uint64(binding.num_accepted_tokens.data_ptr()),
                    ctypes.c_uint64(pref_ptr),
                    ctypes.c_uint64(conv.conv_state.data_ptr()),
                    ctypes.c_uint64(binding.a.data_ptr()),
                    ctypes.c_uint64(binding.b.data_ptr()),
                    ctypes.c_uint64(binding.A_log.data_ptr()),
                    ctypes.c_uint64(binding.dt_bias.data_ptr()),
                    ctypes.c_uint64(binding.recurrent_state.data_ptr()),
                    ctypes.c_uint64(binding.query_start_loc.data_ptr()),
                    ctypes.c_uint64(binding.state_indices.data_ptr()),
                    ctypes.c_uint64(binding.num_seqs.data_ptr()),
                    ctypes.c_uint64(binding.num_tokens.data_ptr()),
                    ctypes.c_uint64(binding.output.data_ptr()),
                    ctypes.c_uint64(binding.z.data_ptr()),
                    ctypes.c_uint64(binding.norm_weight.data_ptr()),
                    ctypes.c_uint64(delta_ptr),
                    ctypes.c_uint64(keys_ptr),
                    ctypes.c_uint64(decay_ptr),
                    ctypes.c_int64(conv.x.stride(0)),
                    ctypes.c_int64(conv.conv_state.stride(0)),
                    ctypes.c_int64(conv.conv_state.stride(1)),
                    ctypes.c_int64(conv.conv_state.stride(2)),
                    ctypes.c_int64(binding.state_indices.stride(0)),
                    ctypes.c_int64(binding.recurrent_state.stride(0)),
                    ctypes.c_int64(delta_stride),
                    ctypes.c_int64(keys_stride),
                    ctypes.c_int64(decay_stride),
                    ctypes.c_int64(binding.a.stride(0)),
                    ctypes.c_int64(binding.a.stride(1)),
                    ctypes.c_int64(binding.b.stride(0)),
                    ctypes.c_int64(binding.b.stride(1)),
                    ctypes.c_int64(binding.z.stride(0)),
                    ctypes.c_int64(binding.z.stride(1)),
                    ctypes.c_int32(q.key_heads),
                    ctypes.c_int32(q.value_heads),
                    ctypes.c_int32(q.window),
                    ctypes.c_int32(q.record_width),
                    ctypes.c_int32(q.max_speculative_tokens),
                    ctypes.c_int32(capacity),
                    ctypes.c_int32(token_capacity),
                    ctypes.c_int64(null_idx),
                    ctypes.c_float(scale_f),
                    ctypes.c_float(eps_f),
                    ctypes.c_uint32(flags),
                ],
            )
            if group_size > 1:
                _launch(
                    fns["sm89_gdn_qk_conv_state_commit_sm89"],
                    (q.key_heads, capacity, 1),
                    (256, 1, 1),
                    stream_ptr,
                    [
                        ctypes.c_uint64(conv.x.data_ptr()),
                        ctypes.c_uint64(conv.state_slot_ids.data_ptr()),
                        ctypes.c_uint64(fresh_u8.data_ptr()),
                        ctypes.c_uint64(binding.num_accepted_tokens.data_ptr()),
                        ctypes.c_uint64(pref_ptr),
                        ctypes.c_uint64(conv.conv_state.data_ptr()),
                        ctypes.c_uint64(binding.query_start_loc.data_ptr()),
                        ctypes.c_uint64(binding.num_seqs.data_ptr()),
                        ctypes.c_int64(conv.x.stride(0)),
                        ctypes.c_int64(conv.conv_state.stride(0)),
                        ctypes.c_int64(conv.conv_state.stride(1)),
                        ctypes.c_int64(conv.conv_state.stride(2)),
                        ctypes.c_int32(q.key_heads),
                        ctypes.c_int32(q.max_speculative_tokens),
                        ctypes.c_int32(capacity),
                    ],
                )
        return binding.output


def prepare_sm89_gdn_preload(
    binding,
    conv,
    *,
    retain_examples: bool = False,
    plan=None,
    round_normalized: bool = True,
) -> Sm89GdnPreloadBinding:
    """Prepare an SM89 preloaded-state GDN verify binding from a prepared plan or examples."""
    if plan is not None:
        from b12x.preparation.types import require_prepared

        prepared = require_prepared(
            plan, "sequence.sm89_gdn_preload", binding.output.device
        )
        query = prepared.query
    else:
        vh = int(binding.output.shape[1])
        conv_dim = int(conv.x.shape[1])
        kh = (conv_dim // 128 - vh) // 2
        window = int(binding.state_indices.shape[1])
        record_width = (
            window if binding.delta_cache is None else int(binding.delta_cache.shape[2])
        )
        max_spec = int(conv.conv_state.shape[2]) - 3
        gate_act = getattr(binding, "gate_activation", "silu")
        null_idx = getattr(binding, "null_state_index", 0)
        query = Sm89GdnPreloadQuery(
            key_heads=kh,
            value_heads=vh,
            window=window,
            record_width=record_width,
            max_speculative_tokens=max_spec,
            max_seqs=int(binding.state_indices.shape[0]),
            max_tokens=int(binding.output.shape[0]),
            null_state_index=null_idx,
            gate_activation=gate_act,
            round_normalized=bool(round_normalized),
            input_row_stride=int(conv.x.stride(0)),
            conv_strides=(int(conv.conv_state.stride(1)), int(conv.conv_state.stride(2))),
            weight_dtype=str(conv.conv_weight.dtype).removeprefix("torch."),
            norm_dtype=str(binding.norm_weight.dtype).removeprefix("torch."),
            a_log_dtype=str(binding.A_log.dtype).removeprefix("torch."),
            dt_bias_dtype=str(binding.dt_bias.dtype).removeprefix("torch."),
            state_indices_dtype=str(binding.state_indices.dtype).removeprefix("torch."),
        )

    _validate_runtime_operands(binding, conv, query)
    if binding.output.device.type == "cuda":
        load_sm89_gdn_preload_functions(binding.output.device)
    return Sm89GdnPreloadBinding(
        query,
        binding.output.device,
        binding=binding if retain_examples else None,
        conv=conv if retain_examples else None,
    )


# ---------------------------------------------------------------------------
# Pure-PyTorch Mathematical References (Sequential & Algebraic WY Form)
# ---------------------------------------------------------------------------


def _bf16_round_f32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float32)


def _bf16_split_matmul(a_f32: torch.Tensor, b_t_f32: torch.Tensor) -> torch.Tensor:
    """Emulate 2-part BF16 residual-split Tensor-Core GEMM ``A @ B^T`` in PyTorch."""
    a_hi = _bf16_round_f32(a_f32)
    a_lo = _bf16_round_f32(a_f32 - a_hi)
    b_hi = _bf16_round_f32(b_t_f32)
    b_lo = _bf16_round_f32(b_t_f32 - b_hi)
    return (a_hi @ b_hi.T) + (a_lo @ b_hi.T) + (a_hi @ b_lo.T)


def sm89_gdn_preload_reference(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_slots: torch.Tensor,
    fresh: torch.Tensor,
    accepted: torch.Tensor,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor | int,
    num_tokens: torch.Tensor | int,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    key_heads: int,
    value_heads: int,
    record_width: int,
    gate_activation: str = "silu",
    round_normalized: bool = True,
    null_state_index: int | None = 0,
    scale: float | None = None,
    eps: float = 1e-6,
    is_prefilling: torch.Tensor | None = None,
    use_accepted_state_col: bool = False,
    use_wy_bf16_split: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/GPU PyTorch oracle matching ``sm89_gdn_preload_verify_sm89``.

    Returns ``(output, delta_cache, keys_cache, decay_cache, updated_conv_state)``.
    When ``use_wy_bf16_split=True``, uses the exact division-free WY + 2-part
    BF16 split algorithm executed by the SM89 CUDA kernel.
    """
    scale_f = float(128**-0.5 if scale is None else scale)
    eps_f = float(eps)
    group_size = value_heads // key_heads
    max_tokens = int(x.shape[0])
    max_seqs, window = map(int, state_indices.shape)
    state_cap = int(conv_state.shape[2])
    max_spec = state_cap - 3
    live_seqs = int(num_seqs.item()) if isinstance(num_seqs, torch.Tensor) else int(num_seqs)
    live_tokens = int(num_tokens.item()) if isinstance(num_tokens, torch.Tensor) else int(num_tokens)
    bounded_tokens = max(0, min(live_tokens, max_tokens))

    output = torch.zeros((max_tokens, value_heads, 128), dtype=torch.bfloat16, device=x.device)
    delta_out = torch.zeros((max_seqs, value_heads, record_width, 128), dtype=torch.float32, device=x.device)
    keys_out = torch.zeros((max_seqs, key_heads, record_width, 128), dtype=torch.float32, device=x.device)
    decay_out = torch.zeros((max_seqs, value_heads, record_width), dtype=torch.float32, device=x.device)
    cs_out = conv_state.clone()

    cw = conv_weight.float()
    nw = norm_weight.float()
    bf16_nw = norm_weight.dtype == torch.bfloat16

    for r in range(min(live_seqs, max_seqs)):
        start = int(query_start_loc[r].item())
        end = int(query_start_loc[r + 1].item())
        count = end - start
        if count <= 0:
            continue
        eff = min(count, window)
        acc_tok = int(accepted[r].item())
        is_pref = bool(is_prefilling[r].item()) if is_prefilling is not None else False
        rollback = 0 if is_pref else min(acc_tok - 1, max_spec)
        conv_slot = int(conv_slots[r].item())
        is_fresh = bool(fresh[r].item())

        # 1. Depthwise 4-tap short conv + SiLU
        conv_dim = (2 * key_heads + value_heads) * 128
        hist = torch.zeros((conv_dim, 3), dtype=torch.float32, device=x.device)
        if conv_slot >= 0 and not is_fresh:
            for p in range(3):
                sp = p + rollback
                if 0 <= sp < state_cap:
                    hist[:, p] = conv_state[conv_slot, :, sp].float()
        xr = x[start : start + count].float()  # [count, conv_dim]
        seq_cat = torch.cat([hist.T, xr], dim=0)  # [3 + count, conv_dim]
        conv_act = torch.zeros((eff, conv_dim), dtype=torch.float32, device=x.device)
        if conv_slot >= 0:
            for rel in range(eff):
                acc = (
                    seq_cat[rel] * cw[:, 0]
                    + seq_cat[rel + 1] * cw[:, 1]
                    + seq_cat[rel + 2] * cw[:, 2]
                    + seq_cat[rel + 3] * cw[:, 3]
                )
                c_bf = _bf16_round_f32(acc)
                conv_act[rel] = _bf16_round_f32(c_bf * torch.sigmoid(c_bf))
            # Update conv_state
            if not is_pref:
                cs_out[conv_slot, :, 0] = hist[:, 1].to(torch.bfloat16)
                cs_out[conv_slot, :, 1] = hist[:, 2].to(torch.bfloat16)
                cs_out[conv_slot, :, 2] = x[start]
                for cand in range(max_spec):
                    rel = cand + 1
                    cs_out[conv_slot, :, 3 + cand] = (
                        x[start + rel] if rel < count else torch.zeros_like(x[start])
                    )
            else:
                for p in range(3):
                    src_pos = p + count
                    if src_pos < 3:
                        cs_out[conv_slot, :, p] = hist[:, src_pos].to(torch.bfloat16)
                    else:
                        rel = src_pos - 3
                        cs_out[conv_slot, :, p] = (
                            x[start + rel] if rel < count else torch.zeros_like(x[start])
                        )
                for cand in range(max_spec):
                    cs_out[conv_slot, :, 3 + cand] = 0

        # 2. Recurrent state index
        state_col = min(max(acc_tok - 1, 0), window - 1) if use_accepted_state_col else 0
        source = int(state_indices[r, state_col].item())
        valid_state = (source >= 0) and (null_state_index is None or source != null_state_index)
        if not valid_state:
            output[start : start + eff].zero_()
            continue

        q_raw = conv_act[:, : key_heads * 128].view(eff, key_heads, 128)
        k_raw = conv_act[:, key_heads * 128 : 2 * key_heads * 128].view(eff, key_heads, 128)
        v_raw = conv_act[:, 2 * key_heads * 128 :].view(eff, value_heads, 128)

        q_norm = q_raw * torch.rsqrt(q_raw.square().sum(dim=-1, keepdim=True) + 1e-6) * scale_f
        k_norm = k_raw * torch.rsqrt(k_raw.square().sum(dim=-1, keepdim=True) + 1e-6)
        keys_out[r, :, :eff, :] = k_norm.permute(1, 0, 2)

        for vh in range(value_heads):
            kh = vh // group_size
            al = torch.exp(A_log[vh].float())
            db = dt_bias[vh].float()
            a_v = a[start : start + eff, vh].float() + db
            sp = torch.where(a_v <= 20.0, torch.log1p(torch.exp(a_v)), a_v)
            dec = torch.exp(-al * sp)  # [eff]
            beta = _bf16_round_f32(torch.sigmoid(b[start : start + eff, vh].float()))  # [eff]
            decay_out[r, vh, :eff] = dec

            s0 = recurrent_state[source, vh].float()  # [128, 128]
            q_h = q_norm[:, kh, :]  # [eff, 128]
            k_h = k_norm[:, kh, :]  # [eff, 128]
            v_h = v_raw[:, vh, :]   # [eff, 128]

            decoded = torch.zeros((eff, 128), dtype=torch.float32, device=x.device)
            if use_wy_bf16_split:
                u_mat = _bf16_split_matmul(s0, k_h)  # [128, eff]
                p_mat = _bf16_split_matmul(s0, q_h)  # [128, eff]
                g_init = torch.empty((eff,), dtype=torch.float32, device=x.device)
                m_mat = torch.zeros((eff, eff), dtype=torch.float32, device=x.device)
                a_mat = torch.zeros((eff, eff), dtype=torch.float32, device=x.device)
                for pos in range(eff):
                    g_acc = 1.0
                    for j in range(pos, -1, -1):
                        a_mat[pos, j] = g_acc * torch.dot(k_h[j], q_h[pos])
                        g_acc = g_acc * float(dec[j].item())
                    g_init[pos] = g_acc
                    g_acc_m = float(dec[pos].item())
                    for j in range(pos - 1, -1, -1):
                        m_mat[pos, j] = g_acc_m * torch.dot(k_h[j], k_h[pos])
                        g_acc_m = g_acc_m * float(dec[j].item())
                deltas = torch.zeros((eff, 128), dtype=torch.float32, device=x.device)
                for pos in range(eff):
                    dot_k = g_init[pos] * u_mat[:, pos]
                    for j in range(pos):
                        dot_k = dot_k + m_mat[pos, j] * deltas[j]
                    d_pos = (v_h[pos] - dot_k) * beta[pos]
                    deltas[pos] = d_pos
                    delta_out[r, vh, pos] = d_pos
                    o_pos = g_init[pos] * p_mat[:, pos]
                    for j in range(pos + 1):
                        o_pos = o_pos + a_mat[pos, j] * deltas[j]
                    decoded[pos] = _bf16_round_f32(o_pos)
            else:
                st = s0.clone()
                for pos in range(eff):
                    st = st * dec[pos]
                    d_pos = (v_h[pos] - st.mv(k_h[pos])) * beta[pos]
                    delta_out[r, vh, pos] = d_pos
                    st = st + d_pos.unsqueeze(1) * k_h[pos].unsqueeze(0)
                    decoded[pos] = _bf16_round_f32(st.mv(q_h[pos]))

            # 3. Gated RMSNorm
            inv_rms = torch.rsqrt(decoded.square().mean(dim=-1, keepdim=True) + eps_f)
            normed = decoded * inv_rms
            if round_normalized:
                normed = _bf16_round_f32(normed)
                weighted = _bf16_round_f32(normed * nw) if bf16_nw else (normed * nw)
            else:
                weighted = normed * nw
            z_h = z[start : start + eff, vh, :].float()
            gate = torch.sigmoid(z_h)
            if gate_activation == "silu":
                gate = gate * z_h
            output[start : start + eff, vh, :] = (weighted * gate).to(torch.bfloat16)

    if bounded_tokens < max_tokens:
        output[bounded_tokens:].zero_()
    return output, delta_out, keys_out, decay_out, cs_out


__all__ = [
    "Sm89CubinProgram",
    "Sm89GdnPreloadBinding",
    "Sm89GdnPreloadQuery",
    "compile_sm89_gdn_preload_cubin",
    "is_supported",
    "load_sm89_gdn_preload_functions",
    "plan_sm89_gdn_preload",
    "prepare_sm89_gdn_preload",
    "prepare_sm89_gdn_preload_program",
    "sm89_gdn_preload_enabled",
    "sm89_gdn_preload_reference",
    "source_digest",
]
