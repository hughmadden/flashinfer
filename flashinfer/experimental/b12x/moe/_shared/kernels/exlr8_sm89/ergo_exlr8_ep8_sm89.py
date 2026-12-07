"""Native SM89 (Ada) & SM120/SM121 (Blackwell) EXLR8-V2 (`mul1`) & ExLlamaV3 (`mcg`) EP4/EP8 MoE Kernel Wrapper.

Compiles ``ergo_exlr8_ep8_sm89.cu`` into a cached ELF64 cubin (``sm_89`` on Ada,
``sm_120a``/``sm_121a`` on Blackwell) via ``nvcc --cubin``, loads it per CUDA
device with ``cuModuleLoadData`` BEFORE CUDA graph capture, and launches via
``cuLaunchKernel``.

Supports BOTH:
  1. **KindlingAI EXLR8-V2 (`codebook="mul1"`, `0x83DCD12D`)** All-VRAM EP4/EP8:
     - ``w_up`` / ``w_dn`` separate tensors (`uint8 [E_local, slot_bytes]`)
     - ``signs_in`` (`int8 [H]`), ``up_su_block`` (`float16 [E_local, H/128]`)
     - ``svh_up`` (`float16 [E_local, I_full]`), ``suh_dn`` (`float16 [E_local, I_full]`)
     - ``svh_dn`` (`float16 [E_local, H]`), ``out_norm`` (`float32 [E_local, H]`)
  2. **Mia-AiLab ExLlamaV3 v1.2.0 (`codebook="mcg"`, `0xCBAC1FED`)** Asymmetric `<bits_up=2, bits_dn=3>`:
     - Shared FP16 ``suh_in`` (`float16 [H]`, bit-identical across all 256 experts in every layer!)
       with ``up_su_block=None``
     - Either separate All-VRAM ``w_up`` / ``w_dn`` OR unified **EP4/EP8 Elastic VMM v2** 20 MiB slab:
       ``w_slab`` (`uint8 [S, 20 MiB]`, `8 MiB up + 12 MiB dn` = exact 10x 2 MiB VMM granules),
       optional ``w_stage`` (`uint8 [C, 20 MiB]` VRAM cold stage for `slot <= -2`),
       optional ``w_host`` (`uint8 [E_local, 20 MiB]` pinned host DRAM fallback for `slot == -1`),
       ``expert_to_slot`` (`int32 [E_local]`), and ``active_slots`` (`int32 [1]`).

Env toggles (optional, for A/B benchmarking / KLD testing):
  - ``FLARE_ERGO_EXLR8_DECODE_MODE``: ``auto``, ``fp16``, or ``fp8``
  - ``FLARE_ERGO_EXLR8_PREFILL_ACC``: ``f32acc`` (SM120/EP4 default) or ``f16acc`` (SM89 EP8 default)
  - ``FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC``: override ``min(1.0, 3.0 / ep_size)`` route capacity fraction
  - ``FLARE_CUBIN_CACHE`` / ``B12X_SM89_CUBIN_CACHE``: cubin cache directory
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import cuda.bindings.driver as cu
import torch

_SOURCE = Path(__file__).with_name("ergo_exlr8_ep8_sm89.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}
_SM_COUNTS: dict[int, int] = {}
_CAPS: dict[int, tuple[int, int]] = {}
_PDL_ATTR_LIST: list[Any] | None = None
_SHARED_WORKSPACES: dict[tuple[int, int, int, int, int, int, int, bool], "Exlr8Ep8Workspace"] = {}

MAX_LOCAL_EXPERTS = 128
ERGO_RMS_EPS = 1e-12
ERGO_ROUTED_SCALE = 2.8284271247461903

_KERNELS: tuple[str, ...] = (
    # Unit-test tile decoders (mul1 & mcg)
    "exlr8_test_decode_tile_k2",
    "exlr8_test_decode_tile_k3",
    "exlr8_test_decode_tile_mcg_k2",
    "exlr8_test_decode_tile_mcg_k3",
    # Route grouping (All-VRAM & Elastic VMM v2)
    "exlr8_route_group_bm16",
    "exlr8_route_group_bm64",
    "exlr8_route_group_bm128",
    "exlr8_route_group_bm256",
    "exlr8_route_group_bm320",
    "exlr8_route_group_elastic_bm16",
    "exlr8_route_group_elastic_bm64",
    "exlr8_route_group_elastic_bm128",
    "exlr8_route_group_elastic_bm256",
    "exlr8_route_group_elastic_bm320",
    # Per-token input prep (shared int8 signs & shared F16 suh)
    "exlr8_up_prep_fp16",
    "exlr8_up_prep_fp8",
    "exlr8_up_prep_f16suh_fp16",
    "exlr8_up_prep_f16suh_fp8",
    # Split-K epilogues
    "exlr8_sk_epilogue_up_fp16",
    "exlr8_sk_epilogue_up_fp8",
    "exlr8_sk_epilogue_down",
    # Decode FP16 (mul1)
    "exlr8_dec_up_k2_fp16_br1",
    "exlr8_dec_up_k2_fp16_br1_sk",
    "exlr8_dec_up_k2_fp16_br2",
    "exlr8_dec_down_k2_fp16_br1",
    "exlr8_dec_down_k2_fp16_br1_sk",
    "exlr8_dec_down_k2_fp16_br2",
    "exlr8_dec_up_k3_fp16_br1",
    "exlr8_dec_up_k3_fp16_br1_sk",
    "exlr8_dec_up_k3_fp16_br2",
    "exlr8_dec_down_k3_fp16_br1",
    "exlr8_dec_down_k3_fp16_br1_sk",
    "exlr8_dec_down_k3_fp16_br2",
    # Decode FP16 (mcg: exact FP16 decode, 0 E4M3 weight quant loss!)
    "exlr8_dec_up_mcg_k2_fp16_br1",
    "exlr8_dec_up_mcg_k2_fp16_br1_sk",
    "exlr8_dec_up_mcg_k2_fp16_br2",
    "exlr8_dec_down_mcg_k2_fp16_br1",
    "exlr8_dec_down_mcg_k2_fp16_br1_sk",
    "exlr8_dec_down_mcg_k2_fp16_br2",
    "exlr8_dec_up_mcg_k3_fp16_br1",
    "exlr8_dec_up_mcg_k3_fp16_br1_sk",
    "exlr8_dec_up_mcg_k3_fp16_br2",
    "exlr8_dec_down_mcg_k3_fp16_br1",
    "exlr8_dec_down_mcg_k3_fp16_br1_sk",
    "exlr8_dec_down_mcg_k3_fp16_br2",
    # Decode FP16 persistent + inline L2-atomic split-K (mul1 & mcg)
    "exlr8_dec_up_k2_fp16_br1_p",
    "exlr8_dec_up_k2_fp16_br1_sk_p",
    "exlr8_dec_down_k2_fp16_br1_p",
    "exlr8_dec_down_k2_fp16_br1_sk_p",
    "exlr8_dec_up_k3_fp16_br1_p",
    "exlr8_dec_up_k3_fp16_br1_sk_p",
    "exlr8_dec_down_k3_fp16_br1_p",
    "exlr8_dec_down_k3_fp16_br1_sk_p",
    "exlr8_dec_up_mcg_k2_fp16_br1_p",
    "exlr8_dec_up_mcg_k2_fp16_br1_sk_p",
    "exlr8_dec_down_mcg_k2_fp16_br1_p",
    "exlr8_dec_down_mcg_k2_fp16_br1_sk_p",
    "exlr8_dec_up_mcg_k3_fp16_br1_p",
    "exlr8_dec_up_mcg_k3_fp16_br1_sk_p",
    "exlr8_dec_down_mcg_k3_fp16_br1_p",
    "exlr8_dec_down_mcg_k3_fp16_br1_sk_p",
    # Decode FP8 P16 zero-SHFL (mul1)
    "exlr8_dec_up_k2_fp8_br1",
    "exlr8_dec_up_k2_fp8_br1_sk",
    "exlr8_dec_up_k2_fp8_br2",
    "exlr8_dec_down_k2_fp8_br1",
    "exlr8_dec_down_k2_fp8_br1_sk",
    "exlr8_dec_down_k2_fp8_br2",
    "exlr8_dec_up_k3_fp8_br1",
    "exlr8_dec_up_k3_fp8_br1_sk",
    "exlr8_dec_up_k3_fp8_br2",
    "exlr8_dec_down_k3_fp8_br1",
    "exlr8_dec_down_k3_fp8_br1_sk",
    "exlr8_dec_down_k3_fp8_br2",
    # Decode FP8 P16 zero-SHFL (mcg)
    "exlr8_dec_up_mcg_k2_fp8_br1",
    "exlr8_dec_up_mcg_k2_fp8_br1_sk",
    "exlr8_dec_up_mcg_k2_fp8_br2",
    "exlr8_dec_down_mcg_k2_fp8_br1",
    "exlr8_dec_down_mcg_k2_fp8_br1_sk",
    "exlr8_dec_down_mcg_k2_fp8_br2",
    "exlr8_dec_up_mcg_k3_fp8_br1",
    "exlr8_dec_up_mcg_k3_fp8_br1_sk",
    "exlr8_dec_up_mcg_k3_fp8_br2",
    "exlr8_dec_down_mcg_k3_fp8_br1",
    "exlr8_dec_down_mcg_k3_fp8_br1_sk",
    "exlr8_dec_down_mcg_k3_fp8_br2",
    # Decode FP8 persistent + inline L2-atomic split-K (mul1 & mcg)
    "exlr8_dec_up_k2_fp8_br1_p",
    "exlr8_dec_up_k2_fp8_br1_sk_p",
    "exlr8_dec_down_k2_fp8_br1_p",
    "exlr8_dec_down_k2_fp8_br1_sk_p",
    "exlr8_dec_up_k3_fp8_br1_p",
    "exlr8_dec_up_k3_fp8_br1_sk_p",
    "exlr8_dec_down_k3_fp8_br1_p",
    "exlr8_dec_down_k3_fp8_br1_sk_p",
    "exlr8_dec_up_mcg_k2_fp8_br1_p",
    "exlr8_dec_up_mcg_k2_fp8_br1_sk_p",
    "exlr8_dec_down_mcg_k2_fp8_br1_p",
    "exlr8_dec_down_mcg_k2_fp8_br1_sk_p",
    "exlr8_dec_up_mcg_k3_fp8_br1_p",
    "exlr8_dec_up_mcg_k3_fp8_br1_sk_p",
    "exlr8_dec_down_mcg_k3_fp8_br1_p",
    "exlr8_dec_down_mcg_k3_fp8_br1_sk_p",
    # EP4/EP8 Local finalize (fast zero-barrier split-H & legacy fallback)
    "exlr8_ep8_local_finalize_fast_bf16",
    "exlr8_ep8_local_finalize_bf16",
    # Prefill (mul1 & mcg, K=2 & K=3)
    *(
        f"exlr8_prefill_{proj}{cb}_k{k}_bm{bm}_{acc}"
        for cb in ("", "_mcg")
        for k in (2, 3)
        for proj in ("up", "down")
        for bm in (64, 128, 256, 320)
        for acc in ("f16acc", "f32acc")
    ),
)


def prefill_dyn_smem_bytes(bits: int, bm: int) -> int:
    """Exact dynamic shared-memory size in bytes for exlr8_prefill_* kernels."""
    blk_bytes = 64 * (8 * bits) * 4  # 4096 (K2) or 6144 (K3)
    if bm <= 256:
        # sm_tok[bm] + sm_asc[2][bm] + sm_wraw[2] + sm_b (16 KiB) + sm_a[2]
        return bm * 12 + 2 * blk_bytes + 16384 + 2 * bm * 128
    # BM=320: sm_tok[bm] + sm_asc[bm] + sm_wraw[1] + sm_b (16 KiB) + sm_a[1] (66 KiB <= 99 KiB)
    return bm * 8 + blk_bytes + 16384 + bm * 128


DYN_SMEM_BYTES: dict[str, int] = {}
for _cb in ("", "_mcg"):
    for _k in (2, 3):
        for _bm in (64, 128, 256, 320):
            _sz = prefill_dyn_smem_bytes(_k, _bm)
            for _proj in ("up", "down"):
                for _acc in ("f16acc", "f32acc"):
                    DYN_SMEM_BYTES[f"exlr8_prefill_{_proj}{_cb}_k{_k}_bm{_bm}_{_acc}"] = _sz


def repack_exl3_trellis_up(trellis: torch.Tensor) -> torch.Tensor:
    """Repack ExLlamaV3 ``up_proj.trellis`` ``[K/16, N/16, 16*bits]`` -> SM89 grouped 1D uint8."""
    k16, n16, w16 = (int(x) for x in trellis.shape)
    if k16 % 8 != 0 or n16 % 8 != 0:
        raise ValueError(f"trellis tile dims must be multiples of 8, got {tuple(trellis.shape)}")
    return (
        trellis.reshape(k16 // 8, 8, n16 // 8, 8, w16)
        .permute(2, 0, 1, 3, 4)
        .contiguous()
        .view(torch.uint8)
        .reshape(-1)
    )


def repack_exl3_trellis_down(trellis: torch.Tensor) -> torch.Tensor:
    """Repack ExLlamaV3 ``down_proj.trellis`` ``[K/16, N/16, 16*bits]`` -> SM89 item128 1D uint8."""
    k16, n16, w16 = (int(x) for x in trellis.shape)
    if k16 % 8 != 0 or n16 % 8 != 0:
        raise ValueError(f"trellis tile dims must be multiples of 8, got {tuple(trellis.shape)}")
    return (
        trellis.reshape(k16 // 8, 8, n16 // 8, 8, w16)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view(torch.uint8)
        .reshape(-1)
    )


def pack_exl3_elastic_slab(up_trellis: torch.Tensor, dn_trellis: torch.Tensor) -> torch.Tensor:
    """Pack one ExLlamaV3 expert into a contiguous Elastic VMM v2 slab ``[up | dn]`` (20 MiB for K2/K3)."""
    return torch.cat((repack_exl3_trellis_up(up_trellis), repack_exl3_trellis_down(dn_trellis)), dim=0)


def _check_cu(res: Any, label: str) -> None:
    status = res[0] if isinstance(res, tuple) else res
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with CUresult={status}")


def find_nvcc() -> str:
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
    raise RuntimeError("nvcc not found")


def cubin_arch_for_capability(capability: tuple[int, int]) -> str:
    """Return nvcc ``-arch=`` target: ``sm_{M}{m}a`` for SM120+, ``sm_{M}{m}`` below SM120."""
    major, minor = int(capability[0]), int(capability[1])
    if (major, minor) >= (12, 0):
        return f"sm_{major}{minor}a"
    return f"sm_{major}{minor}"


def cubin_cache_dir() -> Path:
    """Resolve cubin cache root honoring FLARE_CUBIN_CACHE then B12X_SM89_CUBIN_CACHE."""
    raw = (
        os.environ.get("FLARE_CUBIN_CACHE", "").strip()
        or os.environ.get("B12X_SM89_CUBIN_CACHE", "").strip()
    )
    if raw:
        return Path(raw)
    return Path.home() / ".cache" / "b12x_sm89_cubins"


def _device_sm_count(device: torch.device | int) -> int | None:
    if not torch.cuda.is_available():
        return None
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _SM_COUNTS.get(ordinal)
    if cached is not None:
        return cached
    count = int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
    _SM_COUNTS[ordinal] = count
    return count


def _resolve_ep_size(
    ep_size: int | None,
    e_local: int,
    global_to_local: torch.Tensor | None = None,
) -> int:
    if ep_size is not None:
        val = int(ep_size)
        if val <= 0:
            raise ValueError(f"ep_size must be positive, got {ep_size}")
        return val
    if global_to_local is not None and e_local in (32, 64, 128, 256):
        n_global = int(global_to_local.shape[0])
        if n_global >= e_local and n_global % e_local == 0:
            return n_global // e_local
    if e_local == 64:
        return 4
    return 8


def compile_exlr8_ep8_cubin(capability: tuple[int, int] = (8, 9), *, force: bool = False) -> bytes:
    cap = (int(capability[0]), int(capability[1]))
    if not force:
        cached = _CUBIN_CACHE.get(cap)
        if cached is not None:
            return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing EXLR8 EP8 CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    arch = cubin_arch_for_capability(cap)
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]

    cache_root = cubin_cache_dir()
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"ergo_exlr8_ep8_{arch}_{digest}.cubin"
    if not force and out_path.is_file():
        data = out_path.read_bytes()
        if data.startswith(b"\x7fELF"):
            _CUBIN_CACHE[cap] = data
            return data

    tmp_path = cache_root / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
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
            raise RuntimeError(f"nvcc failed for {arch}:\n{exc.stderr}") from exc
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
    _CUBIN_CACHE[cap] = data
    return data


def load_exlr8_ep8_functions(device: torch.device | int, *, force: bool = False) -> dict[str, object]:
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    if not force and ordinal in _MODULES:
        return _MODULES[ordinal][1]
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        _device_sm_count(ordinal)
        cubin = compile_exlr8_ep8_cubin(cap, force=force)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(ergo_exlr8_ep8_sm89)")
        fns: dict[str, object] = {}
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            smem_req = DYN_SMEM_BYTES.get(name, 0)
            if smem_req > 49152:
                r3 = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_req,
                )
                _check_cu(r3, f"cuFuncSetAttribute({name}, smem={smem_req})")
            fns[name] = fn
        _MODULES[ordinal] = (mod, fns)
        return fns


def _device_capability(device: torch.device | int) -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _CAPS.get(ordinal)
    if cached is not None:
        return cached
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
    _CAPS[ordinal] = cap
    return cap


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    return default


def _pdl_enabled(device: torch.device | int) -> bool:
    if not hasattr(cu, "cuLaunchKernelEx") or not hasattr(cu, "CUlaunchConfig"):
        return False
    cap = _device_capability(device)
    if cap is None or cap < (9, 0):
        return False
    return _env_flag("FLARE_ERGO_EXLR8_PDL", default=(cap >= (12, 0)))


def _persistent_enabled(sm_count: int | None) -> bool:
    # Blackwell GigaThread 2D grid has 0.0 us early-exit overhead and beats persistent
    # loops by 14-33 us across M=1..128; dedicated _p persistent + inline-SK kernels
    # remain opt-in via FLARE_ERGO_EXLR8_PERSISTENT=1.
    _ = sm_count
    return _env_flag("FLARE_ERGO_EXLR8_PERSISTENT", default=False)


def _persistent_cta_count(sm_count: int | None) -> int:
    raw = os.environ.get("FLARE_ERGO_EXLR8_PERSISTENT_CTAS", "").strip()
    if raw:
        val = int(raw)
        if val > 0:
            return val
    return max(1, int(sm_count or 188) * 6)


def _inline_sk_enabled(max_tokens: int) -> bool:
    # Single-wave small-M decode (M<=4) wins with inline L2-atomic split-K (eliminates
    # both dummy CTAs and sk_epilogue launches with zero multi-wave __threadfence stalls);
    # multi-wave decode keeps persistent 1D exact-work dispatch with separate sk_epilogue.
    return _env_flag("FLARE_ERGO_EXLR8_INLINE_SK", default=(max_tokens <= 4))


def _fast_finalize_enabled(max_tokens: int) -> bool:
    # Zero-barrier split-H finalize wins 1.6-3.2x for M<512; at M>=512 (prefill)
    # 1 CTA/token already saturates 188 SMs without extra route_sq_blocks traffic.
    return _env_flag("FLARE_ERGO_EXLR8_FAST_FINALIZE", default=(max_tokens < 512))


def _finalize_grid_block(max_tokens: int, hidden: int, sm_count: int | None) -> tuple[int, int]:
    """Select (h_splits, block_threads) for zero-barrier split-H local_finalize_fast_bf16."""
    n_br = hidden // 128
    total_vec4 = hidden // 4
    raw = os.environ.get("FLARE_ERGO_EXLR8_FINALIZE_HSPLITS", "").strip()
    if raw:
        want_splits = max(1, int(raw))
    elif max_tokens <= 16:
        want_splits = 16
    elif max_tokens <= 64:
        want_splits = 8
    elif max_tokens <= 128:
        want_splits = 2
    else:
        want_splits = 1

    # Ensure h_splits divides total_vec4 cleanly and keeps n_iters <= 4
    h_splits = min(want_splits, max(1, n_br))
    while h_splits > 1 and (total_vec4 % h_splits != 0):
        h_splits -= 1
    vec4_per_split = (total_vec4 + h_splits - 1) // h_splits
    if vec4_per_split <= 128:
        bdim = 128
    elif vec4_per_split <= 256:
        bdim = 256
    elif vec4_per_split <= 1024 and h_splits >= 2:
        bdim = 256
    else:
        bdim = 512
    # Guarantee n_iters = ceil(vec4_per_split / bdim) <= 4
    while (vec4_per_split + bdim - 1) // bdim > 4 and h_splits < total_vec4:
        h_splits *= 2
        vec4_per_split = (total_vec4 + h_splits - 1) // h_splits
    return h_splits, bdim


_LAUNCH_TLS = threading.local()
_VOID_P_ARRAY_TYPES: dict[int, Any] = {}


def _get_pdl_attrs() -> list[Any]:
    global _PDL_ATTR_LIST
    if _PDL_ATTR_LIST is None:
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        _PDL_ATTR_LIST = [attr]
    return _PDL_ATTR_LIST


def _get_thread_pdl_config() -> Any:
    cfg = getattr(_LAUNCH_TLS, "pdl_cfg", None)
    if cfg is None:
        cfg = cu.CUlaunchConfig()
        attrs = _get_pdl_attrs()
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        cfg.gridDimZ = 1
        cfg.blockDimY = 1
        cfg.blockDimZ = 1
        _LAUNCH_TLS.pdl_cfg = cfg
        _LAUNCH_TLS.pdl_attrs = attrs
    return cfg


def _get_thread_cu_stream(stream_ptr: int) -> Any:
    key = int(stream_ptr)
    if getattr(_LAUNCH_TLS, "stream_key", None) != key:
        _LAUNCH_TLS.stream_key = key
        _LAUNCH_TLS.cu_stream = cu.CUstream(key)
    return _LAUNCH_TLS.cu_stream


def _launch(
    fn: object,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    c_args: list,
    *,
    smem_bytes: int = 0,
    use_pdl: bool = False,
) -> None:
    n_args = len(c_args)
    arr_t = _VOID_P_ARRAY_TYPES.get(n_args)
    if arr_t is None:
        arr_t = ctypes.c_void_p * n_args
        _VOID_P_ARRAY_TYPES[n_args] = arr_t
    arr = arr_t(*(ctypes.addressof(a) for a in c_args))
    cu_stream = _get_thread_cu_stream(stream_ptr)
    if use_pdl:
        cfg = _get_thread_pdl_config()
        cfg.gridDimX = int(grid[0])
        cfg.gridDimY = int(grid[1])
        if grid[2] != cfg.gridDimZ:
            cfg.gridDimZ = int(grid[2])
        cfg.blockDimX = int(block[0])
        if block[1] != cfg.blockDimY:
            cfg.blockDimY = int(block[1])
        if block[2] != cfg.blockDimZ:
            cfg.blockDimZ = int(block[2])
        cfg.sharedMemBytes = int(smem_bytes)
        cfg.hStream = cu_stream
        res = cu.cuLaunchKernelEx(cfg, fn, ctypes.cast(arr, ctypes.c_void_p).value, 0)
        _check_cu(res, "cuLaunchKernelEx(PDL)")
        return
    res = cu.cuLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(smem_bytes),
        cu_stream,
        ctypes.cast(arr, ctypes.c_void_p).value,
        0,
    )
    _check_cu(res, "cuLaunchKernel")


def _ptr(t: torch.Tensor | None) -> ctypes.c_uint64:
    return ctypes.c_uint64(0 if t is None else t.data_ptr())


def decode_tiles_gpu(
    tiles_u32: torch.Tensor,
    bits: int,
    *,
    codebook: str = "mul1",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run bit-exact tile decoder verification kernel on GPU.

    Args:
        tiles_u32: ``[n_tiles, 8*bits]`` uint32 (or int32) on CUDA.
        bits: ``2`` or ``3``.
        codebook: ``"mul1"`` or ``"mcg"``.

    Returns:
        ``(out_fp16_f32, out_p16_e4m3_f32, out_contig4_e4m3_f32)`` each ``[n_tiles, 16_n, 16_k]`` float32.
    """
    if bits not in (2, 3):
        raise ValueError(f"bits must be 2 or 3, got {bits}")
    if codebook not in ("mul1", "mcg"):
        raise ValueError(f"codebook must be mul1 or mcg, got {codebook!r}")
    tiles_c = tiles_u32.contiguous()
    n_tiles = int(tiles_c.shape[0])
    dev = tiles_c.device
    fns = load_exlr8_ep8_functions(dev)
    out_fp16 = torch.empty((n_tiles, 16, 16), dtype=torch.float32, device=dev)
    out_c4 = torch.empty((n_tiles, 16, 16), dtype=torch.uint8, device=dev)
    out_mma = torch.empty((n_tiles, 16, 16), dtype=torch.uint8, device=dev)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    cb_tag = "_mcg" if codebook == "mcg" else ""
    _launch(
        fns[f"exlr8_test_decode_tile{cb_tag}_k{bits}"],
        (n_tiles, 1, 1),
        (32, 1, 1),
        stream_ptr,
        [_ptr(tiles_c), _ptr(out_fp16), _ptr(out_c4), _ptr(out_mma), ctypes.c_uint32(n_tiles)],
    )
    return (
        out_fp16,
        out_c4.view(torch.float8_e4m3fn).float(),
        out_mma.view(torch.float8_e4m3fn).float(),
    )


def max_tasks_bound(max_tokens: int, top_k: int, e_local: int, bm: int, r_cap: int | None = None) -> int:
    r_lim = int(r_cap) if r_cap is not None else max_tokens * top_k
    return max(1, min(r_lim, e_local + (r_lim + bm - 1) // bm))


def default_prefill_r_cap(max_tokens: int, top_k: int, ep_size: int = 8) -> int:
    """EP route capacity for prefill (1.0 for EP<=4 so 0 routes drop; min(1.0, 3.0 / ep_size) for EP>4)."""
    eff_ep = int(ep_size)
    if eff_ep <= 0:
        raise ValueError(f"ep_size must be positive, got {ep_size}")
    full = max_tokens * top_k
    if max_tokens <= 128:
        return full
    default_frac = 1.0 if eff_ep <= 4 else min(1.0, 3.0 / float(eff_ep))
    env_raw = os.environ.get("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC")
    frac = float(env_raw) if env_raw is not None and env_raw.strip() != "" else default_frac
    if frac >= 1.0:
        return full
    cap = int((full * frac) + 63) // 64 * 64
    return max(min(full, 1024), min(full, cap))


class Exlr8Ep8Workspace:
    """Static preallocated scratch buffers (100% CUDA Graph capture safe; supports E_local <= 128)."""

    def __init__(
        self,
        *,
        device: torch.device,
        max_tokens: int,
        top_k: int = 8,
        hidden: int = 8192,
        inter: int = 4096,
        e_local: int = 32,
        max_ksplit: int = 8,
        r_cap: int | None = None,
        fp8_only: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.max_tokens = int(max_tokens)
        self.top_k = int(top_k)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.e_local = int(e_local)
        if self.e_local <= 0 or self.e_local > MAX_LOCAL_EXPERTS:
            raise ValueError(f"e_local must be in 1..{MAX_LOCAL_EXPERTS}, got {self.e_local}")
        self.max_ksplit = int(max_ksplit)
        self.fp8_only = bool(fp8_only)
        self.r_cap = int(r_cap if r_cap is not None else max_tokens * top_k)

        n_bc_h = hidden // 128
        n_bc_i = inter // 128
        max_tasks = max_tasks_bound(max_tokens, top_k, self.e_local, 16, r_cap=self.r_cap)

        self.sorted_ridx = torch.empty((self.r_cap,), dtype=torch.int32, device=device)
        self.route_to_pos = torch.empty((max_tokens * top_k,), dtype=torch.int32, device=device)
        self.tasks = torch.empty((max_tasks, 4), dtype=torch.int32, device=device)
        self.num_tasks = torch.empty((1,), dtype=torch.uint32, device=device)
        self.num_local_routes = torch.empty((1,), dtype=torch.uint32, device=device)
        self.overflow_cnt = torch.zeros((1,), dtype=torch.uint32, device=device)

        rot_dtype = torch.uint8 if self.fp8_only else torch.uint16
        self.x_rot_buf = torch.empty((max_tokens, hidden), dtype=rot_dtype, device=device)
        self.x_sc = torch.empty((max_tokens, n_bc_h), dtype=torch.float32, device=device)

        self.act_rot_buf = torch.empty((self.r_cap, inter), dtype=rot_dtype, device=device)
        self.act_sc = torch.empty((self.r_cap, n_bc_i), dtype=torch.float32, device=device)

        self.down_out_bf16 = torch.empty((self.r_cap, hidden), dtype=torch.bfloat16, device=device)
        self.route_sq_blocks = torch.empty((self.r_cap, n_bc_h), dtype=torch.float32, device=device)

        if max_ksplit > 1 and max_tokens <= 128:
            self.sk_buf: torch.Tensor | None = torch.empty(
                (self.r_cap * max_ksplit, max(hidden, inter)), dtype=torch.float32, device=device
            )
            # Zero-initialized inline L2-atomic split-K arrival counters (self-resetting to 0, CUDA Graph safe!)
            self.sk_done: torch.Tensor | None = torch.zeros(
                (max_tasks * max(n_bc_h, n_bc_i),), dtype=torch.int32, device=device
            )
        else:
            self.sk_buf = None
            self.sk_done = None

        self.out_bf16 = torch.empty((max_tokens, hidden), dtype=torch.bfloat16, device=device)

    @property
    def x_rot_u16(self) -> torch.Tensor:
        return self.x_rot_buf

    @property
    def act_rot_u16(self) -> torch.Tensor:
        return self.act_rot_buf


def get_shared_workspace(
    *,
    device: torch.device,
    max_tokens: int,
    top_k: int = 8,
    hidden: int = 8192,
    inter: int = 4096,
    e_local: int = 32,
    max_ksplit: int = 8,
    r_cap: int | None = None,
    fp8_only: bool = False,
) -> Exlr8Ep8Workspace:
    dev = torch.device(device)
    if dev.type == "cuda":
        ordinal = dev.index if dev.index is not None else torch.cuda.current_device()
        target_dev = torch.device(f"cuda:{ordinal}")
    else:
        ordinal = -1
        target_dev = dev
    eff_r_cap = int(r_cap if r_cap is not None else max_tokens * top_k)
    key = (ordinal, int(max_tokens), int(top_k), int(hidden), int(inter), int(e_local), eff_r_cap, bool(fp8_only))
    ws = _SHARED_WORKSPACES.get(key)
    if ws is None or (max_ksplit > ws.max_ksplit and max_tokens <= 128):
        ws = Exlr8Ep8Workspace(
            device=target_dev,
            max_tokens=max_tokens,
            top_k=top_k,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            max_ksplit=max_ksplit,
            r_cap=eff_r_cap,
            fp8_only=fp8_only,
        )
        _SHARED_WORKSPACES[key] = ws
    return ws


def select_default_plan(
    max_tokens: int,
    bits: int,
    *,
    bits_up: int | None = None,
    bits_dn: int | None = None,
    codebook: str = "mul1",
    ep_size: int = 8,
    sm_count: int | None = None,
) -> dict[str, Any]:
    """Dispatch policy for SM89 EP8 (RTX 4090 D) and Blackwell SM120 (188 SMs) / EP4 (E_local=64)."""
    eff_bits_max = max(bits if bits_up is None else bits_up, bits if bits_dn is None else bits_dn)
    dec_env = os.environ.get("FLARE_ERGO_EXLR8_DECODE_MODE", "auto").strip().lower()
    acc_env_raw = os.environ.get("FLARE_ERGO_EXLR8_PREFILL_ACC")
    acc_env = "" if acc_env_raw is None else acc_env_raw.strip().lower()

    use_sm120_ep4 = (int(ep_size) == 4) or (sm_count is not None and int(sm_count) >= 160)
    if use_sm120_ep4:
        prefill_mode_sm120 = "prefill_f16acc" if acc_env == "f16acc" else "prefill_f32acc"
        if max_tokens <= 4:
            # Wave 2.1 CUDA-Graph L2-cold ablation: 8/4 beats 16/8 by -6.1 us/L (+10.3%) at M=1
            # and -3.2 us/L at M=2 while halving sk_buf VRAM.
            mode = "dec_fp8" if dec_env == "fp8" else "dec_fp16"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 8, "ksplit_dn": 4, "quant_cap": 64.0}
        if max_tokens <= 16:
            # 4/4 ties 8/4 at M=9 (315.5 us) with half the up sk_buf traffic and beats 4/2 at M=9 (-10 us) & M=16 (-7 us).
            mode = "dec_fp8" if dec_env == "fp8" else "dec_fp16"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 4, "quant_cap": 64.0}
        if max_tokens <= 36:
            # Lossless dec_fp16 (cos=1.000000) beats 4/1 & 4/2 on 128-thread S=3/S=2 up to B4 W9 (M=36).
            mode = "dec_fp8" if dec_env == "fp8" else "dec_fp16"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 2, "ksplit_dn": 1, "quant_cap": 64.0}
        if max_tokens <= 64:
            # 128-thread S=3 K2 dec_fp8 with ks=2/1 beats 1/1 (-3..6 us) and dec_fp16 (-43 us) at M=64.
            mode = "dec_fp16" if dec_env == "fp16" else "dec_fp8"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 2, "ksplit_dn": 1, "quant_cap": 64.0}
        if max_tokens <= 128:
            # Wave 2.1 CUDA-Graph L2-cold ablation: 1/1 beats 2/1 at M=128 (-3..7 us/L) and eliminates sk_epilogue_up.
            mode = "dec_fp16" if dec_env == "fp16" else "dec_fp8"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
        if max_tokens <= 512:
            return {"mode": "dec_fp8", "bm": 16, "br": 2, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
        if max_tokens <= 1024:
            return {"mode": prefill_mode_sm120, "bm": 64, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
        if max_tokens <= 2048:
            return {"mode": prefill_mode_sm120, "bm": 128, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
        # M > 2048 (incl. 4096 prefill chunks): DBUF_A bm=256 beats bm=128 by -42..48 ms/63L (+12..14%)
        return {"mode": prefill_mode_sm120, "bm": 256, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}

    prefill_mode = "prefill_f32acc" if acc_env == "f32acc" else "prefill_f16acc"

    if codebook == "mul1":
        if max_tokens <= 8:
            mode = "dec_fp8" if dec_env == "fp8" else "dec_fp16"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 8, "ksplit_dn": 4, "quant_cap": 64.0}
        if max_tokens <= 36:
            if eff_bits_max == 3 and dec_env != "fp8":
                return {"mode": "dec_fp16", "bm": 16, "br": 1, "ksplit_up": 8, "ksplit_dn": 4, "quant_cap": 64.0}
            mode = "dec_fp16" if dec_env == "fp16" else "dec_fp8"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 2, "quant_cap": 64.0}
        if max_tokens <= 128:
            mode = "dec_fp16" if dec_env == "fp16" else "dec_fp8"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 2, "quant_cap": 64.0}
    else:
        if max_tokens <= 9:
            mode = "dec_fp8" if dec_env == "fp8" else "dec_fp16"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 8, "ksplit_dn": 4, "quant_cap": 64.0}
        # For MCG, dec_fp16 decodes exact FP16 in 28 ALU ops (vs 32 for E4M3), matching/beating dec_fp8
        # up to T<=64 while delivering cos=0.999998 (0 weight quant loss). At 65<=T<=128, dec_fp8 with
        # ksplit=(2,2) unlocks 2x m16n8k32 throughput and saves 128 MiB/GPU sk_buf (M-06).
        default_mid_dec = "dec_fp16" if codebook == "mcg" else "dec_fp8"
        if max_tokens <= 16:
            mode = "dec_fp16" if dec_env == "fp16" else ("dec_fp8" if dec_env == "fp8" else default_mid_dec)
            if mode == "dec_fp16":
                return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 4, "quant_cap": 64.0}
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
        if max_tokens <= 64:
            mode = "dec_fp16" if dec_env == "fp16" else ("dec_fp8" if dec_env == "fp8" else default_mid_dec)
            if mode == "dec_fp16":
                return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 2, "quant_cap": 64.0}
            if eff_bits_max == 2 and max_tokens <= 32:
                return {"mode": mode, "bm": 16, "br": 2, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 2, "quant_cap": 64.0}
        if max_tokens <= 128:
            if codebook == "mcg" and dec_env != "fp16":
                return {"mode": "dec_fp8", "bm": 16, "br": 1, "ksplit_up": 2, "ksplit_dn": 2, "quant_cap": 64.0}
            mode = "dec_fp16" if dec_env == "fp16" else "dec_fp8"
            return {"mode": mode, "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 2, "quant_cap": 64.0}
    if max_tokens <= 512:
        return {"mode": "dec_fp8", "bm": 16, "br": 2, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
    if max_tokens <= 2048:
        return {"mode": prefill_mode, "bm": 64, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
    if max_tokens <= 5120:
        return {"mode": prefill_mode, "bm": 256, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
    return {"mode": prefill_mode, "bm": 320, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}


def run_exlr8_ep8_moe(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w_up: torch.Tensor | None = None,
    w_dn: torch.Tensor | None = None,
    signs_in: torch.Tensor | None = None,
    up_su_block: torch.Tensor | None = None,
    suh_in: torch.Tensor | None = None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor | None,
    bits: int = 2,
    bits_up: int | None = None,
    bits_dn: int | None = None,
    codebook: str = "mul1",
    w_slab: torch.Tensor | None = None,
    w_stage: torch.Tensor | None = None,
    w_host: torch.Tensor | None = None,
    w_up_stage: torch.Tensor | None = None,
    w_dn_stage: torch.Tensor | None = None,
    w_up_host: torch.Tensor | None = None,
    w_dn_host: torch.Tensor | None = None,
    expert_to_slot: torch.Tensor | None = None,
    active_slots: torch.Tensor | None = None,
    max_slots: int | None = None,
    d_counts: torch.Tensor | None = None,
    workspace: Exlr8Ep8Workspace | None = None,
    valid_tokens: torch.Tensor | None = None,
    shared_partial: torch.Tensor | None = None,
    out_bf16: torch.Tensor | None = None,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
    mode: str = "auto",
    bm: int | None = None,
    br: int | None = None,
    ksplit_up: int | None = None,
    ksplit_dn: int | None = None,
    quant_cap: float = 64.0,
    ep_size: int | None = None,
    sm_count: int | None = None,
) -> torch.Tensor:
    """Execute one full EP4/EP8 EXLR8 (`mul1`) or ExLlamaV3 (`mcg`) MoE layer on SM89/SM120.

    Supports both All-VRAM separate ``w_up``/``w_dn`` and EP4/EP8 Elastic VMM v2 unified
    ``w_slab`` (`[S, 20 MiB]`) + optional ``w_stage`` (`slot <= -2`) + ``w_host`` (`slot == -1`).
    """
    eff_bits_up = int(bits if bits_up is None else bits_up)
    eff_bits_dn = int(bits if bits_dn is None else bits_dn)
    if eff_bits_up not in (2, 3) or eff_bits_dn not in (2, 3):
        raise ValueError(f"bits_up/bits_dn must be 2 or 3, got {eff_bits_up}/{eff_bits_dn}")
    if codebook not in ("mul1", "mcg"):
        raise ValueError(f"codebook must be mul1 or mcg, got {codebook!r}")
    if suh_in is None and signs_in is None:
        raise ValueError("either suh_in (shared F16) or signs_in (shared int8) must be provided")

    dev = hidden.device
    max_tokens, H = int(hidden.shape[0]), int(hidden.shape[1])
    top_k = int(topk_ids.shape[1])
    e_local = int(svh_up.shape[0])
    if e_local <= 0 or e_local > MAX_LOCAL_EXPERTS:
        raise ValueError(f"e_local must be in 1..{MAX_LOCAL_EXPERTS}, got {e_local}")
    I = int(svh_up.shape[1])
    eff_ep_size = _resolve_ep_size(ep_size, e_local, global_to_local)
    eff_sm_count = _device_sm_count(dev) if sm_count is None else int(sm_count)

    if w_slab is not None:
        w_up_buf = w_slab
        w_dn_buf = w_slab
        slab_bytes = int(w_slab.shape[1])
        if slab_bytes % 4 != 0:
            raise ValueError(f"w_slab row bytes must be multiple of 4, got {slab_bytes}")
        up_bytes = (I * H * eff_bits_up) // 8
        dn_bytes = (H * I * eff_bits_dn) // 8
        if slab_bytes < up_bytes + dn_bytes:
            raise ValueError(f"w_slab row bytes {slab_bytes} < up_bytes+dn_bytes ({up_bytes + dn_bytes})")
        slab_words = slab_bytes // 4
        up_off_words = 0
        dn_off_words = up_bytes // 4
        eff_max_slots = int(w_slab.shape[0]) if max_slots is None else int(max_slots)
    else:
        if w_up is None or w_dn is None:
            raise ValueError("must provide either w_slab or both w_up and w_dn")
        w_up_buf = w_up
        w_dn_buf = w_dn
        slab_words = 0
        up_off_words = 0
        dn_off_words = 0
        eff_max_slots = int(w_up.shape[0]) if max_slots is None else int(max_slots)

    plan = select_default_plan(
        max_tokens,
        eff_bits_up,
        bits_up=eff_bits_up,
        bits_dn=eff_bits_dn,
        codebook=codebook,
        ep_size=eff_ep_size,
        sm_count=eff_sm_count,
    )
    eff_mode = plan["mode"] if mode == "auto" else mode
    eff_bm = int(plan["bm"] if bm is None else bm)
    eff_br = int(plan["br"] if br is None else br)
    eff_ku = int(plan["ksplit_up"] if ksplit_up is None else ksplit_up)
    eff_kd = int(plan["ksplit_dn"] if ksplit_dn is None else ksplit_dn)

    if eff_mode in ("dec_fp16", "dec_fp8"):
        eff_bm = 16
        if eff_br not in (1, 2):
            raise ValueError(f"decode br must be 1 or 2, got {eff_br}")
        if eff_br == 2 and (eff_ku > 1 or eff_kd > 1):
            raise ValueError("br=2 does not support ksplit > 1")
    elif eff_mode in ("prefill_f16acc", "prefill_f32acc"):
        if eff_bm not in (64, 128, 256, 320):
            raise ValueError(f"prefill bm must be 64, 128, 256, or 320, got {eff_bm}")
        eff_ku = 1
        eff_kd = 1
    else:
        raise ValueError(f"unknown mode {eff_mode!r}")

    fp8_only_ws = eff_mode != "dec_fp16" and max_tokens > 128
    if workspace is None:
        workspace = get_shared_workspace(
            device=dev,
            max_tokens=max_tokens,
            top_k=top_k,
            hidden=H,
            inter=I,
            e_local=e_local,
            max_ksplit=max(eff_ku, eff_kd, 1),
            fp8_only=fp8_only_ws,
        )
    if eff_mode == "dec_fp16" and workspace.fp8_only:
        raise ValueError("dec_fp16 requires fp8_only=False workspace")
    if out_bf16 is None:
        out_bf16 = workspace.out_bf16[:max_tokens]

    fns = load_exlr8_ep8_functions(dev)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream

    n_br_up = I // 128
    n_br_dn = H // 128
    n_bc_h = H // 128
    r_cap = int(getattr(workspace, "r_cap", workspace.sorted_ridx.shape[0]))
    ws_tasks_cap = int(workspace.tasks.shape[0])
    max_tasks = min(ws_tasks_cap, max_tasks_bound(max_tokens, top_k, e_local, eff_bm, r_cap=r_cap))
    overflow_cnt = getattr(workspace, "overflow_cnt", None)
    route_sq_blocks = getattr(workspace, "route_sq_blocks", None)
    sk_done = getattr(workspace, "sk_done", None)
    cb_tag = "_mcg" if codebook == "mcg" else ""
    use_pdl = _pdl_enabled(dev)
    use_persistent = _persistent_enabled(eff_sm_count)
    p_ctas = _persistent_cta_count(eff_sm_count) if use_persistent else 0
    use_fast_finalize = _fast_finalize_enabled(max_tokens) and (route_sq_blocks is not None) and (H % 128 == 0)
    dn_sq_out = route_sq_blocks if use_fast_finalize else None
    sk_epi_warps = 2 if (eff_sm_count is not None and int(eff_sm_count) >= 160) else 8
    allow_inline_sk = use_persistent and _inline_sk_enabled(max_tokens)
    use_inline_sk_up = (
        allow_inline_sk
        and (eff_ku > 1)
        and (sk_done is not None)
        and (int(sk_done.numel()) >= max_tasks * n_br_up)
    )
    use_inline_sk_dn = (
        allow_inline_sk
        and (eff_kd > 1)
        and (sk_done is not None)
        and (int(sk_done.numel()) >= max_tasks * n_br_dn)
    )

    # 1. Route grouping (All-VRAM or Elastic VMM v2, E-01 bounds-guarded)
    use_elastic_rg = (expert_to_slot is not None) or (active_slots is not None) or (d_counts is not None)
    if use_elastic_rg:
        _launch(
            fns[f"exlr8_route_group_elastic_bm{eff_bm}"],
            (1, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(topk_ids),
                _ptr(global_to_local),
                _ptr(valid_tokens),
                _ptr(expert_to_slot),
                _ptr(active_slots),
                _ptr(d_counts),
                _ptr(workspace.sorted_ridx),
                _ptr(workspace.route_to_pos),
                _ptr(workspace.tasks),
                _ptr(workspace.num_tasks),
                _ptr(workspace.num_local_routes),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(eff_max_slots),
                ctypes.c_uint32(r_cap),
                ctypes.c_uint32(max_tasks),
                _ptr(overflow_cnt),
            ],
            use_pdl=use_pdl,
        )
    else:
        _launch(
            fns[f"exlr8_route_group_bm{eff_bm}"],
            (1, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(topk_ids),
                _ptr(global_to_local),
                _ptr(valid_tokens),
                _ptr(workspace.sorted_ridx),
                _ptr(workspace.route_to_pos),
                _ptr(workspace.tasks),
                _ptr(workspace.num_tasks),
                _ptr(workspace.num_local_routes),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(r_cap),
                ctypes.c_uint32(max_tasks),
                _ptr(overflow_cnt),
            ],
            use_pdl=use_pdl,
        )

    # 2. Shared-input per-token prep (shared F16 suh_in for Mia-AiLab EXL3, or shared int8 signs_in for EXLR8)
    prep_grid_x = (n_bc_h + 7) // 8
    use_f16suh = suh_in is not None
    eff_up_su_block = None if use_f16suh else up_su_block
    if eff_mode == "dec_fp16":
        prep_name = "exlr8_up_prep_f16suh_fp16" if use_f16suh else "exlr8_up_prep_fp16"
        _launch(
            fns[prep_name],
            (prep_grid_x, max_tokens, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(hidden),
                _ptr(suh_in if use_f16suh else signs_in),
                _ptr(valid_tokens),
                _ptr(workspace.x_rot_buf),
                _ptr(workspace.x_sc),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(H),
            ],
            use_pdl=use_pdl,
        )
    else:
        prep_name = "exlr8_up_prep_f16suh_fp8" if use_f16suh else "exlr8_up_prep_fp8"
        _launch(
            fns[prep_name],
            (prep_grid_x, max_tokens, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(hidden),
                _ptr(suh_in if use_f16suh else signs_in),
                _ptr(valid_tokens),
                _ptr(workspace.x_rot_buf),
                _ptr(workspace.x_sc),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(H),
                ctypes.c_float(float(quant_cap)),
            ],
            use_pdl=use_pdl,
        )

    eff_up_stage = w_stage if w_slab is not None else w_up_stage
    eff_dn_stage = w_stage if w_slab is not None else w_dn_stage
    eff_up_host = w_host if w_slab is not None else w_up_host
    eff_dn_host = w_host if w_slab is not None else w_dn_host
    up_elastic_tail = [
        _ptr(eff_up_stage),
        _ptr(eff_up_host),
        ctypes.c_uint64(slab_words),
        ctypes.c_uint64(up_off_words),
    ]
    dn_elastic_tail = [
        _ptr(eff_dn_stage),
        _ptr(eff_dn_host),
        ctypes.c_uint64(slab_words),
        ctypes.c_uint64(dn_off_words),
    ]

    # 3. UP & DOWN projections
    if eff_mode == "dec_fp16":
        if eff_ku > 1:
            assert workspace.sk_buf is not None, "workspace.sk_buf required for ksplit > 1"
            if use_inline_sk_up:
                up_grid = (min(max_tasks * n_br_up * eff_ku, p_ctas), 1, 1)
                _launch(
                    fns[f"exlr8_dec_up{cb_tag}_k{eff_bits_up}_fp16_br1_sk_p"],
                    up_grid,
                    (256, 1, 1),
                    stream_ptr,
                    [
                        _ptr(w_up_buf),
                        _ptr(eff_up_su_block),
                        _ptr(svh_up),
                        _ptr(suh_dn),
                        _ptr(workspace.x_rot_buf),
                        _ptr(workspace.x_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_ku),
                        *up_elastic_tail,
                        _ptr(workspace.sk_buf),
                        _ptr(sk_done),
                        ctypes.c_uint32(1),
                    ],
                    use_pdl=use_pdl,
                )
            else:
                up_sfx = "_p" if use_persistent else ""
                up_grid = (min(max_tasks * n_br_up * eff_ku, p_ctas), 1, 1) if use_persistent else (n_br_up * eff_ku, max_tasks, 1)
                up_block = (256, 1, 1) if use_persistent else (128, 1, 1)
                _launch(
                    fns[f"exlr8_dec_up{cb_tag}_k{eff_bits_up}_fp16_br1_sk{up_sfx}"],
                    up_grid,
                    up_block,
                    stream_ptr,
                    [
                        _ptr(w_up_buf),
                        _ptr(eff_up_su_block),
                        _ptr(svh_up),
                        _ptr(suh_dn),
                        _ptr(workspace.x_rot_buf),
                        _ptr(workspace.x_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_ku),
                        *up_elastic_tail,
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(1 if use_persistent else 0),
                    ],
                    use_pdl=use_pdl,
                )
                _launch(
                    fns["exlr8_sk_epilogue_up_fp16"],
                    ((n_br_up + sk_epi_warps - 1) // sk_epi_warps, max_tasks, 1),
                    (sk_epi_warps * 32, 1, 1),
                    stream_ptr,
                    [
                        _ptr(workspace.sk_buf),
                        _ptr(svh_up),
                        _ptr(suh_dn),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(eff_ku),
                    ],
                    use_pdl=use_pdl,
                )
        else:
            up_grps = (n_br_up + eff_br - 1) // eff_br
            up_p = use_persistent and (eff_br == 1)
            up_sfx = "_p" if up_p else ""
            up_grid = (min(max_tasks * up_grps, p_ctas), 1, 1) if up_p else (up_grps, max_tasks, 1)
            up_block = (128, 1, 1) if (eff_br == 1 and not up_p) else (256, 1, 1)
            _launch(
                fns[f"exlr8_dec_up{cb_tag}_k{eff_bits_up}_fp16_br{eff_br}{up_sfx}"],
                up_grid,
                up_block,
                stream_ptr,
                [
                    _ptr(w_up_buf),
                    _ptr(eff_up_su_block),
                    _ptr(svh_up),
                    _ptr(suh_dn),
                    _ptr(workspace.x_rot_buf),
                    _ptr(workspace.x_sc),
                    _ptr(workspace.sorted_ridx),
                    _ptr(workspace.tasks),
                    _ptr(workspace.num_tasks),
                    _ptr(workspace.act_rot_buf),
                    _ptr(workspace.act_sc),
                    ctypes.c_uint32(I),
                    ctypes.c_uint32(H),
                    ctypes.c_uint32(top_k),
                    ctypes.c_uint32(1),
                    *up_elastic_tail,
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint32(1 if up_p else 0),
                ],
                use_pdl=use_pdl,
            )

        if eff_kd > 1:
            assert workspace.sk_buf is not None, "workspace.sk_buf required for ksplit > 1"
            if use_inline_sk_dn:
                dn_grid = (min(max_tasks * n_br_dn * eff_kd, p_ctas), 1, 1)
                _launch(
                    fns[f"exlr8_dec_down{cb_tag}_k{eff_bits_dn}_fp16_br1_sk_p"],
                    dn_grid,
                    (256, 1, 1),
                    stream_ptr,
                    [
                        _ptr(w_dn_buf),
                        ctypes.c_uint64(0),
                        _ptr(svh_dn),
                        ctypes.c_uint64(0),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.down_out_bf16),
                        _ptr(dn_sq_out),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_kd),
                        *dn_elastic_tail,
                        _ptr(workspace.sk_buf),
                        _ptr(sk_done),
                        ctypes.c_uint32(1),
                    ],
                    use_pdl=use_pdl,
                )
            else:
                dn_sfx = "_p" if use_persistent else ""
                dn_grid = (min(max_tasks * n_br_dn * eff_kd, p_ctas), 1, 1) if use_persistent else (n_br_dn * eff_kd, max_tasks, 1)
                dn_block = (256, 1, 1) if use_persistent else (128, 1, 1)
                _launch(
                    fns[f"exlr8_dec_down{cb_tag}_k{eff_bits_dn}_fp16_br1_sk{dn_sfx}"],
                    dn_grid,
                    dn_block,
                    stream_ptr,
                    [
                        _ptr(w_dn_buf),
                        ctypes.c_uint64(0),
                        _ptr(svh_dn),
                        ctypes.c_uint64(0),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_kd),
                        *dn_elastic_tail,
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(1 if use_persistent else 0),
                    ],
                    use_pdl=use_pdl,
                )
                _launch(
                    fns["exlr8_sk_epilogue_down"],
                    ((n_br_dn + sk_epi_warps - 1) // sk_epi_warps, max_tasks, 1),
                    (sk_epi_warps * 32, 1, 1),
                    stream_ptr,
                    [
                        _ptr(workspace.sk_buf),
                        _ptr(svh_dn),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.down_out_bf16),
                        _ptr(dn_sq_out),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(eff_kd),
                    ],
                    use_pdl=use_pdl,
                )
        else:
            dn_grps = (n_br_dn + eff_br - 1) // eff_br
            dn_p = use_persistent and (eff_br == 1)
            dn_sfx = "_p" if dn_p else ""
            dn_grid = (min(max_tasks * dn_grps, p_ctas), 1, 1) if dn_p else (dn_grps, max_tasks, 1)
            dn_block = (128, 1, 1) if (eff_br == 1 and not dn_p) else (256, 1, 1)
            _launch(
                fns[f"exlr8_dec_down{cb_tag}_k{eff_bits_dn}_fp16_br{eff_br}{dn_sfx}"],
                dn_grid,
                dn_block,
                stream_ptr,
                [
                    _ptr(w_dn_buf),
                    ctypes.c_uint64(0),
                    _ptr(svh_dn),
                    ctypes.c_uint64(0),
                    _ptr(workspace.act_rot_buf),
                    _ptr(workspace.act_sc),
                    _ptr(workspace.sorted_ridx),
                    _ptr(workspace.tasks),
                    _ptr(workspace.num_tasks),
                    _ptr(workspace.down_out_bf16),
                    _ptr(dn_sq_out),
                    ctypes.c_uint32(H),
                    ctypes.c_uint32(I),
                    ctypes.c_uint32(top_k),
                    ctypes.c_uint32(1),
                    *dn_elastic_tail,
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint32(1 if dn_p else 0),
                ],
                use_pdl=use_pdl,
            )

    elif eff_mode == "dec_fp8":
        if eff_ku > 1:
            assert workspace.sk_buf is not None
            if use_inline_sk_up:
                up_grid = (min(max_tasks * n_br_up * eff_ku, p_ctas), 1, 1)
                _launch(
                    fns[f"exlr8_dec_up{cb_tag}_k{eff_bits_up}_fp8_br1_sk_p"],
                    up_grid,
                    (256, 1, 1),
                    stream_ptr,
                    [
                        _ptr(w_up_buf),
                        _ptr(eff_up_su_block),
                        _ptr(svh_up),
                        _ptr(suh_dn),
                        _ptr(workspace.x_rot_buf),
                        _ptr(workspace.x_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_ku),
                        ctypes.c_float(float(quant_cap)),
                        *up_elastic_tail,
                        _ptr(workspace.sk_buf),
                        _ptr(sk_done),
                        ctypes.c_uint32(1),
                    ],
                    use_pdl=use_pdl,
                )
            else:
                up_sfx = "_p" if use_persistent else ""
                up_grid = (min(max_tasks * n_br_up * eff_ku, p_ctas), 1, 1) if use_persistent else (n_br_up * eff_ku, max_tasks, 1)
                up_block = (256, 1, 1) if use_persistent else (128, 1, 1)
                _launch(
                    fns[f"exlr8_dec_up{cb_tag}_k{eff_bits_up}_fp8_br1_sk{up_sfx}"],
                    up_grid,
                    up_block,
                    stream_ptr,
                    [
                        _ptr(w_up_buf),
                        _ptr(eff_up_su_block),
                        _ptr(svh_up),
                        _ptr(suh_dn),
                        _ptr(workspace.x_rot_buf),
                        _ptr(workspace.x_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_ku),
                        ctypes.c_float(float(quant_cap)),
                        *up_elastic_tail,
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(1 if use_persistent else 0),
                    ],
                    use_pdl=use_pdl,
                )
                _launch(
                    fns["exlr8_sk_epilogue_up_fp8"],
                    ((n_br_up + sk_epi_warps - 1) // sk_epi_warps, max_tasks, 1),
                    (sk_epi_warps * 32, 1, 1),
                    stream_ptr,
                    [
                        _ptr(workspace.sk_buf),
                        _ptr(svh_up),
                        _ptr(suh_dn),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(eff_ku),
                        ctypes.c_float(float(quant_cap)),
                    ],
                    use_pdl=use_pdl,
                )
        else:
            up_grps = (n_br_up + eff_br - 1) // eff_br
            up_p = use_persistent and (eff_br == 1)
            up_sfx = "_p" if up_p else ""
            up_grid = (min(max_tasks * up_grps, p_ctas), 1, 1) if up_p else (up_grps, max_tasks, 1)
            up_block = (128, 1, 1) if (eff_br == 1 and not up_p) else (256, 1, 1)
            _launch(
                fns[f"exlr8_dec_up{cb_tag}_k{eff_bits_up}_fp8_br{eff_br}{up_sfx}"],
                up_grid,
                up_block,
                stream_ptr,
                [
                    _ptr(w_up_buf),
                    _ptr(eff_up_su_block),
                    _ptr(svh_up),
                    _ptr(suh_dn),
                    _ptr(workspace.x_rot_buf),
                    _ptr(workspace.x_sc),
                    _ptr(workspace.sorted_ridx),
                    _ptr(workspace.tasks),
                    _ptr(workspace.num_tasks),
                    _ptr(workspace.act_rot_buf),
                    _ptr(workspace.act_sc),
                    ctypes.c_uint32(I),
                    ctypes.c_uint32(H),
                    ctypes.c_uint32(top_k),
                    ctypes.c_uint32(1),
                    ctypes.c_float(float(quant_cap)),
                    *up_elastic_tail,
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint32(1 if up_p else 0),
                ],
                use_pdl=use_pdl,
            )

        if eff_kd > 1:
            assert workspace.sk_buf is not None
            if use_inline_sk_dn:
                dn_grid = (min(max_tasks * n_br_dn * eff_kd, p_ctas), 1, 1)
                _launch(
                    fns[f"exlr8_dec_down{cb_tag}_k{eff_bits_dn}_fp8_br1_sk_p"],
                    dn_grid,
                    (256, 1, 1),
                    stream_ptr,
                    [
                        _ptr(w_dn_buf),
                        ctypes.c_uint64(0),
                        _ptr(svh_dn),
                        ctypes.c_uint64(0),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.down_out_bf16),
                        _ptr(dn_sq_out),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_kd),
                        ctypes.c_float(float(quant_cap)),
                        *dn_elastic_tail,
                        _ptr(workspace.sk_buf),
                        _ptr(sk_done),
                        ctypes.c_uint32(1),
                    ],
                    use_pdl=use_pdl,
                )
            else:
                dn_sfx = "_p" if use_persistent else ""
                dn_grid = (min(max_tasks * n_br_dn * eff_kd, p_ctas), 1, 1) if use_persistent else (n_br_dn * eff_kd, max_tasks, 1)
                dn_block = (256, 1, 1) if use_persistent else (128, 1, 1)
                _launch(
                    fns[f"exlr8_dec_down{cb_tag}_k{eff_bits_dn}_fp8_br1_sk{dn_sfx}"],
                    dn_grid,
                    dn_block,
                    stream_ptr,
                    [
                        _ptr(w_dn_buf),
                        ctypes.c_uint64(0),
                        _ptr(svh_dn),
                        ctypes.c_uint64(0),
                        _ptr(workspace.act_rot_buf),
                        _ptr(workspace.act_sc),
                        _ptr(workspace.sorted_ridx),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(I),
                        ctypes.c_uint32(top_k),
                        ctypes.c_uint32(eff_kd),
                        ctypes.c_float(float(quant_cap)),
                        *dn_elastic_tail,
                        _ptr(workspace.sk_buf),
                        ctypes.c_uint64(0),
                        ctypes.c_uint32(1 if use_persistent else 0),
                    ],
                    use_pdl=use_pdl,
                )
                _launch(
                    fns["exlr8_sk_epilogue_down"],
                    ((n_br_dn + sk_epi_warps - 1) // sk_epi_warps, max_tasks, 1),
                    (sk_epi_warps * 32, 1, 1),
                    stream_ptr,
                    [
                        _ptr(workspace.sk_buf),
                        _ptr(svh_dn),
                        _ptr(workspace.tasks),
                        _ptr(workspace.num_tasks),
                        _ptr(workspace.down_out_bf16),
                        _ptr(dn_sq_out),
                        ctypes.c_uint32(H),
                        ctypes.c_uint32(eff_kd),
                    ],
                    use_pdl=use_pdl,
                )
        else:
            dn_grps = (n_br_dn + eff_br - 1) // eff_br
            dn_p = use_persistent and (eff_br == 1)
            dn_sfx = "_p" if dn_p else ""
            dn_grid = (min(max_tasks * dn_grps, p_ctas), 1, 1) if dn_p else (dn_grps, max_tasks, 1)
            dn_block = (128, 1, 1) if (eff_br == 1 and not dn_p) else (256, 1, 1)
            _launch(
                fns[f"exlr8_dec_down{cb_tag}_k{eff_bits_dn}_fp8_br{eff_br}{dn_sfx}"],
                dn_grid,
                dn_block,
                stream_ptr,
                [
                    _ptr(w_dn_buf),
                    ctypes.c_uint64(0),
                    _ptr(svh_dn),
                    ctypes.c_uint64(0),
                    _ptr(workspace.act_rot_buf),
                    _ptr(workspace.act_sc),
                    _ptr(workspace.sorted_ridx),
                    _ptr(workspace.tasks),
                    _ptr(workspace.num_tasks),
                    _ptr(workspace.down_out_bf16),
                    _ptr(dn_sq_out),
                    ctypes.c_uint32(H),
                    ctypes.c_uint32(I),
                    ctypes.c_uint32(top_k),
                    ctypes.c_uint32(1),
                    ctypes.c_float(float(quant_cap)),
                    *dn_elastic_tail,
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint32(1 if dn_p else 0),
                ],
                use_pdl=use_pdl,
            )

    else:
        acc_tag = "f16acc" if eff_mode == "prefill_f16acc" else "f32acc"
        smem_up = prefill_dyn_smem_bytes(eff_bits_up, eff_bm)
        smem_dn = prefill_dyn_smem_bytes(eff_bits_dn, eff_bm)
        _launch(
            fns[f"exlr8_prefill_up{cb_tag}_k{eff_bits_up}_bm{eff_bm}_{acc_tag}"],
            (n_br_up, max_tasks, 1),
            (512, 1, 1),
            stream_ptr,
            [
                _ptr(w_up_buf),
                _ptr(eff_up_su_block),
                _ptr(svh_up),
                _ptr(suh_dn),
                _ptr(workspace.x_rot_buf),
                _ptr(workspace.x_sc),
                _ptr(workspace.sorted_ridx),
                _ptr(workspace.tasks),
                _ptr(workspace.num_tasks),
                _ptr(workspace.act_rot_buf),
                _ptr(workspace.act_sc),
                ctypes.c_uint32(I),
                ctypes.c_uint32(H),
                ctypes.c_uint32(top_k),
                *up_elastic_tail,
            ],
            smem_bytes=smem_up,
            use_pdl=use_pdl,
        )
        _launch(
            fns[f"exlr8_prefill_down{cb_tag}_k{eff_bits_dn}_bm{eff_bm}_{acc_tag}"],
            (n_br_dn, max_tasks, 1),
            (512, 1, 1),
            stream_ptr,
            [
                _ptr(w_dn_buf),
                ctypes.c_uint64(0),
                _ptr(svh_dn),
                ctypes.c_uint64(0),
                _ptr(workspace.act_rot_buf),
                _ptr(workspace.act_sc),
                _ptr(workspace.sorted_ridx),
                _ptr(workspace.tasks),
                _ptr(workspace.num_tasks),
                _ptr(workspace.down_out_bf16),
                _ptr(dn_sq_out),
                ctypes.c_uint32(H),
                ctypes.c_uint32(I),
                ctypes.c_uint32(top_k),
                *dn_elastic_tail,
            ],
            smem_bytes=smem_dn,
            use_pdl=use_pdl,
        )

    # 4. EP4/EP8 Local Finalize (zero-barrier split-H fast path when route_sq_blocks available)
    if use_fast_finalize:
        h_splits, fin_bdim = _finalize_grid_block(max_tokens, H, eff_sm_count)
        _launch(
            fns["exlr8_ep8_local_finalize_fast_bf16"],
            (max_tokens, h_splits, 1),
            (fin_bdim, 1, 1),
            stream_ptr,
            [
                _ptr(workspace.down_out_bf16),
                _ptr(route_sq_blocks),
                _ptr(out_norm),
                _ptr(topk_weights),
                _ptr(topk_ids),
                _ptr(global_to_local),
                _ptr(workspace.route_to_pos),
                _ptr(valid_tokens),
                _ptr(shared_partial),
                _ptr(out_bf16),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(H),
                ctypes.c_float(float(eps)),
                ctypes.c_float(float(extra_scale)),
                _ptr(overflow_cnt),
            ],
            use_pdl=use_pdl,
        )
    else:
        _launch(
            fns["exlr8_ep8_local_finalize_bf16"],
            (max_tokens, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(workspace.down_out_bf16),
                _ptr(out_norm),
                _ptr(topk_weights),
                _ptr(topk_ids),
                _ptr(global_to_local),
                _ptr(workspace.route_to_pos),
                _ptr(valid_tokens),
                _ptr(shared_partial),
                _ptr(out_bf16),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(H),
                ctypes.c_float(float(eps)),
                ctypes.c_float(float(extra_scale)),
                _ptr(overflow_cnt),
            ],
            use_pdl=use_pdl,
        )
    return out_bf16


def select_shared_plan(max_tokens: int, bits: int = 3) -> dict[str, Any]:
    """Dispatch schedule for single-expert native K2/K3 mul1 shared expert (I=1024, H=8192, E_local=1)."""
    acc_env = os.environ.get("FLARE_ERGO_EXLR8_PREFILL_ACC", "f16acc").strip().lower()
    prefill_mode = "prefill_f32acc" if acc_env == "f32acc" else "prefill_f16acc"
    if max_tokens <= 16:
        # 8 up blocks * ksplit=16 = 128 CTAs; 64 down blocks * ksplit=2 = 128 CTAs; lossless FP16.
        return {"mode": "dec_fp16", "bm": 16, "br": 1, "ksplit_up": 16, "ksplit_dn": 2, "quant_cap": 64.0}
    if max_tokens <= 64:
        # 2..4 tasks -> 8*8*(2..4) = 128..256 up CTAs, 64*2*(2..4) = 256..512 dn CTAs
        return {"mode": "dec_fp16", "bm": 16, "br": 1, "ksplit_up": 8, "ksplit_dn": 2, "quant_cap": 64.0}
    if max_tokens <= 128:
        # 8 tasks -> 8*4*8 = 256 up CTAs, 64*1*8 = 512 dn CTAs
        return {"mode": "dec_fp8", "bm": 16, "br": 1, "ksplit_up": 4, "ksplit_dn": 1, "quant_cap": 64.0}
    if max_tokens <= 256:
        return {"mode": "dec_fp8", "bm": 16, "br": 1, "ksplit_up": 2, "ksplit_dn": 1, "quant_cap": 64.0}
    if max_tokens <= 2048:
        return {"mode": prefill_mode, "bm": 64, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
    if max_tokens <= 5120:
        return {"mode": prefill_mode, "bm": 256, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}
    return {"mode": prefill_mode, "bm": 320, "br": 1, "ksplit_up": 1, "ksplit_dn": 1, "quant_cap": 64.0}


def build_shared_static_tasks(
    max_tokens: int, bm: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build static constant (sorted_ridx, tasks, num_tasks) for E_local=1, top_k=1 shared expert."""
    sorted_ridx = torch.arange(max_tokens, dtype=torch.int32, device=device)
    n_chunks = (max_tokens + bm - 1) // bm
    rows = []
    for ch in range(n_chunks):
        st = ch * bm
        cnt = min(bm, max_tokens - st)
        rows.append([0, st, cnt, 0])
    tasks = torch.tensor(rows, dtype=torch.int32, device=device).contiguous()
    num_tasks = torch.tensor([n_chunks], dtype=torch.int32, device=device)
    return sorted_ridx, tasks, num_tasks


def run_exlr8_shared_mlp(
    hidden: torch.Tensor,
    *,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    signs_in: torch.Tensor,
    up_su_block: torch.Tensor,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    sorted_ridx: torch.Tensor,
    tasks: torch.Tensor,
    num_tasks: torch.Tensor,
    x_rot_buf: torch.Tensor,
    x_sc: torch.Tensor,
    act_rot_buf: torch.Tensor,
    act_sc: torch.Tensor,
    sk_buf: torch.Tensor | None,
    out_bf16: torch.Tensor,
    bits: int = 3,
    mode: str = "dec_fp16",
    bm: int = 16,
    br: int = 1,
    ksplit_up: int = 16,
    ksplit_dn: int = 2,
    quant_cap: float = 64.0,
) -> torch.Tensor:
    """Run single-expert native K2/K3 mul1 shared expert directly into ``out_bf16`` (zero route_group, zero finalize)."""
    dev = hidden.device
    max_tokens, H = int(hidden.shape[0]), int(hidden.shape[1])
    I = int(svh_up.shape[1])
    n_br_up = I // 128
    n_br_dn = H // 128
    n_bc_h = H // 128
    n_tasks = int(tasks.shape[0])
    fns = load_exlr8_ep8_functions(dev)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream

    # 1. Input rotation prep (shared signs_in + FWHT128)
    prep_grid_x = (n_bc_h + 7) // 8
    if mode == "dec_fp16":
        _launch(
            fns["exlr8_up_prep_fp16"],
            (prep_grid_x, max_tokens, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(hidden),
                _ptr(signs_in),
                ctypes.c_uint64(0),
                _ptr(x_rot_buf),
                _ptr(x_sc),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(H),
            ],
        )
    else:
        _launch(
            fns["exlr8_up_prep_fp8"],
            (prep_grid_x, max_tokens, 1),
            (256, 1, 1),
            stream_ptr,
            [
                _ptr(hidden),
                _ptr(signs_in),
                ctypes.c_uint64(0),
                _ptr(x_rot_buf),
                _ptr(x_sc),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(H),
                ctypes.c_float(float(quant_cap)),
            ],
        )

    no_elastic_tail = [
        ctypes.c_uint64(0),
        ctypes.c_uint64(0),
        ctypes.c_uint64(0),
        ctypes.c_uint64(0),
    ]
    no_persist_tail = [
        ctypes.c_uint64(0),
        ctypes.c_uint64(0),
        ctypes.c_uint32(0),
    ]

    # 2. Up + relu2 + Down -> out_bf16 directly
    if mode == "dec_fp16":
        if ksplit_up > 1:
            assert sk_buf is not None
            _launch(
                fns[f"exlr8_dec_up_k{bits}_fp16_br1_sk"],
                (n_br_up * ksplit_up, n_tasks, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    _ptr(w_up), _ptr(up_su_block), _ptr(svh_up), _ptr(suh_dn),
                    _ptr(x_rot_buf), _ptr(x_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(sk_buf), ctypes.c_uint64(0),
                    ctypes.c_uint32(I), ctypes.c_uint32(H), ctypes.c_uint32(1), ctypes.c_uint32(ksplit_up),
                    *no_elastic_tail, _ptr(sk_buf), ctypes.c_uint64(0), ctypes.c_uint32(0),
                ],
            )
            _launch(
                fns["exlr8_sk_epilogue_up_fp16"],
                ((n_br_up + 7) // 8, n_tasks, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    _ptr(sk_buf), _ptr(svh_up), _ptr(suh_dn), _ptr(tasks), _ptr(num_tasks),
                    _ptr(act_rot_buf), _ptr(act_sc), ctypes.c_uint32(I), ctypes.c_uint32(ksplit_up),
                ],
            )
        else:
            _launch(
                fns[f"exlr8_dec_up_k{bits}_fp16_br{br}"],
                ((n_br_up + br - 1) // br, n_tasks, 1),
                (128, 1, 1) if br == 1 else (256, 1, 1),
                stream_ptr,
                [
                    _ptr(w_up), _ptr(up_su_block), _ptr(svh_up), _ptr(suh_dn),
                    _ptr(x_rot_buf), _ptr(x_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(act_rot_buf), _ptr(act_sc),
                    ctypes.c_uint32(I), ctypes.c_uint32(H), ctypes.c_uint32(1), ctypes.c_uint32(1),
                    *no_elastic_tail, *no_persist_tail,
                ],
            )
        if ksplit_dn > 1:
            assert sk_buf is not None
            _launch(
                fns[f"exlr8_dec_down_k{bits}_fp16_br1_sk"],
                (n_br_dn * ksplit_dn, n_tasks, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    _ptr(w_dn), ctypes.c_uint64(0), _ptr(svh_dn), ctypes.c_uint64(0),
                    _ptr(act_rot_buf), _ptr(act_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(sk_buf), ctypes.c_uint64(0),
                    ctypes.c_uint32(H), ctypes.c_uint32(I), ctypes.c_uint32(1), ctypes.c_uint32(ksplit_dn),
                    *no_elastic_tail, _ptr(sk_buf), ctypes.c_uint64(0), ctypes.c_uint32(0),
                ],
            )
            _launch(
                fns["exlr8_sk_epilogue_down"],
                ((n_br_dn + 7) // 8, n_tasks, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    _ptr(sk_buf), _ptr(svh_dn), _ptr(tasks), _ptr(num_tasks),
                    _ptr(out_bf16), ctypes.c_uint64(0), ctypes.c_uint32(H), ctypes.c_uint32(ksplit_dn),
                ],
            )
        else:
            _launch(
                fns[f"exlr8_dec_down_k{bits}_fp16_br{br}"],
                ((n_br_dn + br - 1) // br, n_tasks, 1),
                (128, 1, 1) if br == 1 else (256, 1, 1),
                stream_ptr,
                [
                    _ptr(w_dn), ctypes.c_uint64(0), _ptr(svh_dn), ctypes.c_uint64(0),
                    _ptr(act_rot_buf), _ptr(act_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(out_bf16), ctypes.c_uint64(0),
                    ctypes.c_uint32(H), ctypes.c_uint32(I), ctypes.c_uint32(1), ctypes.c_uint32(1),
                    *no_elastic_tail, *no_persist_tail,
                ],
            )
    elif mode == "dec_fp8":
        if ksplit_up > 1:
            assert sk_buf is not None
            _launch(
                fns[f"exlr8_dec_up_k{bits}_fp8_br1_sk"],
                (n_br_up * ksplit_up, n_tasks, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    _ptr(w_up), _ptr(up_su_block), _ptr(svh_up), _ptr(suh_dn),
                    _ptr(x_rot_buf), _ptr(x_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(sk_buf), ctypes.c_uint64(0),
                    ctypes.c_uint32(I), ctypes.c_uint32(H), ctypes.c_uint32(1), ctypes.c_uint32(ksplit_up),
                    ctypes.c_float(float(quant_cap)),
                    *no_elastic_tail, _ptr(sk_buf), ctypes.c_uint64(0), ctypes.c_uint32(0),
                ],
            )
            _launch(
                fns["exlr8_sk_epilogue_up_fp8"],
                ((n_br_up + 7) // 8, n_tasks, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    _ptr(sk_buf), _ptr(svh_up), _ptr(suh_dn), _ptr(tasks), _ptr(num_tasks),
                    _ptr(act_rot_buf), _ptr(act_sc), ctypes.c_uint32(I), ctypes.c_uint32(ksplit_up),
                    ctypes.c_float(float(quant_cap)),
                ],
            )
        else:
            _launch(
                fns[f"exlr8_dec_up_k{bits}_fp8_br{br}"],
                ((n_br_up + br - 1) // br, n_tasks, 1),
                (128, 1, 1) if br == 1 else (256, 1, 1),
                stream_ptr,
                [
                    _ptr(w_up), _ptr(up_su_block), _ptr(svh_up), _ptr(suh_dn),
                    _ptr(x_rot_buf), _ptr(x_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(act_rot_buf), _ptr(act_sc),
                    ctypes.c_uint32(I), ctypes.c_uint32(H), ctypes.c_uint32(1), ctypes.c_uint32(1),
                    ctypes.c_float(float(quant_cap)),
                    *no_elastic_tail, *no_persist_tail,
                ],
            )
        if ksplit_dn > 1:
            assert sk_buf is not None
            _launch(
                fns[f"exlr8_dec_down_k{bits}_fp8_br1_sk"],
                (n_br_dn * ksplit_dn, n_tasks, 1),
                (128, 1, 1),
                stream_ptr,
                [
                    _ptr(w_dn), ctypes.c_uint64(0), _ptr(svh_dn), ctypes.c_uint64(0),
                    _ptr(act_rot_buf), _ptr(act_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(sk_buf), ctypes.c_uint64(0),
                    ctypes.c_uint32(H), ctypes.c_uint32(I), ctypes.c_uint32(1), ctypes.c_uint32(ksplit_dn),
                    ctypes.c_float(float(quant_cap)),
                    *no_elastic_tail, _ptr(sk_buf), ctypes.c_uint64(0), ctypes.c_uint32(0),
                ],
            )
            _launch(
                fns["exlr8_sk_epilogue_down"],
                ((n_br_dn + 7) // 8, n_tasks, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    _ptr(sk_buf), _ptr(svh_dn), _ptr(tasks), _ptr(num_tasks),
                    _ptr(out_bf16), ctypes.c_uint64(0), ctypes.c_uint32(H), ctypes.c_uint32(ksplit_dn),
                ],
            )
        else:
            _launch(
                fns[f"exlr8_dec_down_k{bits}_fp8_br{br}"],
                ((n_br_dn + br - 1) // br, n_tasks, 1),
                (128, 1, 1) if br == 1 else (256, 1, 1),
                stream_ptr,
                [
                    _ptr(w_dn), ctypes.c_uint64(0), _ptr(svh_dn), ctypes.c_uint64(0),
                    _ptr(act_rot_buf), _ptr(act_sc), _ptr(sorted_ridx),
                    _ptr(tasks), _ptr(num_tasks), _ptr(out_bf16), ctypes.c_uint64(0),
                    ctypes.c_uint32(H), ctypes.c_uint32(I), ctypes.c_uint32(1), ctypes.c_uint32(1),
                    ctypes.c_float(float(quant_cap)),
                    *no_elastic_tail, *no_persist_tail,
                ],
            )
    else:
        acc_tag = "f16acc" if mode == "prefill_f16acc" else "f32acc"
        smem = prefill_dyn_smem_bytes(bits, bm)
        _launch(
            fns[f"exlr8_prefill_up_k{bits}_bm{bm}_{acc_tag}"],
            (n_br_up, n_tasks, 1),
            (512, 1, 1),
            stream_ptr,
            [
                _ptr(w_up), _ptr(up_su_block), _ptr(svh_up), _ptr(suh_dn),
                _ptr(x_rot_buf), _ptr(x_sc), _ptr(sorted_ridx),
                _ptr(tasks), _ptr(num_tasks), _ptr(act_rot_buf), _ptr(act_sc),
                ctypes.c_uint32(I), ctypes.c_uint32(H), ctypes.c_uint32(1),
                *no_elastic_tail,
            ],
            smem_bytes=smem,
        )
        _launch(
            fns[f"exlr8_prefill_down_k{bits}_bm{bm}_{acc_tag}"],
            (n_br_dn, n_tasks, 1),
            (512, 1, 1),
            stream_ptr,
            [
                _ptr(w_dn), ctypes.c_uint64(0), _ptr(svh_dn), ctypes.c_uint64(0),
                _ptr(act_rot_buf), _ptr(act_sc), _ptr(sorted_ridx),
                _ptr(tasks), _ptr(num_tasks), _ptr(out_bf16), ctypes.c_uint64(0),
                ctypes.c_uint32(H), ctypes.c_uint32(I), ctypes.c_uint32(1),
                *no_elastic_tail,
            ],
            smem_bytes=smem,
        )
    return out_bf16


class PreparedExlr8Ep8RoutedExperts:
    """Drop-in EP4/EP8 routed-experts runner for Flare ``PreparedMoE`` (EXLR8 `mul1` & ExLlamaV3 `mcg`)."""

    def __init__(
        self,
        source: torch.Tensor,
        experts: Any,
        expert_output_norm: torch.Tensor | None,
        ids: torch.Tensor,
        *,
        eps: float = ERGO_RMS_EPS,
        extra_scale: float = 1.0,
        mode: str = "auto",
        bm: int | None = None,
        br: int | None = None,
        ksplit_up: int | None = None,
        ksplit_dn: int | None = None,
        quant_cap: float = 64.0,
        ep_size: int | None = None,
        sm_count: int | None = None,
        r_cap: int | None = None,
    ) -> None:
        self.experts = experts
        self.out_norm = expert_output_norm if expert_output_norm is not None else experts.out_norm
        if self.out_norm is None:
            raise ValueError("expert_output_norm or experts.out_norm is required for EP4/EP8 finalize")
        self.eps = float(eps)
        self.extra_scale = float(extra_scale)
        self.mode = mode
        self.bm = bm
        self.br = br
        self.ksplit_up = ksplit_up
        self.ksplit_dn = ksplit_dn
        self.quant_cap = float(quant_cap)

        self.max_tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.top_k = int(ids.shape[1])
        self.codebook = str(getattr(experts, "codebook", "mul1"))
        self.bits = int(getattr(experts, "bits", getattr(experts, "bits_up", 2)))
        self.bits_up = int(getattr(experts, "bits_up", self.bits))
        self.bits_dn = int(getattr(experts, "bits_dn", self.bits))
        self.e_local = int(experts.svh_up.shape[0])
        self.inter = int(experts.svh_up.shape[1])
        self.device = source.device
        self.ep_size = _resolve_ep_size(
            ep_size if ep_size is not None else getattr(experts, "ep_size", None),
            self.e_local,
            getattr(experts, "global_to_local", None),
        )

        # Preload cubin (sm_89 or sm_120a) on this device BEFORE CUDA Graph capture!
        load_exlr8_ep8_functions(self.device)
        self.sm_count = _device_sm_count(self.device) if sm_count is None else int(sm_count)
        plan = select_default_plan(
            self.max_tokens,
            self.bits,
            bits_up=self.bits_up,
            bits_dn=self.bits_dn,
            codebook=self.codebook,
            ep_size=self.ep_size,
            sm_count=self.sm_count,
        )
        eff_mode = plan["mode"] if self.mode == "auto" else self.mode
        max_ks = max(
            int(ksplit_up or plan["ksplit_up"]),
            int(ksplit_dn or plan["ksplit_dn"]),
            1,
        )
        fp8_only_ws = eff_mode != "dec_fp16" and self.max_tokens > 128
        self.workspace = get_shared_workspace(
            device=self.device,
            max_tokens=self.max_tokens,
            top_k=self.top_k,
            hidden=self.hidden,
            inter=self.inter,
            e_local=self.e_local,
            max_ksplit=max_ks,
            r_cap=r_cap,
            fp8_only=fp8_only_ws,
        )

    def __call__(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        live_tokens: torch.Tensor | None = None,
        shared_partial: torch.Tensor | None = None,
        out_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vt = valid_tokens if valid_tokens is not None else live_tokens
        ex = self.experts
        return run_exlr8_ep8_moe(
            hidden,
            ids,
            weights,
            w_up=getattr(ex, "w_up", None),
            w_dn=getattr(ex, "w_dn", None),
            signs_in=getattr(ex, "signs_in", None),
            up_su_block=getattr(ex, "up_su_block", None),
            suh_in=getattr(ex, "suh_in", None),
            svh_up=ex.svh_up,
            suh_dn=ex.suh_dn,
            svh_dn=ex.svh_dn,
            out_norm=self.out_norm,
            global_to_local=getattr(ex, "global_to_local", None),
            bits=self.bits,
            bits_up=self.bits_up,
            bits_dn=self.bits_dn,
            codebook=self.codebook,
            w_slab=getattr(ex, "w_slab", None),
            w_stage=getattr(ex, "w_stage", None),
            w_host=getattr(ex, "w_host", None),
            w_up_stage=getattr(ex, "w_up_stage", None),
            w_dn_stage=getattr(ex, "w_dn_stage", None),
            w_up_host=getattr(ex, "host_w_up", getattr(ex, "w_up_host", None)),
            w_dn_host=getattr(ex, "host_w_dn", getattr(ex, "w_dn_host", None)),
            expert_to_slot=getattr(ex, "expert_to_slot", None),
            active_slots=getattr(ex, "active_slots", None),
            workspace=self.workspace,
            valid_tokens=vt,
            shared_partial=shared_partial,
            out_bf16=out_bf16,
            eps=self.eps,
            extra_scale=self.extra_scale,
            mode=self.mode,
            bm=self.bm,
            br=self.br,
            ksplit_up=self.ksplit_up,
            ksplit_dn=self.ksplit_dn,
            quant_cap=self.quant_cap,
            ep_size=self.ep_size,
            sm_count=self.sm_count,
        )
