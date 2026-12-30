"""SM12x EXL3 2.5 bpw MUL1 W2.5A8-MXFP8 MoE planner, compiler, and executor.

Shares the canonical ``trellis_t256`` weight tensors and full-rotation tables
directly with ``W4A16`` decode — zero duplicate weight buffers in VRAM.

Locked winning hybrid kernel pipeline (``tile_m=96``, ``n_group=8``):
  - Input boundary: ``Exl3Mul1InputBoundaryVecKernel`` (``grid = sms * 8``)
  - FC1: ``Exl3Mul1MxFC1Kernel16W(tile_m=96, stages=2, occ=1, evict=False)``
    (``grid = sms``)
  - FC2: ``Exl3Mul1MxFC2Kernel8W(tile_m=96, stages=3, occ=2, evict=True, n_group=8)``
    (``grid = sms * 2``, ``bf16`` or ``f32`` atomic scatter-add)

All execution is allocation-free, host-sync-free, and CUDA-graph capturable.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import cutlass
import cutlass.cute as cute
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x.moe._shared.kernels.exl3_mul1_mxfp8_8w import (
    Exl3Mul1InputBoundaryVecKernel,
    Exl3Mul1MxFC2Kernel8W,
)
from b12x.moe._shared.kernels.exl3_mul1_mxfp8_moe import Exl3Mul1MxFC1Kernel16W
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.route_pack import (
    W4A16RoutePackLaunches,
    compile_w4a16_route_pack_launches,
    pack_topk_routes_by_expert,
)

MUL1_MXFP8_TILE_M = 96
MUL1_MXFP8_N_GROUP = 8
MUL1_MXFP8_MIN_TOKENS = 512


def exl3_mul1_mxfp8_enabled() -> bool:
    """Whether the SM12x EXL3 2.5 bpw MUL1 MXFP8 prefill path is enabled."""
    raw = os.environ.get("B12X_EXL3_MUL1_MXFP8", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def exl3_mul1_mxfp8_eligible(
    *,
    enabled: bool | None = None,
    trellis_codebook: str | None,
    trellis_bits: int | float,
    intermediate_hadamard: bool,
    activation: str,
    swiglu_clamp_after_silu: bool,
    swiglu_alpha: float | None = 1.0,
    swiglu_beta: float | None = 0.0,
    dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    weight_E: int,
    route_E: int,
    apply_router_weight_on_input: bool,
    collect_activation_amax: bool,
    raw_routes: bool,
    fast_math: bool = True,
    deterministic_output: bool = False,
    device: torch.device | None = None,
) -> bool:
    """Return whether a full-rotation Trellis plan can run on MUL1 2.5 bpw MXFP8."""
    if enabled is None:
        enabled = exl3_mul1_mxfp8_enabled()
    if not enabled or deterministic_output:
        return False
    if device is not None:
        if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 12:
            return False
    if isinstance(trellis_bits, bool) or float(trellis_bits) != 2.5:
        return False
    return (
        trellis_codebook == "mul1"
        and not bool(intermediate_hadamard)
        and activation == "silu"
        and not bool(swiglu_clamp_after_silu)
        and swiglu_alpha in (None, 1.0)
        and swiglu_beta in (None, 0.0)
        and dtype == torch.bfloat16
        and int(hidden_size) > 0
        and int(hidden_size) % 128 == 0
        and int(intermediate_size) > 0
        and int(intermediate_size) % 128 == 0
        and int(route_E) == int(weight_E)
        and not bool(apply_router_weight_on_input)
        and not bool(collect_activation_amax)
        and not bool(raw_routes)
        and bool(fast_math)
    )


def exl3_mul1_mxfp8_scratch_geometry(
    *,
    capacity_tokens: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    tile_m: int = MUL1_MXFP8_TILE_M,
) -> tuple[int, int, int, int, int]:
    """Return ``(max_slots, max_blks, a_u32_words, a_sf_u32_words, inter_u32_words)``."""
    cap_m = max(int(capacity_tokens), 1)
    k = max(int(top_k), 1)
    h = int(hidden_size)
    inter = int(intermediate_size)
    e = int(num_experts)
    bm = int(tile_m)
    if bm <= 0 or bm % 16 != 0:
        raise ValueError(f"tile_m must be a positive multiple of 16, got {bm}")
    if h <= 0 or h % 128 != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 128, got {h}")
    if inter <= 0 or inter % 128 != 0:
        raise ValueError(
            f"intermediate_size must be a positive multiple of 128, got {inter}"
        )
    _, max_slots, max_blks = route_pack_capacity(
        cap_m * k, bm, e, topk=k, bucket_tokens=False
    )
    slots = max(int(max_slots), 1)
    blks = max(int(max_blks), 1)
    a_u32_words = slots * (h // 4)
    a_sf_u32_words = slots * (h // 128)
    inter_u32_words = slots * (inter // 4) + (inter // 128) * slots
    return slots, blks, a_u32_words, a_sf_u32_words, inter_u32_words


@dataclass(frozen=True)
class Exl3Mul1MxLaunches:
    """Precompiled CuTeDSL and Triton carriers for EXL3 2.5 bpw MUL1 MXFP8."""

    capacity_tokens: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    tile_m: int
    n_group: int
    swiglu_limit: float | None
    sms: int
    c_in_vec: object
    c_fc1_16w: object
    c_fc2_8w_bf16: object
    c_fc2_8w_f32: object
    rp_launches_96: W4A16RoutePackLaunches

    def carriers(self) -> tuple[object, ...]:
        return (
            self.c_in_vec,
            self.c_fc1_16w,
            self.c_fc2_8w_bf16,
            self.c_fc2_8w_f32,
            *self.rp_launches_96.carriers(),
        )


@dataclass(frozen=True)
class Exl3Mul1MxBuffers:
    """Caller-owned arena views plus canonical Trellis weight/rotation views."""

    a_gate_u32: torch.Tensor
    a_gate_scales_u32: torch.Tensor
    a_up_u32: torch.Tensor
    a_up_scales_u32: torch.Tensor
    intermediate_u32: torch.Tensor
    packed_route_indices: torch.Tensor
    block_expert_ids: torch.Tensor
    packed_route_count: torch.Tensor
    expert_offsets: torch.Tensor
    expert_counts: torch.Tensor
    w13_u32: torch.Tensor
    w2_u32: torch.Tensor
    gate_suh_u32: torch.Tensor
    up_suh_u32: torch.Tensor
    intermediate_rotations: torch.Tensor
    down_svh: torch.Tensor


def _fake(dtype, shape):
    stride_order = tuple(range(len(shape) - 1, -1, -1))
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=stride_order, assumed_align=16
    )


def compile_exl3_mul1_mxfp8_launches(
    *,
    capacity_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    swiglu_limit: float | None,
    device: torch.device,
    tile_m: int = MUL1_MXFP8_TILE_M,
    n_group: int = MUL1_MXFP8_N_GROUP,
) -> Exl3Mul1MxLaunches:
    """Precompile every CuTeDSL and Triton kernel for MUL1 2.5 bpw MXFP8."""
    if device.type != "cuda":
        raise RuntimeError("EXL3 MUL1 MXFP8 launch planning requires a CUDA device")
    if torch.cuda.get_device_capability(device)[0] != 12:
        raise RuntimeError(
            "EXL3 MUL1 MXFP8 launch planning requires an SM12x Blackwell device"
        )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("EXL3 MUL1 MXFP8 launch planning cannot run during capture")

    cap_m = max(int(capacity_tokens), 1)
    h = int(hidden_size)
    inter = int(intermediate_size)
    e = int(num_experts)
    k = int(top_k)
    bm = int(tile_m)
    ng = int(n_group)
    lim = None if swiglu_limit is None else float(swiglu_limit)
    lim_tag = "none" if lim is None else f"{lim:.8g}"
    ordinal = device.index if device.index is not None else torch.cuda.current_device()

    # 2.5 bpw trellis_t256 stores 8 * 2.5 = 20 uint32 words per 16x16 tile.
    w13_u32_numel = 2 * e * (h // 16) * (inter // 16) * 20
    w2_u32_numel = e * (inter // 16) * (h // 16) * 20
    suh_u32_numel = e * (h // 2)

    with torch.cuda.device(ordinal):
        sms = int(get_active_sm_count(device))
        st = current_cuda_stream()

        sym_m = cute.sym_int()
        sym_x = cute.sym_int()
        sym_a = cute.sym_int()
        sym_s = cute.sym_int()
        sym_int = cute.sym_int()
        sym_r = cute.sym_int()
        sym_b = cute.sym_int()
        sym_rw = cute.sym_int()

        in_vec = Exl3Mul1InputBoundaryVecKernel(top_k=k, tile_m=bm)
        fc1_16w = Exl3Mul1MxFC1Kernel16W(
            top_k=k,
            tile_m=bm,
            swiglu_limit=lim,
            stages=2,
            fast_math=True,
            min_blocks_per_mp=1,
            use_l2_evict_first=False,
        )
        fc2_8w_bf16 = Exl3Mul1MxFC2Kernel8W(
            top_k=k,
            tile_m=bm,
            stages=3,
            min_blocks_per_mp=2,
            use_l2_evict_first=True,
            out_dtype="bf16",
            n_group=ng,
        )
        fc2_8w_f32 = Exl3Mul1MxFC2Kernel8W(
            top_k=k,
            tile_m=bm,
            stages=3,
            min_blocks_per_mp=2,
            use_l2_evict_first=True,
            out_dtype="f32",
            n_group=ng,
        )

        c_in_vec = b12x_compile(
            in_vec,
            _fake(cutlass.Uint32, (sym_x,)),
            _fake(cutlass.Uint32, (suh_u32_numel,)),
            _fake(cutlass.Uint32, (suh_u32_numel,)),
            _fake(cutlass.Uint32, (sym_a,)),
            _fake(cutlass.Uint32, (sym_s,)),
            _fake(cutlass.Uint32, (sym_a,)),
            _fake(cutlass.Uint32, (sym_s,)),
            _fake(cutlass.Int32, (sym_r,)),
            _fake(cutlass.Int32, (sym_b,)),
            _fake(cutlass.Int32, (1,)),
            1,
            h // 128,
            sms * 8,
            st,
            compile_spec=KernelCompileSpec.from_fields(
                "exl3.mul1_in_vec",
                1,
                ("H", h),
                ("E", e),
                ("topk", k),
                ("tile_m", bm),
            ),
        )
        c_fc1_16w = b12x_compile(
            fc1_16w,
            _fake(cutlass.Uint32, (sym_a,)),
            _fake(cutlass.Uint32, (sym_s,)),
            _fake(cutlass.Uint32, (sym_a,)),
            _fake(cutlass.Uint32, (sym_s,)),
            _fake(cutlass.Uint32, (w13_u32_numel,)),
            _fake(cutlass.Uint32, (sym_int,)),
            _fake(cutlass.Float16, (e, 3 * inter)),
            _fake(cutlass.Int32, (sym_r,)),
            _fake(cutlass.Int32, (sym_b,)),
            _fake(cutlass.Int32, (1,)),
            1,
            1,
            h // 128,
            inter // 128,
            sms,
            st,
            compile_spec=KernelCompileSpec.from_fields(
                "exl3.mul1_mx_fc1_16w",
                1,
                ("H", h),
                ("I", inter),
                ("E", e),
                ("topk", k),
                ("tile_m", bm),
                ("swiglu_limit", lim_tag),
            ),
        )
        c_fc2_8w_bf16 = b12x_compile(
            fc2_8w_bf16,
            _fake(cutlass.Uint32, (sym_int,)),
            _fake(cutlass.Uint32, (w2_u32_numel,)),
            _fake(cutlass.Float16, (e, h)),
            _fake(cutlass.BFloat16, (sym_m, h)),
            _fake(cutlass.Int32, (sym_r,)),
            _fake(cutlass.Int32, (sym_b,)),
            _fake(cutlass.Int32, (1,)),
            _fake(cutlass.Float32, (sym_rw,)),
            1,
            1,
            inter // 128,
            h // 128,
            sms * 2,
            st,
            compile_spec=KernelCompileSpec.from_fields(
                "exl3.mul1_mx_fc2_8w_bf16",
                1,
                ("H", h),
                ("I", inter),
                ("E", e),
                ("topk", k),
                ("tile_m", bm),
                ("n_group", ng),
            ),
        )
        c_fc2_8w_f32 = b12x_compile(
            fc2_8w_f32,
            _fake(cutlass.Uint32, (sym_int,)),
            _fake(cutlass.Uint32, (w2_u32_numel,)),
            _fake(cutlass.Float16, (e, h)),
            _fake(cutlass.Float32, (sym_m, h)),
            _fake(cutlass.Int32, (sym_r,)),
            _fake(cutlass.Int32, (sym_b,)),
            _fake(cutlass.Int32, (1,)),
            _fake(cutlass.Float32, (sym_rw,)),
            1,
            1,
            inter // 128,
            h // 128,
            sms * 2,
            st,
            compile_spec=KernelCompileSpec.from_fields(
                "exl3.mul1_mx_fc2_8w_f32",
                1,
                ("H", h),
                ("I", inter),
                ("E", e),
                ("topk", k),
                ("tile_m", bm),
                ("n_group", ng),
            ),
        )
        rp_launches_96 = compile_w4a16_route_pack_launches(
            tokens=cap_m,
            topk=k,
            block_size=bm,
            num_experts=e,
            ordinal=ordinal,
            bucket_tokens=False,
        )

    return Exl3Mul1MxLaunches(
        capacity_tokens=cap_m,
        hidden_size=h,
        intermediate_size=inter,
        num_experts=e,
        top_k=k,
        tile_m=bm,
        n_group=ng,
        swiglu_limit=lim,
        sms=sms,
        c_in_vec=c_in_vec,
        c_fc1_16w=c_fc1_16w,
        c_fc2_8w_bf16=c_fc2_8w_bf16,
        c_fc2_8w_f32=c_fc2_8w_f32,
        rp_launches_96=rp_launches_96,
    )


def run_exl3_mul1_mxfp8_moe(
    *,
    a: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    launches: Exl3Mul1MxLaunches,
    buffers: Exl3Mul1MxBuffers,
    route_expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one bound EXL3 2.5 bpw MUL1 MXFP8 invocation with zero allocations."""
    m = int(a.shape[0])
    h = launches.hidden_size
    inter = launches.intermediate_size
    e = launches.num_experts
    k = launches.top_k
    bm = launches.tile_m
    live_routes = m * k
    if m <= 0 or m > launches.capacity_tokens:
        raise ValueError(
            f"EXL3 MUL1 MXFP8 live tokens {m} out of range [1, {launches.capacity_tokens}]"
        )
    if route_expert_map is not None:
        raise ValueError("EXL3 MUL1 MXFP8 does not support route_expert_map")

    rpl = launches.rp_launches_96
    rows_capacity = int(rpl.max_packed_routes)
    pri = buffers.packed_route_indices[:rows_capacity]
    bei = buffers.block_expert_ids[: int(rpl.max_route_blocks)]
    flat_wts = topk_weights.reshape(-1)
    x_u32 = a.view(torch.uint32).reshape(-1)

    stream = current_cuda_stream()
    sms = launches.sms
    if a.device.type == "cuda":
        sms = min(sms, int(get_active_sm_count(a.device, stream=stream)))

    pack_topk_routes_by_expert(
        topk_ids,
        bm,
        e,
        expert_map=None,
        packed_route_indices=pri,
        block_expert_ids=bei,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
        launches=rpl,
    )
    launches.c_in_vec(
        x_u32,
        buffers.gate_suh_u32,
        buffers.up_suh_u32,
        buffers.a_gate_u32,
        buffers.a_gate_scales_u32,
        buffers.a_up_u32,
        buffers.a_up_scales_u32,
        pri,
        bei,
        buffers.packed_route_count,
        live_routes,
        h // 128,
        sms * 8,
        stream,
    )
    launches.c_fc1_16w(
        buffers.a_gate_u32,
        buffers.a_gate_scales_u32,
        buffers.a_up_u32,
        buffers.a_up_scales_u32,
        buffers.w13_u32,
        buffers.intermediate_u32,
        buffers.intermediate_rotations,
        pri,
        bei,
        buffers.packed_route_count,
        live_routes,
        rows_capacity,
        h // 128,
        inter // 128,
        sms,
        stream,
    )
    scatter_out = output[:m]
    scatter_out.zero_()
    if scatter_out.dtype == torch.bfloat16:
        fc2_kernel = launches.c_fc2_8w_bf16
    elif scatter_out.dtype == torch.float32:
        fc2_kernel = launches.c_fc2_8w_f32
    else:
        raise TypeError(
            f"EXL3 MUL1 MXFP8 output must be bf16 or f32, got {scatter_out.dtype}"
        )
    fc2_kernel(
        buffers.intermediate_u32,
        buffers.w2_u32,
        buffers.down_svh,
        scatter_out,
        pri,
        bei,
        buffers.packed_route_count,
        flat_wts,
        live_routes,
        rows_capacity,
        inter // 128,
        h // 128,
        sms * 2,
        stream,
    )
    return scatter_out


__all__ = [
    "Exl3Mul1MxBuffers",
    "Exl3Mul1MxLaunches",
    "MUL1_MXFP8_MIN_TOKENS",
    "MUL1_MXFP8_N_GROUP",
    "MUL1_MXFP8_TILE_M",
    "compile_exl3_mul1_mxfp8_launches",
    "exl3_mul1_mxfp8_eligible",
    "exl3_mul1_mxfp8_enabled",
    "exl3_mul1_mxfp8_scratch_geometry",
    "run_exl3_mul1_mxfp8_moe",
]
