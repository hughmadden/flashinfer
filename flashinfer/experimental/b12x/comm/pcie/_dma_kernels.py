"""CuTe DSL device primitives for the CE-driven PCIe DMA collective.

The copy engine itself is driven from Python through ``cudaMemcpyAsync``.
This module owns only the small SM kernels that publish/wait on peer flags,
add lossless ring payloads, and encode/decode the compressed wire formats.

All byte/element offsets are widened to ``Int64`` before pointer arithmetic.
The protocol operations use inline PTX deliberately: their system scope and
ordering are part of the collective ABI, not compiler hints.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_cs_v4_f32 as _st_global_cs_v4_f32,
    st_global_cs_v4_u32 as _st_global_cs_v4_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import pack_f32x2_to_half2
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    current_cuda_stream,
    get_active_sm_count,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import ld_relaxed_sys_global_v4_u32
from ._dcp_cute_common import _fence_acquire_sys


_THREADS = 256
_MAX_GRID = 64
DMA_COPY_MAX_GRID = 128
_SM_COPY_MAX_GRID = DMA_COPY_MAX_GRID
DEFAULT_ADD3_LOAD_CS = True
DEFAULT_ADD3_STORE_CS = True
_ADD3_MAX_GRID = 188
_SM89_MAX_GRID = 2048
# Limit spinning CTAs on Ada so the sibling flag producer has room to run.
# This bounds SM pressure, not queue ordering or independent stream progress.
_SM89_WAIT_MAX_GRID = 48
_QUANT_BLOCK = 128
_WARPS_PER_CTA = _THREADS // 32
_SM89_BLOCKS_PER_CTA = _WARPS_PER_CTA * 2
_MX_SCALES_PER_BLOCK = 4
_FP8_MAX = 448.0
_INT8_MAX = 127.0
_INT6_MAX = 31.0
_INT4_MAX = 7.0
_INV_FP8_MAX = 1.0 / _FP8_MAX
_INV_INT8_MAX = 1.0 / _INT8_MAX
_INV_INT6_MAX = 1.0 / _INT6_MAX
_INV_INT4_MAX = 1.0 / _INT4_MAX
# Safe forward/inverse WHT32 scales: the forward transform pre-scales by 1/32
# so every butterfly intermediate is bounded by max|input| (H is unnormalised
# and would otherwise grow by 32x and overflow before quantization). The
# inverse runs the same bounded transform and compensates by 32.
_WHT32_FWD_SCALE = 1.0 / 32.0
_WHT32_INV_SCALE = 32.0
# Maximum finite BF16 output value. Scale ceilings leave 1% headroom so the
# largest saturated code multiplied by the scale stays finite in FP32 and BF16.
_BF16_MAX = (2.0 - 2.0**-7) * (2.0**127)
_SCALE_HEADROOM = 0.99
_MIN_SAFE_SCALE = 2.0**-126  # FP32 FLT_MIN: rcp.approx.f32 maps subnormals to Inf
# i6/i4 scales are stored as BF16.  Keeping the minimum at the BF16 subnormal
# floor (2^-133) preserves tiny sparse groups: the normal 1/32 WHT pre-scale
# maps a single 2^-123 impulse to 2^-128, which needs a subnormal BF16 scale.
# The quantizer boosts subnormal scales and the transformed values by the same
# power of two before rcp so neither side overflows FP32.
_MIN_NORMAL_BF16_SCALE = 2.0**-126
_MIN_SAFE_BF16_SCALE = 2.0**-133
_BF16_SUBNORMAL_BOOST = 65536.0
# i8/e4m3 FP32 scales: |q_max| * scale must not overflow dequantization.
_MAX_SAFE_SCALE = (_BF16_MAX * _SCALE_HEADROOM) / _INT8_MAX
_MAX_SAFE_FP8_SCALE = (_BF16_MAX * _SCALE_HEADROOM) / _FP8_MAX
# i6/i4 BF16 scales: same bound per codec (i6 needs the tighter ceiling).
_MAX_SAFE_BF16_SCALE = (_BF16_MAX * _SCALE_HEADROOM) / _INT6_MAX
_MAX_SAFE_I4_BF16_SCALE = (_BF16_MAX * _SCALE_HEADROOM) / _INT4_MAX
_CODECS = ("e4m3", "i8", "mx", "i6", "i4")
_DTYPES = ("bf16", "fp16", "fp32")
_KERNEL_SPEC_VERSIONS = {
    "comm.pcie_dma.flag": 4,
    "comm.pcie_dma.add": 5,
    "comm.pcie_dma.add3": 3,
    "comm.pcie_dma.sm_copy": 3,
    "comm.pcie_dma.quant": 6,
    "comm.pcie_dma.dequant_store": 7,
    "comm.pcie_dma.dequant_add_store": 5,
    "comm.pcie_dma.dequant_accum": 4,
    "comm.pcie_dma.dequant_add_quant": 8,
    "comm.pcie_dma.wait_copy": 4,
    "comm.pcie_dma.sync_peers3": 3,
    "comm.pcie_dma.sync_peer1": 3,
}


@functools.cache
def _device_ordinal_is_pre_hopper(ordinal: int) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(int(ordinal))
    except (AssertionError, RuntimeError):
        return False
    return int(major) < 9


def _current_device_is_pre_hopper() -> bool:
    if not torch.cuda.is_available():
        return False
    return _device_ordinal_is_pre_hopper(torch.cuda.current_device())


def _device_ordinal_sm_count(ordinal: int, *, stream=None) -> int:
    # Different streams on one device may belong to different Green Contexts.
    return get_active_sm_count(ordinal, stream=stream)


def _sm89_wait_max_grid() -> int:
    raw = os.getenv("B12X_PCIE_DMA_WAIT_MAX_GRID", "").strip()
    if not raw or raw == "0":
        return _SM89_WAIT_MAX_GRID
    val = int(raw)
    if val <= 0:
        raise ValueError(f"B12X_PCIE_DMA_WAIT_MAX_GRID must be positive, got {raw!r}")
    return min(val, _SM89_WAIT_MAX_GRID)


def _wait_max_grid_cap(*, pre_hopper: bool, active_sms: int | None = None) -> int:
    if not pre_hopper:
        return _MAX_GRID
    if active_sms is None:
        active_sms = _device_ordinal_sm_count(torch.cuda.current_device())
    if active_sms <= 0:
        raise ValueError(
            f"PCIe DMA wait_add requires positive co-resident SMs, got {active_sms}"
        )
    return max(1, min(_sm89_wait_max_grid(), (active_sms // 2) - 1))


def _wait_add_grid(grid: int, stream: cuda.CUstream, *, owner: str = "PCIe DMA wait_add") -> int:
    # current_cuda_stream() returns a raw handle for Torch's current device.
    # Resolve that ordinal once for both the capability and partition checks.
    ordinal = torch.cuda.current_device()
    active_sms = None
    required_sms = 1
    if grid > 1 and _device_ordinal_is_pre_hopper(ordinal):
        active_sms = _device_ordinal_sm_count(ordinal, stream=stream)
        grid = min(grid, _wait_max_grid_cap(pre_hopper=True, active_sms=active_sms))
        # Replay cannot shrink a captured grid. Preserve the launch headroom
        # rule, not a full-grid barrier: the last CTA advances the counter
        # without waiting for any other CTA to be resident.
        if grid > 1:
            required_sms = 2 * (grid + 1)
    require_min_compute_sms(
        required_sms,
        device=ordinal,
        stream=stream,
        available_sms=active_sms,
        owner=owner,
    )
    return grid


def _max_grid_cap(*, pre_hopper: bool) -> int:
    raw = os.getenv("B12X_PCIE_DMA_MAX_GRID", "").strip()
    if raw and raw != "0":
        value = int(raw)
        if value <= 0:
            raise ValueError(f"B12X_PCIE_DMA_MAX_GRID must be positive, got {value}")
        return value
    return _SM89_MAX_GRID if pre_hopper else _MAX_GRID


def _one_tensor(ptr: cute.Pointer) -> cute.Tensor:
    return cute.make_tensor(ptr, cute.make_layout((1,)))


@dsl_user_op
def _ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u32(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_f32(addr: Int64, value: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u8(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u8 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u16 val16;
                ld.global.u16 val16, [$1];
                cvt.u32.u16 $0, val16;
            }
            """,
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u16(addr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .u16 val16;
            cvt.u16.u32 val16, $1;
            st.global.u16 [$0], val16;
        }
        """,
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_u32(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v2_u32(
    addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _publish_flag_sys(
    peer_flag_addr: Int64, counter_addr: Int64, *, loc=None, ip=None
) -> None:
    """Increment the local counter and publish it with native CUDA semantics."""

    llvm.inline_asm(
        None,
        [
            Int64(peer_flag_addr).ir_value(loc=loc, ip=ip),
            Int64(counter_addr).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .u32 value;
            ld.acquire.gpu.global.u32 value, [$1];
            add.u32 value, value, 1;
            st.release.gpu.global.u32 [$1], value;
            fence.sc.sys;
            st.relaxed.sys.global.u32 [$0], value;
        }
        """,
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wait_flag_sys(flag_addr: Int64, counter_addr: Int64, *, loc=None, ip=None) -> None:
    """Increment the expected value and wait with acquire-system loads."""

    llvm.inline_asm(
        None,
        [
            Int64(flag_addr).ir_value(loc=loc, ip=ip),
            Int64(counter_addr).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred pending;
            .reg .u32 expected, observed;
            .reg .s32 delta;
            ld.acquire.gpu.global.u32 expected, [$1];
            add.u32 expected, expected, 1;
            st.release.gpu.global.u32 [$1], expected;
        dma_wait_again:
            ld.acquire.sys.global.u32 observed, [$0];
            sub.s32 delta, observed, expected;
            setp.lt.s32 pending, delta, 0;
            @pending nanosleep.u32 64;
            @pending bra dma_wait_again;
        }
        """,
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sync_peers3_sys(
    peer0_addr: Int64,
    peer1_addr: Int64,
    peer2_addr: Int64,
    own0_addr: Int64,
    own1_addr: Int64,
    own2_addr: Int64,
    counter_addr: Int64,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single-launch 3-peer symmetric handshake (1 fence, 3 publishes, 3 acquire waits)."""

    llvm.inline_asm(
        None,
        [
            Int64(peer0_addr).ir_value(loc=loc, ip=ip),
            Int64(peer1_addr).ir_value(loc=loc, ip=ip),
            Int64(peer2_addr).ir_value(loc=loc, ip=ip),
            Int64(own0_addr).ir_value(loc=loc, ip=ip),
            Int64(own1_addr).ir_value(loc=loc, ip=ip),
            Int64(own2_addr).ir_value(loc=loc, ip=ip),
            Int64(counter_addr).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred pending;
            .reg .u32 expected, observed;
            .reg .s32 delta;
            ld.acquire.gpu.global.u32 expected, [$6];
            add.u32 expected, expected, 1;
            st.release.gpu.global.u32 [$6], expected;
            fence.sc.sys;
            st.relaxed.sys.global.u32 [$0], expected;
            st.relaxed.sys.global.u32 [$1], expected;
            st.relaxed.sys.global.u32 [$2], expected;
        dma_sync3_w0:
            ld.acquire.sys.global.u32 observed, [$3];
            sub.s32 delta, observed, expected;
            setp.lt.s32 pending, delta, 0;
            @pending nanosleep.u32 64;
            @pending bra dma_sync3_w0;
        dma_sync3_w1:
            ld.acquire.sys.global.u32 observed, [$4];
            sub.s32 delta, observed, expected;
            setp.lt.s32 pending, delta, 0;
            @pending nanosleep.u32 64;
            @pending bra dma_sync3_w1;
        dma_sync3_w2:
            ld.acquire.sys.global.u32 observed, [$5];
            sub.s32 delta, observed, expected;
            setp.lt.s32 pending, delta, 0;
            @pending nanosleep.u32 64;
            @pending bra dma_sync3_w2;
        }
        """,
        "l,l,l,l,l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sync_peer1_sys(
    peer_addr: Int64,
    own_addr: Int64,
    counter_addr: Int64,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single-launch 1-peer ring end handshake (1 fence, 1 publish, 1 acquire wait)."""

    llvm.inline_asm(
        None,
        [
            Int64(peer_addr).ir_value(loc=loc, ip=ip),
            Int64(own_addr).ir_value(loc=loc, ip=ip),
            Int64(counter_addr).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred pending;
            .reg .u32 expected, observed;
            .reg .s32 delta;
            ld.acquire.gpu.global.u32 expected, [$2];
            add.u32 expected, expected, 1;
            st.release.gpu.global.u32 [$2], expected;
            fence.sc.sys;
            st.relaxed.sys.global.u32 [$0], expected;
        dma_sync1_w0:
            ld.acquire.sys.global.u32 observed, [$1];
            sub.s32 delta, observed, expected;
            setp.lt.s32 pending, delta, 0;
            @pending nanosleep.u32 64;
            @pending bra dma_sync1_w0;
        }
        """,
        "l,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wait_flag_read_sys(
    flag_addr: Int64, counter_addr: Int64, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(flag_addr).ir_value(loc=loc, ip=ip),
                Int64(counter_addr).ir_value(loc=loc, ip=ip),
            ],
            """{
            .reg .pred pending;
            .reg .u32 observed;
            .reg .s32 delta;
            ld.acquire.gpu.global.u32 $0, [$2];
            add.u32 $0, $0, 1;
        wait_reduce_again:
            ld.acquire.sys.global.u32 observed, [$1];
            sub.s32 delta, observed, $0;
            setp.lt.s32 pending, delta, 0;
            @pending nanosleep.u32 64;
            @pending bra wait_reduce_again;
        }""",
            "=r,l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _finish_wait_reduce(
    done: Int64, counter: Int64, expected: Uint32, blocks: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int64(done).ir_value(loc=loc, ip=ip),
            Int64(counter).ir_value(loc=loc, ip=ip),
            Uint32(expected).ir_value(loc=loc, ip=ip),
            Uint32(blocks).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .u32 ticket;
            .reg .pred last;
            atom.acq_rel.gpu.global.add.u32 ticket, [$0], 1;
            add.u32 ticket, ticket, 1;
            setp.eq.u32 last, ticket, $3;
            @last st.release.gpu.global.u32 [$0], 0;
            @last st.release.gpu.global.u32 [$1], $2;
        }""",
        "l,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .u32 lo_u, hi_u;
            shl.b32 lo_u, $2, 16;
            and.b32 hi_u, $2, 0xffff0000;
            mov.b32 $0, lo_u;
            mov.b32 $1, hi_u;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_bf16x2(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_i8x4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .s32 q0, q1, q2, q3;
                .reg .u32 u0, u1, u2, u3;
                cvt.rni.s32.f32 q0, $1;
                cvt.rni.s32.f32 q1, $2;
                cvt.rni.s32.f32 q2, $3;
                cvt.rni.s32.f32 q3, $4;
                max.s32 q0, q0, -127; min.s32 q0, q0, 127;
                max.s32 q1, q1, -127; min.s32 q1, q1, 127;
                max.s32 q2, q2, -127; min.s32 q2, q2, 127;
                max.s32 q3, q3, -127; min.s32 q3, q3, 127;
                and.b32 u0, q0, 255;
                and.b32 u1, q1, 255; shl.b32 u1, u1, 8;
                and.b32 u2, q2, 255; shl.b32 u2, u2, 16;
                and.b32 u3, q3, 255; shl.b32 u3, u3, 24;
                or.b32 u0, u0, u1;
                or.b32 u2, u2, u3;
                or.b32 $0, u0, u2;
            }
            """,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_i8x4(
    packed: Uint32, *, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .s32 q0, q1, q2, q3;
            bfe.s32 q0, $4, 0, 8;
            bfe.s32 q1, $4, 8, 8;
            bfe.s32 q2, $4, 16, 8;
            bfe.s32 q3, $4, 24, 8;
            cvt.rn.f32.s32 $0, q0;
            cvt.rn.f32.s32 $1, q1;
            cvt.rn.f32.s32 $2, q2;
            cvt.rn.f32.s32 $3, q3;
        }
        """,
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [idx], loc=loc, ip=ip))
        for idx in range(4)
    )


@dsl_user_op
def _mx_scale_byte(amax: Float32, *, loc=None, ip=None) -> Uint32:
    """Match ``__nv_cvt_float_to_e8m0(..., cudaRoundPosInf)``."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(amax).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred is_zero, is_underflow, is_inf, is_nan, has_mantissa;
                .reg .u32 original, bits, mantissa, byte;
                mov.b32 original, $1;
                and.b32 original, original, 0x7fffffff;
                setp.eq.u32 is_zero, original, 0;
                setp.eq.u32 is_inf, original, 0x7f800000;
                setp.gt.u32 is_nan, original, 0x7f800000;
                mul.rn.f32 $1, $1, 0f3B124925;
                mov.b32 bits, $1;
                and.b32 mantissa, bits, 0x007fffff;
                setp.ne.u32 has_mantissa, mantissa, 0;
                setp.le.u32 is_underflow, bits, 0x00400000;
                @has_mantissa add.u32 bits, bits, 0x00800000;
                bfe.u32 byte, bits, 23, 8;
                @is_underflow mov.u32 byte, 0;
                @is_zero mov.u32 byte, 127;
                @is_inf mov.u32 byte, 254;
                @is_nan mov.u32 byte, 255;
                mov.u32 $0, byte;
            }
            """,
            "=r,+f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_scale(scale_byte: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred is_zero, is_nan;
                .reg .u32 bits;
                setp.eq.u32 is_zero, $1, 0;
                setp.eq.u32 is_nan, $1, 255;
                shl.b32 bits, $1, 23;
                @is_zero mov.u32 bits, 0x00400000;
                @is_nan mov.u32 bits, 0x7fffffff;
                mov.b32 $0, bits;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_inv_scale(scale_byte: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred is_min, is_nan;
                .reg .u32 exponent, bits;
                setp.eq.u32 is_min, $1, 254;
                setp.eq.u32 is_nan, $1, 255;
                sub.u32 exponent, 254, $1;
                shl.b32 bits, exponent, 23;
                @is_min mov.u32 bits, 0x00400000;
                @is_nan mov.u32 bits, 0x7fffffff;
                mov.b32 $0, bits;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    """Single-instruction IEEE non-FTZ reciprocal (<= 1 ULP, safe on normal scales)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "rcp.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_u32(value: Uint32, offset: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(offset)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_pack_4scales_halfwarp(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    """Gather the 4 MX E8M0 scale bytes (from h_lanes 0, 4, 8, 12) into one u32 at h_lane 0."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 b1, b2, b3, p01, p23;
                shfl.sync.bfly.b32 b1, $1, 4, 0x100f, 0xffffffff;
                shfl.sync.bfly.b32 b2, $1, 8, 0x100f, 0xffffffff;
                shfl.sync.bfly.b32 b3, b1, 8, 0x100f, 0xffffffff;
                prmt.b32 p01, $1, b1, 0x0040;
                prmt.b32 p23, b2, b3, 0x0040;
                prmt.b32 $0, p01, p23, 0x5410;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _extract_byte_u32(
    word: Uint32, byte_idx: Int32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(word).ir_value(loc=loc, ip=ip),
                Int32(byte_idx).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .u32 shift;
                shl.b32 shift, $2, 3;
                bfe.u32 $0, $1, shift, 8;
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_i8x4_fast(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Bit-exact symmetric INT8x4 packer using 3 PRMT byte-permutes instead of 10 bit ops."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .s32 q0, q1, q2, q3;
                .reg .b32 p01, p23;
                cvt.rni.s32.f32 q0, $1;
                cvt.rni.s32.f32 q1, $2;
                cvt.rni.s32.f32 q2, $3;
                cvt.rni.s32.f32 q3, $4;
                max.s32 q0, q0, -127; min.s32 q0, q0, 127;
                max.s32 q1, q1, -127; min.s32 q1, q1, 127;
                max.s32 q2, q2, -127; min.s32 q2, q2, 127;
                max.s32 q3, q3, -127; min.s32 q3, q3, 127;
                prmt.b32 p01, q0, q1, 0x0040;
                prmt.b32 p23, q2, q3, 0x0040;
                prmt.b32 $0, p01, p23, 0x5410;
            }
            """,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_i6x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Pack 8 scaled floats into signed 6-bit symmetric [-31, 31] (w0: 32b, w1: low 16b)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
            Float32(v4).ir_value(loc=loc, ip=ip),
            Float32(v5).ir_value(loc=loc, ip=ip),
            Float32(v6).ir_value(loc=loc, ip=ip),
            Float32(v7).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .s32 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .u32 u0, u1, u2, u3, u4, u5, u6, u7, t0, t1;
            cvt.rni.s32.f32 q0, $2;
            cvt.rni.s32.f32 q1, $3;
            cvt.rni.s32.f32 q2, $4;
            cvt.rni.s32.f32 q3, $5;
            cvt.rni.s32.f32 q4, $6;
            cvt.rni.s32.f32 q5, $7;
            cvt.rni.s32.f32 q6, $8;
            cvt.rni.s32.f32 q7, $9;
            max.s32 q0, q0, -31; min.s32 q0, q0, 31;
            max.s32 q1, q1, -31; min.s32 q1, q1, 31;
            max.s32 q2, q2, -31; min.s32 q2, q2, 31;
            max.s32 q3, q3, -31; min.s32 q3, q3, 31;
            max.s32 q4, q4, -31; min.s32 q4, q4, 31;
            max.s32 q5, q5, -31; min.s32 q5, q5, 31;
            max.s32 q6, q6, -31; min.s32 q6, q6, 31;
            max.s32 q7, q7, -31; min.s32 q7, q7, 31;
            and.b32 u0, q0, 63;
            and.b32 u1, q1, 63; shl.b32 u1, u1, 6;
            and.b32 u2, q2, 63; shl.b32 u2, u2, 12;
            and.b32 u3, q3, 63; shl.b32 u3, u3, 18;
            and.b32 u4, q4, 63; shl.b32 u4, u4, 24;
            and.b32 u5, q5, 63; shl.b32 t0, u5, 30;
            or.b32 u0, u0, u1;
            or.b32 u2, u2, u3;
            or.b32 u4, u4, t0;
            or.b32 u0, u0, u2;
            or.b32 $0, u0, u4;
            shr.u32 t1, u5, 2;
            and.b32 u6, q6, 63; shl.b32 u6, u6, 4;
            and.b32 u7, q7, 63; shl.b32 u7, u7, 10;
            or.b32 t1, t1, u6;
            or.b32 $1, t1, u7;
        }
        """,
        "=r,=r,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_i6x8(
    w0: Uint32, w1: Uint32, *, loc=None, ip=None
) -> tuple[
    Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
]:
    """Unpack 8 signed 6-bit integers from (w0: 32b, w1: low 16b) to FP32."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Uint32(w0).ir_value(loc=loc, ip=ip), Uint32(w1).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .s32 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .u32 hi_lo, hi_hi, hi24;
            bfe.s32 q0, $8, 0, 6;
            bfe.s32 q1, $8, 6, 6;
            bfe.s32 q2, $8, 12, 6;
            bfe.s32 q3, $8, 18, 6;
            bfe.s32 q4, $8, 24, 6;
            shr.u32 hi_lo, $8, 30;
            shl.b32 hi_hi, $9, 2;
            or.b32 hi24, hi_lo, hi_hi;
            bfe.s32 q5, hi24, 0, 6;
            bfe.s32 q6, hi24, 6, 6;
            bfe.s32 q7, hi24, 12, 6;
            cvt.rn.f32.s32 $0, q0;
            cvt.rn.f32.s32 $1, q1;
            cvt.rn.f32.s32 $2, q2;
            cvt.rn.f32.s32 $3, q3;
            cvt.rn.f32.s32 $4, q4;
            cvt.rn.f32.s32 $5, q5;
            cvt.rn.f32.s32 $6, q6;
            cvt.rn.f32.s32 $7, q7;
        }
        """,
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [idx], loc=loc, ip=ip))
        for idx in range(8)
    )


@dsl_user_op
def _pack_i4x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Pack 8 scaled floats into signed 4-bit symmetric [-7, 7] inside one u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
                Float32(v4).ir_value(loc=loc, ip=ip),
                Float32(v5).ir_value(loc=loc, ip=ip),
                Float32(v6).ir_value(loc=loc, ip=ip),
                Float32(v7).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .s32 q0, q1, q2, q3, q4, q5, q6, q7;
                .reg .u32 u0, u1, u2, u3, u4, u5, u6, u7;
                cvt.rni.s32.f32 q0, $1;
                cvt.rni.s32.f32 q1, $2;
                cvt.rni.s32.f32 q2, $3;
                cvt.rni.s32.f32 q3, $4;
                cvt.rni.s32.f32 q4, $5;
                cvt.rni.s32.f32 q5, $6;
                cvt.rni.s32.f32 q6, $7;
                cvt.rni.s32.f32 q7, $8;
                max.s32 q0, q0, -7; min.s32 q0, q0, 7;
                max.s32 q1, q1, -7; min.s32 q1, q1, 7;
                max.s32 q2, q2, -7; min.s32 q2, q2, 7;
                max.s32 q3, q3, -7; min.s32 q3, q3, 7;
                max.s32 q4, q4, -7; min.s32 q4, q4, 7;
                max.s32 q5, q5, -7; min.s32 q5, q5, 7;
                max.s32 q6, q6, -7; min.s32 q6, q6, 7;
                max.s32 q7, q7, -7; min.s32 q7, q7, 7;
                and.b32 u0, q0, 15;
                and.b32 u1, q1, 15; shl.b32 u1, u1, 4;
                and.b32 u2, q2, 15; shl.b32 u2, u2, 8;
                and.b32 u3, q3, 15; shl.b32 u3, u3, 12;
                and.b32 u4, q4, 15; shl.b32 u4, u4, 16;
                and.b32 u5, q5, 15; shl.b32 u5, u5, 20;
                and.b32 u6, q6, 15; shl.b32 u6, u6, 24;
                and.b32 u7, q7, 15; shl.b32 u7, u7, 28;
                or.b32 u0, u0, u1;
                or.b32 u2, u2, u3;
                or.b32 u4, u4, u5;
                or.b32 u6, u6, u7;
                or.b32 u0, u0, u2;
                or.b32 u4, u4, u6;
                or.b32 $0, u0, u4;
            }
            """,
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_i4x8(
    w0: Uint32, *, loc=None, ip=None
) -> tuple[
    Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
]:
    """Unpack 8 signed 4-bit integers from one u32 to FP32."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Uint32(w0).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .s32 q0, q1, q2, q3, q4, q5, q6, q7;
            bfe.s32 q0, $8, 0, 4;
            bfe.s32 q1, $8, 4, 4;
            bfe.s32 q2, $8, 8, 4;
            bfe.s32 q3, $8, 12, 4;
            bfe.s32 q4, $8, 16, 4;
            bfe.s32 q5, $8, 20, 4;
            bfe.s32 q6, $8, 24, 4;
            bfe.s32 q7, $8, 28, 4;
            cvt.rn.f32.s32 $0, q0;
            cvt.rn.f32.s32 $1, q1;
            cvt.rn.f32.s32 $2, q2;
            cvt.rn.f32.s32 $3, q3;
            cvt.rn.f32.s32 $4, q4;
            cvt.rn.f32.s32 $5, q5;
            cvt.rn.f32.s32 $6, q6;
            cvt.rn.f32.s32 $7, q7;
        }
        """,
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [idx], loc=loc, ip=ip))
        for idx in range(8)
    )


@dsl_user_op
def _f32_to_bf16_scale_and_f32(
    scale: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Float32]:
    """Round FP32 scale to BF16 (low 16b of u32) and return exact reconstructed FP32 scale."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(scale).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 packed, hi_bits;
            cvt.rn.bf16x2.f32 packed, $2, $2;
            and.b32 $0, packed, 0xffff;
            shl.b32 hi_bits, $0, 16;
            mov.b32 $1, hi_bits;
        }
        """,
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16_pack_4scales_halfwarp(
    scale_u16: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Gather 4 BF16 scales (from h_lanes 0, 4, 8, 12) into (s01, s23) at h_lane 0."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(scale_u16).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 s1, s2, s3;
            shfl.sync.bfly.b32 s1, $2, 4, 0x100f, 0xffffffff;
            shfl.sync.bfly.b32 s2, $2, 8, 0x100f, 0xffffffff;
            shfl.sync.bfly.b32 s3, s1, 8, 0x100f, 0xffffffff;
            prmt.b32 $0, $2, s1, 0x5410;
            prmt.b32 $1, s2, s3, 0x5410;
        }
        """,
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _extract_bf16_scale(
    word: Uint32, hi_flag: Int32, *, loc=None, ip=None
) -> Float32:
    """Extract low (hi_flag == 0) or high (hi_flag != 0) BF16 scale from u32 as FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip), Int32(hi_flag).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u32 lo_u, hi_u, res_u;
                .reg .pred is_hi;
                shl.b32 lo_u, $1, 16;
                and.b32 hi_u, $1, 0xffff0000;
                setp.ne.s32 is_hi, $2, 0;
                selp.b32 res_u, hi_u, lo_u, is_hi;
                mov.b32 $0, res_u;
            }
            """,
            "=f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _wht_bfly_step_f32(
    val: Float32, sign_mask: Uint32, offset: int, *, loc=None, ip=None
) -> Float32:
    """One 4-lane segment WHT butterfly step: lo lane -> val+peer, hi lane -> peer-val."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Uint32(sign_mask).ir_value(loc=loc, ip=ip),
            ],
            f"""
            {{
                .reg .b32 v_bits, sv_bits;
                .reg .f32 peer, signed_v;
                shfl.sync.bfly.b32 peer, $1, {int(offset)}, 0x1c03, 0xffffffff;
                mov.b32 v_bits, $1;
                xor.b32 sv_bits, v_bits, $2;
                mov.b32 signed_v, sv_bits;
                add.f32 $0, peer, signed_v;
            }}
            """,
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _wht32_fwd_x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    h_lane: Int32,
) -> tuple[
    Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
]:
    """Bounded 32-point WHT (H/32) across 4 lanes x 8 elems.

    Pre-scaling by 1/32 keeps every butterfly intermediate bounded by
    max|input|. The exact inverse is 32 * (H/32) applied to the transformed
    vector.
    """
    fwd = Float32(_WHT32_FWD_SCALE)
    v0 = v0 * fwd
    v1 = v1 * fwd
    v2 = v2 * fwd
    v3 = v3 * fwd
    v4 = v4 * fwd
    v5 = v5 * fwd
    v6 = v6 * fwd
    v7 = v7 * fwd
    a0, a1 = v0 + v1, v0 - v1
    a2, a3 = v2 + v3, v2 - v3
    a4, a5 = v4 + v5, v4 - v5
    a6, a7 = v6 + v7, v6 - v7
    b0, b2 = a0 + a2, a0 - a2
    b1, b3 = a1 + a3, a1 - a3
    b4, b6 = a4 + a6, a4 - a6
    b5, b7 = a5 + a7, a5 - a7
    c0, c4 = b0 + b4, b0 - b4
    c1, c5 = b1 + b5, b1 - b5
    c2, c6 = b2 + b6, b2 - b6
    c3, c7 = b3 + b7, b3 - b7
    sign1 = Uint32(h_lane & Int32(1)) << Uint32(31)
    sign2 = Uint32(h_lane & Int32(2)) << Uint32(30)
    d0 = _wht_bfly_step_f32(c0, sign1, 1)
    d1 = _wht_bfly_step_f32(c1, sign1, 1)
    d2 = _wht_bfly_step_f32(c2, sign1, 1)
    d3 = _wht_bfly_step_f32(c3, sign1, 1)
    d4 = _wht_bfly_step_f32(c4, sign1, 1)
    d5 = _wht_bfly_step_f32(c5, sign1, 1)
    d6 = _wht_bfly_step_f32(c6, sign1, 1)
    d7 = _wht_bfly_step_f32(c7, sign1, 1)
    e0 = _wht_bfly_step_f32(d0, sign2, 2)
    e1 = _wht_bfly_step_f32(d1, sign2, 2)
    e2 = _wht_bfly_step_f32(d2, sign2, 2)
    e3 = _wht_bfly_step_f32(d3, sign2, 2)
    e4 = _wht_bfly_step_f32(d4, sign2, 2)
    e5 = _wht_bfly_step_f32(d5, sign2, 2)
    e6 = _wht_bfly_step_f32(d6, sign2, 2)
    e7 = _wht_bfly_step_f32(d7, sign2, 2)
    return e0, e1, e2, e3, e4, e5, e6, e7


@cute.jit
def _wht32_inv_x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    h_lane: Int32,
) -> tuple[
    Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
]:
    """Exact inverse of ``_wht32_fwd_x8``: returns 32 * (H/32) * x in FP32.

    The inverse deliberately performs no clipping.  Fused additive callers
    (for example ``_DequantAccumLaunch`` and ``_DequantAddStoreLaunch``) add
    the local BF16 operand after this inverse, so a finite FP32 reconstructed
    subtotal above BF16 max must survive through that local addition.  BF16
    saturation is applied only at the final storage boundary in
    ``_store_bf16x8`` / ``_store_bf16x4``.
    """
    e0, e1, e2, e3, e4, e5, e6, e7 = _wht32_fwd_x8(
        v0, v1, v2, v3, v4, v5, v6, v7, h_lane
    )
    inv = Float32(_WHT32_INV_SCALE)
    return (
        e0 * inv,
        e1 * inv,
        e2 * inv,
        e3 * inv,
        e4 * inv,
        e5 * inv,
        e6 * inv,
        e7 * inv,
    )


@cute.jit
def _load_bf16x4(
    src: cute.Tensor, elem0: Int64
) -> tuple[Float32, Float32, Float32, Float32]:
    lo, hi = _ld_global_v2_u32(get_ptr_as_int64(src, elem0))
    v0, v1 = _unpack_bf16x2(lo)
    v2, v3 = _unpack_bf16x2(hi)
    return v0, v1, v2, v3


@cute.jit
def _load_bf16x8(
    src: cute.Tensor, elem0: Int64, aligned16
) -> tuple[
    Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32
]:
    addr = get_ptr_as_int64(src, elem0)
    w0, w1, w2, w3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if aligned16:
        w0, w1, w2, w3 = ld_global_v4_u32(addr)
    else:
        w0, w1 = _ld_global_v2_u32(addr)
        w2, w3 = _ld_global_v2_u32(addr + Int64(8))
    v0, v1 = _unpack_bf16x2(w0)
    v2, v3 = _unpack_bf16x2(w1)
    v4, v5 = _unpack_bf16x2(w2)
    v6, v7 = _unpack_bf16x2(w3)
    return v0, v1, v2, v3, v4, v5, v6, v7


@dsl_user_op
def _saturate_bf16_f32(
    v: Float32, *, loc=None, ip=None
) -> Float32:
    """Clamp finite FP32 to +/-BF16 max while propagating NaN.

    Plain PTX ``min.f32``/``max.f32`` (used by ``fmin_f32``/``fmax_f32``)
    select the numeric operand when exactly one input is NaN, which would
    silently turn the MX NaN scale (byte 255) and any other NaN into
    ``-BF16_MAX``.  Select the original operand when it is NaN so the final
    BF16 pack receives NaN instead of the negative maximum.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(v).ir_value(loc=loc, ip=ip),
                Float32(-_BF16_MAX).ir_value(loc=loc, ip=ip),
                Float32(_BF16_MAX).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 clamped;
                .reg .pred is_nan;
                max.f32 clamped, $1, $2;
                min.f32 clamped, clamped, $3;
                setp.nan.f32 is_nan, $1, $1;
                selp.f32 $0, $1, clamped, is_nan;
            }
            """,
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _store_bf16x8(
    dst: cute.Tensor,
    elem0: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    aligned16,
) -> None:
    addr = get_ptr_as_int64(dst, elem0)
    w0 = _pack_bf16x2(_saturate_bf16_f32(v0), _saturate_bf16_f32(v1))
    w1 = _pack_bf16x2(_saturate_bf16_f32(v2), _saturate_bf16_f32(v3))
    w2 = _pack_bf16x2(_saturate_bf16_f32(v4), _saturate_bf16_f32(v5))
    w3 = _pack_bf16x2(_saturate_bf16_f32(v6), _saturate_bf16_f32(v7))
    if aligned16:
        st_global_v4_u32(addr, w0, w1, w2, w3)
    else:
        _st_global_v2_u32(addr, w0, w1)
        _st_global_v2_u32(addr + Int64(8), w2, w3)


@cute.jit
def _load_u32x2(
    payload: cute.Tensor, word0: Int64, aligned8
) -> tuple[Uint32, Uint32]:
    addr = get_ptr_as_int64(payload, word0)
    p0, p1 = Uint32(0), Uint32(0)
    if aligned8:
        p0, p1 = _ld_global_v2_u32(addr)
    else:
        p0 = _ld_global_u32(addr)
        p1 = _ld_global_u32(addr + Int64(4))
    return p0, p1


@cute.jit
def _store_u32x2(
    payload: cute.Tensor, word0: Int64, p0: Uint32, p1: Uint32, aligned8
) -> None:
    addr = get_ptr_as_int64(payload, word0)
    if aligned8:
        _st_global_v2_u32(addr, p0, p1)
    else:
        _st_global_u32(addr, p0)
        _st_global_u32(addr + Int64(4), p1)


@cute.jit
def _local_amax_8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
) -> Float32:
    m0 = fmax_f32(
        fmax_f32(fabs_f32(v0), fabs_f32(v1)),
        fmax_f32(fabs_f32(v2), fabs_f32(v3)),
    )
    m1 = fmax_f32(
        fmax_f32(fabs_f32(v4), fabs_f32(v5)),
        fmax_f32(fabs_f32(v6), fabs_f32(v7)),
    )
    return fmax_f32(m0, m1)


@cute.jit
def _warp_amax_16_x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
) -> Float32:
    amax = _local_amax_8(v0, v1, v2, v3, v4, v5, v6, v7)
    for offset in cutlass.range_constexpr(4):
        amax = fmax_f32(
            amax,
            cute.arch.shuffle_sync_bfly(
                amax, offset=8 >> offset, mask_and_clamp=0x100F
            ),
        )
    return amax


@cute.jit
def _warp_amax_4_x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
) -> Float32:
    amax = _local_amax_8(v0, v1, v2, v3, v4, v5, v6, v7)
    for offset in cutlass.range_constexpr(2):
        amax = fmax_f32(
            amax,
            cute.arch.shuffle_sync_bfly(
                amax, offset=2 >> offset, mask_and_clamp=0x1C03
            ),
        )
    return amax


@cute.jit
def _decode_payload_x8_raw(
    codec: cutlass.Constexpr,
    payload: cute.Tensor,
    scales: cute.Tensor,
    block: Int64,
    h_lane: Int32,
    aligned8,
) -> tuple[
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
]:
    if cutlass.const_expr(codec == "i6"):
        blk_word = block * Int64(24)
        w0 = _ld_global_u32(get_ptr_as_int64(payload, blk_word + Int64(h_lane)))
        w1 = _ld_global_u16(
            get_ptr_as_int64(payload, blk_word + Int64(16)) + Int64(h_lane) * Int64(2)
        )
        scale_group = h_lane >> Int32(2)
        scale_word = _ld_global_u32(
            get_ptr_as_int64(
                scales, block * Int64(2) + Int64(scale_group >> Int32(1))
            )
        )
        scale = _extract_bf16_scale(scale_word, scale_group & Int32(1))
        q0, q1, q2, q3, q4, q5, q6, q7 = _unpack_i6x8(w0, w1)
        return q0, q1, q2, q3, q4, q5, q6, q7, scale
    if cutlass.const_expr(codec == "i4"):
        blk_word = block * Int64(16)
        w0 = _ld_global_u32(get_ptr_as_int64(payload, blk_word + Int64(h_lane)))
        scale_group = h_lane >> Int32(2)
        scale_word = _ld_global_u32(
            get_ptr_as_int64(
                scales, block * Int64(2) + Int64(scale_group >> Int32(1))
            )
        )
        scale = _extract_bf16_scale(scale_word, scale_group & Int32(1))
        q0, q1, q2, q3, q4, q5, q6, q7 = _unpack_i4x8(w0)
        return q0, q1, q2, q3, q4, q5, q6, q7, scale
    word0 = block * Int64(_QUANT_BLOCK // 4) + Int64(h_lane) * Int64(2)
    p0, p1 = _load_u32x2(payload, word0, aligned8)
    if cutlass.const_expr(codec == "i8"):
        scale = _ld_global_f32(get_ptr_as_int64(scales, block))
        q0, q1, q2, q3 = _unpack_i8x4(p0)
        q4, q5, q6, q7 = _unpack_i8x4(p1)
    elif cutlass.const_expr(codec == "mx"):
        scale_word = _ld_global_u32(
            get_ptr_as_int64(scales, block * Int64(_MX_SCALES_PER_BLOCK))
        )
        scale_group = h_lane >> Int32(2)
        scale = _mx_scale(_extract_byte_u32(scale_word, scale_group))
        q0, q1, q2, q3 = cvt_e4m3x4_to_f32x4(p0)
        q4, q5, q6, q7 = cvt_e4m3x4_to_f32x4(p1)
    else:
        scale = _ld_global_f32(get_ptr_as_int64(scales, block))
        q0, q1, q2, q3 = cvt_e4m3x4_to_f32x4(p0)
        q4, q5, q6, q7 = cvt_e4m3x4_to_f32x4(p1)
    return q0, q1, q2, q3, q4, q5, q6, q7, scale


@cute.jit
def _quantize_and_store_x8(
    codec: cutlass.Constexpr,
    payload_out: cute.Tensor,
    scales_out: cute.Tensor,
    warp_block0: Int64,
    block: Int64,
    blocks: Int64,
    lane: Int32,
    h_lane: Int32,
    active,
    pout_aligned8,
    sout_aligned8,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
) -> None:
    if cutlass.const_expr(codec in ("i6", "i4")):
        amax = _warp_amax_4_x8(v0, v1, v2, v3, v4, v5, v6, v7)
        inv_max = _INV_INT6_MAX if codec == "i6" else _INV_INT4_MAX
        raw_scale = amax * Float32(inv_max)
        max_safe_scale = (
            Float32(_MAX_SAFE_BF16_SCALE)
            if codec == "i6"
            else Float32(_MAX_SAFE_I4_BF16_SCALE)
        )
        if raw_scale > max_safe_scale:
            # Clamp +Inf/overflowing inputs to a codec-specific ceiling so
            # _rcp_approx_f32 stays > 0 and q_max * scale remains finite on
            # dequantization (BF16 max), instead of overflowing to Inf.
            raw_scale = max_safe_scale
        if not (raw_scale >= Float32(_MIN_SAFE_BF16_SCALE)):
            # Clamp subnormal/zero scales to the BF16 subnormal floor rather
            # than resetting to 1.0, which would wipe small non-zero blocks.
            raw_scale = Float32(_MIN_SAFE_BF16_SCALE)
        scale_u16, scale_f32 = _f32_to_bf16_scale_and_f32(raw_scale)
        s01, s23 = _bf16_pack_4scales_halfwarp(scale_u16)
        # rcp.approx.f32 maps subnormal inputs to Inf.  For BF16 subnormal
        # scales, scale both the reciprocal input and the values by 2^16 so
        # the reciprocal stays normal and v/scale remains finite (q <= qmax).
        boost = Float32(1.0)
        if scale_f32 < Float32(_MIN_NORMAL_BF16_SCALE):
            boost = Float32(_BF16_SUBNORMAL_BOOST)
        inv_scale = _rcp_approx_f32(scale_f32 * boost)
        if active and h_lane == Int32(0):
            s_addr = get_ptr_as_int64(scales_out, block * Int64(2))
            if sout_aligned8:
                _st_global_v2_u32(s_addr, s01, s23)
            else:
                _st_global_u32(s_addr, s01)
                _st_global_u32(s_addr + Int64(4), s23)
        if cutlass.const_expr(codec == "i6"):
            w0, w1 = _pack_i6x8(
                (v0 * boost) * inv_scale,
                (v1 * boost) * inv_scale,
                (v2 * boost) * inv_scale,
                (v3 * boost) * inv_scale,
                (v4 * boost) * inv_scale,
                (v5 * boost) * inv_scale,
                (v6 * boost) * inv_scale,
                (v7 * boost) * inv_scale,
            )
            if active:
                blk_word = block * Int64(24)
                _st_global_u32(
                    get_ptr_as_int64(payload_out, blk_word + Int64(h_lane)), w0
                )
                _st_global_u16(
                    get_ptr_as_int64(payload_out, blk_word + Int64(16))
                    + Int64(h_lane) * Int64(2),
                    w1,
                )
        else:
            w0 = _pack_i4x8(
                (v0 * boost) * inv_scale,
                (v1 * boost) * inv_scale,
                (v2 * boost) * inv_scale,
                (v3 * boost) * inv_scale,
                (v4 * boost) * inv_scale,
                (v5 * boost) * inv_scale,
                (v6 * boost) * inv_scale,
                (v7 * boost) * inv_scale,
            )
            if active:
                blk_word = block * Int64(16)
                _st_global_u32(
                    get_ptr_as_int64(payload_out, blk_word + Int64(h_lane)), w0
                )
    else:
        scale_u32 = Uint32(0)
        p0 = Uint32(0)
        p1 = Uint32(0)
        if cutlass.const_expr(codec == "mx"):
            amax = _warp_amax_4_x8(v0, v1, v2, v3, v4, v5, v6, v7)
            scale_byte = _mx_scale_byte(amax)
            scale_u32 = _mx_pack_4scales_halfwarp(scale_byte)
            inv_scale = _mx_inv_scale(scale_byte)
            p0 = cvt_f32x4_to_e4m3x4(
                v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale
            )
            p1 = cvt_f32x4_to_e4m3x4(
                v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale
            )
        else:
            amax = _warp_amax_16_x8(v0, v1, v2, v3, v4, v5, v6, v7)
            inv_max = _INV_INT8_MAX if codec == "i8" else _INV_FP8_MAX
            scale = amax * Float32(inv_max)
            max_safe_scale = (
                Float32(_MAX_SAFE_SCALE)
                if codec == "i8"
                else Float32(_MAX_SAFE_FP8_SCALE)
            )
            if scale > max_safe_scale:
                # Clamp +Inf inputs so Inf * inv_scale saturates instead of NaN,
                # and keep |q_max| * scale finite during dequantization.
                scale = max_safe_scale
            if not (scale >= Float32(_MIN_SAFE_SCALE)):
                # Clamp subnormal/zero scale to FLT_MIN before rcp.approx.f32,
                # which maps subnormal inputs to +/-Inf (0*Inf -> NaN).
                scale = Float32(_MIN_SAFE_SCALE)
            scale_u32 = _f32_as_u32(scale)
            inv_scale = _rcp_approx_f32(scale)
            if cutlass.const_expr(codec == "i8"):
                p0 = _pack_i8x4_fast(
                    v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale
                )
                p1 = _pack_i8x4_fast(
                    v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale
                )
            else:
                p0 = cvt_f32x4_to_e4m3x4(
                    v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale
                )
                p1 = cvt_f32x4_to_e4m3x4(
                    v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale
                )
        scale_hi = _shfl_bfly_u32(scale_u32, 16)
        both_active = warp_block0 + Int64(1) < blocks
        if sout_aligned8 and both_active:
            if lane == Int32(0):
                if cutlass.const_expr(codec == "mx"):
                    _st_global_v2_u32(
                        get_ptr_as_int64(
                            scales_out, warp_block0 * Int64(_MX_SCALES_PER_BLOCK)
                        ),
                        scale_u32,
                        scale_hi,
                    )
                else:
                    _st_global_v2_u32(
                        get_ptr_as_int64(scales_out, warp_block0),
                        scale_u32,
                        scale_hi,
                    )
        else:
            if active and h_lane == Int32(0):
                if cutlass.const_expr(codec == "mx"):
                    _st_global_u32(
                        get_ptr_as_int64(
                            scales_out, block * Int64(_MX_SCALES_PER_BLOCK)
                        ),
                        scale_u32,
                    )
                else:
                    _st_global_u32(get_ptr_as_int64(scales_out, block), scale_u32)
        word0 = block * Int64(_QUANT_BLOCK // 4) + Int64(h_lane) * Int64(2)
        if active:
            _store_u32x2(payload_out, word0, p0, p1, pout_aligned8)


@cute.jit
def _store_bf16x4(
    dst: cute.Tensor,
    elem0: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
) -> None:
    _st_global_v2_u32(
        get_ptr_as_int64(dst, elem0),
        _pack_bf16x2(_saturate_bf16_f32(v0), _saturate_bf16_f32(v1)),
        _pack_bf16x2(_saturate_bf16_f32(v2), _saturate_bf16_f32(v3)),
    )


@cute.jit
def _warp_amax_32(v0: Float32, v1: Float32, v2: Float32, v3: Float32) -> Float32:
    amax = fmax_f32(
        fmax_f32(fabs_f32(v0), fabs_f32(v1)),
        fmax_f32(fabs_f32(v2), fabs_f32(v3)),
    )
    for offset in cutlass.range_constexpr(5):
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=16 >> offset))
    return amax


@cute.jit
def _warp_amax_8(v0: Float32, v1: Float32, v2: Float32, v3: Float32) -> Float32:
    amax = fmax_f32(
        fmax_f32(fabs_f32(v0), fabs_f32(v1)),
        fmax_f32(fabs_f32(v2), fabs_f32(v3)),
    )
    for offset in cutlass.range_constexpr(3):
        amax = fmax_f32(
            amax,
            cute.arch.shuffle_sync_bfly(
                # CUDA's ``width=8`` encodes both the 8-lane clamp and the
                # segment mask in the PTX ``c`` operand: ((32-8)<<8)|7.
                amax,
                offset=4 >> offset,
                mask_and_clamp=0x1807,
            ),
        )
    return amax


class _FlagLaunch:
    def __init__(self, wait: bool) -> None:
        self._wait = bool(wait)

    @cute.jit
    def __call__(
        self,
        flag_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(_one_tensor(flag_ptr), _one_tensor(counter_ptr)).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, flag: cute.Tensor, counter: cute.Tensor) -> None:
        flag_addr = get_ptr_as_int64(flag, Int64(0))
        counter_addr = get_ptr_as_int64(counter, Int64(0))
        if cutlass.const_expr(self._wait):
            _wait_flag_sys(flag_addr, counter_addr)
        else:
            _publish_flag_sys(flag_addr, counter_addr)


class _SyncPeers3Launch:
    @cute.jit
    def __call__(
        self,
        peer0_ptr: cute.Pointer,
        peer1_ptr: cute.Pointer,
        peer2_ptr: cute.Pointer,
        own0_ptr: cute.Pointer,
        own1_ptr: cute.Pointer,
        own2_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(peer0_ptr),
            _one_tensor(peer1_ptr),
            _one_tensor(peer2_ptr),
            _one_tensor(own0_ptr),
            _one_tensor(own1_ptr),
            _one_tensor(own2_ptr),
            _one_tensor(counter_ptr),
        ).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        peer0: cute.Tensor,
        peer1: cute.Tensor,
        peer2: cute.Tensor,
        own0: cute.Tensor,
        own1: cute.Tensor,
        own2: cute.Tensor,
        counter: cute.Tensor,
    ) -> None:
        _sync_peers3_sys(
            get_ptr_as_int64(peer0, Int64(0)),
            get_ptr_as_int64(peer1, Int64(0)),
            get_ptr_as_int64(peer2, Int64(0)),
            get_ptr_as_int64(own0, Int64(0)),
            get_ptr_as_int64(own1, Int64(0)),
            get_ptr_as_int64(own2, Int64(0)),
            get_ptr_as_int64(counter, Int64(0)),
        )


class _SyncPeer1Launch:
    """Single-launch 1-peer ring end handshake (replaces separate set + wait FlagLaunch)."""

    @cute.jit
    def __call__(
        self,
        peer_ptr: cute.Pointer,
        own_ptr: cute.Pointer,
        counter_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(peer_ptr),
            _one_tensor(own_ptr),
            _one_tensor(counter_ptr),
        ).launch(
            grid=(1, 1, 1),
            block=(1, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        peer: cute.Tensor,
        own: cute.Tensor,
        counter: cute.Tensor,
    ) -> None:
        _sync_peer1_sys(
            get_ptr_as_int64(peer, Int64(0)),
            get_ptr_as_int64(own, Int64(0)),
            get_ptr_as_int64(counter, Int64(0)),
        )


class _WaitCopyLaunch:
    """Fused flag-wait + 4x-unrolled 16B local D2D copy (eliminates FlagLaunch + MemcpyD2D)."""

    @cute.jit
    def __call__(
        self,
        dst_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        wait_flag_ptr: cute.Pointer,
        wait_counter_ptr: cute.Pointer,
        wait_arrived_ptr: cute.Pointer,
        packs: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(dst_ptr),
            _one_tensor(src_ptr),
            _one_tensor(wait_flag_ptr),
            _one_tensor(wait_counter_ptr),
            _one_tensor(wait_arrived_ptr),
            packs,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst: cute.Tensor,
        src: cute.Tensor,
        wait_flag: cute.Tensor,
        wait_counter: cute.Tensor,
        wait_arrived: cute.Tensor,
        packs: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        expected = Uint32(0)
        if tidx == 0:
            expected = _wait_flag_read_sys(
                get_ptr_as_int64(wait_flag, Int64(0)),
                get_ptr_as_int64(wait_counter, Int64(0)),
            )
        cute.arch.sync_threads()
        idx = Int64(bidx) * Int64(_THREADS) + Int64(tidx)
        step = Int64(gdim) * Int64(_THREADS)
        step4 = step * Int64(4)
        while idx + step * Int64(3) < packs:
            i0 = idx * Int64(4)
            i1 = (idx + step) * Int64(4)
            i2 = (idx + step * Int64(2)) * Int64(4)
            i3 = (idx + step * Int64(3)) * Int64(4)
            w0 = ld_global_v4_u32(get_ptr_as_int64(src, i0))
            w1 = ld_global_v4_u32(get_ptr_as_int64(src, i1))
            w2 = ld_global_v4_u32(get_ptr_as_int64(src, i2))
            w3 = ld_global_v4_u32(get_ptr_as_int64(src, i3))
            st_global_v4_u32(get_ptr_as_int64(dst, i0), *w0)
            st_global_v4_u32(get_ptr_as_int64(dst, i1), *w1)
            st_global_v4_u32(get_ptr_as_int64(dst, i2), *w2)
            st_global_v4_u32(get_ptr_as_int64(dst, i3), *w3)
            idx += step4
        while idx < packs:
            i0 = idx * Int64(4)
            w0 = ld_global_v4_u32(get_ptr_as_int64(src, i0))
            st_global_v4_u32(get_ptr_as_int64(dst, i0), *w0)
            idx += step
        cute.arch.sync_threads()
        if tidx == 0:
            _finish_wait_reduce(
                get_ptr_as_int64(wait_arrived, Int64(0)),
                get_ptr_as_int64(wait_counter, Int64(0)),
                expected,
                Uint32(gdim),
            )


class _AddLaunch:
    def __init__(self, dtype_name: str, wait=False) -> None:
        self._dtype_name = dtype_name
        self.wait = bool(wait)

    @cute.jit
    def __call__(
        self,
        dst_ptr: cute.Pointer,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        wait_flag_ptr: cute.Pointer,
        wait_counter_ptr: cute.Pointer,
        wait_arrived_ptr: cute.Pointer,
        packs: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(dst_ptr),
            _one_tensor(a_ptr),
            _one_tensor(b_ptr),
            _one_tensor(wait_flag_ptr),
            _one_tensor(wait_counter_ptr),
            _one_tensor(wait_arrived_ptr),
            packs,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst: cute.Tensor,
        a_src: cute.Tensor,
        b_src: cute.Tensor,
        wait_flag: cute.Tensor,
        wait_counter: cute.Tensor,
        wait_arrived: cute.Tensor,
        packs: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        expected = Uint32(0)
        if cutlass.const_expr(self.wait):
            if tidx == 0:
                expected = _wait_flag_read_sys(
                    get_ptr_as_int64(wait_flag, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                )
            cute.arch.sync_threads()
            # Establish CTA-wide system-scope acquire ordering for Warps 1..7
            # that did not participate in thread 0's ld.acquire.sys poll loop.
            _fence_acquire_sys()
        idx = Int64(bidx) * Int64(_THREADS) + Int64(tidx)
        step = Int64(gdim) * Int64(_THREADS)
        while idx < packs:
            if cutlass.const_expr(self._dtype_name == "fp32"):
                elem0 = idx * Int64(4)
                if cutlass.const_expr(self.wait):
                    aw = ld_relaxed_sys_global_v4_u32(get_ptr_as_int64(a_src, elem0))
                    bw = ld_relaxed_sys_global_v4_u32(get_ptr_as_int64(b_src, elem0))
                    av = (
                        u32_as_f32(aw[0]),
                        u32_as_f32(aw[1]),
                        u32_as_f32(aw[2]),
                        u32_as_f32(aw[3]),
                    )
                    bv = (
                        u32_as_f32(bw[0]),
                        u32_as_f32(bw[1]),
                        u32_as_f32(bw[2]),
                        u32_as_f32(bw[3]),
                    )
                else:
                    av = ld_global_v4_f32(get_ptr_as_int64(a_src, elem0))
                    bv = ld_global_v4_f32(get_ptr_as_int64(b_src, elem0))
                st_global_v4_f32(
                    get_ptr_as_int64(dst, elem0),
                    av[0] + bv[0],
                    av[1] + bv[1],
                    av[2] + bv[2],
                    av[3] + bv[3],
                )
            else:
                elem0 = idx * Int64(8)
                if cutlass.const_expr(self.wait):
                    aw = ld_relaxed_sys_global_v4_u32(get_ptr_as_int64(a_src, elem0))
                    bw = ld_relaxed_sys_global_v4_u32(get_ptr_as_int64(b_src, elem0))
                else:
                    aw = ld_global_v4_u32(get_ptr_as_int64(a_src, elem0))
                    bw = ld_global_v4_u32(get_ptr_as_int64(b_src, elem0))
                out = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self._dtype_name == "bf16"):
                        a0, a1 = _unpack_bf16x2(aw[word])
                        b0, b1 = _unpack_bf16x2(bw[word])
                        out[word] = _pack_bf16x2(a0 + b0, a1 + b1)
                    else:
                        a0, a1 = f16x2_to_f32x2(aw[word])
                        b0, b1 = f16x2_to_f32x2(bw[word])
                        out[word] = pack_f32x2_to_half2(a0 + b0, a1 + b1)
                st_global_v4_u32(
                    get_ptr_as_int64(dst, elem0),
                    out[0],
                    out[1],
                    out[2],
                    out[3],
                )
            idx += step

        if cutlass.const_expr(self.wait):
            # The last CTA advances the counter only after every CTA has read
            # the same expected value and completed its reduction.
            cute.arch.sync_threads()
            if tidx == 0:
                _finish_wait_reduce(
                    get_ptr_as_int64(wait_arrived, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                    expected,
                    Uint32(gdim),
                )


class _SmCopyLaunch:
    """Vectorized 16-byte SM device-to-device copy.

    Offloading local D2D copies onto the SM avoids sharing Copy Engine queues
    with concurrent peer-to-peer DMA transfers while keeping grid footprint
    bounded for overlapped compute.
    """

    @cute.jit
    def __call__(
        self,
        dst_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        packs: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(dst_ptr),
            _one_tensor(src_ptr),
            packs,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst: cute.Tensor,
        src: cute.Tensor,
        packs: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        idx = Int64(bidx) * Int64(_THREADS) + Int64(tidx)
        step = Int64(gdim) * Int64(_THREADS)
        while idx < packs:
            word0 = idx * Int64(4)
            v0, v1, v2, v3 = ld_global_v4_u32(get_ptr_as_int64(src, word0))
            st_global_v4_u32(get_ptr_as_int64(dst, word0), v0, v1, v2, v3)
            idx += step


class _Add3Launch:
    """Fused 3-input elementwise reduction with FP32 accumulation and one final round.

    Defaults to streaming (.cs / evict-first) global loads and stores so
    single-use DMA scratch inputs and large reduction outputs do not pollute L2
    during overlapped compute.
    """

    def __init__(
        self,
        dtype_name: str,
        load_cs: bool = DEFAULT_ADD3_LOAD_CS,
        store_cs: bool = DEFAULT_ADD3_STORE_CS,
    ) -> None:
        self._dtype_name = dtype_name
        self._load_cs = bool(load_cs)
        self._store_cs = bool(store_cs)

    @cute.jit
    def __call__(
        self,
        dst_ptr: cute.Pointer,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        packs: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(dst_ptr),
            _one_tensor(a_ptr),
            _one_tensor(b_ptr),
            _one_tensor(c_ptr),
            packs,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        dst: cute.Tensor,
        a_src: cute.Tensor,
        b_src: cute.Tensor,
        c_src: cute.Tensor,
        packs: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        idx = Int64(bidx) * Int64(_THREADS) + Int64(tidx)
        step = Int64(gdim) * Int64(_THREADS)
        while idx < packs:
            if cutlass.const_expr(self._dtype_name == "fp32"):
                elem0 = idx * Int64(4)
                if cutlass.const_expr(self._load_cs):
                    aw = ld_global_cs_v4_u32(get_ptr_as_int64(a_src, elem0))
                    bw = ld_global_cs_v4_u32(get_ptr_as_int64(b_src, elem0))
                    cw = ld_global_cs_v4_u32(get_ptr_as_int64(c_src, elem0))
                    av = tuple(u32_as_f32(w) for w in aw)
                    bv = tuple(u32_as_f32(w) for w in bw)
                    cv = tuple(u32_as_f32(w) for w in cw)
                else:
                    av = ld_global_v4_f32(get_ptr_as_int64(a_src, elem0))
                    bv = ld_global_v4_f32(get_ptr_as_int64(b_src, elem0))
                    cv = ld_global_v4_f32(get_ptr_as_int64(c_src, elem0))
                if cutlass.const_expr(self._store_cs):
                    _st_global_cs_v4_f32(
                        get_ptr_as_int64(dst, elem0),
                        (av[0] + bv[0]) + cv[0],
                        (av[1] + bv[1]) + cv[1],
                        (av[2] + bv[2]) + cv[2],
                        (av[3] + bv[3]) + cv[3],
                    )
                else:
                    st_global_v4_f32(
                        get_ptr_as_int64(dst, elem0),
                        (av[0] + bv[0]) + cv[0],
                        (av[1] + bv[1]) + cv[1],
                        (av[2] + bv[2]) + cv[2],
                        (av[3] + bv[3]) + cv[3],
                    )
            else:
                elem0 = idx * Int64(8)
                if cutlass.const_expr(self._load_cs):
                    aw = ld_global_cs_v4_u32(get_ptr_as_int64(a_src, elem0))
                    bw = ld_global_cs_v4_u32(get_ptr_as_int64(b_src, elem0))
                    cw = ld_global_cs_v4_u32(get_ptr_as_int64(c_src, elem0))
                else:
                    aw = ld_global_v4_u32(get_ptr_as_int64(a_src, elem0))
                    bw = ld_global_v4_u32(get_ptr_as_int64(b_src, elem0))
                    cw = ld_global_v4_u32(get_ptr_as_int64(c_src, elem0))
                out = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self._dtype_name == "bf16"):
                        a0, a1 = _unpack_bf16x2(aw[word])
                        b0, b1 = _unpack_bf16x2(bw[word])
                        c0, c1 = _unpack_bf16x2(cw[word])
                        out[word] = _pack_bf16x2((a0 + b0) + c0, (a1 + b1) + c1)
                    else:
                        a0, a1 = f16x2_to_f32x2(aw[word])
                        b0, b1 = f16x2_to_f32x2(bw[word])
                        c0, c1 = f16x2_to_f32x2(cw[word])
                        out[word] = pack_f32x2_to_half2((a0 + b0) + c0, (a1 + b1) + c1)
                if cutlass.const_expr(self._store_cs):
                    _st_global_cs_v4_u32(
                        get_ptr_as_int64(dst, elem0),
                        out[0],
                        out[1],
                        out[2],
                        out[3],
                    )
                else:
                    st_global_v4_u32(
                        get_ptr_as_int64(dst, elem0),
                        out[0],
                        out[1],
                        out[2],
                        out[3],
                    )
            idx += step


class _QuantLaunch:
    def __init__(self, codec: str) -> None:
        self._codec = codec

    @cute.jit
    def __call__(
        self,
        src_ptr: cute.Pointer,
        payload_ptr: cute.Pointer,
        scales_ptr: cute.Pointer,
        blocks: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(src_ptr),
            _one_tensor(payload_ptr),
            _one_tensor(scales_ptr),
            blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        blocks: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = Int32(tidx) & Int32(31)
        warp = Int32(tidx) >> Int32(5)
        if cutlass.const_expr(target_is_pre_hopper() or self._codec in ("i6", "i4")):
            half_id = lane >> Int32(4)
            h_lane = lane & Int32(15)
            src_aligned16 = (get_ptr_as_int64(src, Int64(0)) & Int64(15)) == Int64(0)
            pout_aligned8 = (
                get_ptr_as_int64(payload, Int64(0)) & Int64(7)
            ) == Int64(0)
            sout_aligned8 = (
                get_ptr_as_int64(scales, Int64(0)) & Int64(7)
            ) == Int64(0)
            warp_block0 = (
                Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            ) * Int64(2)
            step = Int64(gdim) * Int64(_SM89_BLOCKS_PER_CTA)
            while warp_block0 < blocks:
                block = warp_block0 + Int64(half_id)
                active = block < blocks
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                v4 = Float32(0.0)
                v5 = Float32(0.0)
                v6 = Float32(0.0)
                v7 = Float32(0.0)
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(h_lane) * Int64(8)
                if active:
                    v0, v1, v2, v3, v4, v5, v6, v7 = _load_bf16x8(
                        src, elem0, src_aligned16
                    )
                if cutlass.const_expr(self._codec in ("i6", "i4")):
                    v0, v1, v2, v3, v4, v5, v6, v7 = _wht32_fwd_x8(
                        v0, v1, v2, v3, v4, v5, v6, v7, h_lane
                    )
                _quantize_and_store_x8(
                    self._codec,
                    payload,
                    scales,
                    warp_block0,
                    block,
                    blocks,
                    lane,
                    h_lane,
                    active,
                    pout_aligned8,
                    sout_aligned8,
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                )
                warp_block0 += step
        else:
            block = Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            step = Int64(gdim) * Int64(_WARPS_PER_CTA)
            while block < blocks:
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
                v0, v1, v2, v3 = _load_bf16x4(src, elem0)
                if cutlass.const_expr(self._codec == "mx"):
                    amax = _warp_amax_8(v0, v1, v2, v3)
                    scale_byte = _mx_scale_byte(amax)
                    scale_group = lane >> Int32(3)
                    scale_lane = lane & Int32(7)
                    if scale_lane == Int32(0):
                        scale_idx = block * Int64(_MX_SCALES_PER_BLOCK) + Int64(
                            scale_group
                        )
                        _st_global_u8(
                            get_ptr_as_int64(scales, scale_idx), scale_byte
                        )
                    inv_scale = _mx_inv_scale(scale_byte)
                    packed = cvt_f32x4_to_e4m3x4(
                        v0 * inv_scale,
                        v1 * inv_scale,
                        v2 * inv_scale,
                        v3 * inv_scale,
                    )
                else:
                    amax = _warp_amax_32(v0, v1, v2, v3)
                    maximum = _INT8_MAX if self._codec == "i8" else _FP8_MAX
                    scale = div_rn_f32(amax, Float32(maximum))
                    # Match the native ``amax > 0 ? amax / maximum : 1``
                    # predicate exactly.  In particular, unordered (NaN) and
                    # non-positive blocks use the unit scale instead of
                    # propagating a NaN scale into the wire representation.
                    if not (amax > Float32(0.0)):
                        scale = Float32(1.0)
                    if lane == Int32(0):
                        _st_global_f32(get_ptr_as_int64(scales, block), scale)
                    inv_scale = div_rn_f32(Float32(1.0), scale)
                    if cutlass.const_expr(self._codec == "i8"):
                        packed = _pack_i8x4(
                            v0 * inv_scale,
                            v1 * inv_scale,
                            v2 * inv_scale,
                            v3 * inv_scale,
                        )
                    else:
                        packed = cvt_f32x4_to_e4m3x4(
                            v0 * inv_scale,
                            v1 * inv_scale,
                            v2 * inv_scale,
                            v3 * inv_scale,
                        )
                _st_global_u32(
                    get_ptr_as_int64(payload, elem0 // Int64(4)), packed
                )
                block += step


@cute.jit
def _decode_payload(
    codec: cutlass.Constexpr,
    payload: cute.Tensor,
    scales: cute.Tensor,
    block: Int64,
    lane: Int32,
) -> tuple[Float32, Float32, Float32, Float32]:
    elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
    packed = _ld_global_u32(get_ptr_as_int64(payload, elem0 // Int64(4)))
    if cutlass.const_expr(codec == "i8"):
        v0, v1, v2, v3 = _unpack_i8x4(packed)
        scale = _ld_global_f32(get_ptr_as_int64(scales, block))
    elif cutlass.const_expr(codec == "mx"):
        v0, v1, v2, v3 = cvt_e4m3x4_to_f32x4(packed)
        scale_group = lane >> Int32(3)
        scale_idx = block * Int64(_MX_SCALES_PER_BLOCK) + Int64(scale_group)
        scale = _mx_scale(_ld_global_u8(get_ptr_as_int64(scales, scale_idx)))
    else:
        v0, v1, v2, v3 = cvt_e4m3x4_to_f32x4(packed)
        scale = _ld_global_f32(get_ptr_as_int64(scales, block))
    return v0 * scale, v1 * scale, v2 * scale, v3 * scale


class _DequantStoreLaunch:
    def __init__(self, codec: str, wait: bool = False) -> None:
        self._codec = codec
        self.wait = bool(wait)

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        payload_ptr: cute.Pointer,
        scales_ptr: cute.Pointer,
        wait_flag_ptr: cute.Pointer,
        wait_counter_ptr: cute.Pointer,
        wait_arrived_ptr: cute.Pointer,
        blocks: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(out_ptr),
            _one_tensor(payload_ptr),
            _one_tensor(scales_ptr),
            _one_tensor(wait_flag_ptr),
            _one_tensor(wait_counter_ptr),
            _one_tensor(wait_arrived_ptr),
            blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        wait_flag: cute.Tensor,
        wait_counter: cute.Tensor,
        wait_arrived: cute.Tensor,
        blocks: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        expected = Uint32(0)
        if cutlass.const_expr(self.wait):
            if tidx == 0:
                expected = _wait_flag_read_sys(
                    get_ptr_as_int64(wait_flag, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                )
            cute.arch.sync_threads()
        lane = Int32(tidx) & Int32(31)
        warp = Int32(tidx) >> Int32(5)
        if cutlass.const_expr(target_is_pre_hopper() or self._codec in ("i6", "i4")):
            half_id = lane >> Int32(4)
            h_lane = lane & Int32(15)
            out_aligned16 = (
                get_ptr_as_int64(out, Int64(0)) & Int64(15)
            ) == Int64(0)
            pin_aligned8 = (
                get_ptr_as_int64(payload, Int64(0)) & Int64(7)
            ) == Int64(0)
            warp_block0 = (
                Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            ) * Int64(2)
            step = Int64(gdim) * Int64(_SM89_BLOCKS_PER_CTA)
            while warp_block0 < blocks:
                block = warp_block0 + Int64(half_id)
                active = block < blocks
                v0 = Float32(0.0)
                v1 = Float32(0.0)
                v2 = Float32(0.0)
                v3 = Float32(0.0)
                v4 = Float32(0.0)
                v5 = Float32(0.0)
                v6 = Float32(0.0)
                v7 = Float32(0.0)
                if active:
                    q0, q1, q2, q3, q4, q5, q6, q7, scale = _decode_payload_x8_raw(
                        self._codec, payload, scales, block, h_lane, pin_aligned8
                    )
                    v0 = q0 * scale
                    v1 = q1 * scale
                    v2 = q2 * scale
                    v3 = q3 * scale
                    v4 = q4 * scale
                    v5 = q5 * scale
                    v6 = q6 * scale
                    v7 = q7 * scale
                if cutlass.const_expr(self._codec in ("i6", "i4")):
                    v0, v1, v2, v3, v4, v5, v6, v7 = _wht32_inv_x8(
                        v0, v1, v2, v3, v4, v5, v6, v7, h_lane
                    )
                if active:
                    elem0 = block * Int64(_QUANT_BLOCK) + Int64(h_lane) * Int64(8)
                    _store_bf16x8(
                        out,
                        elem0,
                        v0,
                        v1,
                        v2,
                        v3,
                        v4,
                        v5,
                        v6,
                        v7,
                        out_aligned16,
                    )
                warp_block0 += step
        else:
            block = Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            step = Int64(gdim) * Int64(_WARPS_PER_CTA)
            while block < blocks:
                v0, v1, v2, v3 = _decode_payload(
                    self._codec, payload, scales, block, lane
                )
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
                _store_bf16x4(out, elem0, v0, v1, v2, v3)
                block += step
        if cutlass.const_expr(self.wait):
            cute.arch.sync_threads()
            if tidx == 0:
                _finish_wait_reduce(
                    get_ptr_as_int64(wait_arrived, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                    expected,
                    Uint32(gdim),
                )


class _DequantAddStoreLaunch:
    """Fused dequant + add local + store BF16 (skips quantization on final RS hop)."""

    def __init__(self, codec: str, wait: bool = False) -> None:
        self._codec = codec
        self.wait = bool(wait)

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        local_ptr: cute.Pointer,
        payload_in_ptr: cute.Pointer,
        scales_in_ptr: cute.Pointer,
        wait_flag_ptr: cute.Pointer,
        wait_counter_ptr: cute.Pointer,
        wait_arrived_ptr: cute.Pointer,
        blocks: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(out_ptr),
            _one_tensor(local_ptr),
            _one_tensor(payload_in_ptr),
            _one_tensor(scales_in_ptr),
            _one_tensor(wait_flag_ptr),
            _one_tensor(wait_counter_ptr),
            _one_tensor(wait_arrived_ptr),
            blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        local: cute.Tensor,
        payload_in: cute.Tensor,
        scales_in: cute.Tensor,
        wait_flag: cute.Tensor,
        wait_counter: cute.Tensor,
        wait_arrived: cute.Tensor,
        blocks: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        expected = Uint32(0)
        if cutlass.const_expr(self.wait):
            if tidx == 0:
                expected = _wait_flag_read_sys(
                    get_ptr_as_int64(wait_flag, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                )
            cute.arch.sync_threads()
        lane = Int32(tidx) & Int32(31)
        warp = Int32(tidx) >> Int32(5)
        if cutlass.const_expr(target_is_pre_hopper() or self._codec in ("i6", "i4")):
            half_id = lane >> Int32(4)
            h_lane = lane & Int32(15)
            local_aligned16 = (
                get_ptr_as_int64(local, Int64(0)) & Int64(15)
            ) == Int64(0)
            out_aligned16 = (
                get_ptr_as_int64(out, Int64(0)) & Int64(15)
            ) == Int64(0)
            pin_aligned8 = (
                get_ptr_as_int64(payload_in, Int64(0)) & Int64(7)
            ) == Int64(0)
            warp_block0 = (
                Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            ) * Int64(2)
            step = Int64(gdim) * Int64(_SM89_BLOCKS_PER_CTA)
            while warp_block0 < blocks:
                block = warp_block0 + Int64(half_id)
                active = block < blocks
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(h_lane) * Int64(8)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                a4 = Float32(0.0)
                a5 = Float32(0.0)
                a6 = Float32(0.0)
                a7 = Float32(0.0)
                r0 = Float32(0.0)
                r1 = Float32(0.0)
                r2 = Float32(0.0)
                r3 = Float32(0.0)
                r4 = Float32(0.0)
                r5 = Float32(0.0)
                r6 = Float32(0.0)
                r7 = Float32(0.0)
                if active:
                    a0, a1, a2, a3, a4, a5, a6, a7 = _load_bf16x8(
                        local, elem0, local_aligned16
                    )
                    q0, q1, q2, q3, q4, q5, q6, q7, sc = _decode_payload_x8_raw(
                        self._codec, payload_in, scales_in, block, h_lane, pin_aligned8
                    )
                    r0 = q0 * sc
                    r1 = q1 * sc
                    r2 = q2 * sc
                    r3 = q3 * sc
                    r4 = q4 * sc
                    r5 = q5 * sc
                    r6 = q6 * sc
                    r7 = q7 * sc
                if cutlass.const_expr(self._codec in ("i6", "i4")):
                    r0, r1, r2, r3, r4, r5, r6, r7 = _wht32_inv_x8(
                        r0, r1, r2, r3, r4, r5, r6, r7, h_lane
                    )
                if active:
                    _store_bf16x8(
                        out,
                        elem0,
                        r0 + a0,
                        r1 + a1,
                        r2 + a2,
                        r3 + a3,
                        r4 + a4,
                        r5 + a5,
                        r6 + a6,
                        r7 + a7,
                        out_aligned16,
                    )
                warp_block0 += step
        else:
            block = Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            step = Int64(gdim) * Int64(_WARPS_PER_CTA)
            while block < blocks:
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
                a0, a1, a2, a3 = _load_bf16x4(local, elem0)
                b0, b1, b2, b3 = _decode_payload(
                    self._codec, payload_in, scales_in, block, lane
                )
                _store_bf16x4(out, elem0, a0 + b0, a1 + b1, a2 + b2, a3 + b3)
                block += step
        if cutlass.const_expr(self.wait):
            cute.arch.sync_threads()
            if tidx == 0:
                _finish_wait_reduce(
                    get_ptr_as_int64(wait_arrived, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                    expected,
                    Uint32(gdim),
                )


class _DequantAccumLaunch:
    def __init__(self, codec: str, nsrc: int) -> None:
        self._codec = codec
        self._nsrc = int(nsrc)

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        inp_ptr: cute.Pointer,
        p0: cute.Pointer,
        p1: cute.Pointer,
        p2: cute.Pointer,
        p3: cute.Pointer,
        p4: cute.Pointer,
        p5: cute.Pointer,
        p6: cute.Pointer,
        p7: cute.Pointer,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        blocks: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(out_ptr),
            _one_tensor(inp_ptr),
            _one_tensor(p0),
            _one_tensor(p1),
            _one_tensor(p2),
            _one_tensor(p3),
            _one_tensor(p4),
            _one_tensor(p5),
            _one_tensor(p6),
            _one_tensor(p7),
            _one_tensor(s0),
            _one_tensor(s1),
            _one_tensor(s2),
            _one_tensor(s3),
            _one_tensor(s4),
            _one_tensor(s5),
            _one_tensor(s6),
            _one_tensor(s7),
            blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        inp: cute.Tensor,
        p0: cute.Tensor,
        p1: cute.Tensor,
        p2: cute.Tensor,
        p3: cute.Tensor,
        p4: cute.Tensor,
        p5: cute.Tensor,
        p6: cute.Tensor,
        p7: cute.Tensor,
        s0: cute.Tensor,
        s1: cute.Tensor,
        s2: cute.Tensor,
        s3: cute.Tensor,
        s4: cute.Tensor,
        s5: cute.Tensor,
        s6: cute.Tensor,
        s7: cute.Tensor,
        blocks: Int64,
    ) -> None:
        payloads = (p0, p1, p2, p3, p4, p5, p6, p7)
        scales = (s0, s1, s2, s3, s4, s5, s6, s7)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = Int32(tidx) & Int32(31)
        warp = Int32(tidx) >> Int32(5)
        if cutlass.const_expr(target_is_pre_hopper() or self._codec in ("i6", "i4")):
            half_id = lane >> Int32(4)
            h_lane = lane & Int32(15)
            inp_aligned16 = (
                get_ptr_as_int64(inp, Int64(0)) & Int64(15)
            ) == Int64(0)
            out_aligned16 = (
                get_ptr_as_int64(out, Int64(0)) & Int64(15)
            ) == Int64(0)
            warp_block0 = (
                Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            ) * Int64(2)
            step = Int64(gdim) * Int64(_SM89_BLOCKS_PER_CTA)
            while warp_block0 < blocks:
                block = warp_block0 + Int64(half_id)
                active = block < blocks
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(h_lane) * Int64(8)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                a4 = Float32(0.0)
                a5 = Float32(0.0)
                a6 = Float32(0.0)
                a7 = Float32(0.0)
                r0 = Float32(0.0)
                r1 = Float32(0.0)
                r2 = Float32(0.0)
                r3 = Float32(0.0)
                r4 = Float32(0.0)
                r5 = Float32(0.0)
                r6 = Float32(0.0)
                r7 = Float32(0.0)
                if active:
                    a0, a1, a2, a3, a4, a5, a6, a7 = _load_bf16x8(
                        inp, elem0, inp_aligned16
                    )
                    for source in cutlass.range_constexpr(self._nsrc):
                        src_aligned8 = (
                            get_ptr_as_int64(payloads[source], Int64(0)) & Int64(7)
                        ) == Int64(0)
                        q0, q1, q2, q3, q4, q5, q6, q7, sc = _decode_payload_x8_raw(
                            self._codec,
                            payloads[source],
                            scales[source],
                            block,
                            h_lane,
                            src_aligned8,
                        )
                        r0 = q0 * sc + r0
                        r1 = q1 * sc + r1
                        r2 = q2 * sc + r2
                        r3 = q3 * sc + r3
                        r4 = q4 * sc + r4
                        r5 = q5 * sc + r5
                        r6 = q6 * sc + r6
                        r7 = q7 * sc + r7
                if cutlass.const_expr(self._codec in ("i6", "i4")):
                    r0, r1, r2, r3, r4, r5, r6, r7 = _wht32_inv_x8(
                        r0, r1, r2, r3, r4, r5, r6, r7, h_lane
                    )
                if active:
                    _store_bf16x8(
                        out,
                        elem0,
                        a0 + r0,
                        a1 + r1,
                        a2 + r2,
                        a3 + r3,
                        a4 + r4,
                        a5 + r5,
                        a6 + r6,
                        a7 + r7,
                        out_aligned16,
                    )
                warp_block0 += step
        else:
            block = Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            step = Int64(gdim) * Int64(_WARPS_PER_CTA)
            while block < blocks:
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
                a0, a1, a2, a3 = _load_bf16x4(inp, elem0)
                for source in cutlass.range_constexpr(self._nsrc):
                    v0, v1, v2, v3 = _decode_payload(
                        self._codec,
                        payloads[source],
                        scales[source],
                        block,
                        lane,
                    )
                    a0 += v0
                    a1 += v1
                    a2 += v2
                    a3 += v3
                _store_bf16x4(out, elem0, a0, a1, a2, a3)
                block += step


class _DequantAccum9Launch:
    """TP10-only ABI with one pointer pair for every remote source.

    Keep this separate from ``_DequantAccumLaunch``: its eight payload and
    eight scale arguments are the frozen ABI for the existing 1..8-source
    compile keys.  Widening that launcher would perturb every smaller-world
    object solely to make room for TP10's ninth peer.
    """

    def __init__(self, codec: str) -> None:
        self._codec = codec

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        inp_ptr: cute.Pointer,
        p0: cute.Pointer,
        p1: cute.Pointer,
        p2: cute.Pointer,
        p3: cute.Pointer,
        p4: cute.Pointer,
        p5: cute.Pointer,
        p6: cute.Pointer,
        p7: cute.Pointer,
        p8: cute.Pointer,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        blocks: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(out_ptr),
            _one_tensor(inp_ptr),
            _one_tensor(p0),
            _one_tensor(p1),
            _one_tensor(p2),
            _one_tensor(p3),
            _one_tensor(p4),
            _one_tensor(p5),
            _one_tensor(p6),
            _one_tensor(p7),
            _one_tensor(p8),
            _one_tensor(s0),
            _one_tensor(s1),
            _one_tensor(s2),
            _one_tensor(s3),
            _one_tensor(s4),
            _one_tensor(s5),
            _one_tensor(s6),
            _one_tensor(s7),
            _one_tensor(s8),
            blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        inp: cute.Tensor,
        p0: cute.Tensor,
        p1: cute.Tensor,
        p2: cute.Tensor,
        p3: cute.Tensor,
        p4: cute.Tensor,
        p5: cute.Tensor,
        p6: cute.Tensor,
        p7: cute.Tensor,
        p8: cute.Tensor,
        s0: cute.Tensor,
        s1: cute.Tensor,
        s2: cute.Tensor,
        s3: cute.Tensor,
        s4: cute.Tensor,
        s5: cute.Tensor,
        s6: cute.Tensor,
        s7: cute.Tensor,
        s8: cute.Tensor,
        blocks: Int64,
    ) -> None:
        payloads = (p0, p1, p2, p3, p4, p5, p6, p7, p8)
        scales = (s0, s1, s2, s3, s4, s5, s6, s7, s8)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = Int32(tidx) & Int32(31)
        warp = Int32(tidx) >> Int32(5)
        if cutlass.const_expr(target_is_pre_hopper() or self._codec in ("i6", "i4")):
            half_id = lane >> Int32(4)
            h_lane = lane & Int32(15)
            inp_aligned16 = (
                get_ptr_as_int64(inp, Int64(0)) & Int64(15)
            ) == Int64(0)
            out_aligned16 = (
                get_ptr_as_int64(out, Int64(0)) & Int64(15)
            ) == Int64(0)
            warp_block0 = (
                Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            ) * Int64(2)
            step = Int64(gdim) * Int64(_SM89_BLOCKS_PER_CTA)
            while warp_block0 < blocks:
                block = warp_block0 + Int64(half_id)
                active = block < blocks
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(h_lane) * Int64(8)
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                a4 = Float32(0.0)
                a5 = Float32(0.0)
                a6 = Float32(0.0)
                a7 = Float32(0.0)
                r0 = Float32(0.0)
                r1 = Float32(0.0)
                r2 = Float32(0.0)
                r3 = Float32(0.0)
                r4 = Float32(0.0)
                r5 = Float32(0.0)
                r6 = Float32(0.0)
                r7 = Float32(0.0)
                if active:
                    a0, a1, a2, a3, a4, a5, a6, a7 = _load_bf16x8(
                        inp, elem0, inp_aligned16
                    )
                    for source in cutlass.range_constexpr(9):
                        src_aligned8 = (
                            get_ptr_as_int64(payloads[source], Int64(0)) & Int64(7)
                        ) == Int64(0)
                        q0, q1, q2, q3, q4, q5, q6, q7, sc = _decode_payload_x8_raw(
                            self._codec,
                            payloads[source],
                            scales[source],
                            block,
                            h_lane,
                            src_aligned8,
                        )
                        r0 = q0 * sc + r0
                        r1 = q1 * sc + r1
                        r2 = q2 * sc + r2
                        r3 = q3 * sc + r3
                        r4 = q4 * sc + r4
                        r5 = q5 * sc + r5
                        r6 = q6 * sc + r6
                        r7 = q7 * sc + r7
                if cutlass.const_expr(self._codec in ("i6", "i4")):
                    r0, r1, r2, r3, r4, r5, r6, r7 = _wht32_inv_x8(
                        r0, r1, r2, r3, r4, r5, r6, r7, h_lane
                    )
                if active:
                    _store_bf16x8(
                        out,
                        elem0,
                        a0 + r0,
                        a1 + r1,
                        a2 + r2,
                        a3 + r3,
                        a4 + r4,
                        a5 + r5,
                        a6 + r6,
                        a7 + r7,
                        out_aligned16,
                    )
                warp_block0 += step
        else:
            block = Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            step = Int64(gdim) * Int64(_WARPS_PER_CTA)
            while block < blocks:
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
                a0, a1, a2, a3 = _load_bf16x4(inp, elem0)
                for source in cutlass.range_constexpr(9):
                    v0, v1, v2, v3 = _decode_payload(
                        self._codec,
                        payloads[source],
                        scales[source],
                        block,
                        lane,
                    )
                    a0 += v0
                    a1 += v1
                    a2 += v2
                    a3 += v3
                _store_bf16x4(out, elem0, a0, a1, a2, a3)
                block += step


class _DequantAddQuantLaunch:
    def __init__(self, codec: str, store_bf16: bool, wait: bool = False) -> None:
        self._codec = codec
        self._store_bf16 = bool(store_bf16)
        self.wait = bool(wait)

    @cute.jit
    def __call__(
        self,
        out_ptr: cute.Pointer,
        local_ptr: cute.Pointer,
        payload_in_ptr: cute.Pointer,
        scales_in_ptr: cute.Pointer,
        payload_out_ptr: cute.Pointer,
        scales_out_ptr: cute.Pointer,
        wait_flag_ptr: cute.Pointer,
        wait_counter_ptr: cute.Pointer,
        wait_arrived_ptr: cute.Pointer,
        blocks: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _one_tensor(out_ptr),
            _one_tensor(local_ptr),
            _one_tensor(payload_in_ptr),
            _one_tensor(scales_in_ptr),
            _one_tensor(payload_out_ptr),
            _one_tensor(scales_out_ptr),
            _one_tensor(wait_flag_ptr),
            _one_tensor(wait_counter_ptr),
            _one_tensor(wait_arrived_ptr),
            blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out: cute.Tensor,
        local: cute.Tensor,
        payload_in: cute.Tensor,
        scales_in: cute.Tensor,
        payload_out: cute.Tensor,
        scales_out: cute.Tensor,
        wait_flag: cute.Tensor,
        wait_counter: cute.Tensor,
        wait_arrived: cute.Tensor,
        blocks: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        expected = Uint32(0)
        if cutlass.const_expr(self.wait):
            if tidx == 0:
                expected = _wait_flag_read_sys(
                    get_ptr_as_int64(wait_flag, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                )
            cute.arch.sync_threads()
        lane = Int32(tidx) & Int32(31)
        warp = Int32(tidx) >> Int32(5)
        if cutlass.const_expr(target_is_pre_hopper() or self._codec in ("i6", "i4")):
            half_id = lane >> Int32(4)
            h_lane = lane & Int32(15)
            local_aligned16 = (
                get_ptr_as_int64(local, Int64(0)) & Int64(15)
            ) == Int64(0)
            out_aligned16 = (
                (get_ptr_as_int64(out, Int64(0)) & Int64(15)) == Int64(0)
                if cutlass.const_expr(self._store_bf16)
                else cutlass.Boolean(True)
            )
            pin_aligned8 = (
                get_ptr_as_int64(payload_in, Int64(0)) & Int64(7)
            ) == Int64(0)
            pout_aligned8 = (
                get_ptr_as_int64(payload_out, Int64(0)) & Int64(7)
            ) == Int64(0)
            sout_aligned8 = (
                get_ptr_as_int64(scales_out, Int64(0)) & Int64(7)
            ) == Int64(0)
            warp_block0 = (
                Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            ) * Int64(2)
            step = Int64(gdim) * Int64(_SM89_BLOCKS_PER_CTA)
            while warp_block0 < blocks:
                block = warp_block0 + Int64(half_id)
                active = block < blocks
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(h_lane) * Int64(8)
                lw0 = Uint32(0)
                lw1 = Uint32(0)
                lw2 = Uint32(0)
                lw3 = Uint32(0)
                pin0 = Uint32(0)
                pin1 = Uint32(0)
                scale_in = Float32(0.0)
                scale_in_word = Uint32(0)
                local_addr = get_ptr_as_int64(local, elem0)
                if active:
                    if local_aligned16:
                        lw0, lw1, lw2, lw3 = ld_global_v4_u32(local_addr)
                    else:
                        lw0, lw1 = _ld_global_v2_u32(local_addr)
                        lw2, lw3 = _ld_global_v2_u32(local_addr + Int64(8))
                    if cutlass.const_expr(self._codec == "i6"):
                        blk_word = block * Int64(24)
                        pin0 = _ld_global_u32(
                            get_ptr_as_int64(payload_in, blk_word + Int64(h_lane))
                        )
                        pin1 = _ld_global_u16(
                            get_ptr_as_int64(payload_in, blk_word + Int64(16))
                            + Int64(h_lane) * Int64(2)
                        )
                        scale_group = h_lane >> Int32(2)
                        scale_in_word = _ld_global_u32(
                            get_ptr_as_int64(
                                scales_in,
                                block * Int64(2) + Int64(scale_group >> Int32(1)),
                            )
                        )
                    elif cutlass.const_expr(self._codec == "i4"):
                        blk_word = block * Int64(16)
                        pin0 = _ld_global_u32(
                            get_ptr_as_int64(payload_in, blk_word + Int64(h_lane))
                        )
                        scale_group = h_lane >> Int32(2)
                        scale_in_word = _ld_global_u32(
                            get_ptr_as_int64(
                                scales_in,
                                block * Int64(2) + Int64(scale_group >> Int32(1)),
                            )
                        )
                    else:
                        word0 = (
                            block * Int64(_QUANT_BLOCK // 4)
                            + Int64(h_lane) * Int64(2)
                        )
                        pin0, pin1 = _load_u32x2(payload_in, word0, pin_aligned8)
                        if cutlass.const_expr(self._codec == "mx"):
                            scale_in_word = _ld_global_u32(
                                get_ptr_as_int64(
                                    scales_in, block * Int64(_MX_SCALES_PER_BLOCK)
                                )
                            )
                        else:
                            scale_in = _ld_global_f32(
                                get_ptr_as_int64(scales_in, block)
                            )
                a0, a1 = _unpack_bf16x2(lw0)
                a2, a3 = _unpack_bf16x2(lw1)
                a4, a5 = _unpack_bf16x2(lw2)
                a6, a7 = _unpack_bf16x2(lw3)
                if cutlass.const_expr(self._codec == "i6"):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _wht32_fwd_x8(
                        a0, a1, a2, a3, a4, a5, a6, a7, h_lane
                    )
                    scale_group = h_lane >> Int32(2)
                    scale_in = _extract_bf16_scale(
                        scale_in_word, scale_group & Int32(1)
                    )
                    q0, q1, q2, q3, q4, q5, q6, q7 = _unpack_i6x8(pin0, pin1)
                elif cutlass.const_expr(self._codec == "i4"):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _wht32_fwd_x8(
                        a0, a1, a2, a3, a4, a5, a6, a7, h_lane
                    )
                    scale_group = h_lane >> Int32(2)
                    scale_in = _extract_bf16_scale(
                        scale_in_word, scale_group & Int32(1)
                    )
                    q0, q1, q2, q3, q4, q5, q6, q7 = _unpack_i4x8(pin0)
                elif cutlass.const_expr(self._codec == "i8"):
                    q0, q1, q2, q3 = _unpack_i8x4(pin0)
                    q4, q5, q6, q7 = _unpack_i8x4(pin1)
                elif cutlass.const_expr(self._codec == "mx"):
                    scale_group = h_lane >> Int32(2)
                    scale_in = _mx_scale(
                        _extract_byte_u32(scale_in_word, scale_group)
                    )
                    q0, q1, q2, q3 = cvt_e4m3x4_to_f32x4(pin0)
                    q4, q5, q6, q7 = cvt_e4m3x4_to_f32x4(pin1)
                else:
                    q0, q1, q2, q3 = cvt_e4m3x4_to_f32x4(pin0)
                    q4, q5, q6, q7 = cvt_e4m3x4_to_f32x4(pin1)
                v0 = q0 * scale_in + a0
                v1 = q1 * scale_in + a1
                v2 = q2 * scale_in + a2
                v3 = q3 * scale_in + a3
                v4 = q4 * scale_in + a4
                v5 = q5 * scale_in + a5
                v6 = q6 * scale_in + a6
                v7 = q7 * scale_in + a7
                _quantize_and_store_x8(
                    self._codec,
                    payload_out,
                    scales_out,
                    warp_block0,
                    block,
                    blocks,
                    lane,
                    h_lane,
                    active,
                    pout_aligned8,
                    sout_aligned8,
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                )
                if cutlass.const_expr(self._store_bf16):
                    if cutlass.const_expr(self._codec in ("i6", "i4")):
                        v0, v1, v2, v3, v4, v5, v6, v7 = _wht32_inv_x8(
                            v0, v1, v2, v3, v4, v5, v6, v7, h_lane
                        )
                    if active:
                        _store_bf16x8(
                            out, elem0, v0, v1, v2, v3, v4, v5, v6, v7, out_aligned16
                        )
                warp_block0 += step
        else:
            block = Int64(bidx) * Int64(_WARPS_PER_CTA) + Int64(warp)
            step = Int64(gdim) * Int64(_WARPS_PER_CTA)
            while block < blocks:
                elem0 = block * Int64(_QUANT_BLOCK) + Int64(lane) * Int64(4)
                a0, a1, a2, a3 = _load_bf16x4(local, elem0)
                b0, b1, b2, b3 = _decode_payload(
                    self._codec, payload_in, scales_in, block, lane
                )
                v0 = a0 + b0
                v1 = a1 + b1
                v2 = a2 + b2
                v3 = a3 + b3
                if cutlass.const_expr(self._codec == "mx"):
                    amax = _warp_amax_8(v0, v1, v2, v3)
                    scale = _mx_scale_byte(amax)
                    scale_group = lane >> Int32(3)
                    scale_lane = lane & Int32(7)
                    if scale_lane == Int32(0):
                        scale_idx = block * Int64(_MX_SCALES_PER_BLOCK) + Int64(
                            scale_group
                        )
                        _st_global_u8(
                            get_ptr_as_int64(scales_out, scale_idx), scale
                        )
                    inv_scale = _mx_inv_scale(scale)
                    packed = cvt_f32x4_to_e4m3x4(
                        v0 * inv_scale,
                        v1 * inv_scale,
                        v2 * inv_scale,
                        v3 * inv_scale,
                    )
                else:
                    amax = _warp_amax_32(v0, v1, v2, v3)
                    maximum = _INT8_MAX if self._codec == "i8" else _FP8_MAX
                    scale = div_rn_f32(amax, Float32(maximum))
                    if not (amax > Float32(0.0)):
                        scale = Float32(1.0)
                    if lane == Int32(0):
                        _st_global_f32(
                            get_ptr_as_int64(scales_out, block), scale
                        )
                    inv_scale = div_rn_f32(Float32(1.0), scale)
                    if cutlass.const_expr(self._codec == "i8"):
                        packed = _pack_i8x4(
                            v0 * inv_scale,
                            v1 * inv_scale,
                            v2 * inv_scale,
                            v3 * inv_scale,
                        )
                    else:
                        packed = cvt_f32x4_to_e4m3x4(
                            v0 * inv_scale,
                            v1 * inv_scale,
                            v2 * inv_scale,
                            v3 * inv_scale,
                        )
                _st_global_u32(
                    get_ptr_as_int64(payload_out, elem0 // Int64(4)), packed
                )
                if cutlass.const_expr(self._store_bf16):
                    _store_bf16x4(out, elem0, v0, v1, v2, v3)
                block += step
        if cutlass.const_expr(self.wait):
            cute.arch.sync_threads()
            if tidx == 0:
                _finish_wait_reduce(
                    get_ptr_as_int64(wait_arrived, Int64(0)),
                    get_ptr_as_int64(wait_counter, Int64(0)),
                    expected,
                    Uint32(gdim),
                )


def _dtype_type(dtype_name: str) -> type[cutlass.Numeric]:
    if dtype_name == "bf16":
        return cutlass.BFloat16
    if dtype_name == "fp16":
        return cutlass.Float16
    if dtype_name == "fp32":
        return cutlass.Float32
    raise ValueError(f"unknown DMA dtype {dtype_name!r}")


def _payload_type(codec: str) -> type[cutlass.Numeric]:
    if codec not in _CODECS:
        raise ValueError(f"unknown DMA codec {codec!r}")
    return Uint32


def _scale_type(codec: str) -> type[cutlass.Numeric]:
    if codec == "mx":
        return Uint8
    if codec in ("i6", "i4"):
        return Uint32
    return Float32


def _fake_ptr(dtype: type[cutlass.Numeric], align: int) -> cute.Pointer:
    return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)


def _compile(
    kernel_id: str,
    key: tuple[object, ...],
    launch: object,
    *args: object,
) -> Callable:
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    version = _KERNEL_SPEC_VERSIONS.get(kernel_id, 1)
    return b12x_compile(
        launch,
        *args,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(kernel_id, version, key),
    )


@program_cache
def _compiled_flag(wait: bool) -> Callable:
    launch = _FlagLaunch(wait)
    return _compile(
        "comm.pcie_dma.flag",
        ("wait" if wait else "set",),
        launch,
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
    )


@program_cache
def _compiled_sync_peers3() -> Callable:
    launch = _SyncPeers3Launch()
    return _compile(
        "comm.pcie_dma.sync_peers3",
        (),
        launch,
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
    )


@program_cache
def _compiled_sync_peer1() -> Callable:
    launch = _SyncPeer1Launch()
    return _compile(
        "comm.pcie_dma.sync_peer1",
        (),
        launch,
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
    )


@program_cache
def _compiled_wait_copy() -> Callable:
    launch = _WaitCopyLaunch()
    return _compile(
        "comm.pcie_dma.wait_copy",
        (),
        launch,
        _fake_ptr(Uint32, 16),
        _fake_ptr(Uint32, 16),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        Int64(1),
        Int32(1),
    )


@program_cache
def _compiled_add(dtype_name: str, wait=False) -> Callable:
    dtype = _dtype_type(dtype_name)
    launch = _AddLaunch(dtype_name, wait)
    return _compile(
        "comm.pcie_dma.add",
        (dtype_name, bool(wait)),
        launch,
        _fake_ptr(dtype, 16),
        _fake_ptr(dtype, 16),
        _fake_ptr(dtype, 16),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        Int64(1),
        Int32(1),
    )



@program_cache
def _compiled_sm_copy() -> Callable:
    launch = _SmCopyLaunch()
    return _compile(
        "comm.pcie_dma.sm_copy",
        (),
        launch,
        _fake_ptr(Uint32, 16),
        _fake_ptr(Uint32, 16),
        Int64(1),
        Int32(1),
    )


def _add3_compile_key(
    dtype_name: str,
    load_cs: bool = DEFAULT_ADD3_LOAD_CS,
    store_cs: bool = DEFAULT_ADD3_STORE_CS,
) -> tuple[object, ...]:
    key: list[object] = [dtype_name]
    if load_cs:
        key.append("load_cs")
    if store_cs:
        key.append("store_cs")
    return tuple(key)


@program_cache
def _compiled_add3(
    dtype_name: str,
    load_cs: bool = DEFAULT_ADD3_LOAD_CS,
    store_cs: bool = DEFAULT_ADD3_STORE_CS,
) -> Callable:
    dtype = _dtype_type(dtype_name)
    load_cs_flag = bool(load_cs)
    store_cs_flag = bool(store_cs)
    launch = _Add3Launch(dtype_name, load_cs=load_cs_flag, store_cs=store_cs_flag)
    return _compile(
        "comm.pcie_dma.add3",
        _add3_compile_key(dtype_name, load_cs_flag, store_cs_flag),
        launch,
        _fake_ptr(dtype, 16),
        _fake_ptr(dtype, 16),
        _fake_ptr(dtype, 16),
        _fake_ptr(dtype, 16),
        Int64(1),
        Int32(1),
    )


@program_cache
def _compiled_quant(codec: str) -> Callable:
    launch = _QuantLaunch(codec)
    return _compile(
        "comm.pcie_dma.quant",
        (codec,),
        launch,
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(_payload_type(codec), 4),
        _fake_ptr(_scale_type(codec), 4),
        Int64(1),
        Int32(1),
    )


@program_cache
def _compiled_dequant_store(codec: str, wait: bool = False) -> Callable:
    launch = _DequantStoreLaunch(codec, wait)
    return _compile(
        "comm.pcie_dma.dequant_store",
        (codec, bool(wait)),
        launch,
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(_payload_type(codec), 4),
        _fake_ptr(_scale_type(codec), 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        Int64(1),
        Int32(1),
    )


@program_cache
def _compiled_dequant_add_store(codec: str, wait: bool = False) -> Callable:
    launch = _DequantAddStoreLaunch(codec, wait)
    return _compile(
        "comm.pcie_dma.dequant_add_store",
        (codec, bool(wait)),
        launch,
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(_payload_type(codec), 4),
        _fake_ptr(_scale_type(codec), 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        Int64(1),
        Int32(1),
    )


@program_cache
def _compiled_dequant_accum(codec: str, nsrc: int) -> Callable:
    if not 1 <= nsrc <= 9:
        raise ValueError(f"DMA dequant accumulate requires 1..9 sources, got {nsrc}")
    if nsrc == 9:
        launch = _DequantAccum9Launch(codec)
        abi_sources = 9
    else:
        launch = _DequantAccumLaunch(codec, nsrc)
        abi_sources = 8
    payload = _fake_ptr(_payload_type(codec), 4)
    scale = _fake_ptr(_scale_type(codec), 4)
    return _compile(
        "comm.pcie_dma.dequant_accum",
        (codec, nsrc),
        launch,
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(cutlass.BFloat16, 8),
        *(payload for _ in range(abi_sources)),
        *(scale for _ in range(abi_sources)),
        Int64(1),
        Int32(1),
    )


@program_cache
def _compiled_dequant_add_quant(
    codec: str, store_bf16: bool, wait: bool = False
) -> Callable:
    launch = _DequantAddQuantLaunch(codec, store_bf16, wait)
    return _compile(
        "comm.pcie_dma.dequant_add_quant",
        (codec, bool(store_bf16), bool(wait)),
        launch,
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(cutlass.BFloat16, 8),
        _fake_ptr(_payload_type(codec), 4),
        _fake_ptr(_scale_type(codec), 4),
        _fake_ptr(_payload_type(codec), 4),
        _fake_ptr(_scale_type(codec), 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        _fake_ptr(Uint32, 4),
        Int64(1),
        Int32(1),
    )


def _grid_for_packs(
    packs: int,
    *,
    max_grid: int | None = None,
    pre_hopper: bool | None = None,
    wait: bool = False,
) -> int:
    if max_grid is not None:
        return max(1, min(int(max_grid), (int(packs) + _THREADS - 1) // _THREADS))
    use_pre = (
        _current_device_is_pre_hopper()
        if pre_hopper is None
        else bool(pre_hopper)
    )
    if wait:
        cap = min(_max_grid_cap(pre_hopper=use_pre), _sm89_wait_max_grid() if use_pre else _MAX_GRID)
    else:
        cap = _max_grid_cap(pre_hopper=use_pre)
    return max(1, min(cap, (int(packs) + _THREADS - 1) // _THREADS))


def _grid_for_quant_blocks(
    blocks: int,
    *,
    codec: str = "",
    pre_hopper: bool | None = None,
    wait: bool = False,
) -> int:
    use_pre = (
        _current_device_is_pre_hopper()
        if pre_hopper is None
        else bool(pre_hopper)
    )
    cap = _max_grid_cap(pre_hopper=use_pre)
    if wait:
        cap = min(cap, _sm89_wait_max_grid() if use_pre else _MAX_GRID)
    blocks_per_cta = (
        _SM89_BLOCKS_PER_CTA
        if (use_pre or codec in ("i6", "i4"))
        else _WARPS_PER_CTA
    )
    return max(
        1,
        min(cap, (int(blocks) + blocks_per_cta - 1) // blocks_per_cta),
    )


def _ptr(dtype: type[cutlass.Numeric], address: int, align: int) -> cute.Pointer:
    return make_ptr(dtype, int(address), cute.AddressSpace.gmem, assumed_align=align)


@dataclass(frozen=True)
class DmaLaunchers:
    """Resolved CuTe entry points required by one fixed DMA wire protocol."""

    set_flag: Callable
    wait_flag: Callable
    add: tuple[Callable, ...]
    wait_add: tuple[Callable, ...]
    add3: tuple[Callable, ...] = ()
    sm_copy: Callable | None = None
    quant: Callable | None = None
    dequant_store: Callable | None = None
    dequant_add_store: Callable | None = None
    dequant_accum: Callable | None = None
    dequant_add_quant_false: Callable | None = None
    dequant_add_quant_true: Callable | None = None
    sync_peers3: Callable | None = None
    sync_peer1: Callable | None = None
    wait_copy: Callable | None = None
    wait_dequant_store: Callable | None = None
    wait_dequant_add_store: Callable | None = None
    wait_dequant_add_quant_false: Callable | None = None
    wait_dequant_add_quant_true: Callable | None = None

    @property
    def __b12x_dependencies__(self):
        return (
            self.set_flag,
            self.wait_flag,
            self.add,
            self.wait_add,
            self.add3,
            self.sm_copy,
            self.quant,
            self.dequant_store,
            self.dequant_add_store,
            self.dequant_accum,
            self.dequant_add_quant_false,
            self.dequant_add_quant_true,
            self.sync_peers3,
            self.sync_peer1,
            self.wait_copy,
            self.wait_dequant_store,
            self.wait_dequant_add_store,
            self.wait_dequant_add_quant_false,
            self.wait_dequant_add_quant_true,
        )

    @property
    def __b12x_programs__(self):
        from b12x._lib.compile_plan import program_keys

        return program_keys(self.__b12x_dependencies__)


def _require_bool_flag(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _codec_for_wire_mode(wire_mode: str) -> str:
    mode = str(wire_mode)
    if mode.startswith("i8"):
        return "i8"
    if mode.startswith("i6"):
        return "i6"
    if mode.startswith("i4"):
        return "i4"
    if mode.startswith("mx"):
        return "mx"
    return "e4m3"


def compile_launchers(
    *,
    world_size: int,
    wire_mode: str,
    add3_load_cs: bool = DEFAULT_ADD3_LOAD_CS,
    add3_store_cs: bool = DEFAULT_ADD3_STORE_CS,
) -> DmaLaunchers:
    """Resolve the primitive programs reachable by declaration metadata."""

    if int(world_size) not in (2, 3, 4, 6, 8, 10, 16):
        raise ValueError(f"unsupported DMA world size {world_size}")
    mode = str(wire_mode)
    codec = _codec_for_wire_mode(mode)
    compressed = bool(mode)
    a2a = mode == "a2a" or mode.endswith("a2a")
    use_load_cs = _require_bool_flag("add3_load_cs", add3_load_cs)
    use_store_cs = _require_bool_flag("add3_store_cs", add3_store_cs)
    return DmaLaunchers(
        set_flag=_compiled_flag(False),
        wait_flag=_compiled_flag(True),
        add=tuple(_compiled_add(dtype) for dtype in _DTYPES),
        wait_add=tuple(_compiled_add(dtype, True) for dtype in _DTYPES),
        add3=tuple(
            _compiled_add3(dtype, use_load_cs, use_store_cs) for dtype in _DTYPES
        ),
        sm_copy=_compiled_sm_copy(),
        quant=_compiled_quant(codec) if compressed else None,
        dequant_store=_compiled_dequant_store(codec, False) if compressed else None,
        dequant_add_store=_compiled_dequant_add_store(codec, False)
        if compressed
        else None,
        dequant_accum=_compiled_dequant_accum(codec, int(world_size) - 1)
        if a2a
        else None,
        dequant_add_quant_false=_compiled_dequant_add_quant(codec, False, False)
        if compressed
        else None,
        dequant_add_quant_true=_compiled_dequant_add_quant(codec, True, False)
        if compressed
        else None,
        sync_peers3=_compiled_sync_peers3(),
        sync_peer1=_compiled_sync_peer1(),
        wait_copy=_compiled_wait_copy(),
        wait_dequant_store=_compiled_dequant_store(codec, True) if compressed else None,
        wait_dequant_add_store=_compiled_dequant_add_store(codec, True)
        if compressed
        else None,
        wait_dequant_add_quant_false=_compiled_dequant_add_quant(codec, False, True)
        if compressed
        else None,
        wait_dequant_add_quant_true=_compiled_dequant_add_quant(codec, True, True)
        if compressed
        else None,
    )


def supports_stream_mem_ops(device_ordinal: int) -> bool:
    """Return True when the CUDA device supports stream memory operations (V1 or CUDA 12+ V2)."""
    rc, dev = cuda.cuDeviceGet(int(device_ordinal))
    if rc != cuda.CUresult.CUDA_SUCCESS:
        return False
    for attr_name in (
        "CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS",
        "CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1",
    ):
        attr = getattr(cuda.CUdevice_attribute, attr_name, None)
        if attr is None:
            continue
        rc, supported = cuda.cuDeviceGetAttribute(attr, dev)
        if rc == cuda.CUresult.CUDA_SUCCESS and int(supported) != 0:
            return True
    return False


def _memop_wait_eq_u32(addr: int, value: int) -> cuda.CUstreamBatchMemOpParams:
    param = cuda.CUstreamBatchMemOpParams()
    op = cuda.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WAIT_VALUE_32
    param.operation = op
    param.waitValue.operation = op
    param.waitValue.address = int(addr)
    param.waitValue.value = int(value)
    param.waitValue.flags = int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ)
    return param


def _memop_write_u32(addr: int, value: int) -> cuda.CUstreamBatchMemOpParams:
    param = cuda.CUstreamBatchMemOpParams()
    op = cuda.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WRITE_VALUE_32
    param.operation = op
    param.writeValue.operation = op
    param.writeValue.address = int(addr)
    param.writeValue.value = int(value)
    param.writeValue.flags = int(
        cuda.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT
    )
    return param


def _memop_barrier_sys() -> cuda.CUstreamBatchMemOpParams:
    param = cuda.CUstreamBatchMemOpParams()
    op = cuda.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_BARRIER
    param.operation = op
    param.memoryBarrier.operation = op
    param.memoryBarrier.flags = int(
        cuda.CUstreamMemoryBarrier_flags.CU_STREAM_MEMORY_BARRIER_TYPE_SYS
    )
    return param


class DmaKernels:
    """Python-callable façade bound to preparation-resolved launchers."""

    def __init__(self, ipc) -> None:
        self._ipc = ipc
        self._launchers: DmaLaunchers | None = None

    def install(self, launchers: DmaLaunchers) -> None:
        if not isinstance(launchers, DmaLaunchers):
            raise TypeError("DMA kernels require preparation-resolved launchers")
        self._launchers = launchers

    def _require_launchers(self) -> DmaLaunchers:
        if self._launchers is None:
            raise RuntimeError("DMA kernels have not been prepared")
        return self._launchers

    def dma_copy(self, dst_ptr: int, src_ptr: int, bytes_: int) -> None:
        stream = int(current_cuda_stream())
        self._ipc.cudaMemcpyAsync(int(dst_ptr), int(src_ptr), int(bytes_), stream)

    def dma_memop_wait_reset(self, flag_ptrs: Sequence[int]) -> None:
        """Wait for every local 32-bit flag to equal 1, fence at system scope, and reset to 0."""
        ptrs = tuple(int(p) for p in flag_ptrs)
        if not ptrs:
            raise ValueError("dma_memop_wait_reset requires at least one flag address")
        ops = [
            *(_memop_wait_eq_u32(ptr, 1) for ptr in ptrs),
            _memop_barrier_sys(),
            *(_memop_write_u32(ptr, 0) for ptr in ptrs),
        ]
        if len(ops) > 255:
            raise ValueError(
                f"cuStreamBatchMemOp supports at most 255 ops, got {len(ops)}"
            )
        (status,) = cuda.cuStreamBatchMemOp(current_cuda_stream(), len(ops), ops, 0)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuStreamBatchMemOp(wait_reset) failed: {status}")

    def dma_memop_barrier_sys(self) -> None:
        """Issue a system-scope stream memory barrier without occupying any SM."""
        ops = [_memop_barrier_sys()]
        (status,) = cuda.cuStreamBatchMemOp(current_cuda_stream(), 1, ops, 0)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuStreamBatchMemOp(barrier_sys) failed: {status}")

    def dma_sm_copy(
        self,
        dst_ptr: int,
        src_ptr: int,
        bytes_: int,
        *,
        max_grid: int | None = None,
    ) -> None:
        """Local D2D 16-byte SM copy (capped at DMA_COPY_MAX_GRID=128 to avoid preempting compute)."""
        nbytes = int(bytes_)
        if nbytes <= 0:
            return
        dst_addr = int(dst_ptr)
        src_addr = int(src_ptr)
        raw = self._require_launchers().sm_copy
        if (
            raw is None
            or (nbytes & 15) != 0
            or (dst_addr & 15) != 0
            or (src_addr & 15) != 0
        ):
            self.dma_copy(dst_addr, src_addr, nbytes)
            return
        packs = nbytes >> 4
        cap = DMA_COPY_MAX_GRID if max_grid is None else max(1, int(max_grid))
        grid = max(1, min(cap, (packs + _THREADS - 1) // _THREADS))
        raw(
            _ptr(Uint32, dst_addr, 16),
            _ptr(Uint32, src_addr, 16),
            packs,
            grid,
            current_cuda_stream(),
        )

    def dma_wait_copy(
        self, dst_ptr: int, src_ptr: int, bytes_: int, *, wait
    ) -> None:
        if int(bytes_) <= 0 or int(bytes_) % 16 != 0:
            raise ValueError(
                f"DMA fused wait_copy requires positive 16B-aligned bytes, got {bytes_}"
            )
        raw = self._require_launchers().wait_copy
        if raw is None:
            raise RuntimeError("DMA fused wait_copy launcher was not prepared")
        packs = int(bytes_) // 16
        launch_stream = current_cuda_stream()
        grid_x = _wait_add_grid(
            _grid_for_packs(packs, wait=True),
            launch_stream,
            owner="PCIe DMA wait_copy",
        )
        w_flag, w_cnt, w_arr = wait
        raw(
            _ptr(Uint32, dst_ptr, 16),
            _ptr(Uint32, src_ptr, 16),
            _ptr(Uint32, w_flag, 4),
            _ptr(Uint32, w_cnt, 4),
            _ptr(Uint32, w_arr, 4),
            packs,
            grid_x,
            launch_stream,
        )

    def dma_set_flag(self, peer_flag_ptr: int, counter_ptr: int) -> None:
        raw = self._require_launchers().set_flag
        raw(
            _ptr(Uint32, peer_flag_ptr, 4),
            _ptr(Uint32, counter_ptr, 4),
            current_cuda_stream(),
        )

    def dma_wait_flag(self, flag_ptr: int, counter_ptr: int) -> None:
        raw = self._require_launchers().wait_flag
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            1,
            stream=launch_stream,
            owner="PCIe DMA wait_flag",
        )
        raw(
            _ptr(Uint32, flag_ptr, 4),
            _ptr(Uint32, counter_ptr, 4),
            launch_stream,
        )

    def dma_sync_peer1(
        self,
        peer_flag_ptr: int,
        own_flag_ptr: int,
        counter_ptr: int,
    ) -> None:
        raw = self._require_launchers().sync_peer1
        if raw is None:
            raise RuntimeError("DMA 1-peer sync launcher was not prepared")
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            1,
            stream=launch_stream,
            owner="PCIe DMA sync_peer1",
        )
        raw(
            _ptr(Uint32, peer_flag_ptr, 4),
            _ptr(Uint32, own_flag_ptr, 4),
            _ptr(Uint32, counter_ptr, 4),
            launch_stream,
        )

    def dma_sync_peers3(
        self,
        peer0_flag_ptr: int,
        peer1_flag_ptr: int,
        peer2_flag_ptr: int,
        own0_flag_ptr: int,
        own1_flag_ptr: int,
        own2_flag_ptr: int,
        counter_ptr: int,
    ) -> None:
        raw = self._require_launchers().sync_peers3
        if raw is None:
            raise RuntimeError("DMA 3-peer sync launcher was not prepared")
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            1,
            stream=launch_stream,
            owner="PCIe DMA sync_peers3",
        )
        raw(
            _ptr(Uint32, peer0_flag_ptr, 4),
            _ptr(Uint32, peer1_flag_ptr, 4),
            _ptr(Uint32, peer2_flag_ptr, 4),
            _ptr(Uint32, own0_flag_ptr, 4),
            _ptr(Uint32, own1_flag_ptr, 4),
            _ptr(Uint32, own2_flag_ptr, 4),
            _ptr(Uint32, counter_ptr, 4),
            launch_stream,
        )

    def dma_add(
        self,
        dst_ptr: int,
        a_ptr: int,
        b_ptr: int,
        elems: int,
        dtype_code: int,
        *,
        wait=None,
        grid_cap: int | None = None,
    ) -> None:
        dtype_name = _DTYPES[int(dtype_code)]
        dtype = _dtype_type(dtype_name)
        elems_per_pack = 4 if dtype_name == "fp32" else 8
        packs = int(elems) // elems_per_pack
        launchers = self._require_launchers()
        raw = (launchers.add if wait is None else launchers.wait_add)[int(dtype_code)]
        grid_x = _grid_for_packs(packs, wait=(wait is not None))
        if grid_cap is not None:
            if int(grid_cap) <= 0:
                raise ValueError(f"DMA add grid_cap must be positive, got {grid_cap}")
            grid_x = max(1, min(grid_x, int(grid_cap)))
        launch_stream = current_cuda_stream()
        if wait is not None:
            grid_x = _wait_add_grid(grid_x, launch_stream)
        w_flag, w_cnt, w_arr = (0, 0, 0) if wait is None else wait
        raw(
            _ptr(dtype, dst_ptr, 16),
            _ptr(dtype, a_ptr, 16),
            _ptr(dtype, b_ptr, 16),
            _ptr(Uint32, w_flag, 4),
            _ptr(Uint32, w_cnt, 4),
            _ptr(Uint32, w_arr, 4),
            packs,
            grid_x,
            launch_stream,
        )

    def dma_add3(
        self,
        dst_ptr: int,
        a_ptr: int,
        b_ptr: int,
        c_ptr: int,
        elems: int,
        dtype_code: int,
    ) -> None:
        dtype_name = _DTYPES[int(dtype_code)]
        dtype = _dtype_type(dtype_name)
        elems_per_pack = 4 if dtype_name == "fp32" else 8
        if int(elems) % elems_per_pack != 0:
            raise ValueError(
                f"DMA add requires elems divisible by {elems_per_pack} for {dtype_name}, got {elems}"
            )
        packs = int(elems) // elems_per_pack
        launchers = self._require_launchers()
        if not launchers.add3:
            raise RuntimeError("DMA add3 launcher was not prepared")
        raw = launchers.add3[int(dtype_code)]
        raw(
            _ptr(dtype, dst_ptr, 16),
            _ptr(dtype, a_ptr, 16),
            _ptr(dtype, b_ptr, 16),
            _ptr(dtype, c_ptr, 16),
            packs,
            _grid_for_packs(packs, max_grid=_ADD3_MAX_GRID),
            current_cuda_stream(),
        )

    def _quant(
        self, codec: str, src_ptr: int, payload_ptr: int, scales_ptr: int, elems: int
    ) -> None:
        blocks = int(elems) // _QUANT_BLOCK
        raw = self._require_launchers().quant
        if raw is None:
            raise RuntimeError("DMA quantization launcher was not prepared")
        raw(
            _ptr(cutlass.BFloat16, src_ptr, 8),
            _ptr(_payload_type(codec), payload_ptr, 4),
            _ptr(_scale_type(codec), scales_ptr, 4),
            blocks,
            _grid_for_quant_blocks(blocks, codec=codec),
            current_cuda_stream(),
        )

    def _dequant_store(
        self,
        codec: str,
        out_ptr: int,
        payload_ptr: int,
        scales_ptr: int,
        elems: int,
        *,
        wait=None,
    ) -> None:
        blocks = int(elems) // _QUANT_BLOCK
        launchers = self._require_launchers()
        raw = launchers.dequant_store if wait is None else launchers.wait_dequant_store
        if raw is None:
            raise RuntimeError("DMA dequantization launcher was not prepared")
        w_flag, w_cnt, w_arr = (0, 0, 0) if wait is None else wait
        launch_stream = current_cuda_stream()
        grid_x = _grid_for_quant_blocks(blocks, codec=codec, wait=(wait is not None))
        if wait is not None:
            grid_x = _wait_add_grid(grid_x, launch_stream, owner="PCIe DMA wait_dequant_store")
        raw(
            _ptr(cutlass.BFloat16, out_ptr, 8),
            _ptr(_payload_type(codec), payload_ptr, 4),
            _ptr(_scale_type(codec), scales_ptr, 4),
            _ptr(Uint32, w_flag, 4),
            _ptr(Uint32, w_cnt, 4),
            _ptr(Uint32, w_arr, 4),
            blocks,
            grid_x,
            launch_stream,
        )

    def _dequant_add_store(
        self,
        codec: str,
        out_ptr: int,
        local_ptr: int,
        payload_in_ptr: int,
        scales_in_ptr: int,
        elems: int,
        *,
        wait=None,
    ) -> None:
        blocks = int(elems) // _QUANT_BLOCK
        launchers = self._require_launchers()
        raw = (
            launchers.dequant_add_store
            if wait is None
            else launchers.wait_dequant_add_store
        )
        if raw is None:
            raise RuntimeError("DMA dequant-add-store launcher was not prepared")
        w_flag, w_cnt, w_arr = (0, 0, 0) if wait is None else wait
        launch_stream = current_cuda_stream()
        grid_x = _grid_for_quant_blocks(blocks, codec=codec, wait=(wait is not None))
        if wait is not None:
            grid_x = _wait_add_grid(grid_x, launch_stream, owner="PCIe DMA wait_dequant_add_store")
        raw(
            _ptr(cutlass.BFloat16, out_ptr, 8),
            _ptr(cutlass.BFloat16, local_ptr, 8),
            _ptr(_payload_type(codec), payload_in_ptr, 4),
            _ptr(_scale_type(codec), scales_in_ptr, 4),
            _ptr(Uint32, w_flag, 4),
            _ptr(Uint32, w_cnt, 4),
            _ptr(Uint32, w_arr, 4),
            blocks,
            grid_x,
            launch_stream,
        )

    def _dequant_accum(
        self,
        codec: str,
        out_ptr: int,
        inp_ptr: int,
        payload_ptrs: Sequence[int],
        scale_ptrs: Sequence[int],
        elems: int,
    ) -> None:
        if len(payload_ptrs) != len(scale_ptrs):
            raise ValueError("DMA payload and scale source counts must match")
        if not 1 <= len(payload_ptrs) <= 9:
            raise ValueError(
                f"DMA dequant accumulate requires 1..9 sources, got {len(payload_ptrs)}"
            )
        payloads = list(map(int, payload_ptrs))
        scales = list(map(int, scale_ptrs))
        abi_sources = 9 if len(payloads) == 9 else 8
        payloads.extend([payloads[0]] * (abi_sources - len(payloads)))
        scales.extend([scales[0]] * (abi_sources - len(scales)))
        blocks = int(elems) // _QUANT_BLOCK
        raw = self._require_launchers().dequant_accum
        if raw is None:
            raise RuntimeError("DMA all-to-all accumulation launcher was not prepared")
        raw(
            _ptr(cutlass.BFloat16, out_ptr, 8),
            _ptr(cutlass.BFloat16, inp_ptr, 8),
            *(_ptr(_payload_type(codec), address, 4) for address in payloads),
            *(_ptr(_scale_type(codec), address, 4) for address in scales),
            blocks,
            _grid_for_quant_blocks(blocks, codec=codec),
            current_cuda_stream(),
        )

    def _dequant_add_quant(
        self,
        codec: str,
        out_ptr: int,
        local_ptr: int,
        payload_in_ptr: int,
        scales_in_ptr: int,
        payload_out_ptr: int,
        scales_out_ptr: int,
        elems: int,
        store_bf16: bool,
        *,
        wait=None,
    ) -> None:
        blocks = int(elems) // _QUANT_BLOCK
        launchers = self._require_launchers()
        if wait is None:
            raw = (
                launchers.dequant_add_quant_true
                if store_bf16
                else launchers.dequant_add_quant_false
            )
        else:
            raw = (
                launchers.wait_dequant_add_quant_true
                if store_bf16
                else launchers.wait_dequant_add_quant_false
            )
        if raw is None:
            raise RuntimeError("DMA quantized reduction launcher was not prepared")
        w_flag, w_cnt, w_arr = (0, 0, 0) if wait is None else wait
        launch_stream = current_cuda_stream()
        grid_x = _grid_for_quant_blocks(blocks, codec=codec, wait=(wait is not None))
        if wait is not None:
            grid_x = _wait_add_grid(grid_x, launch_stream, owner="PCIe DMA wait_dequant_add_quant")
        raw(
            _ptr(cutlass.BFloat16, out_ptr, 8),
            _ptr(cutlass.BFloat16, local_ptr, 8),
            _ptr(_payload_type(codec), payload_in_ptr, 4),
            _ptr(_scale_type(codec), scales_in_ptr, 4),
            _ptr(_payload_type(codec), payload_out_ptr, 4),
            _ptr(_scale_type(codec), scales_out_ptr, 4),
            _ptr(Uint32, w_flag, 4),
            _ptr(Uint32, w_cnt, 4),
            _ptr(Uint32, w_arr, 4),
            blocks,
            grid_x,
            launch_stream,
        )


def _install_codec_methods() -> None:
    for suffix, codec in (
        ("", "e4m3"),
        ("_i8", "i8"),
        ("_mx", "mx"),
        ("_i6", "i6"),
        ("_i4", "i4"),
    ):
        setattr(
            DmaKernels,
            f"dma_quant{suffix}",
            lambda self, src, payload, scales, elems, _codec=codec: self._quant(
                _codec, src, payload, scales, elems
            ),
        )
        setattr(
            DmaKernels,
            f"dma_dequant_store{suffix}",
            lambda self,
            out,
            payload,
            scales,
            elems,
            *,
            wait=None,
            _codec=codec: self._dequant_store(
                _codec, out, payload, scales, elems, wait=wait
            ),
        )
        setattr(
            DmaKernels,
            f"dma_dequant_add_store{suffix}",
            lambda self,
            out,
            local,
            payload_in,
            scales_in,
            elems,
            *,
            wait=None,
            _codec=codec: self._dequant_add_store(
                _codec, out, local, payload_in, scales_in, elems, wait=wait
            ),
        )
        setattr(
            DmaKernels,
            f"dma_dequant_accum{suffix}",
            lambda self,
            out,
            inp,
            payloads,
            scales,
            elems,
            _codec=codec: self._dequant_accum(
                _codec, out, inp, payloads, scales, elems
            ),
        )
        setattr(
            DmaKernels,
            f"dma_dequant_add_quant{suffix}",
            lambda self,
            out,
            local,
            payload_in,
            scales_in,
            payload_out,
            scales_out,
            elems,
            store_bf16,
            *,
            wait=None,
            _codec=codec: self._dequant_add_quant(
                _codec,
                out,
                local,
                payload_in,
                scales_in,
                payload_out,
                scales_out,
                elems,
                store_bf16,
                wait=wait,
            ),
        )


_install_codec_methods()


__all__ = ["DmaKernels", "DmaLaunchers", "compile_launchers"]
