# SPDX-License-Identifier: Apache-2.0
"""Split RMSNorm with a BF16 query seam before floored MXFP8 encoding."""

import triton
import triton.language as tl
from b12x.gemm.blockscaled._quantize import _scale_offset


@triton.jit(do_not_specialize=["COS_STRIDE", "SIN_STRIDE"])
def mla_norm_mxfp8_kernel(
    X,
    QW,
    KW,
    QBF,
    KV,
    Q8,
    ROWS,
    S,
    Q_FEATURES: tl.constexpr,
    KV_FEATURES: tl.constexpr,
    EPSILON: tl.constexpr,
    MIN_AMAX: tl.constexpr,
    INCOMING_PDL: tl.constexpr,
    RELEASE_DEPENDENTS: tl.constexpr,
    ANGLES=None,
    FUSE_KV_ROPE: tl.constexpr = False,
    SPLIT_ANGLES: tl.constexpr = False,
    WRITE_QBF: tl.constexpr = True,
    WRITE_SCALE_ROWS: tl.constexpr = True,
    COS=None,
    SIN=None,
    COS_STRIDE=0,
    SIN_STRIDE=0,
    KV_ROPE_DIM: tl.constexpr = 0,
    KV_SWA_OUT=None,
    QUANTIZE_SWA_KV: tl.constexpr = False,
    WRITE_KV_BF16: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if RELEASE_DEPENDENTS:
        # The dependent GEMM may load its immutable RHS now; it waits before
        # consuming Q8 and S, which are written below.
        tl.extra.cuda.gdc_launch_dependents()
    if task == 0:
        c = tl.arange(0, 2048)
        w = tl.load(QW + c, c < Q_FEATURES, 0).to(tl.float32)
        if INCOMING_PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(X + row * (Q_FEATURES + KV_FEATURES) + c, c < Q_FEATURES, 0).to(
            tl.float32
        )
        variance = tl.sum(x * x, 0) / Q_FEATURES
        y = (x * tl.rsqrt(variance + EPSILON) * w).to(QBF.dtype.element_ty)
        if WRITE_QBF:
            tl.store(QBF + row * Q_FEATURES + c, y, c < Q_FEATURES)
        grouped = tl.reshape(y.to(tl.float32), (64, 32))
        amax = tl.maximum(tl.max(tl.abs(grouped), 1), MIN_AMAX)
        bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
        exponent = (
            ((bits >> 23) & 255).to(tl.int32)
            - 127
            + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        )
        exponent = tl.minimum(tl.maximum(exponent, -127), 127)
        inv_scale_bits = tl.where(
            exponent == 127,
            bits * 0 + 0x00400000,
            (127 - exponent).to(tl.uint32) << 23,
        )
        inv_scale = inv_scale_bits.to(tl.float32, bitcast=True)
        quant = tl.minimum(tl.maximum(grouped * inv_scale[:, None], -448.0), 448.0).to(
            tl.float8e4nv
        )
        tl.store(Q8 + row * Q_FEATURES + c, tl.reshape(quant, (2048,)), c < Q_FEATURES)
        group = tl.arange(0, 64)
        byte = (exponent + 127).to(tl.uint8)
        groups: tl.constexpr = Q_FEATURES // 32
        if WRITE_SCALE_ROWS:
            tl.store(ROWS + row * groups + group, byte, group < groups)
        tl.store(S + _scale_offset(row, group, groups), byte, group < groups)
    else:
        kc = tl.arange(0, 512)
        kw = tl.load(KW + kc).to(tl.float32)
        if INCOMING_PDL:
            tl.extra.cuda.gdc_wait()
        kx = tl.load(X + row * (Q_FEATURES + KV_FEATURES) + Q_FEATURES + kc).to(
            tl.float32
        )
        inv_rms = tl.rsqrt(tl.sum(kx * kx, 0) / KV_FEATURES + EPSILON)
        if KV_ROPE_DIM > 0 and not QUANTIZE_SWA_KV:
            if WRITE_KV_BF16:
                NOPE_DIM: tl.constexpr = KV_FEATURES - KV_ROPE_DIM
                HALF_ROPE: tl.constexpr = KV_ROPE_DIM // 2
                tl.store(
                    KV + row * KV_FEATURES + kc,
                    (kx * inv_rms * kw).to(KV.dtype.element_ty),
                    kc < NOPE_DIM,
                )
                pair = tl.arange(0, HALF_ROPE)
                xa = tl.load(
                    X
                    + row * (Q_FEATURES + KV_FEATURES)
                    + Q_FEATURES
                    + NOPE_DIM
                    + 2 * pair
                ).to(tl.float32)
                xb = tl.load(
                    X
                    + row * (Q_FEATURES + KV_FEATURES)
                    + Q_FEATURES
                    + NOPE_DIM
                    + 2 * pair
                    + 1
                ).to(tl.float32)
                wa = tl.load(KW + NOPE_DIM + 2 * pair).to(tl.float32)
                wb = tl.load(KW + NOPE_DIM + 2 * pair + 1).to(tl.float32)
                a = (xa * inv_rms * wa).to(KV.dtype.element_ty).to(tl.float32)
                b = (xb * inv_rms * wb).to(KV.dtype.element_ty).to(tl.float32)
                cos = tl.load(COS + row * COS_STRIDE + pair).to(tl.float32)
                sin = tl.load(SIN + row * SIN_STRIDE + pair).to(tl.float32)
                tl.store(
                    KV + row * KV_FEATURES + NOPE_DIM + 2 * pair,
                    (a * cos - b * sin).to(KV.dtype.element_ty),
                )
                tl.store(
                    KV + row * KV_FEATURES + NOPE_DIM + 2 * pair + 1,
                    (a * sin + b * cos).to(KV.dtype.element_ty),
                )
        else:
            ky = (kx * inv_rms * kw).to(X.dtype.element_ty)
            if KV_ROPE_DIM > 0:
                # Fused KV RMSNorm + split-cos/sin RoPE + block-32 SWA MXFP8 quant.
                ev, od = tl.split(tl.reshape(ky, (256, 2)))
                pair_idx = tl.arange(0, 256)
                NOPE_PAIRS: tl.constexpr = (KV_FEATURES - KV_ROPE_DIM) // 2
                is_rope = pair_idx >= NOPE_PAIRS
                rp = pair_idx - NOPE_PAIRS
                cos = tl.load(COS + row * COS_STRIDE + rp, mask=is_rope, other=1.0).to(
                    tl.float32
                )
                sin = tl.load(SIN + row * SIN_STRIDE + rp, mask=is_rope, other=0.0).to(
                    tl.float32
                )
                a = ev.to(tl.float32)
                b = od.to(tl.float32)
                out_ev = tl.where(
                    is_rope, (a * cos - b * sin).to(X.dtype.element_ty), ev
                )
                out_od = tl.where(
                    is_rope, (a * sin + b * cos).to(X.dtype.element_ty), od
                )
                ky_out = tl.reshape(tl.join(out_ev, out_od), (512,))
            elif FUSE_KV_ROPE:
                ev, od = tl.split(tl.reshape(ky, (256, 2)))
                pair_idx = tl.arange(0, 256)
                is_rope = pair_idx >= (KV_FEATURES - 64) // 2
                rp = pair_idx - (KV_FEATURES - 64) // 2
                if SPLIT_ANGLES:
                    cos = tl.load(ANGLES + row * 64 + rp, mask=is_rope, other=1.0)
                    sin = tl.load(ANGLES + row * 64 + 32 + rp, mask=is_rope, other=0.0)
                else:
                    cos = tl.load(ANGLES + row * 64 + 2 * rp, mask=is_rope, other=1.0)
                    sin = tl.load(
                        ANGLES + row * 64 + 2 * rp + 1, mask=is_rope, other=0.0
                    )
                a = ev.to(tl.float32)
                b = od.to(tl.float32)
                out_ev = tl.where(
                    is_rope, (a * cos - b * sin).to(X.dtype.element_ty), ev
                )
                out_od = tl.where(
                    is_rope, (a * sin + b * cos).to(X.dtype.element_ty), od
                )
                ky_out = tl.reshape(tl.join(out_ev, out_od), (512,))
            else:
                ky_out = ky
            if WRITE_KV_BF16:
                tl.store(KV + row * KV_FEATURES + kc, ky_out)
            if QUANTIZE_SWA_KV:
                kv_grouped = tl.reshape(ky_out.to(tl.float32), (16, 32))
                kv_amax = tl.maximum(tl.max(tl.abs(kv_grouped), 1), MIN_AMAX)
                kv_bits = (kv_amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
                kv_exp = (
                    ((kv_bits >> 23) & 255).to(tl.int32)
                    - 127
                    + ((kv_bits & 0x7FFFFF) != 0).to(tl.int32)
                )
                kv_exp = tl.minimum(tl.maximum(kv_exp, -127), 127)
                kv_inv_bits = tl.where(
                    kv_exp == 127,
                    kv_bits * 0 + 0x00400000,
                    (127 - kv_exp).to(tl.uint32) << 23,
                )
                kv_inv = kv_inv_bits.to(tl.float32, bitcast=True)
                kv_q = tl.minimum(
                    tl.maximum(kv_grouped * kv_inv[:, None], -448.0), 448.0
                ).to(tl.float8e4nv)
                tl.store(
                    KV_SWA_OUT + row * 528 + kc,
                    tl.reshape(kv_q.to(tl.uint8, bitcast=True), (512,)),
                )
                kv_g = tl.arange(0, 16)
                tl.store(
                    KV_SWA_OUT + row * 528 + 512 + kv_g, (kv_exp + 127).to(tl.uint8)
                )


# =============================================================================
# Fused Single-Grid CuTeDSL MLA Norm + MXFP8 (1 CTA/token)
# =============================================================================

from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_cute,
    run_compiled,
)
from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_FUSED_MLA_NORM_LOCK = RLock()
_FUSED_MLA_NORM_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_FUSED_MLA_NORM_CACHE, lock=_FUSED_MLA_NORM_LOCK)


def _add_f32(a: Float32, b: Float32) -> Float32:
    return a + b


@dsl_user_op
def _mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Non-FMA IEEE RN multiply matching Triton enable_fp_fusion=False."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Non-FMA IEEE RN add matching Triton enable_fp_fusion=False."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sub_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Non-FMA IEEE RN subtract matching Triton enable_fp_fusion=False."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_bf16_pair_mla(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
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


class FusedMlaNormMxfp8Kernel:
    """Single-grid 1-CTA/token warp-specialized MLA RMSNorm + MXFP8 kernel.

    Fuses ``task=0`` (``q_features // 256`` warps, e.g. 6 warps for Q=1536 with
    zero padding) and ``task=1`` (``kv_features // 256`` warps, e.g. 2 warps for
    KV=512) into a single CTA (``grid=(rows, 1, 1)``, ``block=(256, 1, 1)`` for
    1536+512) with one shared CTA barrier and bit-exact BF16-seam MXFP8
    (E4M3/UE8M0) quantization given identical finite BF16 inputs.
    """

    def __init__(
        self,
        q_features: int,
        kv_features: int,
        epsilon: float,
        min_amax: float,
        *,
        qw_is_bf16: bool = True,
        kw_is_bf16: bool = True,
        incoming_pdl: bool = False,
        release_dependents: bool = False,
        fuse_kv_rope: bool = False,
        split_angles: bool = False,
        write_qbf: bool = True,
        write_scale_rows: bool = True,
        kv_rope_dim: int = 0,
        quantize_swa_kv: bool = False,
        write_kv_bf16: bool = True,
    ) -> None:
        self.q_features = int(q_features)
        self.kv_features = int(kv_features)
        if self.q_features <= 0 or self.q_features % 256 != 0:
            raise ValueError(
                f"FusedMlaNormMxfp8Kernel requires q_features divisible by 256, got {self.q_features}"
            )
        if self.kv_features <= 0 or self.kv_features % 256 != 0:
            raise ValueError(
                f"FusedMlaNormMxfp8Kernel requires kv_features divisible by 256, got {self.kv_features}"
            )
        self.q_warps = self.q_features // 256
        self.kv_warps = self.kv_features // 256
        self.total_warps = self.q_warps + self.kv_warps
        self.threads = self.total_warps * 32
        self.q_groups = self.q_features // 32
        self.q_k_tiles = self.q_features // 128
        self.epsilon = float(epsilon)
        self.min_amax = float(min_amax)
        self.qw_is_bf16 = bool(qw_is_bf16)
        self.kw_is_bf16 = bool(kw_is_bf16)
        from b12x._lib.sm80_pipeline import target_is_pre_hopper

        pre_hopper = target_is_pre_hopper()
        self.incoming_pdl = bool(incoming_pdl) and not pre_hopper
        self.release_dependents = bool(release_dependents) and not pre_hopper
        self.fuse_kv_rope = bool(fuse_kv_rope)
        self.split_angles = bool(split_angles)
        self.write_qbf = bool(write_qbf)
        self.write_scale_rows = bool(write_scale_rows)
        self.kv_rope_dim = int(kv_rope_dim)
        if self.kv_rope_dim > 0 and (
            self.kv_rope_dim % 8 != 0 or self.kv_rope_dim > self.kv_features
        ):
            raise ValueError(
                f"kv_rope_dim must be a multiple of 8 <= kv_features, got {self.kv_rope_dim}"
            )
        self.quantize_swa_kv = bool(quantize_swa_kv)
        if self.quantize_swa_kv and self.kv_features != 512:
            raise ValueError(
                "FusedMlaNormMxfp8Kernel quantize_swa_kv=True requires "
                f"kv_features=512, got {self.kv_features}"
            )
        self.write_kv_bf16 = bool(write_kv_bf16)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        qw_ptr: cute.Pointer,
        kw_ptr: cute.Pointer,
        qbf_ptr: cute.Pointer,
        kv_ptr: cute.Pointer,
        q8_ptr: cute.Pointer,
        rows_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        angles_ptr: cute.Pointer,
        cos_ptr: cute.Pointer,
        sin_ptr: cute.Pointer,
        kv_swa_ptr: cute.Pointer,
        cos_stride: Int64,
        sin_stride: Int64,
        num_rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            qw_ptr,
            kw_ptr,
            qbf_ptr,
            kv_ptr,
            q8_ptr,
            rows_ptr,
            s_ptr,
            angles_ptr,
            cos_ptr,
            sin_ptr,
            kv_swa_ptr,
            cos_stride,
            sin_stride,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.incoming_pdl,
        )

    @cute.jit
    def _quantize_8_bf16(
        self,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        lane: Int32,
    ):
        """Exact bit-identical MXFP8 E4M3/UE8M0 quantization matching ``mla_norm_mxfp8_kernel``."""
        qv0 = u32_as_f32(p0 << Uint32(16))
        qv1 = u32_as_f32(p0 & Uint32(0xFFFF0000))
        qv2 = u32_as_f32(p1 << Uint32(16))
        qv3 = u32_as_f32(p1 & Uint32(0xFFFF0000))
        qv4 = u32_as_f32(p2 << Uint32(16))
        qv5 = u32_as_f32(p2 & Uint32(0xFFFF0000))
        qv6 = u32_as_f32(p3 << Uint32(16))
        qv7 = u32_as_f32(p3 & Uint32(0xFFFF0000))

        amax = fabs_f32(qv0)
        amax = fmax_f32(amax, fabs_f32(qv1))
        amax = fmax_f32(amax, fabs_f32(qv2))
        amax = fmax_f32(amax, fabs_f32(qv3))
        amax = fmax_f32(amax, fabs_f32(qv4))
        amax = fmax_f32(amax, fabs_f32(qv5))
        amax = fmax_f32(amax, fabs_f32(qv6))
        amax = fmax_f32(amax, fabs_f32(qv7))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        amax = fmax_f32(amax, Float32(self.min_amax))

        bits = f32_to_raw_bits(amax * Float32(1.0 / 448.0))
        raw_exp = Int32((bits >> Uint32(23)) & Uint32(255)) - Int32(127)
        has_mant = Int32(1) if (bits & Uint32(0x7FFFFF)) != Uint32(0) else Int32(0)
        exp = raw_exp + has_mant
        if exp < Int32(-127):
            exp = Int32(-127)
        if exp > Int32(127):
            exp = Int32(127)
        inv_scale_bits = (
            Uint32(0x00400000)
            if exp == Int32(127)
            else (Uint32(127 - exp) << Uint32(23))
        )
        inv_scale = u32_as_f32(inv_scale_bits)
        q0 = cvt_f32x4_to_e4m3x4(
            qv0 * inv_scale,
            qv1 * inv_scale,
            qv2 * inv_scale,
            qv3 * inv_scale,
        )
        q1 = cvt_f32x4_to_e4m3x4(
            qv4 * inv_scale,
            qv5 * inv_scale,
            qv6 * inv_scale,
            qv7 * inv_scale,
        )
        sb0 = Uint32(exp + Int32(127)) & Uint32(0xFF)
        half_lane0 = (lane >> Int32(4)) << Int32(4)
        sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
        sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
        sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
        packed_sf = sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
        return q0, q1, packed_sf

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        qw_ptr: cute.Pointer,
        kw_ptr: cute.Pointer,
        qbf_ptr: cute.Pointer,
        kv_ptr: cute.Pointer,
        q8_ptr: cute.Pointer,
        rows_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        angles_ptr: cute.Pointer,
        cos_ptr: cute.Pointer,
        sin_ptr: cute.Pointer,
        kv_swa_ptr: cute.Pointer,
        cos_stride: Int64,
        sin_stride: Int64,
    ) -> None:
        row_i, _, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        row = Int64(row_i)
        tid = Int32(tid_i)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = utils.SmemAllocator()
        red_smem = smem.allocate_tensor(
            Float32, cute.make_layout((self.total_warps,), stride=(1,)), 16
        )

        x_base = Int64(x_ptr.toint())
        qw_base = Int64(qw_ptr.toint())
        kw_base = Int64(kw_ptr.toint())
        row_x_base = x_base + row * Int64((self.q_features + self.kv_features) * 2)

        is_q = warp < Int32(self.q_warps)
        local_tid = tid if is_q else (tid - Int32(self.q_warps * 32))
        elem_off = Int64(local_tid) * Int64(8)

        # Load static affine weights BEFORE griddepcontrol_wait (matching Triton PDL overlap).
        w0 = Float32(0.0)
        w1 = Float32(0.0)
        w2 = Float32(0.0)
        w3 = Float32(0.0)
        w4 = Float32(0.0)
        w5 = Float32(0.0)
        w6 = Float32(0.0)
        w7 = Float32(0.0)
        if is_q:
            if const_expr(self.qw_is_bf16):
                ww = ld_global_v4_u32(qw_base + elem_off * Int64(2))
                w0 = u32_as_f32(ww[0] << Uint32(16))
                w1 = u32_as_f32(ww[0] & Uint32(0xFFFF0000))
                w2 = u32_as_f32(ww[1] << Uint32(16))
                w3 = u32_as_f32(ww[1] & Uint32(0xFFFF0000))
                w4 = u32_as_f32(ww[2] << Uint32(16))
                w5 = u32_as_f32(ww[2] & Uint32(0xFFFF0000))
                w6 = u32_as_f32(ww[3] << Uint32(16))
                w7 = u32_as_f32(ww[3] & Uint32(0xFFFF0000))
            else:
                w0, w1, w2, w3 = ld_global_v4_f32(qw_base + elem_off * Int64(4))
                w4, w5, w6, w7 = ld_global_v4_f32(
                    qw_base + elem_off * Int64(4) + Int64(16)
                )
        else:
            if const_expr(self.kw_is_bf16):
                ww = ld_global_v4_u32(kw_base + elem_off * Int64(2))
                w0 = u32_as_f32(ww[0] << Uint32(16))
                w1 = u32_as_f32(ww[0] & Uint32(0xFFFF0000))
                w2 = u32_as_f32(ww[1] << Uint32(16))
                w3 = u32_as_f32(ww[1] & Uint32(0xFFFF0000))
                w4 = u32_as_f32(ww[2] << Uint32(16))
                w5 = u32_as_f32(ww[2] & Uint32(0xFFFF0000))
                w6 = u32_as_f32(ww[3] << Uint32(16))
                w7 = u32_as_f32(ww[3] & Uint32(0xFFFF0000))
            else:
                w0, w1, w2, w3 = ld_global_v4_f32(kw_base + elem_off * Int64(4))
                w4, w5, w6, w7 = ld_global_v4_f32(
                    kw_base + elem_off * Int64(4) + Int64(16)
                )

        if const_expr(self.incoming_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        x_byte_off = (
            elem_off * Int64(2)
            if is_q
            else (Int64(self.q_features * 2) + elem_off * Int64(2))
        )
        xw = ld_global_v4_u32(row_x_base + x_byte_off)
        x0 = u32_as_f32(xw[0] << Uint32(16))
        x1 = u32_as_f32(xw[0] & Uint32(0xFFFF0000))
        x2 = u32_as_f32(xw[1] << Uint32(16))
        x3 = u32_as_f32(xw[1] & Uint32(0xFFFF0000))
        x4 = u32_as_f32(xw[2] << Uint32(16))
        x5 = u32_as_f32(xw[2] & Uint32(0xFFFF0000))
        x6 = u32_as_f32(xw[3] << Uint32(16))
        x7 = u32_as_f32(xw[3] & Uint32(0xFFFF0000))

        local_sq = (
            x0 * x0
            + x1 * x1
            + x2 * x2
            + x3 * x3
            + x4 * x4
            + x5 * x5
            + x6 * x6
            + x7 * x7
        )
        w_sq = warp_reduce(local_sq, _add_f32)
        if lane == Int32(0):
            red_smem[warp] = w_sq
        cute.arch.sync_threads()

        if is_q:
            q_tot = Float32(0.0)
            for w_idx in cutlass.range_constexpr(self.q_warps):
                q_tot = q_tot + Float32(red_smem[Int32(w_idx)])
            inv_rms = cute.math.rsqrt(
                div_rn_f32(q_tot, Float32(self.q_features)) + Float32(self.epsilon),
                fastmath=False,
            )
            p0 = _pack_bf16_pair_mla(x0 * inv_rms * w0, x1 * inv_rms * w1)
            p1 = _pack_bf16_pair_mla(x2 * inv_rms * w2, x3 * inv_rms * w3)
            p2 = _pack_bf16_pair_mla(x4 * inv_rms * w4, x5 * inv_rms * w5)
            p3 = _pack_bf16_pair_mla(x6 * inv_rms * w6, x7 * inv_rms * w7)
            if const_expr(self.write_qbf):
                qbf_base = Int64(qbf_ptr.toint())
                st_global_v4_u32(
                    qbf_base + row * Int64(self.q_features * 2) + elem_off * Int64(2),
                    p0,
                    p1,
                    p2,
                    p3,
                )
            q0, q1, packed_sf = self._quantize_8_bf16(p0, p1, p2, p3, lane)
            q8_base = Int64(q8_ptr.toint())
            st_global_v2_u32(
                q8_base + row * Int64(self.q_features) + elem_off,
                q0,
                q1,
            )
            if (lane & Int32(15)) == Int32(0):
                group0 = local_tid >> Int32(2)
                if const_expr(self.write_scale_rows):
                    rows_base = Int64(rows_ptr.toint())
                    st_global_u32(
                        rows_base + row * Int64(self.q_groups) + Int64(group0),
                        packed_sf,
                    )
                s_base = Int64(s_ptr.toint())
                row32 = Int32(row_i) & Int32(31)
                row4 = (Int32(row_i) >> Int32(5)) & Int32(3)
                tile_m = Int32(row_i) >> Int32(7)
                tile_k = local_tid >> Int32(4)
                s_off = (
                    Int64(tile_m) * Int64(self.q_k_tiles * 512)
                    + Int64(tile_k) * Int64(512)
                    + Int64(row32 * 16 + row4 * 4)
                )
                st_global_u32(s_base + s_off, packed_sf)
        else:
            kv_tot = Float32(0.0)
            for w_idx in cutlass.range_constexpr(self.kv_warps):
                kv_tot = kv_tot + Float32(red_smem[Int32(self.q_warps + w_idx)])
            inv_rms = cute.math.rsqrt(
                div_rn_f32(kv_tot, Float32(self.kv_features)) + Float32(self.epsilon),
                fastmath=False,
            )
            kp0 = _pack_bf16_pair_mla(x0 * inv_rms * w0, x1 * inv_rms * w1)
            kp1 = _pack_bf16_pair_mla(x2 * inv_rms * w2, x3 * inv_rms * w3)
            kp2 = _pack_bf16_pair_mla(x4 * inv_rms * w4, x5 * inv_rms * w5)
            kp3 = _pack_bf16_pair_mla(x6 * inv_rms * w6, x7 * inv_rms * w7)

            if const_expr(self.kv_rope_dim > 0):
                nope_dim = self.kv_features - self.kv_rope_dim
                kcol0 = local_tid * Int32(8)
                if kcol0 >= Int32(nope_dim):
                    rp0 = (kcol0 - Int32(nope_dim)) >> Int32(1)
                    cos_base = Int64(cos_ptr.toint())
                    sin_base = Int64(sin_ptr.toint())
                    c0, c1, c2, c3 = ld_global_v4_f32(
                        cos_base + (row * cos_stride + Int64(rp0)) * Int64(4)
                    )
                    s0, s1, s2, s3 = ld_global_v4_f32(
                        sin_base + (row * sin_stride + Int64(rp0)) * Int64(4)
                    )
                    a0 = u32_as_f32(kp0 << Uint32(16))
                    b0 = u32_as_f32(kp0 & Uint32(0xFFFF0000))
                    a1 = u32_as_f32(kp1 << Uint32(16))
                    b1 = u32_as_f32(kp1 & Uint32(0xFFFF0000))
                    a2 = u32_as_f32(kp2 << Uint32(16))
                    b2 = u32_as_f32(kp2 & Uint32(0xFFFF0000))
                    a3 = u32_as_f32(kp3 << Uint32(16))
                    b3 = u32_as_f32(kp3 & Uint32(0xFFFF0000))
                    kp0 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a0, c0), _mul_rn_f32(b0, s0)),
                        _add_rn_f32(_mul_rn_f32(a0, s0), _mul_rn_f32(b0, c0)),
                    )
                    kp1 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a1, c1), _mul_rn_f32(b1, s1)),
                        _add_rn_f32(_mul_rn_f32(a1, s1), _mul_rn_f32(b1, c1)),
                    )
                    kp2 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a2, c2), _mul_rn_f32(b2, s2)),
                        _add_rn_f32(_mul_rn_f32(a2, s2), _mul_rn_f32(b2, c2)),
                    )
                    kp3 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a3, c3), _mul_rn_f32(b3, s3)),
                        _add_rn_f32(_mul_rn_f32(a3, s3), _mul_rn_f32(b3, c3)),
                    )
            elif const_expr(self.fuse_kv_rope):
                nope_dim = self.kv_features - 64
                kcol0 = local_tid * Int32(8)
                if kcol0 >= Int32(nope_dim):
                    rp0 = (kcol0 - Int32(nope_dim)) >> Int32(1)
                    ang_row_base = Int64(angles_ptr.toint()) + row * Int64(64 * 4)
                    if const_expr(self.split_angles):
                        c0, c1, c2, c3 = ld_global_v4_f32(
                            ang_row_base + Int64(rp0) * Int64(4)
                        )
                        s0, s1, s2, s3 = ld_global_v4_f32(
                            ang_row_base + Int64(32 + rp0) * Int64(4)
                        )
                    else:
                        c0, s0, c1, s1 = ld_global_v4_f32(
                            ang_row_base + Int64(rp0 * 2) * Int64(4)
                        )
                        c2, s2, c3, s3 = ld_global_v4_f32(
                            ang_row_base + Int64(rp0 * 2 + 4) * Int64(4)
                        )
                    a0 = u32_as_f32(kp0 << Uint32(16))
                    b0 = u32_as_f32(kp0 & Uint32(0xFFFF0000))
                    a1 = u32_as_f32(kp1 << Uint32(16))
                    b1 = u32_as_f32(kp1 & Uint32(0xFFFF0000))
                    a2 = u32_as_f32(kp2 << Uint32(16))
                    b2 = u32_as_f32(kp2 & Uint32(0xFFFF0000))
                    a3 = u32_as_f32(kp3 << Uint32(16))
                    b3 = u32_as_f32(kp3 & Uint32(0xFFFF0000))
                    kp0 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a0, c0), _mul_rn_f32(b0, s0)),
                        _add_rn_f32(_mul_rn_f32(a0, s0), _mul_rn_f32(b0, c0)),
                    )
                    kp1 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a1, c1), _mul_rn_f32(b1, s1)),
                        _add_rn_f32(_mul_rn_f32(a1, s1), _mul_rn_f32(b1, c1)),
                    )
                    kp2 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a2, c2), _mul_rn_f32(b2, s2)),
                        _add_rn_f32(_mul_rn_f32(a2, s2), _mul_rn_f32(b2, c2)),
                    )
                    kp3 = _pack_bf16_pair_mla(
                        _sub_rn_f32(_mul_rn_f32(a3, c3), _mul_rn_f32(b3, s3)),
                        _add_rn_f32(_mul_rn_f32(a3, s3), _mul_rn_f32(b3, c3)),
                    )

            if const_expr(self.write_kv_bf16):
                kv_base = Int64(kv_ptr.toint())
                st_global_v4_u32(
                    kv_base + row * Int64(self.kv_features * 2) + elem_off * Int64(2),
                    kp0,
                    kp1,
                    kp2,
                    kp3,
                )
            if const_expr(self.quantize_swa_kv):
                kq0, kq1, kv_packed_sf = self._quantize_8_bf16(kp0, kp1, kp2, kp3, lane)
                swa_row_base = Int64(kv_swa_ptr.toint()) + row * Int64(528)
                st_global_v2_u32(swa_row_base + elem_off, kq0, kq1)
                if (lane & Int32(15)) == Int32(0):
                    kv_g0 = local_tid >> Int32(2)
                    st_global_u32(
                        swa_row_base + Int64(512) + Int64(kv_g0), kv_packed_sf
                    )


def _fused_mla_norm_spec_key(
    *,
    q_features: int,
    kv_features: int,
    epsilon: float,
    min_amax: float,
    qw_is_bf16: bool,
    kw_is_bf16: bool,
    incoming_pdl: bool,
    release_dependents: bool,
    fuse_kv_rope: bool,
    split_angles: bool,
    write_qbf: bool,
    write_scale_rows: bool,
    kv_rope_dim: int,
    quantize_swa_kv: bool,
    write_kv_bf16: bool,
) -> tuple[object, ...]:
    """Device-independent compile key for ``FusedMlaNormMxfp8Kernel``."""
    return (
        int(q_features),
        int(kv_features),
        float(epsilon),
        float(min_amax),
        bool(qw_is_bf16),
        bool(kw_is_bf16),
        bool(incoming_pdl),
        bool(release_dependents),
        bool(fuse_kv_rope),
        bool(split_angles),
        bool(write_qbf),
        bool(write_scale_rows),
        int(kv_rope_dim),
        bool(quantize_swa_kv),
        bool(write_kv_bf16),
    )


def _fused_mla_norm_compile_spec(spec_key: tuple[object, ...]) -> KernelCompileSpec:
    return KernelCompileSpec.from_key(
        "quantization.mla_norm_mxfp8.fused_grid",
        3,
        spec_key,
        labels=(
            "q_features",
            "kv_features",
            "epsilon",
            "min_amax",
            "qw_is_bf16",
            "kw_is_bf16",
            "incoming_pdl",
            "release_dependents",
            "fuse_kv_rope",
            "split_angles",
            "write_qbf",
            "write_scale_rows",
            "kv_rope_dim",
            "quantize_swa_kv",
            "write_kv_bf16",
        ),
    )


def compile_fused_mla_norm_mxfp8(
    *,
    q_features: int,
    kv_features: int,
    epsilon: float,
    min_amax: float,
    qw_is_bf16: bool,
    kw_is_bf16: bool,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
    fuse_kv_rope: bool = False,
    split_angles: bool = False,
    write_qbf: bool = True,
    write_scale_rows: bool = True,
    kv_rope_dim: int = 0,
    quantize_swa_kv: bool = False,
    write_kv_bf16: bool = True,
    rows: int = 1,
) -> object:
    """Compile ``FusedMlaNormMxfp8Kernel`` from metadata only (offline-worker safe)."""
    from b12x._lib.sm80_pipeline import target_is_pre_hopper

    pre_hopper = target_is_pre_hopper()
    incoming_pdl = bool(incoming_pdl) and not pre_hopper
    release_dependents = bool(release_dependents) and not pre_hopper
    spec_key = _fused_mla_norm_spec_key(
        q_features=q_features,
        kv_features=kv_features,
        epsilon=epsilon,
        min_amax=min_amax,
        qw_is_bf16=qw_is_bf16,
        kw_is_bf16=kw_is_bf16,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
        fuse_kv_rope=fuse_kv_rope,
        split_angles=split_angles,
        write_qbf=write_qbf,
        write_scale_rows=write_scale_rows,
        kv_rope_dim=kv_rope_dim,
        quantize_swa_kv=quantize_swa_kv,
        write_kv_bf16=write_kv_bf16,
    )
    kernel = FusedMlaNormMxfp8Kernel(
        q_features=q_features,
        kv_features=kv_features,
        epsilon=epsilon,
        min_amax=min_amax,
        qw_is_bf16=qw_is_bf16,
        kw_is_bf16=kw_is_bf16,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
        fuse_kv_rope=fuse_kv_rope,
        split_angles=split_angles,
        write_qbf=write_qbf,
        write_scale_rows=write_scale_rows,
        kv_rope_dim=kv_rope_dim,
        quantize_swa_kv=quantize_swa_kv,
        write_kv_bf16=write_kv_bf16,
    )
    qw_dt = BFloat16 if qw_is_bf16 else Float32
    kw_dt = BFloat16 if kw_is_bf16 else Float32
    dummy_args = (
        make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(qw_dt, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(kw_dt, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16),
        Int64(0),
        Int64(0),
        Int32(rows),
        current_cuda_stream(),
    )
    spec = _fused_mla_norm_compile_spec(spec_key)
    return compile_cute(kernel, *dummy_args, compile_spec=spec)


def _fused_mla_norm_runtime_args(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor | None,
    kv: torch.Tensor | None,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor | None,
    scale_mma_base: torch.Tensor,
    *,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_rope_dim: int = 0,
    kv_swa_out: torch.Tensor | None = None,
) -> tuple[object, ...]:
    def _p(t: torch.Tensor | None, dtype, fallback: torch.Tensor, align: int = 16):
        src = fallback if t is None else t
        return make_ptr(
            dtype, src.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    qw_dt = BFloat16 if qw.dtype == torch.bfloat16 else Float32
    kw_dt = BFloat16 if kw.dtype == torch.bfloat16 else Float32
    cos_stride = int(cos.stride(0)) if (kv_rope_dim > 0 and cos is not None) else 0
    sin_stride = int(sin.stride(0)) if (kv_rope_dim > 0 and sin is not None) else 0
    return (
        _p(projected, BFloat16, projected, 16),
        _p(qw, qw_dt, qw, 16),
        _p(kw, kw_dt, kw, 16),
        _p(query, BFloat16, projected, 16),
        _p(kv, BFloat16, projected, 16),
        _p(values_base, Uint8, values_base, 16),
        _p(scale_rows_base, Uint8, scale_mma_base, 4),
        _p(scale_mma_base, Uint8, scale_mma_base, 16),
        _p(angles, Float32, projected, 16),
        _p(cos, Float32, projected, 16),
        _p(sin, Float32, projected, 16),
        _p(kv_swa_out, Uint8, scale_mma_base, 16),
        Int64(cos_stride),
        Int64(sin_stride),
        Int32(int(projected.shape[0])),
        current_cuda_stream(),
    )


def launch_fused_mla_norm_mxfp8(
    compiled: object,
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor | None,
    kv: torch.Tensor | None,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor | None,
    scale_mma_base: torch.Tensor,
    *,
    angles: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_rope_dim: int = 0,
    kv_swa_out: torch.Tensor | None = None,
) -> None:
    """Launch a pre-compiled ``FusedMlaNormMxfp8Kernel`` on live tensors."""
    rows = int(projected.shape[0])
    if rows == 0:
        return
    with torch.cuda.device(projected.device):
        args = _fused_mla_norm_runtime_args(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            angles=angles,
            cos=cos,
            sin=sin,
            kv_rope_dim=kv_rope_dim,
            kv_swa_out=kv_swa_out,
        )
        run_compiled(compiled, args)


def mla_norm_mxfp8_fused_grid(
    projected: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    query: torch.Tensor | None,
    kv: torch.Tensor | None,
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor | None,
    scale_mma_base: torch.Tensor,
    *,
    q_features: int,
    kv_features: int,
    epsilon: float,
    min_amax: float,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
    angles: torch.Tensor | None = None,
    fuse_kv_rope: bool = False,
    split_angles: bool = False,
    write_qbf: bool = True,
    write_scale_rows: bool = True,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_rope_dim: int = 0,
    kv_swa_out: torch.Tensor | None = None,
    quantize_swa_kv: bool = False,
    write_kv_bf16: bool = True,
) -> None:
    """Launch ``FusedMlaNormMxfp8Kernel`` (1 CTA/token, grid=(M, 1, 1), blk=224/256)."""
    rows = int(projected.shape[0])
    if rows == 0:
        return
    device_index = projected.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    qw_is_bf16 = qw.dtype == torch.bfloat16
    kw_is_bf16 = kw.dtype == torch.bfloat16
    has_pdl_hw = torch.cuda.get_device_capability(device_index)[0] >= 9
    incoming_pdl = bool(incoming_pdl) and has_pdl_hw
    release_dependents = bool(release_dependents) and has_pdl_hw
    spec_key = _fused_mla_norm_spec_key(
        q_features=q_features,
        kv_features=kv_features,
        epsilon=epsilon,
        min_amax=min_amax,
        qw_is_bf16=qw_is_bf16,
        kw_is_bf16=kw_is_bf16,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
        fuse_kv_rope=fuse_kv_rope,
        split_angles=split_angles,
        write_qbf=write_qbf,
        write_scale_rows=write_scale_rows,
        kv_rope_dim=kv_rope_dim,
        quantize_swa_kv=quantize_swa_kv,
        write_kv_bf16=write_kv_bf16,
    )
    cache_key = (int(device_index), *spec_key)
    with torch.cuda.device(device_index):
        args = _fused_mla_norm_runtime_args(
            projected,
            qw,
            kw,
            query,
            kv,
            values_base,
            scale_rows_base,
            scale_mma_base,
            angles=angles,
            cos=cos,
            sin=sin,
            kv_rope_dim=kv_rope_dim,
            kv_swa_out=kv_swa_out,
        )
        with _FUSED_MLA_NORM_LOCK:
            compiled = _FUSED_MLA_NORM_CACHE.get(cache_key)
        if compiled is None:
            kernel = FusedMlaNormMxfp8Kernel(
                q_features=q_features,
                kv_features=kv_features,
                epsilon=epsilon,
                min_amax=min_amax,
                qw_is_bf16=qw_is_bf16,
                kw_is_bf16=kw_is_bf16,
                incoming_pdl=incoming_pdl,
                release_dependents=release_dependents,
                fuse_kv_rope=fuse_kv_rope,
                split_angles=split_angles,
                write_qbf=write_qbf,
                write_scale_rows=write_scale_rows,
                kv_rope_dim=kv_rope_dim,
                quantize_swa_kv=quantize_swa_kv,
                write_kv_bf16=write_kv_bf16,
            )
            spec = _fused_mla_norm_compile_spec(spec_key)
            compiled = compile_cute(kernel, *args, compile_spec=spec)
            with _FUSED_MLA_NORM_LOCK:
                _FUSED_MLA_NORM_CACHE[cache_key] = compiled
        run_compiled(compiled, args)
