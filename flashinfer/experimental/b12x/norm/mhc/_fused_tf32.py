"""Row-tile mHC projection with full-range BF16 operands.

The row-tile, split-K scheduling follows DeepSeek TileKernels' mHC projection;
SM120 uses compensated mma.sync TF32 with the lagged four-stream contract.
"""

from functools import cache
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x._lib.compiler import DimKey, KernelCompileSpec, run_compiled, tensor_key
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_v4_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.atomics import st_shared_u32
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32, tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits, pack_f32x2_to_bfloat2
from b12x._lib.utils.device import current_cuda_stream
from ._kernels import (
    _bf16x2_to_f32x2,
    _compile_mhc_entry,
    _contract_four,
    _ld_global_evict_first_v4_u32,
    _mhc_pdl_enabled,
    _mhc_sm89_w10c_enabled,
    _st_global_cs_v4_u32,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
    _warp_column4_allreduce_sum,
)


@dsl_user_op
def _shfl_xor_f32_mhc(value: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 31, -1;",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_f32_mhc(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_f32_mhc(
    smem_addr: Int32, value: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32x2_to_bf16x2_split(
    v0: Float32, v1: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Split two FP32 weights into compensated (hi_bf16x2, lo_bf16x2) pairs."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Float32(v0).ir_value(loc=loc, ip=ip), Float32(v1).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .u32 hi_lo_u, hi_hi_u;
            .reg .f32 hi0, hi1, res0, res1;
            cvt.rn.bf16x2.f32 $0, $3, $2;
            shl.b32 hi_lo_u, $0, 16;
            and.b32 hi_hi_u, $0, 0xffff0000;
            mov.b32 hi0, hi_lo_u;
            mov.b32 hi1, hi_hi_u;
            sub.f32 res0, $2, hi0;
            sub.f32 res1, $3, hi1;
            cvt.rn.bf16x2.f32 $1, res1, res0;
        }
        """,
        "=r,=r,f,f",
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


def _mhc_sm89_w12b_enabled(explicit: bool | None = None) -> bool:
    """Resolve SM89 Wave 12B BF16-TC fused prefill mHC (default ON on SM89)."""
    if not _mhc_sm89_w10c_enabled():
        return False
    if explicit is not None:
        return bool(explicit)
    return os.getenv("B12X_MHC_SM89_W12B", "1") != "0"


@cute.jit
def _sm89_fused_active_splits(tokens: Int32, tile_m: int, hidden: int) -> Int32:
    """Adaptive coarse K-split count dividing hidden // 32 (128, 160, or 224).

    All supported hidden sizes (4096, 5120, 7168) have (hidden // 32) % 32 == 0,
    so splits in {4, 8, 16, 32, hidden // 32} divide evenly and keep >= 128 CTAs
    on 114-SM AD102 while shrinking partials up to 40x at M >= 1024.
    """
    grid_m = (tokens + Int32(tile_m - 1)) // Int32(tile_m)
    max_splits = Int32(hidden // 32)
    splits = max_splits
    if grid_m >= Int32(32):
        splits = Int32(4)
    elif grid_m >= Int32(16):
        splits = Int32(8)
    elif grid_m >= Int32(8):
        splits = Int32(16)
    elif grid_m >= Int32(4):
        splits = Int32(32)
    return splits


@cute.jit
def _sm89_w12b_active_splits(tokens: Int32, tile_m: int, hidden: int) -> Int32:
    """Adaptive H_CHUNK=64 split count keeping 224..320 CTAs (1 resident wave on 114-SM AD102).

    Divides hidden // 64 (64, 80, or 112) evenly for all supported hidden sizes
    (4096, 5120, 7168) using divisors {2, 4, 8, 16, hidden//128, hidden//64}.
    """
    grid_m = (tokens + Int32(tile_m - 1)) // Int32(tile_m)
    max_splits = Int32(hidden // 64)
    splits = max_splits
    if grid_m >= Int32(96):
        splits = Int32(2)
    elif grid_m >= Int32(48):
        splits = Int32(4)
    elif grid_m >= Int32(24):
        splits = Int32(8)
    elif grid_m >= Int32(12):
        splits = Int32(16)
    elif grid_m >= Int32(6):
        splits = Int32(hidden // 128)
    return splits


@dsl_user_op
def _pack_bf16_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _FusedPartial:
    def __init__(self, hidden, pre_only, tile_m, fuse_norm):
        self.hidden = hidden
        self.pre_only = pre_only
        self.tile_m = tile_m
        self.fuse_norm = fuse_norm
        self.splits = hidden // 32
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x, residual, post, comb, fn, incoming, out, y, partials, tokens
        ).launch(
            grid=((tokens + self.tile_m - 1) // self.tile_m, self.splits, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def load(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        a: cute.Tensor,
        b: cute.Tensor,
        stats: cute.Tensor,
        tile: Int32,
        split: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        hbase = split * 32
        bbase = shared_ptr_to_u32(b.iterator)
        incoming_values = cute.make_rmem_tensor(
            cute.make_layout((self.tile_m // 8, 4), stride=(4, 1)), Float32
        )
        incoming_values.fill(0.0)
        for mi in cutlass.range_constexpr(self.tile_m // 8):
            row = tile * self.tile_m + warp + mi * 8
            if row < tokens:
                for stream in cutlass.range_constexpr(4):
                    incoming_values[mi, stream] = Float32(incoming[row, stream])
        for i in cutlass.range_constexpr(3):
            linear = i * 1024 + tid * 4
            n, k = linear // 128, linear % 128
            src = (
                Int64(n) * Int64(4 * self.hidden)
                + Int64(k // 32) * Int64(self.hidden)
                + Int64(hbase + k % 32)
            )
            dst = bbase + (n * 132 + k) * 4
            address = get_ptr_as_int64(fn, src)
            if address & Int64(15) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + part * 4, address + Int64(part * 4)
                    )
        for mi in cutlass.range_constexpr(self.tile_m // 8):
            localrow = warp + mi * 8
            row = tile * self.tile_m + localrow
            for half in cutlass.range_constexpr(1):
                h = hbase + half * 32 + lane
                r0, r1, r2, r3 = Float32(0), Float32(0), Float32(0), Float32(0)
                if row < tokens:
                    r0 = Float32(residual[row, 0, h])
                    r1 = Float32(residual[row, 1, h])
                    r2 = Float32(residual[row, 2, h])
                    r3 = Float32(residual[row, 3, h])
                    if const_expr(not self.pre_only):
                        cv, pv = Float32(0), Float32(0)
                        if lane < 16:
                            cv = Float32(comb[row, lane // 4, lane % 4])
                        if lane < 4:
                            pv = Float32(post[row, lane])
                        xv = Float32(x[row, h])
                        b0 = (
                            Float32(cute.arch.shuffle_sync(pv, Int32(0))) * xv
                            + Float32(cute.arch.shuffle_sync(cv, Int32(0))) * r0
                            + Float32(cute.arch.shuffle_sync(cv, Int32(4))) * r1
                            + Float32(cute.arch.shuffle_sync(cv, Int32(8))) * r2
                            + Float32(cute.arch.shuffle_sync(cv, Int32(12))) * r3
                        ).to(cutlass.BFloat16)
                        b1 = (
                            Float32(cute.arch.shuffle_sync(pv, Int32(1))) * xv
                            + Float32(cute.arch.shuffle_sync(cv, Int32(1))) * r0
                            + Float32(cute.arch.shuffle_sync(cv, Int32(5))) * r1
                            + Float32(cute.arch.shuffle_sync(cv, Int32(9))) * r2
                            + Float32(cute.arch.shuffle_sync(cv, Int32(13))) * r3
                        ).to(cutlass.BFloat16)
                        b2 = (
                            Float32(cute.arch.shuffle_sync(pv, Int32(2))) * xv
                            + Float32(cute.arch.shuffle_sync(cv, Int32(2))) * r0
                            + Float32(cute.arch.shuffle_sync(cv, Int32(6))) * r1
                            + Float32(cute.arch.shuffle_sync(cv, Int32(10))) * r2
                            + Float32(cute.arch.shuffle_sync(cv, Int32(14))) * r3
                        ).to(cutlass.BFloat16)
                        b3 = (
                            Float32(cute.arch.shuffle_sync(pv, Int32(3))) * xv
                            + Float32(cute.arch.shuffle_sync(cv, Int32(3))) * r0
                            + Float32(cute.arch.shuffle_sync(cv, Int32(7))) * r1
                            + Float32(cute.arch.shuffle_sync(cv, Int32(11))) * r2
                            + Float32(cute.arch.shuffle_sync(cv, Int32(15))) * r3
                        ).to(cutlass.BFloat16)
                        r0, r1, r2, r3 = (
                            Float32(b0),
                            Float32(b1),
                            Float32(b2),
                            Float32(b3),
                        )
                    out[row, 0, h] = r0.to(cutlass.BFloat16)
                    out[row, 1, h] = r1.to(cutlass.BFloat16)
                    out[row, 2, h] = r2.to(cutlass.BFloat16)
                    out[row, 3, h] = r3.to(cutlass.BFloat16)
                a[localrow, 0 + half * 32 + lane] = r0.to(cutlass.BFloat16)
                a[localrow, 32 + half * 32 + lane] = r1.to(cutlass.BFloat16)
                a[localrow, 64 + half * 32 + lane] = r2.to(cutlass.BFloat16)
                a[localrow, 96 + half * 32 + lane] = r3.to(cutlass.BFloat16)
                yv = Float32(0)
                if row < tokens:
                    yb = _contract_four(
                        incoming_values[mi, 0],
                        incoming_values[mi, 1],
                        incoming_values[mi, 2],
                        incoming_values[mi, 3],
                        r0,
                        r1,
                        r2,
                        r3,
                    ).to(cutlass.BFloat16)
                    y[row, h] = yb
                    yv = Float32(yb)
                stats[mi, 0] += _warp_allreduce_sum(
                    r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
                )
                if const_expr(self.fuse_norm):
                    stats[mi, 1] += _warp_allreduce_sum(yv * yv)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((self.tile_m, 128), stride=(132, 1)),
            16,
        )
        b = smem.allocate_tensor(
            Float32, cute.make_layout((24, 128), stride=(132, 1)), 16
        )
        stats = cute.make_rmem_tensor(
            cute.make_layout((self.tile_m // 8, 2), stride=(2, 1)), Float32
        )
        stats.fill(0.0)
        total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)
        group, sub = lane // 4, lane % 4
        row0, row1 = (warp // 3) * 16 + group, (warp // 3) * 16 + group + 8
        mix = (warp % 3) * 8 + group
        self.load(
            x,
            residual,
            post,
            comb,
            fn,
            incoming,
            out,
            y,
            a,
            b,
            stats,
            tile,
            split,
            tokens,
        )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if warp < self.tile_m // 16 * 3:
            for kk in cutlass.range_constexpr(16):
                k0, k1 = kk * 8 + sub, kk * 8 + sub + 4
                a0, a1 = (
                    f32_to_raw_bits(Float32(a[row0, k0])),
                    f32_to_raw_bits(Float32(a[row1, k0])),
                )
                a2, a3 = (
                    f32_to_raw_bits(Float32(a[row0, k1])),
                    f32_to_raw_bits(Float32(a[row1, k1])),
                )
                b0, b1 = (
                    Float32(b[mix, k0]),
                    Float32(b[mix, k1]),
                )
                h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                d0, d1, d2, d3 = tf32_mma_m16n8k8_f32(
                    hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, h0, h1
                )
                l0, l1, l2, l3 = tf32_mma_m16n8k8_f32(
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = l0, l1, l2, l3
                if const_expr(kk % 4 == 3):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0), Float32(0)
        cute.arch.sync_threads()
        if warp < self.tile_m // 16 * 3:
            n0 = (warp % 3) * 8 + sub * 2
            if tile * self.tile_m + row0 < tokens:
                partials[tile * self.tile_m + row0, split, n0 + 1] = total[0]
                partials[tile * self.tile_m + row0, split, n0 + 2] = total[1]
            if tile * self.tile_m + row1 < tokens:
                partials[tile * self.tile_m + row1, split, n0 + 1] = total[2]
                partials[tile * self.tile_m + row1, split, n0 + 2] = total[3]
        if lane == 0:
            for mi in cutlass.range_constexpr(self.tile_m // 8):
                row = tile * self.tile_m + warp + mi * 8
                if row < tokens:
                    partials[row, split, 0] = stats[mi, 0]
                    if const_expr(self.fuse_norm):
                        partials[row, split, 25] = stats[mi, 1]
        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _FusedFinalize:
    def __init__(self, hidden, rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm):
        self.hidden, self.rms_eps, self.hc_eps = hidden, rms_eps, hc_eps
        self.norm_eps, self.sinkhorn_iters = norm_eps, sinkhorn_iters
        self.fuse_norm = fuse_norm
        self.splits = hidden // 32
        # Parallelize the K-split reduction across warps (hidden % 512 == 0 => splits % 16 == 0).
        self.num_warps = 16 if (self.splits % 16 == 0) else 8
        self.splits_per_warp = self.splits // self.num_warps
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(partials, scale, bias, norm, y, pre, post, comb).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )

        # Phase 1: all warps cooperatively reduce splits in parallel (10 splits/warp for H=5120).
        cols = 26 if const_expr(self.fuse_norm) else 25
        if lane < cols:
            acc = Float32(0)
            split_base = warp * self.splits_per_warp
            for s in cutlass.range_constexpr(self.splits_per_warp):
                acc += Float32(partials[row, split_base + s, lane])
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        # Phase 2: warp 0 finishes Sinkhorn + pre/post/comb while warps 1..15 normalize y (128-bit v4).
        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + 1))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + 5))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + 9))
            if lane < 4:
                pre[row, lane] = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[row, lane] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            if lane < 16:
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < 16:
                comb[row, lane // 4, lane % 4] = cvalue
        elif const_expr(self.fuse_norm):
            sq = warp_partials[lane, 25] if lane < self.num_warps else Float32(0)
            square = _warp_allreduce_sum(sq)
            inv = cute.math.rsqrt(
                square / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - 32
            nthreads = (self.num_warps - 1) * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            for chunk in cutlass.range_constexpr(pack_iters):
                pack = chunk * nthreads + ntid
                if pack < total_packs:
                    byte_off = Int64(pack) * Int64(16)
                    yaddr = y_row_base + byte_off
                    yw = ld_global_v4_u32(yaddr)
                    outw = cute.make_rmem_tensor((4,), Uint32)
                    if norm_aligned:
                        if const_expr(norm.element_type == cutlass.BFloat16):
                            ww = ld_global_v4_u32(norm_base + byte_off)
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                w0 = u32_as_f32(ww[wd] << Uint32(16))
                                w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * w0,
                                    v1 * inv * w1,
                                )
                        else:
                            wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                            whi = ld_global_v4_u32(
                                norm_base + Int64(pack) * Int64(32) + Int64(16)
                            )
                            ws = (
                                u32_as_f32(wlo[0]),
                                u32_as_f32(wlo[1]),
                                u32_as_f32(wlo[2]),
                                u32_as_f32(wlo[3]),
                                u32_as_f32(whi[0]),
                                u32_as_f32(whi[1]),
                                u32_as_f32(whi[2]),
                                u32_as_f32(whi[3]),
                            )
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * ws[wd * 2],
                                    v1 * inv * ws[wd * 2 + 1],
                                )
                    else:
                        col_base = pack * 8
                        for wd in cutlass.range_constexpr(4):
                            v0 = u32_as_f32(yw[wd] << Uint32(16))
                            v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                            w0 = Float32(norm[col_base + wd * 2])
                            w1 = Float32(norm[col_base + wd * 2 + 1])
                            outw[wd] = _pack_bf16_pair(
                                v0 * inv * w0,
                                v1 * inv * w1,
                            )
                    st_global_v4_u32(yaddr, outw[0], outw[1], outw[2], outw[3])
        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dsl_user_op
def _st_shared_u32_mhc(smem_addr: Uint32, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _Sm89FusedPartial:
    """SM89 adaptive coarse-split vectorized pipelined fused mHC partial kernel.

    Single-pass 10x M*H DRAM floor (eliminates both 4x M*H re-reads of out):
    - 16B v4 L2::evict_first reads of x and residual, 16B v4 streaming (cs)
      writes of out (keeps y and fn L2-hot), 16B v4 WB writes of y.
    - 2-inst BF16 unpack (4x less ALU than bfloat2_to_float2_scaled).
    - 2-stage XOR-swizzled cp.async double-buffering of fn (32.5 KiB SMEM ->
      3 CTAs/SM on AD102 100 KiB) overlapped with 100%-active-warp compensated
      2x TF32 MMA (hi + lo).
    - Adaptive active_splits in {4, 8, 16, 32, hidden//32} computed from live
      tokens (100% CUDA-graph & multi-live safe; shrinks partials 10x-40x).
    """

    def __init__(self, hidden: int, pre_only: bool, tile_m: int, fuse_norm: bool):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.tile_m = int(tile_m)
        self.fuse_norm = bool(fuse_norm)
        self.total_h_chunks = self.hidden // 32
        self.num_m_warps = self.tile_m // 16
        self.num_warps = self.num_m_warps * 3
        self.num_threads = self.num_warps * 32
        self.io_threads = self.tile_m * 4
        self.fn_chunks_per_thread = (24 * 32) // self.num_threads
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        active_splits = _sm89_fused_active_splits(tokens, self.tile_m, self.hidden)
        grid_m = (tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(
            x,
            residual,
            post,
            comb,
            fn,
            incoming,
            out,
            y,
            partials,
            tokens,
            active_splits,
        ).launch(
            grid=(grid_m, active_splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _load_fn_stage(
        self,
        fn: cute.Tensor,
        sB_base: Uint32,
        stage: Int32,
        hbase: Int32,
        tid: Int32,
    ):
        stage_base = sB_base + (stage * Int32(12288)).to(Uint32)
        for i in cutlass.range_constexpr(self.fn_chunks_per_thread):
            chunk_idx = Int32(i * self.num_threads) + tid
            mix = chunk_idx >> Int32(5)
            k_chunk = chunk_idx & Int32(31)
            src = (
                Int64(mix) * Int64(4 * self.hidden)
                + Int64(k_chunk >> Int32(3)) * Int64(self.hidden)
                + Int64(hbase + ((k_chunk & Int32(7)) << Int32(2)))
            )
            swz_chunk = k_chunk ^ (mix & Int32(7))
            dst = stage_base + (
                mix * Int32(512) + (swz_chunk << Int32(4))
            ).to(Uint32)
            address = get_ptr_as_int64(fn, src)
            if (address & Int64(15)) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )

    @cute.jit
    def _io_chunk_aligned16(
        self,
        x_row_addr: Int64,
        res_row_addr: Int64,
        out_row_addr: Int64,
        y_row_addr: Int64,
        row_bytes: Int64,
        boff: Int64,
        sA_pack_base: Uint32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
        policy: cutlass.Uint64,
    ):
        rw0 = _ld_global_evict_first_v4_u32(res_row_addr + boff, policy)
        rw1 = _ld_global_evict_first_v4_u32(res_row_addr + row_bytes + boff, policy)
        rw2 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(2) * row_bytes + boff, policy
        )
        rw3 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(3) * row_bytes + boff, policy
        )
        o0_v = cute.make_rmem_tensor((4,), Uint32)
        o1_v = cute.make_rmem_tensor((4,), Uint32)
        o2_v = cute.make_rmem_tensor((4,), Uint32)
        o3_v = cute.make_rmem_tensor((4,), Uint32)
        y_v = cute.make_rmem_tensor((4,), Uint32)
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        if const_expr(self.pre_only):
            for wd in cutlass.range_constexpr(4):
                o0_pair = rw0[wd]
                o1_pair = rw1[wd]
                o2_pair = rw2[wd]
                o3_pair = rw3[wd]
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                _st_shared_u32_mhc(sA_pack_base + Uint32(wd * 4), o0_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(64 + wd * 4), o1_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(128 + wd * 4), o2_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(192 + wd * 4), o3_pair)
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        else:
            xw = _ld_global_evict_first_v4_u32(x_row_addr + boff, policy)
            for wd in cutlass.range_constexpr(4):
                x0, x1 = _bf16x2_to_f32x2(xw[wd])
                rin00, rin01 = _bf16x2_to_f32x2(rw0[wd])
                rin10, rin11 = _bf16x2_to_f32x2(rw1[wd])
                rin20, rin21 = _bf16x2_to_f32x2(rw2[wd])
                rin30, rin31 = _bf16x2_to_f32x2(rw3[wd])
                o0_pair = _pack_bf16_pair(
                    p0 * x0 + c00 * rin00 + c10 * rin10 + c20 * rin20 + c30 * rin30,
                    p0 * x1 + c00 * rin01 + c10 * rin11 + c20 * rin21 + c30 * rin31,
                )
                o1_pair = _pack_bf16_pair(
                    p1 * x0 + c01 * rin00 + c11 * rin10 + c21 * rin20 + c31 * rin30,
                    p1 * x1 + c01 * rin01 + c11 * rin11 + c21 * rin21 + c31 * rin31,
                )
                o2_pair = _pack_bf16_pair(
                    p2 * x0 + c02 * rin00 + c12 * rin10 + c22 * rin20 + c32 * rin30,
                    p2 * x1 + c02 * rin01 + c12 * rin11 + c22 * rin21 + c32 * rin31,
                )
                o3_pair = _pack_bf16_pair(
                    p3 * x0 + c03 * rin00 + c13 * rin10 + c23 * rin20 + c33 * rin30,
                    p3 * x1 + c03 * rin01 + c13 * rin11 + c23 * rin21 + c33 * rin31,
                )
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                _st_shared_u32_mhc(sA_pack_base + Uint32(wd * 4), o0_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(64 + wd * 4), o1_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(128 + wd * 4), o2_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(192 + wd * 4), o3_pair)
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        _st_global_cs_v4_u32(out_row_addr + boff, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        _st_global_cs_v4_u32(
            out_row_addr + row_bytes + boff, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(2) * row_bytes + boff,
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(3) * row_bytes + boff,
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        st_global_v4_u32(y_row_addr + boff, y_v[0], y_v[1], y_v[2], y_v[3])
        return sq_o, sq_y

    @cute.jit
    def _io_chunk_unaligned(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        a: cute.Tensor,
        row: Int32,
        localrow: Int32,
        h0: Int32,
        pack: Int32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
    ):
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        for idx in cutlass.range_constexpr(8):
            h = h0 + Int32(idx)
            r0 = Float32(residual[row, 0, h])
            r1 = Float32(residual[row, 1, h])
            r2 = Float32(residual[row, 2, h])
            r3 = Float32(residual[row, 3, h])
            if const_expr(not self.pre_only):
                xv = Float32(x[row, h])
                b0 = (p0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(
                    cutlass.BFloat16
                )
                b1 = (p1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(
                    cutlass.BFloat16
                )
                b2 = (p2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(
                    cutlass.BFloat16
                )
                b3 = (p3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(
                    cutlass.BFloat16
                )
                r0, r1, r2, r3 = Float32(b0), Float32(b1), Float32(b2), Float32(b3)
            out[row, 0, h] = r0.to(cutlass.BFloat16)
            out[row, 1, h] = r1.to(cutlass.BFloat16)
            out[row, 2, h] = r2.to(cutlass.BFloat16)
            out[row, 3, h] = r3.to(cutlass.BFloat16)
            col = pack * Int32(8) + Int32(idx)
            a[localrow, col] = r0.to(cutlass.BFloat16)
            a[localrow, Int32(32) + col] = r1.to(cutlass.BFloat16)
            a[localrow, Int32(64) + col] = r2.to(cutlass.BFloat16)
            a[localrow, Int32(96) + col] = r3.to(cutlass.BFloat16)
            sq_o += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
            yb = _contract_four(inc0, inc1, inc2, inc3, r0, r1, r2, r3).to(
                cutlass.BFloat16
            )
            y[row, h] = yb
            if const_expr(self.fuse_norm):
                yv = Float32(yb)
                sq_y += yv * yv
        return sq_o, sq_y

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        active_splits: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        chunks_per_split = Int32(self.total_h_chunks) // active_splits
        h_chunk_start = split * chunks_per_split

        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((self.tile_m, 128), stride=(132, 1)),
            16,
        )
        b_raw = smem.allocate_tensor(Float32, cute.make_layout((2 * 24 * 128,)), 16)
        sA_base = shared_ptr_to_u32(a.iterator)
        sB_base = shared_ptr_to_u32(b_raw.iterator)

        localrow = tid >> Int32(2)
        pack = tid & Int32(3)
        io_row = tile * Int32(self.tile_m) + localrow
        sA_pack_base = sA_base + (localrow * Int32(264) + pack * Int32(16)).to(Uint32)

        inc0 = Float32(0.0)
        inc1 = Float32(0.0)
        inc2 = Float32(0.0)
        inc3 = Float32(0.0)
        p0 = Float32(0.0)
        p1 = Float32(0.0)
        p2 = Float32(0.0)
        p3 = Float32(0.0)
        c00 = Float32(0.0)
        c10 = Float32(0.0)
        c20 = Float32(0.0)
        c30 = Float32(0.0)
        c01 = Float32(0.0)
        c11 = Float32(0.0)
        c21 = Float32(0.0)
        c31 = Float32(0.0)
        c02 = Float32(0.0)
        c12 = Float32(0.0)
        c22 = Float32(0.0)
        c32 = Float32(0.0)
        c03 = Float32(0.0)
        c13 = Float32(0.0)
        c23 = Float32(0.0)
        c33 = Float32(0.0)
        if tid < Int32(self.io_threads) and io_row < tokens:
            inc0 = Float32(incoming[io_row, 0])
            inc1 = Float32(incoming[io_row, 1])
            inc2 = Float32(incoming[io_row, 2])
            inc3 = Float32(incoming[io_row, 3])
            if const_expr(not self.pre_only):
                p0 = Float32(post[io_row, 0])
                p1 = Float32(post[io_row, 1])
                p2 = Float32(post[io_row, 2])
                p3 = Float32(post[io_row, 3])
                c00 = Float32(comb[io_row, 0, 0])
                c10 = Float32(comb[io_row, 1, 0])
                c20 = Float32(comb[io_row, 2, 0])
                c30 = Float32(comb[io_row, 3, 0])
                c01 = Float32(comb[io_row, 0, 1])
                c11 = Float32(comb[io_row, 1, 1])
                c21 = Float32(comb[io_row, 2, 1])
                c31 = Float32(comb[io_row, 3, 1])
                c02 = Float32(comb[io_row, 0, 2])
                c12 = Float32(comb[io_row, 1, 2])
                c22 = Float32(comb[io_row, 2, 2])
                c32 = Float32(comb[io_row, 3, 2])
                c03 = Float32(comb[io_row, 0, 3])
                c13 = Float32(comb[io_row, 1, 3])
                c23 = Float32(comb[io_row, 2, 3])
                c33 = Float32(comb[io_row, 3, 3])

        row_bytes = Int64(self.hidden * 2)
        x_row_addr = get_ptr_as_int64(x, Int64(io_row) * Int64(self.hidden))
        res_row_addr = get_ptr_as_int64(residual, Int64(io_row) * Int64(4 * self.hidden))
        out_row_addr = get_ptr_as_int64(out, Int64(io_row) * Int64(4 * self.hidden))
        y_row_addr = get_ptr_as_int64(y, Int64(io_row) * Int64(self.hidden))
        aligned16 = (
            (
                (
                    get_ptr_as_int64(x, Int64(0))
                    | get_ptr_as_int64(residual, Int64(0))
                    | get_ptr_as_int64(out, Int64(0))
                    | get_ptr_as_int64(y, Int64(0))
                )
                & Int64(15)
            )
            == Int64(0)
        )
        policy = create_l2_evict_first_policy()

        total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)
        row_sq_out = Float32(0.0)
        row_sq_y = Float32(0.0)

        group = lane >> Int32(2)
        sub = lane & Int32(3)
        row0 = (warp // Int32(3)) * Int32(16) + group
        row1 = row0 + Int32(8)
        mix = (warp % Int32(3)) * Int32(8) + group
        mix_swz = mix & Int32(7)

        # Prologue: prefetch chunk 0 of fn into stage 0 while threads prepare chunk 0 I/O.
        self._load_fn_stage(fn, sB_base, Int32(0), h_chunk_start * Int32(32), tid)
        cute.arch.cp_async_commit_group()

        for c_iter in range(chunks_per_split):
            cur_stage = c_iter & Int32(1)
            nxt_stage = cur_stage ^ Int32(1)
            hbase = (h_chunk_start + c_iter) * Int32(32)
            if tid < Int32(self.io_threads):
                sq_o = Float32(0.0)
                sq_y = Float32(0.0)
                if io_row < tokens:
                    if aligned16:
                        boff = Int64(hbase + pack * Int32(8)) * Int64(2)
                        sq_o, sq_y = self._io_chunk_aligned16(
                            x_row_addr,
                            res_row_addr,
                            out_row_addr,
                            y_row_addr,
                            row_bytes,
                            boff,
                            sA_pack_base,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                            policy,
                        )
                    else:
                        sq_o, sq_y = self._io_chunk_unaligned(
                            x,
                            residual,
                            out,
                            y,
                            a,
                            io_row,
                            localrow,
                            hbase + pack * Int32(8),
                            pack,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                        )
                    row_sq_out += sq_o
                    row_sq_y += sq_y
                else:
                    for wd in cutlass.range_constexpr(4):
                        _st_shared_u32_mhc(sA_pack_base + Uint32(wd * 4), Uint32(0))
                        _st_shared_u32_mhc(sA_pack_base + Uint32(64 + wd * 4), Uint32(0))
                        _st_shared_u32_mhc(sA_pack_base + Uint32(128 + wd * 4), Uint32(0))
                        _st_shared_u32_mhc(sA_pack_base + Uint32(192 + wd * 4), Uint32(0))

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if c_iter + Int32(1) < chunks_per_split:
                self._load_fn_stage(
                    fn,
                    sB_base,
                    nxt_stage,
                    (h_chunk_start + c_iter + Int32(1)) * Int32(32),
                    tid,
                )
                cute.arch.cp_async_commit_group()

            b_row_base = (
                sB_base.to(Int32) + cur_stage * Int32(12288) + mix * Int32(512)
            )
            sub_bytes = sub << Int32(2)
            for kk in cutlass.range_constexpr(16):
                k0 = Int32(kk * 8) + sub
                k1 = k0 + Int32(4)
                a0 = f32_to_raw_bits(Float32(a[row0, k0]))
                a1 = f32_to_raw_bits(Float32(a[row1, k0]))
                a2 = f32_to_raw_bits(Float32(a[row0, k1]))
                a3 = f32_to_raw_bits(Float32(a[row1, k1]))
                swz0 = Int32(kk * 2) ^ mix_swz
                swz1 = Int32(kk * 2 + 1) ^ mix_swz
                b0 = _ld_shared_f32_mhc(b_row_base + (swz0 << Int32(4)) + sub_bytes)
                b1 = _ld_shared_f32_mhc(b_row_base + (swz1 << Int32(4)) + sub_bytes)
                h0 = f32_to_tf32_bits(b0)
                h1 = f32_to_tf32_bits(b1)
                d0, d1, d2, d3 = tf32_mma_m16n8k8_f32(
                    hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, h0, h1
                )
                l0, l1, l2, l3 = tf32_mma_m16n8k8_f32(
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = l0, l1, l2, l3
                if const_expr(kk % 4 == 3):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0.0), Float32(0.0)
            cute.arch.sync_threads()

        n0 = (warp % Int32(3)) * Int32(8) + sub * Int32(2)
        if tile * Int32(self.tile_m) + row0 < tokens:
            partials[tile * Int32(self.tile_m) + row0, split, n0 + Int32(1)] = total[0]
            partials[tile * Int32(self.tile_m) + row0, split, n0 + Int32(2)] = total[1]
        if tile * Int32(self.tile_m) + row1 < tokens:
            partials[tile * Int32(self.tile_m) + row1, split, n0 + Int32(1)] = total[2]
            partials[tile * Int32(self.tile_m) + row1, split, n0 + Int32(2)] = total[3]

        if tid < Int32(self.io_threads):
            row_sq_out += _shfl_xor_f32_mhc(row_sq_out, 1)
            row_sq_out += _shfl_xor_f32_mhc(row_sq_out, 2)
            if const_expr(self.fuse_norm):
                row_sq_y += _shfl_xor_f32_mhc(row_sq_y, 1)
                row_sq_y += _shfl_xor_f32_mhc(row_sq_y, 2)
            if pack == Int32(0) and io_row < tokens:
                partials[io_row, split, 0] = row_sq_out
                if const_expr(self.fuse_norm):
                    partials[io_row, split, 25] = row_sq_y

        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _Sm89W12bFusedPartial:
    """Wave 12B SM89 BF16-TC full-cache-line fused mHC partial kernel.

    Fixes all four bottlenecks observed in Wave 11 (_Sm89FusedPartial):
    1. H_CHUNK = 64 BF16 (128 B = exact full cache line per row per stream),
       eliminating the 2x DRAM over-read caused by H_CHUNK=32 L2::128B+evict_first.
    2. 4 warps (128 threads) with 100% active threads in both I/O and MMA phases
       (2 M-warps x 2 K-warps for tile_m=32; 1 M-warp x 4 K-warps for tile_m=16).
    3. 2x compensated BF16 MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32,
       165 TF peak / 82.5 TF compensated = 2x over 2x TF32) fed by conflict-free
       XOR-swizzled ldmatrix.m8n8.x4.b16 (sA) + ld.shared.v2.u32 (sB).
    4. Compact 31 KiB SMEM (16 KiB sA + 12 KiB 2-stage per-stream sB + 3 KiB sCoeff)
       -> 3 CTAs/SM (342 resident CTAs on 114-SM AD102) with adaptive splits
       targeting 224..320 CTAs (1 single resident wave) across M=128..4096.
    """

    def __init__(self, hidden: int, pre_only: bool, tile_m: int, fuse_norm: bool):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.tile_m = int(tile_m)
        self.fuse_norm = bool(fuse_norm)
        self.total_h_chunks = self.hidden // 64
        self.num_warps = 4
        self.num_threads = 128
        self.rows_per_thread = self.tile_m // 16  # 2 for tile_m=32, 1 for tile_m=16
        self.k_iters_per_stream = 2 if self.tile_m == 32 else 1
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        active_splits = _sm89_w12b_active_splits(tokens, self.tile_m, self.hidden)
        grid_m = (tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(
            x,
            residual,
            post,
            comb,
            fn,
            incoming,
            out,
            y,
            partials,
            tokens,
            active_splits,
        ).launch(
            grid=(grid_m, active_splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _load_fn_stream(
        self,
        fn: cute.Tensor,
        sB_base: Int32,
        stage: Int32,
        hbase: Int32,
        s_idx: Int32,
        tid: Int32,
    ):
        # 24 mixes x 16 16B chunks = 384 chunks across 128 threads = 3 chunks/thread.
        stage_base = sB_base + stage * Int32(6144)
        stream_off = Int64(s_idx) * Int64(self.hidden)
        for i in cutlass.range_constexpr(3):
            chunk_idx = Int32(i * 128) + tid
            mix = chunk_idx >> Int32(4)
            k_chunk = chunk_idx & Int32(15)
            src = (
                Int64(mix) * Int64(4 * self.hidden)
                + stream_off
                + Int64(hbase + (k_chunk << Int32(2)))
            )
            swz_chunk = k_chunk ^ ((mix & Int32(3)) << Int32(1))
            dst = stage_base + mix * Int32(256) + (swz_chunk << Int32(4))
            address = get_ptr_as_int64(fn, src)
            if (address & Int64(15)) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Int32(part * 4), address + Int64(part * 4)
                    )

    @cute.jit
    def _io_row_aligned16(
        self,
        x_row_addr: Int64,
        res_row_addr: Int64,
        out_row_addr: Int64,
        y_row_addr: Int64,
        row_bytes: Int64,
        boff: Int64,
        sA_row_pack_addr: Int32,
        sA_stream_bytes: Int32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
        policy: cutlass.Uint64,
    ):
        rw0 = _ld_global_evict_first_v4_u32(res_row_addr + boff, policy)
        rw1 = _ld_global_evict_first_v4_u32(res_row_addr + row_bytes + boff, policy)
        rw2 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(2) * row_bytes + boff, policy
        )
        rw3 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(3) * row_bytes + boff, policy
        )
        o0_v = cute.make_rmem_tensor((4,), Uint32)
        o1_v = cute.make_rmem_tensor((4,), Uint32)
        o2_v = cute.make_rmem_tensor((4,), Uint32)
        o3_v = cute.make_rmem_tensor((4,), Uint32)
        y_v = cute.make_rmem_tensor((4,), Uint32)
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        if const_expr(self.pre_only):
            for wd in cutlass.range_constexpr(4):
                o0_pair = rw0[wd]
                o1_pair = rw1[wd]
                o2_pair = rw2[wd]
                o3_pair = rw3[wd]
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        else:
            xw = _ld_global_evict_first_v4_u32(x_row_addr + boff, policy)
            for wd in cutlass.range_constexpr(4):
                x0, x1 = _bf16x2_to_f32x2(xw[wd])
                rin00, rin01 = _bf16x2_to_f32x2(rw0[wd])
                rin10, rin11 = _bf16x2_to_f32x2(rw1[wd])
                rin20, rin21 = _bf16x2_to_f32x2(rw2[wd])
                rin30, rin31 = _bf16x2_to_f32x2(rw3[wd])
                o0_pair = _pack_bf16_pair(
                    p0 * x0 + c00 * rin00 + c10 * rin10 + c20 * rin20 + c30 * rin30,
                    p0 * x1 + c00 * rin01 + c10 * rin11 + c20 * rin21 + c30 * rin31,
                )
                o1_pair = _pack_bf16_pair(
                    p1 * x0 + c01 * rin00 + c11 * rin10 + c21 * rin20 + c31 * rin30,
                    p1 * x1 + c01 * rin01 + c11 * rin11 + c21 * rin21 + c31 * rin31,
                )
                o2_pair = _pack_bf16_pair(
                    p2 * x0 + c02 * rin00 + c12 * rin10 + c22 * rin20 + c32 * rin30,
                    p2 * x1 + c02 * rin01 + c12 * rin11 + c22 * rin21 + c32 * rin31,
                )
                o3_pair = _pack_bf16_pair(
                    p3 * x0 + c03 * rin00 + c13 * rin10 + c23 * rin20 + c33 * rin30,
                    p3 * x1 + c03 * rin01 + c13 * rin11 + c23 * rin21 + c33 * rin31,
                )
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        st_shared_v4_u32(sA_row_pack_addr, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(2),
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(3),
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        _st_global_cs_v4_u32(out_row_addr + boff, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        _st_global_cs_v4_u32(
            out_row_addr + row_bytes + boff, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(2) * row_bytes + boff,
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(3) * row_bytes + boff,
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        st_global_v4_u32(y_row_addr + boff, y_v[0], y_v[1], y_v[2], y_v[3])
        return sq_o, sq_y

    @cute.jit
    def _io_row_unaligned(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        row: Int32,
        h0: Int32,
        sA_row_pack_addr: Int32,
        sA_stream_bytes: Int32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
    ):
        o0_v = cute.make_rmem_tensor((4,), Uint32)
        o1_v = cute.make_rmem_tensor((4,), Uint32)
        o2_v = cute.make_rmem_tensor((4,), Uint32)
        o3_v = cute.make_rmem_tensor((4,), Uint32)
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        for wd in cutlass.range_constexpr(4):
            ha = h0 + Int32(wd * 2)
            hb = ha + Int32(1)
            r0a = Float32(residual[row, 0, ha])
            r1a = Float32(residual[row, 1, ha])
            r2a = Float32(residual[row, 2, ha])
            r3a = Float32(residual[row, 3, ha])
            r0b = Float32(residual[row, 0, hb])
            r1b = Float32(residual[row, 1, hb])
            r2b = Float32(residual[row, 2, hb])
            r3b = Float32(residual[row, 3, hb])
            if const_expr(not self.pre_only):
                xa = Float32(x[row, ha])
                xb = Float32(x[row, hb])
                o0_pair = _pack_bf16_pair(
                    p0 * xa + c00 * r0a + c10 * r1a + c20 * r2a + c30 * r3a,
                    p0 * xb + c00 * r0b + c10 * r1b + c20 * r2b + c30 * r3b,
                )
                o1_pair = _pack_bf16_pair(
                    p1 * xa + c01 * r0a + c11 * r1a + c21 * r2a + c31 * r3a,
                    p1 * xb + c01 * r0b + c11 * r1b + c21 * r2b + c31 * r3b,
                )
                o2_pair = _pack_bf16_pair(
                    p2 * xa + c02 * r0a + c12 * r1a + c22 * r2a + c32 * r3a,
                    p2 * xb + c02 * r0b + c12 * r1b + c22 * r2b + c32 * r3b,
                )
                o3_pair = _pack_bf16_pair(
                    p3 * xa + c03 * r0a + c13 * r1a + c23 * r2a + c33 * r3a,
                    p3 * xb + c03 * r0b + c13 * r1b + c23 * r2b + c33 * r3b,
                )
            else:
                o0_pair = _pack_bf16_pair(r0a, r0b)
                o1_pair = _pack_bf16_pair(r1a, r1b)
                o2_pair = _pack_bf16_pair(r2a, r2b)
                o3_pair = _pack_bf16_pair(r3a, r3b)
            o0_v[wd] = o0_pair
            o1_v[wd] = o1_pair
            o2_v[wd] = o2_pair
            o3_v[wd] = o3_pair
            r0a, r0b = _bf16x2_to_f32x2(o0_pair)
            r1a, r1b = _bf16x2_to_f32x2(o1_pair)
            r2a, r2b = _bf16x2_to_f32x2(o2_pair)
            r3a, r3b = _bf16x2_to_f32x2(o3_pair)
            out[row, 0, ha] = r0a.to(cutlass.BFloat16)
            out[row, 0, hb] = r0b.to(cutlass.BFloat16)
            out[row, 1, ha] = r1a.to(cutlass.BFloat16)
            out[row, 1, hb] = r1b.to(cutlass.BFloat16)
            out[row, 2, ha] = r2a.to(cutlass.BFloat16)
            out[row, 2, hb] = r2b.to(cutlass.BFloat16)
            out[row, 3, ha] = r3a.to(cutlass.BFloat16)
            out[row, 3, hb] = r3b.to(cutlass.BFloat16)
            sq_o += (
                r0a * r0a
                + r0b * r0b
                + r1a * r1a
                + r1b * r1b
                + r2a * r2a
                + r2b * r2b
                + r3a * r3a
                + r3b * r3b
            )
            ya = _contract_four(inc0, inc1, inc2, inc3, r0a, r1a, r2a, r3a).to(
                cutlass.BFloat16
            )
            yb = _contract_four(inc0, inc1, inc2, inc3, r0b, r1b, r2b, r3b).to(
                cutlass.BFloat16
            )
            y[row, ha] = ya
            y[row, hb] = yb
            if const_expr(self.fuse_norm):
                yaf = Float32(ya)
                ybf = Float32(yb)
                sq_y += yaf * yaf + ybf * ybf
        st_shared_v4_u32(sA_row_pack_addr, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(2),
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(3),
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        return sq_o, sq_y

    @cute.jit
    def _mma_stream(
        self,
        sA_base: Int32,
        sB_stage_base: Int32,
        s_idx: Int32,
        m_base: Int32,
        k_tile_start: Int32,
        lane: Int32,
        group: Int32,
        sub: Int32,
        hi: cute.Tensor,
        lo: cute.Tensor,
    ):
        sA_stream_off = s_idx * Int32(self.tile_m * 128)
        ldm_row = m_base + (lane & Int32(15))
        ldm_row_off = sA_stream_off + ldm_row * Int32(128)
        ldm_row_swz = ldm_row & Int32(7)
        ldm_lane_hi = lane >> Int32(4)
        b_mix_swz = (group & Int32(3)) << Int32(1)
        b_sub_chunk = sub >> Int32(1)
        b_half_off = (sub & Int32(1)) << Int32(3)
        for ki in cutlass.range_constexpr(self.k_iters_per_stream):
            k_tile = k_tile_start + Int32(ki)
            ldm_pack = (k_tile << Int32(1)) + ldm_lane_hi
            ldm_swz = ldm_pack ^ ldm_row_swz
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                sA_base + ldm_row_off + (ldm_swz << Int32(4))
            )
            kc0 = (k_tile << Int32(2)) + b_sub_chunk
            kc1 = kc0 + Int32(2)
            swz0 = kc0 ^ b_mix_swz
            swz1 = kc1 ^ b_mix_swz
            off0 = (swz0 << Int32(4)) + b_half_off
            off1 = (swz1 << Int32(4)) + b_half_off
            for nt in cutlass.range_constexpr(3):
                mix_base = sB_stage_base + (Int32(nt * 8) + group) * Int32(256)
                u00, u01 = ld_shared_v2_u32(mix_base + off0)
                u10, u11 = ld_shared_v2_u32(mix_base + off1)
                b0_hi, b0_lo = _f32x2_to_bf16x2_split(
                    u32_as_f32(u00), u32_as_f32(u01)
                )
                b1_hi, b1_lo = _f32x2_to_bf16x2_split(
                    u32_as_f32(u10), u32_as_f32(u11)
                )
                h0, h1, h2, h3 = bf16_mma_m16n8k16_f32(
                    hi[nt, 0],
                    hi[nt, 1],
                    hi[nt, 2],
                    hi[nt, 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_hi,
                    b1_hi,
                )
                l0, l1, l2, l3 = bf16_mma_m16n8k16_f32(
                    lo[nt, 0],
                    lo[nt, 1],
                    lo[nt, 2],
                    lo[nt, 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_lo,
                    b1_lo,
                )
                hi[nt, 0], hi[nt, 1], hi[nt, 2], hi[nt, 3] = h0, h1, h2, h3
                lo[nt, 0], lo[nt, 1], lo[nt, 2], lo[nt, 3] = l0, l1, l2, l3

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        active_splits: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        chunks_per_split = Int32(self.total_h_chunks) // active_splits
        h_chunk_start = split * chunks_per_split

        # Compact SMEM: sA (16 or 8 KiB) + sB (12 KiB) + sCoeff (3 or 1.5 KiB) <= 31 KiB -> 3 CTAs/SM.
        smem = utils.SmemAllocator()
        sA_raw = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((4 * self.tile_m * 64,)), 16
        )
        sB_raw = smem.allocate_tensor(Float32, cute.make_layout((2 * 24 * 64,)), 16)
        sCoeff = smem.allocate_tensor(
            Float32, cute.make_layout((self.tile_m, 24), stride=(24, 1)), 16
        )
        sA_base = shared_ptr_to_u32(sA_raw.iterator)
        sB_base = shared_ptr_to_u32(sB_raw.iterator)
        sA_stream_bytes = Int32(self.tile_m * 128)

        # Load per-row mHC coefficients once into sCoeff (zero spills across 2 rows/thread).
        coeff_row_local = tid >> Int32(2)
        coeff_col = tid & Int32(3)
        if coeff_row_local < Int32(self.tile_m):
            g_row = tile * Int32(self.tile_m) + coeff_row_local
            if g_row < tokens:
                sCoeff[coeff_row_local, coeff_col] = Float32(incoming[g_row, coeff_col])
                if const_expr(not self.pre_only):
                    sCoeff[coeff_row_local, Int32(4) + coeff_col] = Float32(
                        post[g_row, coeff_col]
                    )
                    sCoeff[coeff_row_local, Int32(8) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 0]
                    )
                    sCoeff[coeff_row_local, Int32(12) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 1]
                    )
                    sCoeff[coeff_row_local, Int32(16) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 2]
                    )
                    sCoeff[coeff_row_local, Int32(20) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 3]
                    )
                else:
                    sCoeff[coeff_row_local, Int32(4) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(8) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(12) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(16) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(20) + coeff_col] = Float32(0.0)
            else:
                for blk in cutlass.range_constexpr(6):
                    sCoeff[coeff_row_local, Int32(blk * 4) + coeff_col] = Float32(0.0)

        # Prologue: prefetch (chunk 0, stream 0) into sB stage 0 before barrier.
        self._load_fn_stream(
            fn, sB_base, Int32(0), h_chunk_start * Int32(64), Int32(0), tid
        )
        cute.arch.cp_async_commit_group()
        cute.arch.sync_threads()

        row_in_half = tid >> Int32(3)  # 0..15
        pack = tid & Int32(7)  # 0..7
        row_bytes = Int64(self.hidden * 2)
        aligned16 = (
            (
                (
                    get_ptr_as_int64(x, Int64(0))
                    | get_ptr_as_int64(residual, Int64(0))
                    | get_ptr_as_int64(out, Int64(0))
                    | get_ptr_as_int64(y, Int64(0))
                )
                & Int64(15)
            )
            == Int64(0)
        )
        policy = create_l2_evict_first_policy()

        total = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)

        row_sq_out = cute.make_rmem_tensor(
            cute.make_layout((self.rows_per_thread,)), Float32
        )
        row_sq_y = cute.make_rmem_tensor(
            cute.make_layout((self.rows_per_thread,)), Float32
        )
        row_sq_out.fill(0.0)
        row_sq_y.fill(0.0)

        group = lane >> Int32(2)
        sub = lane & Int32(3)
        if const_expr(self.tile_m == 32):
            m_warp = warp >> Int32(1)
            k_warp = warp & Int32(1)
            m_base = m_warp * Int32(16)
            k_tile_start = k_warp * Int32(2)
        else:
            m_warp = Int32(0)
            k_warp = warp
            m_base = Int32(0)
            k_tile_start = k_warp

        for c_iter in range(chunks_per_split):
            hbase = (h_chunk_start + c_iter) * Int32(64)
            boff = Int64(hbase + pack * Int32(8)) * Int64(2)
            # Full-cache-line I/O phase (overlaps sB[0] cp.async for (c_iter, s=0)).
            for rh in cutlass.range_constexpr(self.rows_per_thread):
                lrow = row_in_half + Int32(rh * 16)
                g_row = tile * Int32(self.tile_m) + lrow
                swz_pack = pack ^ (lrow & Int32(7))
                sA_rp = sA_base + lrow * Int32(128) + (swz_pack << Int32(4))
                if g_row < tokens:
                    inc0 = sCoeff[lrow, 0]
                    inc1 = sCoeff[lrow, 1]
                    inc2 = sCoeff[lrow, 2]
                    inc3 = sCoeff[lrow, 3]
                    p0 = sCoeff[lrow, 4]
                    p1 = sCoeff[lrow, 5]
                    p2 = sCoeff[lrow, 6]
                    p3 = sCoeff[lrow, 7]
                    c00 = sCoeff[lrow, 8]
                    c10 = sCoeff[lrow, 9]
                    c20 = sCoeff[lrow, 10]
                    c30 = sCoeff[lrow, 11]
                    c01 = sCoeff[lrow, 12]
                    c11 = sCoeff[lrow, 13]
                    c21 = sCoeff[lrow, 14]
                    c31 = sCoeff[lrow, 15]
                    c02 = sCoeff[lrow, 16]
                    c12 = sCoeff[lrow, 17]
                    c22 = sCoeff[lrow, 18]
                    c32 = sCoeff[lrow, 19]
                    c03 = sCoeff[lrow, 20]
                    c13 = sCoeff[lrow, 21]
                    c23 = sCoeff[lrow, 22]
                    c33 = sCoeff[lrow, 23]
                    sq_o = Float32(0.0)
                    sq_y = Float32(0.0)
                    if aligned16:
                        x_r = get_ptr_as_int64(x, Int64(g_row) * Int64(self.hidden))
                        res_r = get_ptr_as_int64(
                            residual, Int64(g_row) * Int64(4 * self.hidden)
                        )
                        out_r = get_ptr_as_int64(
                            out, Int64(g_row) * Int64(4 * self.hidden)
                        )
                        y_r = get_ptr_as_int64(y, Int64(g_row) * Int64(self.hidden))
                        sq_o, sq_y = self._io_row_aligned16(
                            x_r,
                            res_r,
                            out_r,
                            y_r,
                            row_bytes,
                            boff,
                            sA_rp,
                            sA_stream_bytes,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                            policy,
                        )
                    else:
                        sq_o, sq_y = self._io_row_unaligned(
                            x,
                            residual,
                            out,
                            y,
                            g_row,
                            hbase + pack * Int32(8),
                            sA_rp,
                            sA_stream_bytes,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                        )
                    row_sq_out[rh] = row_sq_out[rh] + sq_o
                    row_sq_y[rh] = row_sq_y[rh] + sq_y
                else:
                    z = Uint32(0)
                    st_shared_v4_u32(sA_rp, z, z, z, z)
                    st_shared_v4_u32(sA_rp + sA_stream_bytes, z, z, z, z)
                    st_shared_v4_u32(
                        sA_rp + sA_stream_bytes * Int32(2), z, z, z, z
                    )
                    st_shared_v4_u32(
                        sA_rp + sA_stream_bytes * Int32(3), z, z, z, z
                    )

            # Prefetch stream 1 into sB[1]; wait for stream 0 in sB[0].
            self._load_fn_stream(fn, sB_base, Int32(1), hbase, Int32(1), tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            # Stream 0 MMA (sB[0], sA[0]).
            self._mma_stream(
                sA_base, sB_base, Int32(0), m_base, k_tile_start, lane, group, sub, hi, lo
            )
            cute.arch.sync_threads()

            # Prefetch stream 2 into sB[0]; wait for stream 1 in sB[1].
            self._load_fn_stream(fn, sB_base, Int32(0), hbase, Int32(2), tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            # Stream 1 MMA (sB[1], sA[1]).
            self._mma_stream(
                sA_base,
                sB_base + Int32(6144),
                Int32(1),
                m_base,
                k_tile_start,
                lane,
                group,
                sub,
                hi,
                lo,
            )
            cute.arch.sync_threads()

            # Prefetch stream 3 into sB[1]; wait for stream 2 in sB[0].
            self._load_fn_stream(fn, sB_base, Int32(1), hbase, Int32(3), tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            # Stream 2 MMA (sB[0], sA[2]).
            self._mma_stream(
                sA_base, sB_base, Int32(2), m_base, k_tile_start, lane, group, sub, hi, lo
            )
            cute.arch.sync_threads()

            # Prefetch (c_iter + 1, stream 0) into sB[0] if another chunk follows.
            if c_iter + Int32(1) < chunks_per_split:
                self._load_fn_stream(
                    fn,
                    sB_base,
                    Int32(0),
                    (h_chunk_start + c_iter + Int32(1)) * Int32(64),
                    Int32(0),
                    tid,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Stream 3 MMA (sB[1], sA[3]).
            self._mma_stream(
                sA_base,
                sB_base + Int32(6144),
                Int32(3),
                m_base,
                k_tile_start,
                lane,
                group,
                sub,
                hi,
                lo,
            )
            for nt in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(4):
                    total[nt, j] = total[nt, j] + hi[nt, j] + lo[nt, j]
                    hi[nt, j] = Float32(0.0)
                    lo[nt, j] = Float32(0.0)
            cute.arch.sync_threads()

        # K-warp reduction reusing dead sA (0 extra SMEM bytes).
        row0 = m_base + group
        row1 = row0 + Int32(8)
        g_row0 = tile * Int32(self.tile_m) + row0
        g_row1 = tile * Int32(self.tile_m) + row1
        if const_expr(self.tile_m == 32):
            # 2 K-warps per M-warp: k_warp==1 writes to sA[m_warp], k_warp==0 sums & stores.
            if k_warp == Int32(1):
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    _st_shared_f32_mhc(sA_base + off0, total[nt, 0])
                    _st_shared_f32_mhc(sA_base + off0 + Int32(4), total[nt, 1])
                    _st_shared_f32_mhc(sA_base + off1, total[nt, 2])
                    _st_shared_f32_mhc(sA_base + off1 + Int32(4), total[nt, 3])
            cute.arch.sync_threads()
            if k_warp == Int32(0):
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    v0 = total[nt, 0] + _ld_shared_f32_mhc(sA_base + off0)
                    v1 = total[nt, 1] + _ld_shared_f32_mhc(sA_base + off0 + Int32(4))
                    v2 = total[nt, 2] + _ld_shared_f32_mhc(sA_base + off1)
                    v3 = total[nt, 3] + _ld_shared_f32_mhc(sA_base + off1 + Int32(4))
                    if g_row0 < tokens:
                        partials[g_row0, split, n0 + Int32(1)] = v0
                        partials[g_row0, split, n0 + Int32(2)] = v1
                    if g_row1 < tokens:
                        partials[g_row1, split, n0 + Int32(1)] = v2
                        partials[g_row1, split, n0 + Int32(2)] = v3
        else:
            # 4 K-warps for tile_m=16: k_warp in {1,2,3} write to sA[(k_warp-1)*16*24], k_warp==0 sums.
            if k_warp > Int32(0):
                kw_base = sA_base + (k_warp - Int32(1)) * Int32(16 * 24 * 4)
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    _st_shared_f32_mhc(kw_base + off0, total[nt, 0])
                    _st_shared_f32_mhc(kw_base + off0 + Int32(4), total[nt, 1])
                    _st_shared_f32_mhc(kw_base + off1, total[nt, 2])
                    _st_shared_f32_mhc(kw_base + off1 + Int32(4), total[nt, 3])
            cute.arch.sync_threads()
            if k_warp == Int32(0):
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    v0 = total[nt, 0]
                    v1 = total[nt, 1]
                    v2 = total[nt, 2]
                    v3 = total[nt, 3]
                    for kw in cutlass.range_constexpr(3):
                        kw_base = sA_base + Int32(kw * 16 * 24 * 4)
                        v0 += _ld_shared_f32_mhc(kw_base + off0)
                        v1 += _ld_shared_f32_mhc(kw_base + off0 + Int32(4))
                        v2 += _ld_shared_f32_mhc(kw_base + off1)
                        v3 += _ld_shared_f32_mhc(kw_base + off1 + Int32(4))
                    if g_row0 < tokens:
                        partials[g_row0, split, n0 + Int32(1)] = v0
                        partials[g_row0, split, n0 + Int32(2)] = v1
                    if g_row1 < tokens:
                        partials[g_row1, split, n0 + Int32(1)] = v2
                        partials[g_row1, split, n0 + Int32(2)] = v3

        # Reduce row_sq_out / row_sq_y across the 8 packs (lanes 0..7 per row) via warp shuffles.
        for rh in cutlass.range_constexpr(self.rows_per_thread):
            sq_o = row_sq_out[rh]
            sq_o += _shfl_xor_f32_mhc(sq_o, 1)
            sq_o += _shfl_xor_f32_mhc(sq_o, 2)
            sq_o += _shfl_xor_f32_mhc(sq_o, 4)
            sq_y = row_sq_y[rh]
            if const_expr(self.fuse_norm):
                sq_y += _shfl_xor_f32_mhc(sq_y, 1)
                sq_y += _shfl_xor_f32_mhc(sq_y, 2)
                sq_y += _shfl_xor_f32_mhc(sq_y, 4)
            g_row = tile * Int32(self.tile_m) + row_in_half + Int32(rh * 16)
            if pack == Int32(0) and g_row < tokens:
                partials[g_row, split, 0] = sq_o
                if const_expr(self.fuse_norm):
                    partials[g_row, split, 25] = sq_y

        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _Sm89FusedFinalize:
    """SM89 adaptive-split finalize: 5 warps (warp 0 Sinkhorn || warps 1..4 128-thread v4 norm)."""

    def __init__(
        self,
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        tile_m,
        w12b=False,
    ):
        self.hidden = int(hidden)
        self.rms_eps = rms_eps
        self.hc_eps = hc_eps
        self.norm_eps = norm_eps
        self.sinkhorn_iters = sinkhorn_iters
        self.fuse_norm = bool(fuse_norm)
        self.tile_m = int(tile_m)
        self.w12b = bool(w12b)
        self.num_warps = 5 if self.fuse_norm else 4
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        active_splits = (
            _sm89_w12b_active_splits(tokens, self.tile_m, self.hidden)
            if const_expr(self.w12b)
            else _sm89_fused_active_splits(tokens, self.tile_m, self.hidden)
        )
        self.kernel(
            partials, scale, bias, norm, y, pre, post, comb, active_splits
        ).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _norm_y_aligned16(
        self,
        y_row_base: Int64,
        norm_base: Int64,
        norm: cute.Tensor,
        norm_inv: Float32,
        ntid: Int32,
        nthreads: cutlass.Constexpr,
    ):
        total_packs = self.hidden // 8
        pack_iters = total_packs // nthreads
        outw = cute.make_rmem_tensor((4,), Uint32)
        for chunk in cutlass.range_constexpr(pack_iters):
            pack = Int32(chunk * nthreads) + ntid
            byte_off = Int64(pack) * Int64(16)
            yaddr = y_row_base + byte_off
            yw = ld_global_v4_u32(yaddr)
            if const_expr(norm.element_type == cutlass.BFloat16):
                ww = ld_global_v4_u32(norm_base + byte_off)
                for wd in cutlass.range_constexpr(4):
                    v0, v1 = _bf16x2_to_f32x2(yw[wd])
                    w0, w1 = _bf16x2_to_f32x2(ww[wd])
                    outw[wd] = _pack_bf16_pair(v0 * norm_inv * w0, v1 * norm_inv * w1)
            else:
                wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                whi = ld_global_v4_u32(
                    norm_base + Int64(pack) * Int64(32) + Int64(16)
                )
                ws = (
                    u32_as_f32(wlo[0]),
                    u32_as_f32(wlo[1]),
                    u32_as_f32(wlo[2]),
                    u32_as_f32(wlo[3]),
                    u32_as_f32(whi[0]),
                    u32_as_f32(whi[1]),
                    u32_as_f32(whi[2]),
                    u32_as_f32(whi[3]),
                )
                for wd in cutlass.range_constexpr(4):
                    v0, v1 = _bf16x2_to_f32x2(yw[wd])
                    outw[wd] = _pack_bf16_pair(
                        v0 * norm_inv * ws[wd * 2], v1 * norm_inv * ws[wd * 2 + 1]
                    )
            st_global_v4_u32(yaddr, outw[0], outw[1], outw[2], outw[3])

    @cute.jit
    def _norm_y_unaligned(
        self,
        y: cute.Tensor,
        norm: cute.Tensor,
        row: Int32,
        norm_inv: Float32,
        ntid: Int32,
        nthreads: cutlass.Constexpr,
    ):
        for chunk in cutlass.range_constexpr(self.hidden // nthreads):
            col = Int32(chunk * nthreads) + ntid
            val = Float32(y[row, col]) * norm_inv * Float32(norm[col])
            y[row, col] = val.to(cutlass.BFloat16)

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        active_splits: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )

        cols = 26 if const_expr(self.fuse_norm) else 25
        if lane < Int32(cols):
            acc = Float32(0.0)
            s = warp
            while s < active_splits:
                acc += Float32(partials[row, s, lane])
                s += Int32(self.num_warps)
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        if warp == Int32(0):
            value = Float32(0.0)
            if lane < Int32(25):
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(9)))
            if lane < Int32(4):
                pre[row, lane] = Float32(1.0) / (
                    Float32(1.0)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[row, lane] = Float32(2.0) / (
                    Float32(1.0)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + Int32(4)])
                        ),
                        fastmath=True,
                    )
                )
            if lane < Int32(16):
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(
                    bias[lane + Int32(8)]
                )
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < Int32(16):
                comb[row, lane // Int32(4), lane % Int32(4)] = cvalue
        elif const_expr(self.fuse_norm):
            sq = warp_partials[lane, 25] if lane < Int32(self.num_warps) else Float32(0.0)
            norm_sq = _warp_allreduce_sum(sq)
            norm_inv = cute.math.rsqrt(
                norm_sq / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - Int32(32)
            nthreads = (self.num_warps - 1) * 32  # 128 threads -> 0% tail waste on 4096/5120/7168
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            both_aligned16 = ((y_row_base | norm_base) & Int64(15)) == Int64(0)
            if both_aligned16:
                self._norm_y_aligned16(
                    y_row_base, norm_base, norm, norm_inv, ntid, nthreads
                )
            else:
                self._norm_y_unaligned(y, norm, Int32(row), norm_inv, ntid, nthreads)
        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _partial_for_pdl(
    hidden, pre_only, tile_m, fuse_norm, use_pdl, sm89_w10c, sm89_w12b
):
    del use_pdl
    if sm89_w12b:
        return _Sm89W12bFusedPartial(hidden, pre_only, tile_m, fuse_norm)
    if sm89_w10c:
        return _Sm89FusedPartial(hidden, pre_only, tile_m, fuse_norm)
    return _FusedPartial(hidden, pre_only, tile_m, fuse_norm)


def _partial(hidden, pre_only, tile_m, fuse_norm, *, sm89_w12b=None):
    return _partial_for_pdl(
        hidden,
        pre_only,
        tile_m,
        fuse_norm,
        _mhc_pdl_enabled(),
        _mhc_sm89_w10c_enabled(),
        _mhc_sm89_w12b_enabled(sm89_w12b),
    )


@cache
def _finalize_for_pdl(
    hidden,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    fuse_norm,
    tile_m,
    use_pdl,
    sm89_w10c,
    sm89_w12b,
):
    del use_pdl
    if sm89_w10c:
        return _Sm89FusedFinalize(
            hidden,
            rms_eps,
            hc_eps,
            norm_eps,
            sinkhorn_iters,
            fuse_norm,
            tile_m,
            w12b=sm89_w12b,
        )
    return _FusedFinalize(hidden, rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm)


def _finalize(
    hidden,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    fuse_norm,
    tile_m=16,
    *,
    sm89_w12b=None,
):
    return _finalize_for_pdl(
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        tile_m,
        _mhc_pdl_enabled(),
        _mhc_sm89_w10c_enabled(),
        _mhc_sm89_w12b_enabled(sm89_w12b),
    )


def _compact_tensor(value):
    dtype = cutlass.BFloat16 if value.element_size() == 2 else cutlass.Float32
    if compile_only_launches_enabled() and hasattr(value, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            dtype,
            (cute.sym_int(32), *value.shape[1:]),
            tuple(value.stride()),
            assumed_align=4,
        )
    from cutlass.cute.runtime import from_dlpack

    tensor = from_dlpack(value.detach(), assumed_align=4)
    tensor = tensor.mark_compact_shape_dynamic(
        mode=0, stride_order=tuple(range(value.ndim))
    )
    tensor.element_type = dtype
    return tensor


def _launch(kernel, family, operands, *, _prepared, constants):
    args = tuple(_compact_tensor(value) for value in operands.values())
    args += (Int32(next(iter(operands.values())).shape[0]), current_cuda_stream())
    if _prepared is not None:
        return run_compiled(_prepared, args)
    key = tuple(
        tensor_key(
            name,
            value,
            dims=(DimKey.dynamic(),) + tuple(DimKey.exact(d) for d in value.shape[1:]),
        )
        for name, value in operands.items()
    ) + tuple(constants)
    return _compile_mhc_entry(
        kernel,
        compile_spec=KernelCompileSpec.from_key(family, 9, key),
        compile_args=args,
        runtime_args=args,
    )


def partial(
    *,
    residual,
    fn,
    partials,
    out,
    pre_mix,
    y,
    pre_only=False,
    tile_m=16,
    fuse_norm=True,
    x=None,
    prev_post=None,
    prev_comb=None,
    fn_bf16=None,
    sm89_w12b=None,
    _prepared=None,
):
    use_w12b = _mhc_sm89_w12b_enabled(sm89_w12b)
    operands = dict(
        x=residual if pre_only else x,
        residual=residual,
        post=pre_mix if pre_only else prev_post,
        comb=pre_mix if pre_only else prev_comb,
        fn=fn,
        incoming=pre_mix,
        out=out,
        y=y,
        partials=partials,
    )
    return _launch(
        _partial(residual.shape[-1], pre_only, tile_m, fuse_norm, sm89_w12b=use_w12b),
        "norm.mhc.fused_tf32_partial",
        operands,
        _prepared=_prepared,
        constants=(
            ("pre_only", pre_only),
            ("tile_m", tile_m),
            ("fuse_norm", fuse_norm),
            ("pdl", _mhc_pdl_enabled()),
            ("sm89_w10c", _mhc_sm89_w10c_enabled()),
            ("sm89_w12b", use_w12b),
        ),
    )


def finalize(
    *,
    residual,
    partials,
    scale,
    bias,
    y,
    post,
    comb,
    norm_weight,
    pre_mix,
    pre_out,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    fuse_norm=True,
    tile_m=16,
    sm89_w12b=None,
    _prepared=None,
):
    use_w12b = _mhc_sm89_w12b_enabled(sm89_w12b)
    operands = dict(
        partials=partials,
        scale=scale,
        bias=bias,
        norm=norm_weight if fuse_norm else bias,
        y=y,
        pre=pre_out,
        post=post,
        comb=comb,
    )
    return _launch(
        _finalize(
            residual.shape[-1],
            rms_eps,
            hc_eps,
            norm_eps,
            sinkhorn_iters,
            fuse_norm,
            tile_m,
            sm89_w12b=use_w12b,
        ),
        "norm.mhc.fused_tf32_finalize",
        operands,
        _prepared=_prepared,
        constants=(
            ("rms_eps", rms_eps),
            ("hc_eps", hc_eps),
            ("norm_eps", norm_eps),
            ("sinkhorn_iters", sinkhorn_iters),
            ("fuse_norm", fuse_norm),
            ("tile_m", tile_m),
            ("pdl", _mhc_pdl_enabled()),
            ("sm89_w10c", _mhc_sm89_w10c_enabled()),
            ("sm89_w12b", use_w12b),
        ),
    )
