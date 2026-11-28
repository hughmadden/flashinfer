"""Caller-owned preparation for lagged four-stream MHC prefill projection.

The residual is already post-mixed. Copy its BF16 bits and compute the squared
norm; the incoming lagged mix lets the finalizer omit pairwise Gram statistics.
"""

from functools import cache
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr

from b12x._lib.compiler import DimKey, KernelCompileSpec, launch, tensor_key
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream
from ._kernels import (
    _bf16x2_to_f32x2,
    _compile_mhc_entry,
    _ld_global_evict_first_v4_u32,
    _mhc_sm89_w10c_enabled,
    _to_kernel_tensor,
    _warp_allreduce_sum,
)
from ._alias import overlaps
from b12x._lib.compiler import run_compiled


class _PrepareLaggedPrefill:
    def __init__(self, hidden: int, *, vectorized: bool = False):
        self.hidden = hidden
        self.vectorized = bool(vectorized)
        self.num_threads = 128 if self.vectorized else 512
        self.num_warps = self.num_threads // 32
        self.total_packs = (self.hidden * 4) // 8
        self.pack_iters = (self.total_packs + self.num_threads - 1) // self.num_threads

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        output: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(residual, output, partials).launch(
            grid=(tokens, 1, 1), block=(self.num_threads, 1, 1), stream=stream
        )

    @cute.jit
    def _copy_aligned16(
        self,
        src_row: Int64,
        dst_row: Int64,
        tidx: Int32,
        policy: Uint64,
    ) -> Float32:
        acc = Float32(0)
        for p_iter in cutlass.range_constexpr(self.pack_iters):
            pack = Int32(p_iter * self.num_threads) + tidx
            if pack < Int32(self.total_packs):
                boff = Int64(pack) * Int64(16)
                vals = _ld_global_evict_first_v4_u32(src_row + boff, policy)
                st_global_v4_u32(dst_row + boff, vals[0], vals[1], vals[2], vals[3])
                for wd in cutlass.range_constexpr(4):
                    lo, hi = _bf16x2_to_f32x2(vals[wd])
                    acc += lo * lo + hi * hi
        return acc

    @cute.jit
    def _copy_unaligned(
        self,
        residual: cute.Tensor,
        output: cute.Tensor,
        row: Int64,
        tidx: Int32,
    ) -> Float32:
        acc = Float32(0)
        source = cute.recast_tensor(residual, Uint32)
        target = cute.recast_tensor(output, Uint32)
        for offset in cutlass.range_constexpr(
            (self.hidden * 2 + self.num_threads - 1) // self.num_threads
        ):
            pair = Int32(offset * self.num_threads) + tidx
            if pair < Int32(self.hidden * 2):
                stream_id = pair // Int32(self.hidden // 2)
                column = pair % Int32(self.hidden // 2)
                value = source[row, stream_id, column]
                target[row, stream_id, column] = value
                lo, hi = _bf16x2_to_f32x2(value)
                acc += lo * lo + hi * hi
        return acc

    @cute.kernel
    def kernel(self, residual: cute.Tensor, output: cute.Tensor, partials: cute.Tensor):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        tidx = Int32(tid)
        lane, warp = tidx % Int32(32), tidx // Int32(32)
        smem = utils.SmemAllocator()
        sums = smem.allocate_tensor(Float32, cute.make_layout((self.num_warps,)), 16)
        total = Float32(0)
        if const_expr(self.vectorized):
            src_row = get_ptr_as_int64(residual, Int64(row) * Int64(self.hidden * 4))
            dst_row = get_ptr_as_int64(output, Int64(row) * Int64(self.hidden * 4))
            aligned16 = ((src_row | dst_row) & Int64(15)) == Int64(0) and (
                self.hidden % 8 == 0
            )
            policy = create_l2_evict_first_policy()
            if aligned16:
                total = self._copy_aligned16(src_row, dst_row, tidx, policy)
            else:
                total = self._copy_unaligned(residual, output, Int64(row), tidx)
        else:
            source = cute.recast_tensor(residual, Uint32)
            target = cute.recast_tensor(output, Uint32)
            for offset in cutlass.range_constexpr((self.hidden * 2 + 511) // 512):
                pair = Int32(offset * 512) + tidx
                if pair < Int32(self.hidden * 2):
                    stream_id = pair // Int32(self.hidden // 2)
                    column = pair % Int32(self.hidden // 2)
                    value = source[Int64(row), stream_id, column]
                    target[Int64(row), stream_id, column] = value
                    lo, hi = bfloat2_to_float2_scaled(value, Float32(1))
                    total += lo * lo
                    total += hi * hi
        total = _warp_allreduce_sum(total)
        if lane == Int32(0):
            sums[warp] = total
        cute.arch.sync_threads()
        if tidx == Int32(0):
            square_sum = Float32(0)
            for index in cutlass.range_constexpr(self.num_warps):
                square_sum += sums[index]
            partials[Int64(row), 0, 0] = square_sum


@cache
def _kernel(hidden: int, vectorized: bool):
    return _PrepareLaggedPrefill(hidden, vectorized=vectorized)


def prepare_lagged_prefill(
    residual: torch.Tensor,
    output: torch.Tensor,
    partials: torch.Tensor,
    *,
    _prepared=None,
):
    if (
        residual.ndim != 3
        or residual.shape[1] != 4
        or residual.shape[2] <= 0
        or residual.shape[2] % 2
        or residual.dtype != torch.bfloat16
        or not residual.is_cuda
    ):
        raise ValueError("lagged MHC prefill requires BF16 [tokens,4,hidden] residual")
    if not residual.is_contiguous() or not output.is_contiguous():
        raise ValueError("lagged MHC prefill requires contiguous residual and output")
    if output.shape != residual.shape or output.dtype != residual.dtype:
        raise ValueError("lagged MHC output must match the residual")
    if (
        partials.dtype != torch.float32
        or partials.ndim != 3
        or partials.shape[0] != residual.shape[0]
        or partials.shape[1] < 1
        or partials.shape[2] < 1
        or not partials.is_contiguous()
    ):
        raise ValueError("lagged MHC partials require FP32 [tokens,splits,statistics]")
    if output.device != residual.device or partials.device != residual.device:
        raise ValueError("lagged MHC inputs and outputs must share a CUDA device")
    if (
        overlaps(residual, output)
        or overlaps(partials, output)
        or overlaps(residual, partials)
    ):
        raise ValueError(
            "lagged MHC preparation outputs must not alias inputs or scratch"
        )
    tokens, _, hidden = residual.shape
    if not tokens:
        return
    args = (
        _to_kernel_tensor(residual, cutlass.BFloat16, dynamic_layout=True),
        _to_kernel_tensor(output, cutlass.BFloat16, dynamic_layout=True),
        _to_kernel_tensor(partials, cutlass.Float32, dynamic_layout=True),
        Int32(tokens),
        current_cuda_stream(),
    )
    if _prepared is not None:
        return run_compiled(_prepared, args)
    vectorized = _mhc_sm89_w10c_enabled()
    key = tuple(
        tensor_key(
            name,
            tensor,
            dims=(DimKey.dynamic(),) + tuple(DimKey.exact(v) for v in tensor.shape[1:]),
        )
        for name, tensor in (
            ("residual", residual),
            ("output", output),
            ("partials", partials),
        )
    ) + (("vectorized", vectorized),)
    return _compile_mhc_entry(
        _kernel(hidden, vectorized),
        compile_spec=KernelCompileSpec.from_key(
            "norm.mhc.lagged_prefill_prepare", 2, key
        ),
        compile_args=args,
        runtime_args=args,
    )
