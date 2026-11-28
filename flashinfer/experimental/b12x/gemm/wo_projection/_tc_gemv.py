"""Single-launch SM120a Grouped MXFP8 A16 Tensor-Core GEMV for WO-A (+ optional fused inv-RoPE).

Streams grouped MXFP8 WO-A weights [groups, rank, group_width] + F8_128x4 UE8M0
block scales directly from global memory, optionally inverse-rotates the trailing
``rope_dim`` elements of each head in registers via 128-bit coalesced cos/sin loads,
contracts against up to 32 BF16 token rows via ``bf16_mma_m16n8k16_f32``, and writes
contiguous ``[tokens, groups * rank]`` BF16 intermediate activations directly for
``MXFP8MultiRowTCGemvKernel`` (WO-B).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.conversion import (
    e4m3x8_scaled_to_bf16x2x4_sm89_f32,
    e4m3x8_scaled_to_bf16x2x4_sm89_lowreg,
    ue8m0_to_f32_sm89,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.bf16_gemv._tensor_core import (
    _ld_act_nc_v4_u32,
    sm89_w12d_gemv_enabled,
)
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _atomic_add_gpu_u32,
    _bfe_u32,
    _e4m3x8_scaled_to_bf16x2x4,
    _e4m3x8_sm89_single_dispatch,
    _e4m3x16_pair_sm89_dispatch,
    _f8_128x4_row_base,
    _ld_global_cg_v4_f32,
    _ld_global_nc_u8,
    _ld_scale_nc_u32,
    _ld_weight_v4_u32,
    _mxfp8_device_sm_count,
    _sm89_chunk_is_fast,
    _st_global_release_u32,
    _st_global_wb_v4_f32,
    _ue8m0_to_scale,
    effective_mxfp8_tc_gemv_warps,
)

_LANES = 32
_WOA_FLAGS_CACHE: dict[tuple[int, ...], torch.Tensor] = {}


def _align_up(value: int, alignment: int = 256) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def wo_a16_tc_gemv_tmp_bytes(max_tokens: int, groups: int, rank: int) -> int:
    return _align_up(int(max_tokens) * int(groups) * int(rank) * 2, 256)


def _woa_streamk_geometry(
    groups: int, rank: int, group_width: int, num_ctas: int
) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(n_blocks_per_group, total_n_blocks, total_chunks, eff_ctas, q, r, max_contrib)``."""
    n_blocks_per_group = (int(rank) + 7) // 8
    total_n_blocks = int(groups) * n_blocks_per_group
    total_chunks = int(group_width) // 64
    total_work = total_n_blocks * total_chunks
    eff_ctas = max(1, min(int(num_ctas), total_work))
    q, r = divmod(total_work, eff_ctas)
    r_end = r * (q + 1)

    def _owner(x: int) -> int:
        if x < r_end:
            return x // (q + 1)
        return r + (x - r_end) // q

    max_contrib = 1
    for t in range(total_n_blocks):
        c0 = _owner(t * total_chunks)
        c1 = _owner((t + 1) * total_chunks - 1)
        span = c1 - c0 + 1
        if span > max_contrib:
            max_contrib = span
    return n_blocks_per_group, total_n_blocks, total_chunks, eff_ctas, q, r, max_contrib


def wo_a16_tc_gemv_splitk_bytes(
    max_tokens: int,
    groups: int,
    rank: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    group_width: int | None = None,
    sm_count: int = 114,
) -> int:
    split_k = int(split_k)
    if split_k < 0:
        num_ctas = abs(split_k) * int(sm_count)
        n_blocks = int(groups) * ((int(rank) + 7) // 8)
        m_tiles = (int(max_tokens) + 15) // 16
        if group_width is not None:
            _, _, _, _, _, _, max_contrib = _woa_streamk_geometry(
                groups, rank, group_width, num_ctas
            )
            if max_contrib <= 1:
                return 0
        else:
            max_contrib = max(2, (num_ctas + n_blocks - 1) // max(1, n_blocks) + 1)
        return _align_up(n_blocks * max_contrib * m_tiles * 128 * 4, 256)
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_blocks = int(groups) * ((int(rank) + n_per_cta - 1) // n_per_cta)
    m_tile_rows = 16 if n_per_cta == 8 else 8
    m_tiles = (int(max_tokens) + m_tile_rows - 1) // m_tile_rows
    return _align_up(n_blocks * split_k * m_tiles * 128 * 4, 256)


def wo_a16_tc_gemv_flags_bytes(
    groups: int,
    rank: int,
    split_k: int,
    n_per_cta: int = 16,
    *,
    group_width: int | None = None,
    sm_count: int = 114,
) -> int:
    split_k = int(split_k)
    if split_k < 0:
        num_ctas = abs(split_k) * int(sm_count)
        if group_width is not None:
            _, _, _, _, _, _, max_contrib = _woa_streamk_geometry(
                groups, rank, group_width, num_ctas
            )
            if max_contrib <= 1:
                return 0
        return int(groups) * ((int(rank) + 7) // 8) * 4
    if split_k <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return int(groups) * ((int(rank) + n_per_cta - 1) // n_per_cta) * 4


def wo_a16_tc_gemv_scratch_bytes(
    max_tokens: int,
    groups: int,
    rank: int,
    split_k: int = 1,
    n_per_cta: int = 16,
    *,
    group_width: int | None = None,
    sm_count: int = 114,
) -> int:
    return wo_a16_tc_gemv_tmp_bytes(max_tokens, groups, rank) + (
        wo_a16_tc_gemv_splitk_bytes(
            max_tokens,
            groups,
            rank,
            split_k,
            n_per_cta,
            group_width=group_width,
            sm_count=sm_count,
        )
    )


def cached_wo_a16_tc_gemv_flags(
    device: torch.device,
    groups: int,
    rank: int,
    group_width: int,
    split_k: int,
    n_per_cta: int = 16,
) -> torch.Tensor:
    """Return a cached zero-initialized split-K/Stream-K completion-counter tensor."""
    split_k = int(split_k)
    n_per_cta = 8 if split_k < 0 else int(n_per_cta)
    key: tuple[int, ...] = (
        int(device.index or 0),
        int(groups),
        int(rank),
        int(group_width),
        split_k,
    )
    if n_per_cta != 16:
        key = (*key, n_per_cta)
    cached = _WOA_FLAGS_CACHE.get(key)
    if cached is not None:
        return cached
    n_blocks = int(groups) * ((int(rank) + n_per_cta - 1) // n_per_cta)
    flags = torch.zeros((n_blocks,), dtype=torch.uint32, device=device)
    _WOA_FLAGS_CACHE[key] = flags
    return flags


@dsl_user_op
def _ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _inv_rotate_bf16x2(
    packed: Uint32, cos_v: Float32, sin_v: Float32, *, loc=None, ip=None
) -> Uint32:
    """Inverse-rotate one interleaved BF16 pair (a, b) with FP32 (cos, sin) -> BF16x2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(packed).ir_value(loc=loc, ip=ip),
                Float32(cos_v).ir_value(loc=loc, ip=ip),
                Float32(sin_v).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 lo_bits, hi_bits;
                .reg .f32 a, b, ra, rb;
                shl.b32 lo_bits, $1, 16;
                and.b32 hi_bits, $1, 0xffff0000;
                mov.b32 a, lo_bits;
                mov.b32 b, hi_bits;
                mul.f32 ra, a, $2;
                fma.rn.f32 ra, b, $3, ra;
                mul.f32 rb, b, $2;
                neg.f32 a, a;
                fma.rn.f32 rb, a, $3, rb;
                cvt.rn.bf16x2.f32 $0, rb, ra;
            }""",
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class GroupedWoaTCGemvKernel:
    """Single-launch grouped MXFP8 A16 TC-GEMV for WO-A with optional fused inverse RoPE."""

    def __init__(
        self,
        groups: int,
        rank: int,
        group_width: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        fuse_inv_rope: bool = False,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        positions_dtype: str = "int64",
        n_per_cta: int = 16,
        max_rows: int | None = None,
        sm89_dequant: str = "f32",
        cache_hint: str = "stream",
        w12d: bool = False,
    ):
        self.groups = int(groups)
        self.rank = int(rank)
        self.k = int(group_width)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        if self.n_per_cta not in (8, 16):
            raise ValueError(
                f"Grouped WO-A TC-GEMV requires n_per_cta in (8, 16), got {self.n_per_cta}"
            )
        if sm89_dequant not in ("f32", "bit_nv", "bit"):
            raise ValueError(f"unsupported sm89_dequant {sm89_dequant!r}")
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.sm89_dequant = str(sm89_dequant)
        self.cache_hint = str(cache_hint)
        self.max_rows = (
            int(max_rows)
            if max_rows is not None
            else self.max_m_tiles * (16 if self.n_per_cta == 8 else 8)
        )
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.half_rope = self.rope_dim // 2
        self.positions_is_i64 = positions_dtype == "int64"
        self.n_blocks_per_group = (self.rank + self.n_per_cta - 1) // self.n_per_cta
        self.total_n_blocks = self.groups * self.n_blocks_per_group
        self.total_out_cols = self.groups * self.rank
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        self.s_group_bytes = ((self.rank + 127) // 128) * self.k_blocks4 * 512
        self.w_group_bytes = self.rank * self.k
        self.chunks_per_split = (self.k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self._is_sm89 = target_is_pre_hopper()
        self._w12d = bool(w12d) and self._is_sm89
        self.use_u32_scale = (
            self.k % 128 == 0
            and self.chunks_per_split % 2 == 0
            and (
                self.chunks_per_warp % 2 == 0
                or (self._is_sm89 and self.chunks_per_warp >= 3)
            )
        )
        self.u32_odd_tail = self.use_u32_scale and (self.chunks_per_warp % 2 == 1)
        self.head_dim_pow2 = (
            self.head_dim > 0 and (self.head_dim & (self.head_dim - 1)) == 0
        )
        self.chunk_uniform_rope = (
            self._w12d
            and self.fuse_inv_rope
            and self.nope_dim % 16 == 0
            and self.rope_dim % 16 == 0
        )

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        positions: cute.Pointer,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            cute.make_tensor(positions, cute.make_layout((Int64(1) << Int64(30),))),
            cos_sin,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            cos_sin_stride,
            s_is_linear,
        ).launch(
            grid=(self.total_n_blocks, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _compute_chunk_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
        cs_row_ptr_a: cute.Tensor,
        cs_row_ptr_b: cute.Tensor,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        s_byte: Uint32,
        k_col: Int32,
    ):
        x_off = Int64(k_col) * Int64(2)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "f32"):
            s_sc = ue8m0_to_f32_sm89(s_byte)
        else:
            s_sc = _ue8m0_to_scale(s_byte, self._is_sm89)
        is_fast = Int32(0)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "bit"):
            is_fast = _sm89_chunk_is_fast(
                s_sc, s_sc, p0, p1, p2, p3, p0, p1, p2, p3
            )
        head_d_base = Int32(0)
        chunk_in_rope = False
        if cutlass.const_expr(self.chunk_uniform_rope):
            if cutlass.const_expr(self.head_dim_pow2):
                head_d_base = k_col & Int32(self.head_dim - 1)
            else:
                head_d_base = k_col % Int32(self.head_dim)
            chunk_in_rope = head_d_base >= Int32(self.nope_dim)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            p_lo = p0 if cutlass.const_expr(half == 0) else p2
            p_hi = p1 if cutlass.const_expr(half == 0) else p3
            if cutlass.const_expr(self.chunk_uniform_rope):
                head_d = head_d_base + Int32(half * 8)
            elif cutlass.const_expr(self.head_dim_pow2):
                head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
            else:
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
            if cutlass.const_expr(self.max_m_tiles == 1):
                if cutlass.const_expr(self._w12d):
                    xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[0] + h_off)
                else:
                    xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row_ptr_a[0] + h_off)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                if cutlass.const_expr(self.max_rows > 8):
                    if cutlass.const_expr(self._w12d):
                        xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_row_ptr_b[0] + h_off)
                    else:
                        xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_row_ptr_b[0] + h_off)
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                if cutlass.const_expr(self.fuse_inv_rope):
                    do_rot = (
                        chunk_in_rope
                        if cutlass.const_expr(self.chunk_uniform_rope)
                        else (head_d >= Int32(self.nope_dim))
                    )
                    if do_rot:
                        pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                        row_cs_a = cs_row_ptr_a[0]
                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(pair0) * Int64(4)
                        )
                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                        )
                        xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                        xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                        xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                        xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                        if cutlass.const_expr(self.max_rows > 8):
                            row_cs_b = cs_row_ptr_b[0]
                            bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(pair0) * Int64(4)
                            )
                            bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                            xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                            xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                            xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0],
                    acc[0, 1],
                    acc[0, 2],
                    acc[0, 3],
                    xa0,
                    xb0,
                    xa1,
                    xb1,
                    w0,
                    w1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    xa2,
                    xb2,
                    xa3,
                    xb3,
                    w2,
                    w3,
                )
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
            else:
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if cutlass.const_expr(self._w12d):
                        xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[mt] + h_off)
                    else:
                        xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row_ptr_a[mt] + h_off)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                        if cutlass.const_expr(self._w12d):
                            xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(
                                x_row_ptr_b[mt] + h_off
                            )
                        else:
                            xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(
                                x_row_ptr_b[mt] + h_off
                            )
                    if cutlass.const_expr(self.fuse_inv_rope):
                        do_rot = (
                            chunk_in_rope
                            if cutlass.const_expr(self.chunk_uniform_rope)
                            else (head_d >= Int32(self.nope_dim))
                        )
                        if do_rot:
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            row_cs_a = cs_row_ptr_a[mt]
                            c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(pair0) * Int64(4)
                            )
                            s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                            xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                            xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                            xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                row_cs_b = cs_row_ptr_b[mt]
                                bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(pair0) * Int64(4)
                                )
                                bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                                )
                                xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                                xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                                xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                                xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0],
                        acc[mt, 1],
                        acc[mt, 2],
                        acc[mt, 3],
                        xa0,
                        xb0,
                        xa1,
                        xb1,
                        w0,
                        w1,
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        xa2,
                        xb2,
                        xa3,
                        xb3,
                        w2,
                        w3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.jit
    def _load_chunk_n8(
        self,
        w_row: Int64,
        s_row: Int64,
        chunk: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        sf_g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        p0, p1, p2, p3 = _ld_weight_v4_u32(
            w_row + w_off, self._is_sm89, self.cache_hint
        )
        s_k_off = Int64(sf_g >> Int32(2)) * s_kb_stride + Int64(sf_g & Int32(3))
        s_b = _ld_global_nc_u8(s_row + s_k_off)
        return p0, p1, p2, p3, s_b

    @cute.jit
    def _k_loop_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
        cs_row_ptr_a: cute.Tensor,
        cs_row_ptr_b: cute.Tensor,
        w_row: Int64,
        s_row: Int64,
        split_chunk_base: Int32,
        warp: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        if cutlass.const_expr(self.use_u32_scale):
            pairs = self.chunks_per_warp // 2
            pair_chunk_base = split_chunk_base + warp * Int32(pairs * 2)
            tail_chunk = split_chunk_base + Int32(self.warps * pairs * 2) + warp
            shift_lo = (quad >> Int32(1)) << Int32(3)
            shift_hi = shift_lo + Int32(16)
            kb_base = pair_chunk_base >> Int32(1)
            s_ptr = s_row + Int64(kb_base) * s_kb_stride
            k_col_base = pair_chunk_base * Int32(64) + quad * Int32(16)
            w_ptr = w_row + Int64(k_col_base)

            if cutlass.const_expr(self._w12d and pairs <= 10):
                c0, c1, c2, c3 = _ld_weight_v4_u32(w_ptr, True, self.cache_hint)
                cs = _ld_scale_nc_u32(s_ptr)
                for p in cutlass.range_constexpr(pairs):
                    w_off = Int64(p * 128)
                    k_col0 = k_col_base + Int32(p * 128)
                    o0, o1, o2, o3 = _ld_weight_v4_u32(
                        w_ptr + w_off + Int64(64), True, self.cache_hint
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        c0,
                        c1,
                        c2,
                        c3,
                        _bfe_u32(cs, shift_lo),
                        k_col0,
                    )
                    s1_b = _bfe_u32(cs, shift_hi)
                    if cutlass.const_expr(p + 1 < pairs):
                        c0, c1, c2, c3 = _ld_weight_v4_u32(
                            w_ptr + w_off + Int64(128), True, self.cache_hint
                        )
                        cs = _ld_scale_nc_u32(s_ptr + Int64(p + 1) * s_kb_stride)
                    elif cutlass.const_expr(self.u32_odd_tail):
                        t0, t1, t2, t3, ts = self._load_chunk_n8(
                            w_row, s_row, tail_chunk, quad, s_kb_stride
                        )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        o0,
                        o1,
                        o2,
                        o3,
                        s1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        t0,
                        t1,
                        t2,
                        t3,
                        ts,
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
            else:
                w_buf = cute.make_rmem_tensor((4,), Uint32)
                s_buf = cute.make_rmem_tensor((1,), Uint32)
                p0, p1, p2, p3 = _ld_weight_v4_u32(w_ptr, self._is_sm89, self.cache_hint)
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = p0, p1, p2, p3
                s_buf[0] = (
                    _ld_scale_nc_u32(s_ptr)
                    if cutlass.const_expr(self._w12d)
                    else ld_global_nc_u32(s_ptr)
                )

                for pair in cutlass.range(pairs, unroll=1):
                    pair_i32 = Int32(pair)
                    w_off = Int64(pair_i32) * Int64(128)
                    k_col0 = k_col_base + pair_i32 * Int32(128)
                    o0, o1, o2, o3 = _ld_weight_v4_u32(
                        w_ptr + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    s0_b = _bfe_u32(s_buf[0], shift_lo)
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        s0_b,
                        k_col0,
                    )
                    s1_b = _bfe_u32(s_buf[0], shift_hi)
                    if cutlass.const_expr(pairs > 1):
                        if pair_i32 + Int32(1) < Int32(pairs):
                            nxt_w_off = w_off + Int64(128)
                            nxt_s_off = Int64(pair_i32 + Int32(1)) * s_kb_stride
                            n0, n1, n2, n3 = _ld_weight_v4_u32(
                                w_ptr + nxt_w_off, self._is_sm89, self.cache_hint
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = n0, n1, n2, n3
                            s_buf[0] = (
                                _ld_scale_nc_u32(s_ptr + nxt_s_off)
                                if cutlass.const_expr(self._w12d)
                                else ld_global_nc_u32(s_ptr + nxt_s_off)
                            )
                        elif cutlass.const_expr(self.u32_odd_tail):
                            t0, t1, t2, t3, ts = self._load_chunk_n8(
                                w_row, s_row, tail_chunk, quad, s_kb_stride
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = t0, t1, t2, t3
                            s_buf[0] = ts
                    elif cutlass.const_expr(self.u32_odd_tail):
                        t0, t1, t2, t3, ts = self._load_chunk_n8(
                            w_row, s_row, tail_chunk, quad, s_kb_stride
                        )
                        w_buf[0], w_buf[1], w_buf[2], w_buf[3] = t0, t1, t2, t3
                        s_buf[0] = ts
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        o0,
                        o1,
                        o2,
                        o3,
                        s1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        s_buf[0],
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
        elif cutlass.const_expr(self.chunks_per_warp == 1):
            warp_chunk_base = split_chunk_base + warp
            p0, p1, p2, p3, s_b = self._load_chunk_n8(
                w_row, s_row, warp_chunk_base, quad, s_kb_stride
            )
            self._compute_chunk_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                cs_row_ptr_a,
                cs_row_ptr_b,
                p0,
                p1,
                p2,
                p3,
                s_b,
                warp_chunk_base * Int32(64) + quad * Int32(16),
            )
        else:
            warp_chunk_base = split_chunk_base + warp * self.chunks_per_warp
            w_buf = cute.make_rmem_tensor((4,), Uint32)
            s_buf = cute.make_rmem_tensor((1,), Uint32)
            p0, p1, p2, p3, s_b = self._load_chunk_n8(
                w_row, s_row, warp_chunk_base, quad, s_kb_stride
            )
            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = p0, p1, p2, p3
            s_buf[0] = s_b
            for step in cutlass.range(self.chunks_per_warp - 1, unroll=1):
                cur_chunk = warp_chunk_base + Int32(step)
                n0, n1, n2, n3, ns = self._load_chunk_n8(
                    w_row, s_row, cur_chunk + Int32(1), quad, s_kb_stride
                )
                self._compute_chunk_n8(
                    acc,
                    x_row_ptr_a,
                    x_row_ptr_b,
                    cs_row_ptr_a,
                    cs_row_ptr_b,
                    w_buf[0],
                    w_buf[1],
                    w_buf[2],
                    w_buf[3],
                    s_buf[0],
                    cur_chunk * Int32(64) + quad * Int32(16),
                )
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = n0, n1, n2, n3
                s_buf[0] = ns
            last_chunk = warp_chunk_base + Int32(self.chunks_per_warp - 1)
            self._compute_chunk_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                cs_row_ptr_a,
                cs_row_ptr_b,
                w_buf[0],
                w_buf[1],
                w_buf[2],
                w_buf[3],
                s_buf[0],
                last_chunk * Int32(64) + quad * Int32(16),
            )

    @cute.jit
    def _compute_chunk(
        self,
        acc: cute.Tensor,
        x_row_ptr: cute.Tensor,
        cs_row_ptr: cute.Tensor,
        pa0: Uint32,
        pa1: Uint32,
        pa2: Uint32,
        pa3: Uint32,
        pb0: Uint32,
        pb1: Uint32,
        pb2: Uint32,
        pb3: Uint32,
        sa_byte: Uint32,
        sb_byte: Uint32,
        k_col: Int32,
    ):
        x_off = Int64(k_col) * Int64(2)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "f32"):
            sa = ue8m0_to_f32_sm89(sa_byte)
            sb = ue8m0_to_f32_sm89(sb_byte)
        else:
            sa = _ue8m0_to_scale(sa_byte, self._is_sm89)
            sb = _ue8m0_to_scale(sb_byte, self._is_sm89)
        is_fast = Int32(0)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "bit"):
            is_fast = _sm89_chunk_is_fast(
                sa, sb, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3
            )
        head_d_base = Int32(0)
        chunk_in_rope = False
        if cutlass.const_expr(self.chunk_uniform_rope):
            if cutlass.const_expr(self.head_dim_pow2):
                head_d_base = k_col & Int32(self.head_dim - 1)
            else:
                head_d_base = k_col % Int32(self.head_dim)
            chunk_in_rope = head_d_base >= Int32(self.nope_dim)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            pa_lo = pa0 if cutlass.const_expr(half == 0) else pa2
            pa_hi = pa1 if cutlass.const_expr(half == 0) else pa3
            pb_lo = pb0 if cutlass.const_expr(half == 0) else pb2
            pb_hi = pb1 if cutlass.const_expr(half == 0) else pb3
            if cutlass.const_expr(self.chunk_uniform_rope):
                head_d = head_d_base + Int32(half * 8)
            elif cutlass.const_expr(self.head_dim_pow2):
                head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
            else:
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
            if cutlass.const_expr(self.max_m_tiles == 1):
                # Issue L1-cached activation load before E4M3->BF16 dequant.
                if cutlass.const_expr(self._w12d):
                    x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_row_ptr[0] + h_off)
                else:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[0] + h_off)
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pb_lo, pb_hi, sb
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pb_lo, pb_hi, sb
                        )
                    else:
                        wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3 = (
                            _e4m3x16_pair_sm89_dispatch(
                                pa_lo, pa_hi, pb_lo, pb_hi, sa, sb, is_fast
                            )
                        )
                else:
                    wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4(
                        pa_lo, pa_hi, sa, False
                    )
                    wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4(
                        pb_lo, pb_hi, sb, False
                    )
                if cutlass.const_expr(self.fuse_inv_rope):
                    do_rot = (
                        chunk_in_rope
                        if cutlass.const_expr(self.chunk_uniform_rope)
                        else (head_d >= Int32(self.nope_dim))
                    )
                    if do_rot:
                        pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                        row_cs = cs_row_ptr[0]
                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                            row_cs + Int64(pair0) * Int64(4)
                        )
                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                            row_cs + Int64(self.half_rope + pair0) * Int64(4)
                        )
                        x0 = _inv_rotate_bf16x2(x0, c0, s0)
                        x1 = _inv_rotate_bf16x2(x1, c1, s1)
                        x2 = _inv_rotate_bf16x2(x2, c2, s2)
                        x3 = _inv_rotate_bf16x2(x3, c3, s3)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0],
                    acc[0, 1],
                    acc[0, 2],
                    acc[0, 3],
                    wa0,
                    wb0,
                    wa1,
                    wb1,
                    x0,
                    x1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa2,
                    wb2,
                    wa3,
                    wb3,
                    x2,
                    x3,
                )
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
            else:
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            pb_lo, pb_hi, sb
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        wa0, wa1, wa2, wa3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pa_lo, pa_hi, sa
                        )
                        wb0, wb1, wb2, wb3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            pb_lo, pb_hi, sb
                        )
                    else:
                        wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3 = (
                            _e4m3x16_pair_sm89_dispatch(
                                pa_lo, pa_hi, pb_lo, pb_hi, sa, sb, is_fast
                            )
                        )
                else:
                    wa0, wa1, wa2, wa3 = _e4m3x8_scaled_to_bf16x2x4(
                        pa_lo, pa_hi, sa, False
                    )
                    wb0, wb1, wb2, wb3 = _e4m3x8_scaled_to_bf16x2x4(
                        pb_lo, pb_hi, sb, False
                    )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if cutlass.const_expr(self._w12d):
                        x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_row_ptr[mt] + h_off)
                    else:
                        x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_ptr[mt] + h_off)
                    if cutlass.const_expr(self.fuse_inv_rope):
                        do_rot = (
                            chunk_in_rope
                            if cutlass.const_expr(self.chunk_uniform_rope)
                            else (head_d >= Int32(self.nope_dim))
                        )
                        if do_rot:
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            row_cs = cs_row_ptr[mt]
                            c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                row_cs + Int64(pair0) * Int64(4)
                            )
                            s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                row_cs + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            x0 = _inv_rotate_bf16x2(x0, c0, s0)
                            x1 = _inv_rotate_bf16x2(x1, c1, s1)
                            x2 = _inv_rotate_bf16x2(x2, c2, s2)
                            x3 = _inv_rotate_bf16x2(x3, c3, s3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0],
                        acc[mt, 1],
                        acc[mt, 2],
                        acc[mt, 3],
                        wa0,
                        wb0,
                        wa1,
                        wb1,
                        x0,
                        x1,
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa2,
                        wb2,
                        wa3,
                        wb3,
                        x2,
                        x3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.jit
    def _load_chunk(
        self,
        w_row_a: Int64,
        w_row_b: Int64,
        s_row_a: Int64,
        s_row_b: Int64,
        chunk: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        sf_g = chunk * Int32(2) + (quad >> Int32(1))
        w_off = Int64(k_col)
        pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
            w_row_a + w_off, self._is_sm89, self.cache_hint
        )
        pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
            w_row_b + w_off, self._is_sm89, self.cache_hint
        )
        s_k_off = Int64(sf_g >> Int32(2)) * s_kb_stride + Int64(sf_g & Int32(3))
        sa_b = _ld_global_nc_u8(s_row_a + s_k_off)
        sb_b = _ld_global_nc_u8(s_row_b + s_k_off)
        return pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b

    @cute.jit
    def _k_loop(
        self,
        acc: cute.Tensor,
        x_row_ptr: cute.Tensor,
        cs_row_ptr: cute.Tensor,
        w_row_a: Int64,
        w_row_b: Int64,
        s_row_a: Int64,
        s_row_b: Int64,
        split_chunk_base: Int32,
        warp: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        if cutlass.const_expr(self.use_u32_scale):
            # Paired 2-chunk (128-K) ping-pong 2-stage pipeline with u32 scale loads
            # and optional balanced odd tail chunk on SM89.
            pairs = self.chunks_per_warp // 2
            pair_chunk_base = split_chunk_base + warp * Int32(pairs * 2)
            tail_chunk = split_chunk_base + Int32(self.warps * pairs * 2) + warp
            shift_lo = (quad >> Int32(1)) << Int32(3)
            shift_hi = shift_lo + Int32(16)
            kb_base = pair_chunk_base >> Int32(1)
            s_ptr_a = s_row_a + Int64(kb_base) * s_kb_stride
            s_ptr_b = s_row_b + Int64(kb_base) * s_kb_stride
            k_col_base = pair_chunk_base * Int32(64) + quad * Int32(16)
            w_ptr_a = w_row_a + Int64(k_col_base)
            w_ptr_b = w_row_b + Int64(k_col_base)

            if cutlass.const_expr(self._w12d and pairs <= 10):
                ca0, ca1, ca2, ca3 = _ld_weight_v4_u32(w_ptr_a, True, self.cache_hint)
                cb0, cb1, cb2, cb3 = _ld_weight_v4_u32(w_ptr_b, True, self.cache_hint)
                csa = _ld_scale_nc_u32(s_ptr_a)
                csb = _ld_scale_nc_u32(s_ptr_b)
                for p in cutlass.range_constexpr(pairs):
                    w_off = Int64(p * 128)
                    k_col0 = k_col_base + Int32(p * 128)
                    oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                        w_ptr_a + w_off + Int64(64), True, self.cache_hint
                    )
                    ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                        w_ptr_b + w_off + Int64(64), True, self.cache_hint
                    )
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        ca0,
                        ca1,
                        ca2,
                        ca3,
                        cb0,
                        cb1,
                        cb2,
                        cb3,
                        _bfe_u32(csa, shift_lo),
                        _bfe_u32(csb, shift_lo),
                        k_col0,
                    )
                    sa1_b = _bfe_u32(csa, shift_hi)
                    sb1_b = _bfe_u32(csb, shift_hi)
                    if cutlass.const_expr(p + 1 < pairs):
                        nxt_w_off = w_off + Int64(128)
                        nxt_s_off = Int64(p + 1) * s_kb_stride
                        ca0, ca1, ca2, ca3 = _ld_weight_v4_u32(
                            w_ptr_a + nxt_w_off, True, self.cache_hint
                        )
                        cb0, cb1, cb2, cb3 = _ld_weight_v4_u32(
                            w_ptr_b + nxt_w_off, True, self.cache_hint
                        )
                        csa = _ld_scale_nc_u32(s_ptr_a + nxt_s_off)
                        csb = _ld_scale_nc_u32(s_ptr_b + nxt_s_off)
                    elif cutlass.const_expr(self.u32_odd_tail):
                        (
                            ta0,
                            ta1,
                            ta2,
                            ta3,
                            tb0,
                            tb1,
                            tb2,
                            tb3,
                            tsa,
                            tsb,
                        ) = self._load_chunk(
                            w_row_a,
                            w_row_b,
                            s_row_a,
                            s_row_b,
                            tail_chunk,
                            quad,
                            s_kb_stride,
                        )
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        oa0,
                        oa1,
                        oa2,
                        oa3,
                        ob0,
                        ob1,
                        ob2,
                        ob3,
                        sa1_b,
                        sb1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        ta0,
                        ta1,
                        ta2,
                        ta3,
                        tb0,
                        tb1,
                        tb2,
                        tb3,
                        tsa,
                        tsb,
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
            else:
                w_buf = cute.make_rmem_tensor((8,), Uint32)
                s_buf = cute.make_rmem_tensor((2,), Uint32)
                pa0, pa1, pa2, pa3 = _ld_weight_v4_u32(
                    w_ptr_a, self._is_sm89, self.cache_hint
                )
                pb0, pb1, pb2, pb3 = _ld_weight_v4_u32(
                    w_ptr_b, self._is_sm89, self.cache_hint
                )
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = pa0, pa1, pa2, pa3
                w_buf[4], w_buf[5], w_buf[6], w_buf[7] = pb0, pb1, pb2, pb3
                s_buf[0] = (
                    _ld_scale_nc_u32(s_ptr_a)
                    if cutlass.const_expr(self._w12d)
                    else ld_global_nc_u32(s_ptr_a)
                )
                s_buf[1] = (
                    _ld_scale_nc_u32(s_ptr_b)
                    if cutlass.const_expr(self._w12d)
                    else ld_global_nc_u32(s_ptr_b)
                )

                for pair in cutlass.range(pairs, unroll=1):
                    pair_i32 = Int32(pair)
                    w_off = Int64(pair_i32) * Int64(128)
                    k_col0 = k_col_base + pair_i32 * Int32(128)
                    oa0, oa1, oa2, oa3 = _ld_weight_v4_u32(
                        w_ptr_a + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    ob0, ob1, ob2, ob3 = _ld_weight_v4_u32(
                        w_ptr_b + w_off + Int64(64), self._is_sm89, self.cache_hint
                    )
                    sa0_b = _bfe_u32(s_buf[0], shift_lo)
                    sb0_b = _bfe_u32(s_buf[1], shift_lo)
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        w_buf[4],
                        w_buf[5],
                        w_buf[6],
                        w_buf[7],
                        sa0_b,
                        sb0_b,
                        k_col0,
                    )
                    sa1_b = _bfe_u32(s_buf[0], shift_hi)
                    sb1_b = _bfe_u32(s_buf[1], shift_hi)
                    if cutlass.const_expr(pairs > 1):
                        if pair_i32 + Int32(1) < Int32(pairs):
                            nxt_w_off = w_off + Int64(128)
                            nxt_s_off = Int64(pair_i32 + Int32(1)) * s_kb_stride
                            na0, na1, na2, na3 = _ld_weight_v4_u32(
                                w_ptr_a + nxt_w_off, self._is_sm89, self.cache_hint
                            )
                            nb0, nb1, nb2, nb3 = _ld_weight_v4_u32(
                                w_ptr_b + nxt_w_off, self._is_sm89, self.cache_hint
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = na0, na1, na2, na3
                            w_buf[4], w_buf[5], w_buf[6], w_buf[7] = nb0, nb1, nb2, nb3
                            s_buf[0] = (
                                _ld_scale_nc_u32(s_ptr_a + nxt_s_off)
                                if cutlass.const_expr(self._w12d)
                                else ld_global_nc_u32(s_ptr_a + nxt_s_off)
                            )
                            s_buf[1] = (
                                _ld_scale_nc_u32(s_ptr_b + nxt_s_off)
                                if cutlass.const_expr(self._w12d)
                                else ld_global_nc_u32(s_ptr_b + nxt_s_off)
                            )
                        elif cutlass.const_expr(self.u32_odd_tail):
                            (
                                ta0,
                                ta1,
                                ta2,
                                ta3,
                                tb0,
                                tb1,
                                tb2,
                                tb3,
                                tsa,
                                tsb,
                            ) = self._load_chunk(
                                w_row_a,
                                w_row_b,
                                s_row_a,
                                s_row_b,
                                tail_chunk,
                                quad,
                                s_kb_stride,
                            )
                            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = ta0, ta1, ta2, ta3
                            w_buf[4], w_buf[5], w_buf[6], w_buf[7] = tb0, tb1, tb2, tb3
                            s_buf[0], s_buf[1] = tsa, tsb
                    elif cutlass.const_expr(self.u32_odd_tail):
                        (
                            ta0,
                            ta1,
                            ta2,
                            ta3,
                            tb0,
                            tb1,
                            tb2,
                            tb3,
                            tsa,
                            tsb,
                        ) = self._load_chunk(
                            w_row_a,
                            w_row_b,
                            s_row_a,
                            s_row_b,
                            tail_chunk,
                            quad,
                            s_kb_stride,
                        )
                        w_buf[0], w_buf[1], w_buf[2], w_buf[3] = ta0, ta1, ta2, ta3
                        w_buf[4], w_buf[5], w_buf[6], w_buf[7] = tb0, tb1, tb2, tb3
                        s_buf[0], s_buf[1] = tsa, tsb
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        oa0,
                        oa1,
                        oa2,
                        oa3,
                        ob0,
                        ob1,
                        ob2,
                        ob3,
                        sa1_b,
                        sb1_b,
                        k_col0 + Int32(64),
                    )
                if cutlass.const_expr(self.u32_odd_tail):
                    self._compute_chunk(
                        acc,
                        x_row_ptr,
                        cs_row_ptr,
                        w_buf[0],
                        w_buf[1],
                        w_buf[2],
                        w_buf[3],
                        w_buf[4],
                        w_buf[5],
                        w_buf[6],
                        w_buf[7],
                        s_buf[0],
                        s_buf[1],
                        tail_chunk * Int32(64) + quad * Int32(16),
                    )
        elif cutlass.const_expr(self.chunks_per_warp == 1):
            warp_chunk_base = split_chunk_base + warp
            pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b = self._load_chunk(
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                warp_chunk_base,
                quad,
                s_kb_stride,
            )
            self._compute_chunk(
                acc,
                x_row_ptr,
                cs_row_ptr,
                pa0,
                pa1,
                pa2,
                pa3,
                pb0,
                pb1,
                pb2,
                pb3,
                sa_b,
                sb_b,
                warp_chunk_base * Int32(64) + quad * Int32(16),
            )
        else:
            warp_chunk_base = split_chunk_base + warp * self.chunks_per_warp
            w_buf = cute.make_rmem_tensor((8,), Uint32)
            s_buf = cute.make_rmem_tensor((2,), Uint32)
            pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_b, sb_b = self._load_chunk(
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                warp_chunk_base,
                quad,
                s_kb_stride,
            )
            w_buf[0], w_buf[1], w_buf[2], w_buf[3] = pa0, pa1, pa2, pa3
            w_buf[4], w_buf[5], w_buf[6], w_buf[7] = pb0, pb1, pb2, pb3
            s_buf[0], s_buf[1] = sa_b, sb_b
            for step in cutlass.range(self.chunks_per_warp - 1, unroll=1):
                cur_chunk = warp_chunk_base + Int32(step)
                na0, na1, na2, na3, nb0, nb1, nb2, nb3, nsa, nsb = self._load_chunk(
                    w_row_a,
                    w_row_b,
                    s_row_a,
                    s_row_b,
                    cur_chunk + Int32(1),
                    quad,
                    s_kb_stride,
                )
                self._compute_chunk(
                    acc,
                    x_row_ptr,
                    cs_row_ptr,
                    w_buf[0],
                    w_buf[1],
                    w_buf[2],
                    w_buf[3],
                    w_buf[4],
                    w_buf[5],
                    w_buf[6],
                    w_buf[7],
                    s_buf[0],
                    s_buf[1],
                    cur_chunk * Int32(64) + quad * Int32(16),
                )
                w_buf[0], w_buf[1], w_buf[2], w_buf[3] = na0, na1, na2, na3
                w_buf[4], w_buf[5], w_buf[6], w_buf[7] = nb0, nb1, nb2, nb3
                s_buf[0], s_buf[1] = nsa, nsb
            last_chunk = warp_chunk_base + Int32(self.chunks_per_warp - 1)
            self._compute_chunk(
                acc,
                x_row_ptr,
                cs_row_ptr,
                w_buf[0],
                w_buf[1],
                w_buf[2],
                w_buf[3],
                w_buf[4],
                w_buf[5],
                w_buf[6],
                w_buf[7],
                s_buf[0],
                s_buf[1],
                last_chunk * Int32(64) + quad * Int32(16),
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        positions: cute.Tensor,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        gn_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        g_idx = Int32(gn_tile) // Int32(self.n_blocks_per_group)
        n_local = Int32(gn_tile) - g_idx * Int32(self.n_blocks_per_group)
        first_n = n_local * Int32(self.n_per_cta)

        w_base = Int64(w_u8.toint()) + Int64(g_idx) * Int64(self.w_group_bytes)
        x_base = Int64(x.toint()) + Int64(g_idx) * Int64(self.k * 2)
        x_row_bytes = Int64(self.groups * self.k * 2)
        cs_base = Int64(cos_sin.toint())

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        s_kb_stride = Int64(512)
        s_base = Int64(s_u8.toint()) + Int64(g_idx) * Int64(self.s_group_bytes)
        if cutlass.const_expr(self._is_sm89):
            if s_is_linear != Int32(0):
                s_kb_stride = Int64(4)
                s_base = Int64(s_u8.toint()) + Int64(g_idx) * Int64(
                    self.rank * self.sf_k
                )

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.n_per_cta == 8):
            row_w = cutlass.min(first_n + group, Int32(self.rank - 1))
            w_row = w_base + Int64(row_w) * Int64(self.k)
            s_row = s_base + _f8_128x4_row_base(row_w, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row = s_base + Int64(row_w) * Int64(self.sf_k)
            x_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            x_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            cs_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            cs_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok_a = cutlass.min(Int32(mt * 16) + group, rows - 1)
                tok_b = cutlass.min(Int32(mt * 16 + 8) + group, rows - 1)
                x_row_ptr_a[mt] = x_base + Int64(tok_a) * x_row_bytes
                x_row_ptr_b[mt] = x_base + Int64(tok_b) * x_row_bytes
                if cutlass.const_expr(self.fuse_inv_rope):
                    pos_a = Int64(positions[tok_a])
                    pos_b = Int64(positions[tok_b])
                    cs_row_ptr_a[mt] = cs_base + pos_a * cos_sin_stride * Int64(4)
                    cs_row_ptr_b[mt] = cs_base + pos_b * cos_sin_stride * Int64(4)
                else:
                    cs_row_ptr_a[mt] = Int64(0)
                    cs_row_ptr_b[mt] = Int64(0)
            self._k_loop_n8(
                acc,
                x_row_ptr_a,
                x_row_ptr_b,
                cs_row_ptr_a,
                cs_row_ptr_b,
                w_row,
                s_row,
                split_chunk_base,
                warp,
                quad,
                s_kb_stride,
            )
        else:
            row_a = cutlass.min(first_n + group, Int32(self.rank - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.rank - 1))
            w_row_a = w_base + Int64(row_a) * Int64(self.k)
            w_row_b = w_base + Int64(row_b) * Int64(self.k)
            s_row_a = s_base + _f8_128x4_row_base(row_a, self.k_blocks4)
            s_row_b = s_base + _f8_128x4_row_base(row_b, self.k_blocks4)
            if cutlass.const_expr(self._is_sm89):
                if s_is_linear != Int32(0):
                    s_row_a = s_base + Int64(row_a) * Int64(self.sf_k)
                    s_row_b = s_base + Int64(row_b) * Int64(self.sf_k)
            x_row_ptr = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            cs_row_ptr = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                x_row_ptr[mt] = x_base + Int64(token) * x_row_bytes
                if cutlass.const_expr(self.fuse_inv_rope):
                    pos = Int64(positions[token])
                    cs_row_ptr[mt] = cs_base + pos * cos_sin_stride * Int64(4)
                else:
                    cs_row_ptr[mt] = Int64(0)
            self._k_loop(
                acc,
                x_row_ptr,
                cs_row_ptr,
                w_row_a,
                w_row_b,
                s_row_a,
                s_row_b,
                split_chunk_base,
                warp,
                quad,
                s_kb_stride,
            )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        if cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                wbase = (mt * self.warps + warp) * 4
                for e in cutlass.range_constexpr(4):
                    partials[(wbase + e) * _LANES + lane] = acc[mt, e]
            cute.arch.sync_threads()

        g_col_base = g_idx * Int32(self.rank)
        if cutlass.const_expr(self.split_k == 1):
            if cutlass.const_expr(self.n_per_cta == 8):
                f0 = first_n + quad * Int32(2)
                f1 = f0 + Int32(1)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        t0 = (
                            acc[mt, 0]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t1 = (
                            acc[mt, 1]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t2 = (
                            acc[mt, 2]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        t3 = (
                            acc[mt, 3]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                wbase = (mt * self.warps + w_i) * 4
                                t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                        r_lo = Int32(mt * 16) + group
                        if r_lo < rows:
                            if f0 < Int32(self.rank):
                                out[
                                    Int64(r_lo) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f0)
                                ] = t0.to(BFloat16)
                            if f1 < Int32(self.rank):
                                out[
                                    Int64(r_lo) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + f1)
                                ] = t1.to(BFloat16)
                        if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                            r_hi = r_lo + Int32(8)
                            if r_hi < rows:
                                if f0 < Int32(self.rank):
                                    out[
                                        Int64(r_hi) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f0)
                                    ] = t2.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[
                                        Int64(r_hi) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f1)
                                    ] = t3.to(BFloat16)
            else:
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        for e in cutlass.range_constexpr(4):
                            total = (
                                acc[mt, e]
                                if cutlass.const_expr(self.warps == 1)
                                else Float32(0.0)
                            )
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    total = (
                                        total
                                        + partials[
                                            ((mt * self.warps + w_i) * 4 + e) * _LANES
                                            + lane
                                        ]
                                    )
                            feature = first_n + group + (8 if e >= 2 else 0)
                            row = Int32(mt * 8) + quad * 2 + (e % 2)
                            if feature < self.rank and row < rows:
                                out[
                                    Int64(row) * Int64(self.total_out_cols)
                                    + Int64(g_col_base + feature)
                                ] = total.to(BFloat16)
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(gn_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w_i in cutlass.range_constexpr(self.warps):
                            wbase = (mt * self.warps + w_i) * 4
                            t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                            t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                            t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                            t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                    vaddr = scratch_base + (
                        sbase + Int64((mt * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(gn_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(gn_tile) * self.split_k * tile_elems
                if cutlass.const_expr(self.n_per_cta == 8):
                    f0 = first_n + quad * Int32(2)
                    f1 = f0 + Int32(1)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((mt * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            r_lo = Int32(mt * 16) + group
                            if r_lo < rows:
                                if f0 < Int32(self.rank):
                                    out[
                                        Int64(r_lo) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f0)
                                    ] = s0.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[
                                        Int64(r_lo) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f1)
                                    ] = s1.to(BFloat16)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                if r_hi < rows:
                                    if f0 < Int32(self.rank):
                                        out[
                                            Int64(r_hi) * Int64(self.total_out_cols)
                                            + Int64(g_col_base + f0)
                                        ] = s2.to(BFloat16)
                                    if f1 < Int32(self.rank):
                                        out[
                                            Int64(r_hi) * Int64(self.total_out_cols)
                                            + Int64(g_col_base + f1)
                                        ] = s3.to(BFloat16)
                else:
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            s0 = Float32(0.0)
                            s1 = Float32(0.0)
                            s2 = Float32(0.0)
                            s3 = Float32(0.0)
                            lane_off = Int64((mt * _LANES + lane) * 4)
                            for sp in cutlass.range_constexpr(self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            f_lo = first_n + group
                            f_hi = first_n + group + 8
                            r0 = Int32(mt * 8) + quad * 2
                            r1 = r0 + 1
                            if f_lo < self.rank:
                                if r0 < rows:
                                    out[
                                        Int64(r0) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_lo)
                                    ] = s0.to(BFloat16)
                                if r1 < rows:
                                    out[
                                        Int64(r1) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_lo)
                                    ] = s1.to(BFloat16)
                            if f_hi < self.rank:
                                if r0 < rows:
                                    out[
                                        Int64(r0) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_hi)
                                    ] = s2.to(BFloat16)
                                if r1 < rows:
                                    out[
                                        Int64(r1) * Int64(self.total_out_cols)
                                        + Int64(g_col_base + f_hi)
                                    ] = s3.to(BFloat16)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


class GroupedWoaStreamKTCGemvKernel:
    """Wave-exact SM89 BN=8 Stream-K grouped MXFP8 A16 TC-GEMV (+ optional inv-RoPE).

    Eliminates SM underutilization (64 CTAs on 114 SMs = 56%) by launching exact
    multiples of SM count (114 / 228 CTAs) across ``total_n_blocks * (group_width // 64)``
    work chunks using paired 128-K ``u32`` scale loads, pure read-only activation
    loads, hoisted chunk-uniform inv-RoPE, zero-atomic ``contrib == 1`` epilogue,
    and self-resetting GPU-scope boundary flags (CUDA-graph safe).
    """

    def __init__(
        self,
        groups: int,
        rank: int,
        group_width: int,
        max_rows: int = 8,
        num_ctas: int = 114,
        warps: int = 8,
        fuse_inv_rope: bool = False,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        positions_dtype: str = "int64",
        sm89_dequant: str = "f32",
        cache_hint: str = "stream",
    ):
        self.groups = int(groups)
        self.rank = int(rank)
        self.k = int(group_width)
        if self.k <= 0 or self.k % 64 != 0:
            raise ValueError(
                f"GroupedWoaStreamKTCGemvKernel requires group_width % 64 == 0, got {self.k}"
            )
        if sm89_dequant not in ("f32", "bit_nv", "bit"):
            raise ValueError(f"unsupported sm89_dequant {sm89_dequant!r}")
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.sm89_dequant = str(sm89_dequant)
        self.cache_hint = str(cache_hint)
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 15) // 16
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.half_rope = self.rope_dim // 2
        self.positions_is_i64 = positions_dtype == "int64"
        self.total_out_cols = self.groups * self.rank
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        self.s_group_bytes = ((self.rank + 127) // 128) * self.k_blocks4 * 512
        self.w_group_bytes = self.rank * self.k
        self._is_sm89 = target_is_pre_hopper()
        self.head_dim_pow2 = (
            self.head_dim > 0 and (self.head_dim & (self.head_dim - 1)) == 0
        )
        self.chunk_uniform_rope = (
            self.fuse_inv_rope and self.nope_dim % 16 == 0 and self.rope_dim % 16 == 0
        )
        self.use_paired_u32 = self.k % 128 == 0
        (
            self.n_blocks_per_group,
            self.total_n_blocks,
            self.total_chunks,
            self.eff_ctas,
            self.q,
            self.r,
            self.max_contrib,
        ) = _woa_streamk_geometry(self.groups, self.rank, self.k, int(num_ctas))
        self.r_end = self.r * (self.q + 1)
        self.warps = max(1, min(int(warps), 8))

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        positions: cute.Pointer,
        cos_sin: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            cute.make_tensor(positions, cute.make_layout((Int64(1) << Int64(30),))),
            cos_sin,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            cos_sin_stride,
            s_is_linear,
        ).launch(
            grid=(self.eff_ctas, 1, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _owner_cta(self, work_idx: Int32) -> Int32:
        if cutlass.const_expr(self.r == 0):
            return work_idx // Int32(self.q)
        hi_cta = work_idx // Int32(self.q + 1)
        lo_cta = Int32(self.r) + (work_idx - Int32(self.r_end)) // Int32(self.q)
        return hi_cta if work_idx < Int32(self.r_end) else lo_cta

    @cute.jit
    def _load_chunk_n8(
        self,
        w_row: Int64,
        s_row: Int64,
        chunk: Int32,
        quad: Int32,
        s_kb_stride: Int64,
    ):
        k_col = chunk * Int32(64) + quad * Int32(16)
        sf_g = chunk * Int32(2) + (quad >> Int32(1))
        p0, p1, p2, p3 = _ld_weight_v4_u32(
            w_row + Int64(k_col), self._is_sm89, self.cache_hint
        )
        s_k_off = Int64(sf_g >> Int32(2)) * s_kb_stride + Int64(sf_g & Int32(3))
        s_b = _ld_global_nc_u8(s_row + s_k_off)
        return p0, p1, p2, p3, s_b

    @cute.jit
    def _compute_chunk_n8(
        self,
        acc: cute.Tensor,
        x_row_ptr_a: cute.Tensor,
        x_row_ptr_b: cute.Tensor,
        cs_row_ptr_a: cute.Tensor,
        cs_row_ptr_b: cute.Tensor,
        x_group_off: Int64,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        s_byte: Uint32,
        k_col: Int32,
    ):
        x_off = x_group_off + Int64(k_col) * Int64(2)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "f32"):
            s_sc = ue8m0_to_f32_sm89(s_byte)
        else:
            s_sc = _ue8m0_to_scale(s_byte, self._is_sm89)
        is_fast = Int32(0)
        if cutlass.const_expr(self._is_sm89 and self.sm89_dequant == "bit"):
            is_fast = _sm89_chunk_is_fast(
                s_sc, s_sc, p0, p1, p2, p3, p0, p1, p2, p3
            )
        head_d_base = Int32(0)
        chunk_in_rope = False
        if cutlass.const_expr(self.chunk_uniform_rope):
            if cutlass.const_expr(self.head_dim_pow2):
                head_d_base = k_col & Int32(self.head_dim - 1)
            else:
                head_d_base = k_col % Int32(self.head_dim)
            chunk_in_rope = head_d_base >= Int32(self.nope_dim)
        for half in cutlass.range_constexpr(2):
            h_off = x_off + Int64(half * 16)
            p_lo = p0 if cutlass.const_expr(half == 0) else p2
            p_hi = p1 if cutlass.const_expr(half == 0) else p3
            if cutlass.const_expr(self.chunk_uniform_rope):
                head_d = head_d_base + Int32(half * 8)
            elif cutlass.const_expr(self.head_dim_pow2):
                head_d = (k_col + Int32(half * 8)) & Int32(self.head_dim - 1)
            else:
                head_d = (k_col + Int32(half * 8)) % Int32(self.head_dim)
            if cutlass.const_expr(self.max_m_tiles == 1):
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[0] + h_off)
                xb0 = Uint32(0)
                xb1 = Uint32(0)
                xb2 = Uint32(0)
                xb3 = Uint32(0)
                if cutlass.const_expr(self.max_rows > 8):
                    xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_row_ptr_b[0] + h_off)
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                if cutlass.const_expr(self.fuse_inv_rope):
                    do_rot = (
                        chunk_in_rope
                        if cutlass.const_expr(self.chunk_uniform_rope)
                        else (head_d >= Int32(self.nope_dim))
                    )
                    if do_rot:
                        pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                        row_cs_a = cs_row_ptr_a[0]
                        c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(pair0) * Int64(4)
                        )
                        s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                            row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                        )
                        xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                        xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                        xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                        xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                        if cutlass.const_expr(self.max_rows > 8):
                            row_cs_b = cs_row_ptr_b[0]
                            bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(pair0) * Int64(4)
                            )
                            bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                            xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                            xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                            xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                    xa0, xb0, xa1, xb1, w0, w1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, xa2, xb2, xa3, xb3, w2, w3,
                )
                acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = a0, a1, a2, a3
            else:
                if cutlass.const_expr(self._is_sm89):
                    if cutlass.const_expr(self.sm89_dequant == "f32"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_f32(
                            p_lo, p_hi, s_sc
                        )
                    elif cutlass.const_expr(self.sm89_dequant == "bit_nv"):
                        w0, w1, w2, w3 = e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
                            p_lo, p_hi, s_sc
                        )
                    else:
                        w0, w1, w2, w3 = _e4m3x8_sm89_single_dispatch(
                            p_lo, p_hi, s_sc, is_fast
                        )
                else:
                    w0, w1, w2, w3 = _e4m3x8_scaled_to_bf16x2x4(
                        p_lo, p_hi, s_sc, False
                    )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_row_ptr_a[mt] + h_off)
                    xb0 = Uint32(0)
                    xb1 = Uint32(0)
                    xb2 = Uint32(0)
                    xb3 = Uint32(0)
                    if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                        xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_row_ptr_b[mt] + h_off)
                    if cutlass.const_expr(self.fuse_inv_rope):
                        do_rot = (
                            chunk_in_rope
                            if cutlass.const_expr(self.chunk_uniform_rope)
                            else (head_d >= Int32(self.nope_dim))
                        )
                        if do_rot:
                            pair0 = (head_d - Int32(self.nope_dim)) >> Int32(1)
                            row_cs_a = cs_row_ptr_a[mt]
                            c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(pair0) * Int64(4)
                            )
                            s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                row_cs_a + Int64(self.half_rope + pair0) * Int64(4)
                            )
                            xa0 = _inv_rotate_bf16x2(xa0, c0, s0)
                            xa1 = _inv_rotate_bf16x2(xa1, c1, s1)
                            xa2 = _inv_rotate_bf16x2(xa2, c2, s2)
                            xa3 = _inv_rotate_bf16x2(xa3, c3, s3)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                row_cs_b = cs_row_ptr_b[mt]
                                bc0, bc1, bc2, bc3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(pair0) * Int64(4)
                                )
                                bs0, bs1, bs2, bs3 = _ld_global_nc_v4_f32(
                                    row_cs_b + Int64(self.half_rope + pair0) * Int64(4)
                                )
                                xb0 = _inv_rotate_bf16x2(xb0, bc0, bs0)
                                xb1 = _inv_rotate_bf16x2(xb1, bc1, bs1)
                                xb2 = _inv_rotate_bf16x2(xb2, bc2, bs2)
                                xb3 = _inv_rotate_bf16x2(xb3, bc3, bs3)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3],
                        xa0, xb0, xa1, xb1, w0, w1,
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa2, xb2, xa3, xb3, w2, w3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        positions: cute.Tensor,
        cos_sin_ptr: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        cos_sin_stride: Int64,
        s_is_linear: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cid_raw, _, _ = cute.arch.block_idx()
        cid = Int32(cid_raw)
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4

        x_base = Int64(x_ptr.toint())
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        cs_base = Int64(cos_sin_ptr.toint())
        x_tok_bytes = Int64(self.groups * self.k) * Int64(2)
        cs_row_bytes = cos_sin_stride * Int64(4)

        x_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        x_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        cs_row_ptr_a = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        cs_row_ptr_b = cute.make_rmem_tensor((self.max_m_tiles,), Int64)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            tok_a = cutlass.min(Int32(mt * 16) + group, rows - Int32(1))
            tok_b = cutlass.min(Int32(mt * 16 + 8) + group, rows - Int32(1))
            x_row_ptr_a[mt] = x_base + Int64(tok_a) * x_tok_bytes
            x_row_ptr_b[mt] = x_base + Int64(tok_b) * x_tok_bytes
            if cutlass.const_expr(self.fuse_inv_rope):
                pos_a = Int64(positions[tok_a])
                pos_b = Int64(positions[tok_b])
                cs_row_ptr_a[mt] = cs_base + pos_a * cs_row_bytes
                cs_row_ptr_b[mt] = cs_base + pos_b * cs_row_bytes
            else:
                cs_row_ptr_a[mt] = cs_base
                cs_row_ptr_b[mt] = cs_base

        s_kb_stride = Int64(512)
        if s_is_linear != Int32(0):
            s_kb_stride = Int64(4)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        last_flag = storage.last.get_tensor(cute.make_layout((1,)))

        if cutlass.const_expr(self.r == 0):
            start_idx = cid * Int32(self.q)
            end_idx = start_idx + Int32(self.q)
        else:
            start_idx = (
                cid * Int32(self.q + 1)
                if cid < Int32(self.r)
                else Int32(self.r_end) + (cid - Int32(self.r)) * Int32(self.q)
            )
            end_idx = start_idx + (
                Int32(self.q + 1) if cid < Int32(self.r) else Int32(self.q)
            )

        tile_elems = self.max_m_tiles * 128
        scratch_base = Int64(scratch.toint())
        flags_base = Int64(flags.toint())
        quad_off = quad * Int32(16)
        shift_lo = (quad >> Int32(1)) << Int32(3)
        shift_hi = shift_lo + Int32(16)

        cur_idx = start_idx
        while cur_idx < end_idx:
            tile = cur_idx // Int32(self.total_chunks)
            tile_base = tile * Int32(self.total_chunks)
            tile_end = tile_base + Int32(self.total_chunks)
            seg_end = cutlass.min(end_idx, tile_end)
            c_start = cur_idx - tile_base
            c_end = seg_end - tile_base

            g_idx = tile // Int32(self.n_blocks_per_group)
            n_blk = tile % Int32(self.n_blocks_per_group)
            first_n = n_blk * Int32(8)
            g_col_base = g_idx * Int32(self.rank)
            x_group_off = Int64(g_idx) * Int64(self.k) * Int64(2)

            row_w = cutlass.min(first_n + group, Int32(self.rank - 1))
            w_row = (
                w_base
                + Int64(g_idx) * Int64(self.w_group_bytes)
                + Int64(row_w) * Int64(self.k)
            )
            s_row = (
                s_base
                + Int64(g_idx) * Int64(self.s_group_bytes)
                + _f8_128x4_row_base(row_w, self.k_blocks4)
            )
            if s_is_linear != Int32(0):
                s_row = (
                    s_base
                    + Int64(g_idx) * Int64(self.rank * self.sf_k)
                    + Int64(row_w) * Int64(self.sf_k)
                )

            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[mt, e] = Float32(0.0)

            if cutlass.const_expr(self.use_paired_u32):
                rem_start = c_start + (c_start & Int32(1))
                num_pairs = (c_end - rem_start) >> Int32(1)
                pair_base = rem_start >> Int32(1)
                p_idx = warp
                if p_idx < num_pairs:
                    kb = pair_base + p_idx
                    k_col0 = kb * Int32(128) + quad_off
                    c0, c1, c2, c3 = _ld_weight_v4_u32(
                        w_row + Int64(k_col0), self._is_sm89, self.cache_hint
                    )
                    cs = _ld_scale_nc_u32(s_row + Int64(kb) * s_kb_stride)
                    nxt_p = p_idx + Int32(self.warps)
                    while nxt_p < num_pairs:
                        o0, o1, o2, o3 = _ld_weight_v4_u32(
                            w_row + Int64(k_col0) + Int64(64),
                            self._is_sm89,
                            self.cache_hint,
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cs_row_ptr_a,
                            cs_row_ptr_b,
                            x_group_off,
                            c0,
                            c1,
                            c2,
                            c3,
                            _bfe_u32(cs, shift_lo),
                            k_col0,
                        )
                        s_hi = _bfe_u32(cs, shift_hi)
                        n_kb = pair_base + nxt_p
                        nk_col0 = n_kb * Int32(128) + quad_off
                        c0, c1, c2, c3 = _ld_weight_v4_u32(
                            w_row + Int64(nk_col0), self._is_sm89, self.cache_hint
                        )
                        cs = _ld_scale_nc_u32(s_row + Int64(n_kb) * s_kb_stride)
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cs_row_ptr_a,
                            cs_row_ptr_b,
                            x_group_off,
                            o0,
                            o1,
                            o2,
                            o3,
                            s_hi,
                            k_col0 + Int32(64),
                        )
                        k_col0 = nk_col0
                        nxt_p = nxt_p + Int32(self.warps)
                    o0, o1, o2, o3 = _ld_weight_v4_u32(
                        w_row + Int64(k_col0) + Int64(64),
                        self._is_sm89,
                        self.cache_hint,
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        c0,
                        c1,
                        c2,
                        c3,
                        _bfe_u32(cs, shift_lo),
                        k_col0,
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        o0,
                        o1,
                        o2,
                        o3,
                        _bfe_u32(cs, shift_hi),
                        k_col0 + Int32(64),
                    )
                if (c_start & Int32(1)) != Int32(0) and warp == Int32(0):
                    hp0, hp1, hp2, hp3, hsb = self._load_chunk_n8(
                        w_row, s_row, c_start, quad, s_kb_stride
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        hp0,
                        hp1,
                        hp2,
                        hp3,
                        hsb,
                        c_start * Int32(64) + quad_off,
                    )
                if ((c_end - rem_start) & Int32(1)) != Int32(0) and warp == Int32(
                    self.warps - 1
                ):
                    tc = c_end - Int32(1)
                    tp0, tp1, tp2, tp3, tsb = self._load_chunk_n8(
                        w_row, s_row, tc, quad, s_kb_stride
                    )
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        tp0,
                        tp1,
                        tp2,
                        tp3,
                        tsb,
                        tc * Int32(64) + quad_off,
                    )
            else:
                c = c_start + warp
                if c < c_end:
                    p0, p1, p2, p3, sb = self._load_chunk_n8(
                        w_row, s_row, c, quad, s_kb_stride
                    )
                    nxt_c = c + Int32(self.warps)
                    while nxt_c < c_end:
                        np0, np1, np2, np3, nsb = self._load_chunk_n8(
                            w_row, s_row, nxt_c, quad, s_kb_stride
                        )
                        self._compute_chunk_n8(
                            acc,
                            x_row_ptr_a,
                            x_row_ptr_b,
                            cs_row_ptr_a,
                            cs_row_ptr_b,
                            x_group_off,
                            p0,
                            p1,
                            p2,
                            p3,
                            sb,
                            c * Int32(64) + quad_off,
                        )
                        p0, p1, p2, p3, sb = np0, np1, np2, np3, nsb
                        c = nxt_c
                        nxt_c = nxt_c + Int32(self.warps)
                    self._compute_chunk_n8(
                        acc,
                        x_row_ptr_a,
                        x_row_ptr_b,
                        cs_row_ptr_a,
                        cs_row_ptr_b,
                        x_group_off,
                        p0,
                        p1,
                        p2,
                        p3,
                        sb,
                        c * Int32(64) + quad_off,
                    )

            if cutlass.const_expr(self.warps > 1):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    wbase = (mt * self.warps + warp) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[(wbase + e) * _LANES + lane] = acc[mt, e]
                cute.arch.sync_threads()

            first_cta = self._owner_cta(tile_base)
            last_cta = self._owner_cta(tile_end - Int32(1))
            contrib = last_cta - first_cta + Int32(1)
            f0 = first_n + quad * Int32(2)
            f1 = f0 + Int32(1)

            if cutlass.const_expr(self.max_contrib == 1):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                        if cutlass.const_expr(self.warps > 1):
                            for w_i in cutlass.range_constexpr(self.warps):
                                wbase = (mt * self.warps + w_i) * 4
                                t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                        r_lo = Int32(mt * 16) + group
                        if r_lo < rows:
                            if f0 < Int32(self.rank):
                                out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t0.to(BFloat16)
                            if f1 < Int32(self.rank):
                                out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t1.to(BFloat16)
                        if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                            r_hi = r_lo + Int32(8)
                            if r_hi < rows:
                                if f0 < Int32(self.rank):
                                    out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t2.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t3.to(BFloat16)
            else:
                if contrib == Int32(1):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    wbase = (mt * self.warps + w_i) * 4
                                    t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                    t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                    t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                    t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                            r_lo = Int32(mt * 16) + group
                            if r_lo < rows:
                                if f0 < Int32(self.rank):
                                    out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t0.to(BFloat16)
                                if f1 < Int32(self.rank):
                                    out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t1.to(BFloat16)
                            if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                r_hi = r_lo + Int32(8)
                                if r_hi < rows:
                                    if f0 < Int32(self.rank):
                                        out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = t2.to(BFloat16)
                                    if f1 < Int32(self.rank):
                                        out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = t3.to(BFloat16)
                else:
                    slot = cid - first_cta
                    sbase = (
                        Int64(tile) * Int64(self.max_contrib) + Int64(slot)
                    ) * Int64(tile_elems)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if warp == Int32(mt % self.warps):
                            t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                            if cutlass.const_expr(self.warps > 1):
                                for w_i in cutlass.range_constexpr(self.warps):
                                    wbase = (mt * self.warps + w_i) * 4
                                    t0 = t0 + partials[(wbase + 0) * _LANES + lane]
                                    t1 = t1 + partials[(wbase + 1) * _LANES + lane]
                                    t2 = t2 + partials[(wbase + 2) * _LANES + lane]
                                    t3 = t3 + partials[(wbase + 3) * _LANES + lane]
                            vaddr = (
                                scratch_base
                                + (sbase + Int64((mt * _LANES + lane) * 4)) * Int64(4)
                            )
                            _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
                    cute.arch.sync_threads()
                    flag_addr = flags_base + Int64(tile) * Int64(4)
                    if Int32(tid) == 0:
                        old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                        last_flag[Int32(0)] = (
                            Uint32(1)
                            if old == Uint32(contrib - Int32(1))
                            else Uint32(0)
                        )
                    cute.arch.sync_threads()
                    if last_flag[Int32(0)] == Uint32(1):
                        tbase = (
                            Int64(tile) * Int64(self.max_contrib) * Int64(tile_elems)
                        )
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            if warp == Int32(mt % self.warps):
                                s0 = Float32(0.0)
                                s1 = Float32(0.0)
                                s2 = Float32(0.0)
                                s3 = Float32(0.0)
                                lane_off = Int64((mt * _LANES + lane) * 4)
                                sp = Int32(0)
                                while sp < contrib:
                                    raddr = (
                                        scratch_base
                                        + (
                                            tbase
                                            + Int64(sp) * Int64(tile_elems)
                                            + lane_off
                                        )
                                        * Int64(4)
                                    )
                                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                    s0 = s0 + v0
                                    s1 = s1 + v1
                                    s2 = s2 + v2
                                    s3 = s3 + v3
                                    sp = sp + Int32(1)
                                r_lo = Int32(mt * 16) + group
                                if r_lo < rows:
                                    if f0 < Int32(self.rank):
                                        out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = s0.to(BFloat16)
                                    if f1 < Int32(self.rank):
                                        out[Int64(r_lo) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = s1.to(BFloat16)
                                if cutlass.const_expr(self.max_rows > mt * 16 + 8):
                                    r_hi = r_lo + Int32(8)
                                    if r_hi < rows:
                                        if f0 < Int32(self.rank):
                                            out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f0)] = s2.to(BFloat16)
                                        if f1 < Int32(self.rank):
                                            out[Int64(r_hi) * Int64(self.total_out_cols) + Int64(g_col_base + f1)] = s3.to(BFloat16)
                        cute.arch.sync_threads()
                        if Int32(tid) == 0:
                            _st_global_release_u32(flag_addr, Uint32(0))

            if seg_end < end_idx:
                cute.arch.sync_threads()
            cur_idx = seg_end


@program_cache
def _compile_grouped_woa_streamk_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    num_ctas: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
):
    compiled_max_rows = (
        8 if int(max_rows) <= 8 else (((int(max_rows) + 15) // 16) * 16)
    )
    num_ctas = int(num_ctas)
    warps = max(1, min(int(warps), 8))
    fuse_inv_rope = bool(fuse_inv_rope)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = GroupedWoaStreamKTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_rows=compiled_max_rows,
        num_ctas=num_ctas,
        warps=warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        compiled_max_rows,
        num_ctas,
        warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        sm89_dequant,
        cache_hint,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(rope_dim),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_streamk_tc_gemv", 1, key
            ),
        )

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
    ):
        pos_ptr = (
            make_ptr(
                pos_ct,
                positions.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if positions_dtype == "int64" else 4,
            )
            if positions is not None
            else make_ptr(
                pos_ct, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
            )
        )
        cs_ptr = (
            make_ptr(
                Float32, cos_sin.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if cos_sin is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        cs_stride = Int64(cos_sin.stride(0)) if cos_sin is not None else Int64(rope_dim)
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                pos_ptr,
                cs_ptr,
                make_ptr(
                    Uint8, w_values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    w_scale_mma.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                cs_stride,
                Int32(1 if w_scale_mma.ndim == 3 else 0),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)


@program_cache
def _compile_grouped_woa_tc_gemv_cached(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    n_per_cta: int = 16,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool = False,
):
    n_per_cta = int(n_per_cta)
    compiled_max_rows = ((int(max_rows) + 7) // 8) * 8
    max_m_tiles = (
        (compiled_max_rows + 15) // 16
        if n_per_cta == 8
        else (compiled_max_rows + 7) // 8
    )
    eff_warps = effective_mxfp8_tc_gemv_warps(group_width, split_k, warps)
    fuse_inv_rope = bool(fuse_inv_rope)
    sm89_dequant = str(sm89_dequant)
    cache_hint = str(cache_hint)
    w12d_flag = bool(w12d)
    pos_ct = Int64 if positions_dtype == "int64" else Int32
    kernel = GroupedWoaTCGemvKernel(
        groups=groups,
        rank=rank,
        group_width=group_width,
        max_m_tiles=max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        n_per_cta=n_per_cta,
        max_rows=compiled_max_rows,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
    )
    key = (
        int(groups),
        int(rank),
        int(group_width),
        compiled_max_rows,
        int(split_k),
        eff_warps,
        fuse_inv_rope,
        int(head_dim) if fuse_inv_rope else 0,
        int(nope_dim) if fuse_inv_rope else 0,
        int(rope_dim) if fuse_inv_rope else 0,
        positions_dtype if fuse_inv_rope else "",
        n_per_cta,
        sm89_dequant,
        cache_hint,
        w12d_flag,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            pos_ct,
            16,
            cute.AddressSpace.gmem,
            assumed_align=8 if positions_dtype == "int64" else 4,
        ),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(rope_dim),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.wo_projection.grouped_woa_tc_gemv", 8, key
            ),
        )

    def run(
        source,
        positions,
        cos_sin,
        w_values,
        w_scale_mma,
        tmp_out,
        scratch,
        flags,
        stream,
    ):
        pos_ptr = (
            make_ptr(
                pos_ct,
                positions.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=8 if positions_dtype == "int64" else 4,
            )
            if positions is not None
            else make_ptr(
                pos_ct, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8
            )
        )
        cs_ptr = (
            make_ptr(
                Float32, cos_sin.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if cos_sin is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        cs_stride = Int64(cos_sin.stride(0)) if cos_sin is not None else Int64(rope_dim)
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, tmp_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                pos_ptr,
                cs_ptr,
                make_ptr(
                    Uint8, w_values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    w_scale_mma.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    tmp_out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                cs_stride,
                Int32(1 if w_scale_mma.ndim == 3 else 0),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)


def compile_grouped_woa_tc_gemv(
    ordinal: int,
    groups: int,
    rank: int,
    group_width: int,
    max_rows: int,
    split_k: int,
    warps: int,
    fuse_inv_rope: bool = False,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    positions_dtype: str = "int64",
    n_per_cta: int = 16,
    sm89_dequant: str = "f32",
    cache_hint: str = "stream",
    w12d: bool | None = None,
):
    """Compile grouped WO-A TC-GEMV (or wave-exact Stream-K when ``split_k < 0``)."""
    is_sm89 = target_is_pre_hopper()
    if int(split_k) < 0:
        num_ctas = abs(int(split_k)) * _mxfp8_device_sm_count(ordinal)
        return _compile_grouped_woa_streamk_tc_gemv_cached(
            ordinal,
            groups,
            rank,
            group_width,
            max_rows,
            num_ctas,
            warps,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            positions_dtype=positions_dtype,
            sm89_dequant=sm89_dequant,
            cache_hint=cache_hint,
        )
    w12d_flag = (
        (sm89_w12d_gemv_enabled() and is_sm89)
        if w12d is None
        else (bool(w12d) and is_sm89)
    )
    return _compile_grouped_woa_tc_gemv_cached(
        ordinal,
        groups,
        rank,
        group_width,
        max_rows,
        split_k,
        warps,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        positions_dtype=positions_dtype,
        n_per_cta=n_per_cta,
        sm89_dequant=sm89_dequant,
        cache_hint=cache_hint,
        w12d=w12d_flag,
    )


compile_grouped_woa_tc_gemv.cache_clear = _compile_grouped_woa_tc_gemv_cached.cache_clear
compile_grouped_woa_tc_gemv.cache_info = _compile_grouped_woa_tc_gemv_cached.cache_info
